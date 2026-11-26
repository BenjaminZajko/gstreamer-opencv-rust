//! Meranie celkového oneskorenia obrazu pri otáčaní: kamera dostane príkaz otáčať sa a meria sa,
//! kedy sa to prejaví v obraze (rozdiel snímok), oproti času príkazu. Oneskorenie z kamery =
//! príchod snímky s pohybom − (príkaz + rozbeh motora ~65 ms) − oneskorenie v našom spracovaní.
//!
//!   ptz_lag            # 4 pokusy, potom kamera domov (STREAM=stream1)

use std::time::{Duration, Instant};

use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_video as gst_video;
use object_detect::ptz::{load_camera_conf, Ptz};
use object_detect::video_io::{self, Codec};
use opencv::{core::Mat, imgproc};

fn small_gray(m: &Mat) -> object_detect::Result<Mat> {
    let mut s = Mat::default();
    imgproc::resize(m, &mut s, opencv::core::Size::new(320, 90), 0.0, 0.0, imgproc::INTER_AREA)?;
    let mut g = Mat::default();
    imgproc::cvt_color_def(&s, &mut g, imgproc::COLOR_BGR2GRAY)?;
    Ok(g)
}

fn diff(a: &Mat, b: &Mat) -> object_detect::Result<f64> {
    let mut d = Mat::default();
    opencv::core::absdiff(a, b, &mut d)?;
    Ok(opencv::core::mean_def(&d)?[0])
}

#[tokio::main]
async fn main() -> object_detect::Result<()> {
    gst::init()?;
    let conf = load_camera_conf()?;
    let stream = std::env::var("STREAM").unwrap_or_else(|_| "stream1".into());
    let url = format!("rtsp://{}:{}@{}:554/{}", conf.user, conf.pass, conf.ip, stream);
    let (pipeline, sink) = video_io::open_live_input(&url, Codec::H265, 2560)?;
    pipeline.set_state(gst::State::Playing)?;
    let ptz = Ptz::connect(&conf).await?;
    let home = (-0.021f32, -0.714f32);
    ptz.goto(home.0 - 0.08, home.1).await?;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    ptz.goto(home.0, home.1).await?;
    tokio::time::sleep(Duration::from_millis(2000)).await;

    // snímky čítané v samostatnom vlákne: (čas príchodu do aplikácie, oneskorenie v pipeline ms, obraz)
    let (tx, rx) = std::sync::mpsc::channel::<(Instant, f64, Mat)>();
    let p2 = pipeline.clone();
    std::thread::spawn(move || {
        while let Ok(sample) = sink.pull_sample() {
            let Some(buffer) = sample.buffer() else { continue };
            let Some(caps) = sample.caps() else { continue };
            let Ok(info) = gst_video::VideoInfo::from_caps(caps) else { continue };
            let lag = match (p2.current_running_time(), buffer.pts()) {
                (Some(now), Some(pts)) => (now.nseconds() as f64 - pts.nseconds() as f64) / 1e6,
                _ => f64::NAN,
            };
            if let Ok(m) = video_io::buffer_to_mat(buffer, &info) {
                if let Ok(g) = small_gray(&m) {
                    if tx.send((Instant::now(), lag, g)).is_err() {
                        break;
                    }
                }
            }
        }
    });

    // oneskorenie v našom spracovaní a fps v pokoji (5 s)
    {
        let t0 = Instant::now();
        let (mut n, mut sum, mut mx) = (0, 0.0, 0.0f64);
        while t0.elapsed() < Duration::from_secs(5) {
            let (_, lag, _) = rx.recv()?;
            n += 1;
            sum += lag;
            mx = mx.max(lag);
        }
        println!("spracovanie: {:.1} fps, oneskorenie v pipeline priemer {:.0} ms, max {:.0} ms", n as f64 / 5.0, sum / n as f64, mx);
        if std::env::var("ONLY_PIPE").is_ok() {
            pipeline.set_state(gst::State::Null)?;
            return Ok(());
        }
    }
    let mut results = vec![];
    for k in 0..6 {
        let dir = if k % 2 == 0 { -0.5f32 } else { 0.5 };
        // pokoj: základný šum rozdielu snímok
        let t_end = Instant::now() + Duration::from_millis(1500);
        let mut prev: Option<Mat> = None;
        let mut noise: Vec<f64> = vec![];
        while Instant::now() < t_end {
            let (_, _, g) = rx.recv()?;
            if let Some(p) = &prev {
                noise.push(diff(p, &g)?);
            }
            prev = Some(g);
        }
        while let Ok((_, _, g)) = rx.try_recv() {
            prev = Some(g);
        }
        noise.sort_by(|a, b| a.total_cmp(b));
        let base = noise.get(noise.len() * 9 / 10).copied().unwrap_or(1.0);
        let t_cmd = Instant::now();
        ptz.continuous(dir, 0.0).await?;
        let mut found = None;
        while t_cmd.elapsed() < Duration::from_millis(2500) {
            let (ta, lag, g) = rx.recv()?;
            if let Some(p) = &prev {
                let d = diff(p, &g)?;
                if found.is_none() && ta > t_cmd && d > 2.0 * base + 1.0 {
                    found = Some(((ta - t_cmd).as_secs_f64() * 1e3, lag));
                }
            }
            prev = Some(g);
            if found.is_some() && t_cmd.elapsed() > Duration::from_millis(1200) {
                break;
            }
        }
        ptz.stop().await?;
        match found {
            Some((ms, lag)) => {
                let cam = ms - 65.0 - lag;
                println!("pokus {}: pohyb v obraze {ms:.0} ms po príkaze; z toho naše spracovanie {lag:.0} ms → kamera+sieť ≈ {cam:.0} ms", k + 1);
                results.push((ms, cam));
            }
            None => println!("pokus {}: pohyb v obraze nenájdený", k + 1),
        }
        tokio::time::sleep(Duration::from_millis(2500)).await;
    }
    if !results.is_empty() {
        let n = results.len() as f64;
        println!(
            "priemer: obraz sa pohne {:.0} ms po príkaze, oneskorenie kamery+siete {:.0} ms",
            results.iter().map(|r| r.0).sum::<f64>() / n,
            results.iter().map(|r| r.1).sum::<f64>() / n
        );
    }
    ptz.goto(home.0 - 0.08, home.1).await?;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    ptz.goto(home.0, home.1).await?;
    pipeline.set_state(gst::State::Null)?;
    Ok(())
}
