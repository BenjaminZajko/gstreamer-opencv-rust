//! Živá detekcia: kamera (RTSP) -> detekcia (OpenCV/YOLOX) -> vlastný RTSP server.
//! Na výsledok sa pripojíš z VLC: rtsp://<ip-tohto-macu>:8554/detect
//!
//!   LIVE_INPUT=rtsp://user:heslo@192.168.0.100:554/stream1 \
//!     cargo run --release --bin object_detect_live -- [--mode people] [--port 8554] [--mount /detect]
//!
//! Dva režimy:
//!   * bez `--line`: detekcia s rámčekmi (people/objects/motion). Beží len kým sa niekto pozerá.
//!   * s `--line`: počítanie áut a ľudí, ktorí prejdú cez zvislú čiaru. Beží stále (aj keď sa nik
//!     nepozerá), vo videu je celý záber; detekcia sa robí na výreze `--roi`. Prechody sa ukladajú
//!     do `--out-dir` (live_<čas>_events.csv, live_counts.txt).
//!
//! Zdroj môže byť rtsp://... (kamera), file:/cesta/video.mp4 (súbor v reálnom tempe) alebo test:ball.

use std::{
    fs::{self, OpenOptions},
    io::Write,
    thread::sleep,
    time::{Duration, Instant},
};

use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_video as gst_video;
use opencv::prelude::*;
use object_detect::{
    anchor::AnchorConfig,
    args::{parse_live_args, LiveArgs},
    counter::{CrossEvent, Group, LineCounter, COUNTED_CLASSES},
    detector::Detector,
    dewarp::{DewarpParams, LazyDewarp},
    history::{Clock, ObjectLog},
    follow::{DigitalZoom, FollowConfig, FollowState, Follower, Seen},
    ptz::{load_camera_conf, PtzWorker},
    draw,
    live_count::Session,
    rtsp_out::{ensure_port_free, RtspOutput},
    scene::{SceneConfig, SceneCounter},
    speed::GroundModel,
    video_io, Result,
};

fn main() -> Result<()> {
    let args = parse_live_args()?;
    ensure_port_free(args.port)?; // chyba hneď, nie až po pripojení ku kamere
    gst::init()?;
    match args.line {
        Some(line) => run_counting(&args, line),
        None => run_detection(&args),
    }
}

/// Pri výpadku zdroja (kamera sa reštartovala, Wi-Fi...) sa po chvíli pripojíme znova.
fn retry_pause() {
    eprintln!("skúsim znova o 3 s");
    sleep(Duration::from_secs(3));
}

/// Režim bez počítania: rámčeky okolo detekcií, len kým sa niekto pozerá.
fn run_detection(args: &LiveArgs) -> Result<()> {
    let mut detector = Detector::new(args.mode, &args.model, args.conf)?;
    let mut output: Option<RtspOutput> = None; // vznikne pri prvej snímke (poznáme rozmery)
    let mut frames = 0u64;

    loop {
        match video_io::open_live_input(&args.input, args.codec, args.width) {
            Ok((pipeline, sink)) => {
                eprintln!("zdroj pripojený");
                let (mut window_start, mut window_frames) = (Instant::now(), 0u32);

                // pull_sample vráti Err, keď stream skončí alebo zlyhá
                while let Ok(sample) = sink.pull_sample() {
                    let buffer = sample.buffer().ok_or("snímka bez buffera")?;
                    let info = gst_video::VideoInfo::from_caps(sample.caps().ok_or("snímka bez caps")?)?;

                    // Server sa spustí až teraz, lebo potrebuje poznať rozmery snímok.
                    if output.is_none() {
                        output = Some(RtspOutput::start(args.port, &args.mount, &info, args.fps, args.bitrate)?);
                        println!(
                            "RTSP server beží: rtsp://<ip-tohto-macu>:{}{}  ({}x{}, režim {:?})",
                            args.port, args.mount, info.width(), info.height(), args.mode
                        );
                    }
                    let out = output.as_ref().unwrap();

                    // Nik sa nepozerá -> detekciu preskočíme (šetrí CPU), snímky len zahadzujeme.
                    if !out.has_client() {
                        continue;
                    }

                    let mut frame = video_io::buffer_to_mat(buffer, &info)?;
                    let dets = detector.detect(&frame)?;
                    draw::draw(&mut frame, &dets, frames)?;
                    out.push(video_io::mat_to_untimed_buffer(&frame, &info)?)?;

                    frames += 1;
                    window_frames += 1;
                    if window_start.elapsed() >= Duration::from_secs(10) {
                        let fps = window_frames as f64 / window_start.elapsed().as_secs_f64();
                        println!("{fps:.1} fps, {} detekcií na poslednej snímke", dets.len());
                        (window_start, window_frames) = (Instant::now(), 0);
                    }
                }
                let _ = pipeline.set_state(gst::State::Null);
                eprintln!("zdroj sa prerušil");
            }
            Err(e) => eprintln!("zdroj sa nepodarilo otvoriť ({e})"),
        }
        retry_pause();
    }
}

/// Zápis prechodov: CSV (každý prechod) a textový súhrn (aktuálne počty).
struct CountLog {
    csv_path: String,
    counts_path: String,
    started: String,
}

impl CountLog {
    fn new(out_dir: &str) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        let now = chrono::Local::now();
        let log = CountLog {
            csv_path: format!("{out_dir}/live_{}_events.csv", now.format("%Y%m%d_%H%M%S")),
            counts_path: format!("{out_dir}/live_counts.txt"),
            started: now.format("%Y-%m-%d %H:%M:%S").to_string(),
        };
        fs::write(&log.csv_path, "cas,track_id,skupina,smer,spolu_auta,spolu_ludia,rychlost_kmh\n")?;
        Ok(log)
    }

    /// Pripíše prechod do CSV a prepíše súhrn.
    fn record(&self, ev: &CrossEvent, c: &LineCounter) -> Result<()> {
        let mut f = OpenOptions::new().append(true).open(&self.csv_path)?;
        writeln!(
            f,
            "{},{},{},{},{},{},{}",
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
            ev.track,
            ev.group.name(),
            ev.direction.name(),
            c.total(Group::Vehicle),
            c.total(Group::Person),
            ev.speed_kmh.map(|v| format!("{v:.1}")).unwrap_or_default()
        )?;
        self.write_counts(c)
    }

    fn write_counts(&self, c: &LineCounter) -> Result<()> {
        let text = format!(
            "Počítanie od: {}\nPosledná zmena: {}\n\n{}",
            self.started,
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
            c.summary()
        );
        fs::write(&self.counts_path, text)?;
        Ok(())
    }
}

/// Režim počítania: celý záber vo výstupe, detekcia na výreze, stále zapnuté.
///
/// Čiara a výrez sú ukotvené k scéne (modul `anchor`, pozri `scene::SceneCounter`).
fn run_counting(args: &LiveArgs, line: f64) -> Result<()> {
    let log = CountLog::new(&args.out_dir)?;
    let cfg = scene_config(args, line)?;

    // všetko, čo závisí od rozmerov snímky, sa pripraví pri prvej snímke
    let mut scene: Option<(SceneCounter, RtspOutput)> = None;
    // voliteľný záznam polohy čiary (na meranie stability ukotvenia)
    let mut anchor_log: Option<std::fs::File> = if args.anchor_log {
        let mut f = std::fs::File::create(format!("{}/anchor_log.csv", args.out_dir))?;
        writeln!(f, "frame,cas_s,rezim,sledovanie,body,ciara_hore_x,ciara_hore_y,ciara_dole_x,ciara_dole_y,podpis_bodov,pocet_bodov,zabery,aktivny,zaloha,pohyb_px,kamera_stoji,zmrazene")?;
        Some(f)
    } else {
        None
    };
    // relácia diváka: panel a čísla objektov začínajú od nuly, keď sa pripojí divák
    let mut session: Option<Session> = None;
    let start = Instant::now();
    let mut dewarp = args.dewarp.as_deref().map(DewarpParams::load).transpose()?.map(LazyDewarp::new);
    // história objektov: JPG každého objektu + historia.csv (out/objekty)
    let mut history = args.history.then(|| ObjectLog::new(&format!("{}/objekty", args.out_dir), "", Clock::Wall)).transpose()?;
    // sledovanie auta otáčaním kamery (ONVIF): aktuálna poloha kamery je domov
    let ptz = if args.follow {
        let w = PtzWorker::start(load_camera_conf()?, args.ptz_home.map(|(p, t)| (p as f32, t as f32)))?;
        println!("PTZ: kamera pripojená, domovská poloha pan {:+.3} tilt {:+.3}", w.home.0, w.home.1);
        Some(w)
    } else {
        None
    };
    let mut follower: Option<Follower> = None;
    let mut zoom: Option<DigitalZoom> = None;
    let mut follow_state = FollowState::Waiting;
    let ocr_dir: Option<String> = std::env::var("OCR_DIR").ok().filter(|d| !d.is_empty());
    let mut ocr_pass: Option<(u32, String)> = None;
    // mobil ako druhá kamera na EČV (PHONE_URL): fotí, keď je sledované auto v jeho zornom poli
    let phone = object_detect::phone::PhoneConfig::from_env();
    let mut phone_pass: Option<object_detect::phone::PhonePass> = None;
    if let Some(ph) = phone.as_ref() {
        if let Some(z) = ph.zoom {
            ph.set_zoom(z);
        }
        println!("mobil: fotí autá v uhle {:.0}° až {:.0}° (od domovskej polohy), do {}", ph.az.0, ph.az.1, ph.dir);
    }
    let cam_lag: f64 = std::env::var("PTZ_CAM_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(0.30);
    // pri čakaní sa kreslia len objekty, ktoré sa naozaj pohli (nie zaparkované autá, ktorým
    // tracker stále mení číslo, ani prázdne dokreslené rámčeky): prvá poloha stredu každého čísla
    let mut first_pos: std::collections::HashMap<u32, (f64, f64)> = std::collections::HashMap::new();
    let mut moved_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    // kontrola domova podľa obrazu: rovná snímka ulice z kalibrácie (sivá, 1280 px)
    // iný domov než pri kalibrácii (PTZ_HOME_CHECK=0): obraz sa so snímkou nekontroluje
    // (snapshot_4k.jpg z kalibrácie + home_snapshot_*.jpg, napr. zimná so snehom – stačí zhoda s jednou)
    let home_ref: Option<Vec<opencv::core::Mat>> = if args.follow && std::env::var("PTZ_HOME_CHECK").map_or(true, |v| v != "0") {
        args.dewarp.as_deref().and_then(|d| {
            let dir = std::path::Path::new(d).parent()?.to_path_buf();
            let mut paths = vec![dir.join("snapshot_4k.jpg")];
            if let Ok(rd) = std::fs::read_dir(&dir) {
                let mut extra: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("home_snapshot_") && n.ends_with(".jpg"))).collect();
                extra.sort();
                paths.extend(extra);
            }
            let refs: Vec<opencv::core::Mat> = paths
                .iter()
                .filter_map(|p| {
                    let img = opencv::imgcodecs::imread(p.to_str()?, opencv::imgcodecs::IMREAD_GRAYSCALE).ok()?;
                    if img.empty() {
                        return None;
                    }
                    let mut g = opencv::core::Mat::default();
                    opencv::imgproc::resize(&img, &mut g, opencv::core::Size::new(1280, 720), 0.0, 0.0, opencv::imgproc::INTER_AREA).ok()?;
                    Some(g)
                })
                .collect();
            (!refs.is_empty()).then_some(refs)
        })
    } else {
        None
    };
    if args.follow && home_ref.is_none() && std::env::var("PTZ_HOME_CHECK").map_or(true, |v| v != "0") {
        println!("UPOZORNENIE: chýba snímka ulice (snapshot_4k.jpg vedľa dewarp.json) – domov sa podľa obrazu nekontroluje");
    }
    let mut saved_home = false;
    let mut home_weather_note = false;
    let (mut waiting_since, mut last_home_check, mut home_fails, mut home_blocked) = (0.0f64, f64::NEG_INFINITY, 0u32, false);
    // pri sledovaní: detekcia beží na celom fisheye (vidí aj okraje, auto zachytí skôr), rovný
    // obraz je len na zobrazenie; model objektívu dáva uhol auta a prepočet rámčekov
    let dw_params = args.dewarp.as_deref().map(DewarpParams::load).transpose()?;
    let mut display_dw = if args.follow { dewarp.take() } else { None };
    if args.follow && dw_params.is_none() {
        return Err("sledovanie (--follow) potrebuje model objektívu: --dewarp calib/dewarp/dewarp.json".into());
    }
    // výška kamery (model z kalibrácie vedľa dewarp.json): poloha auta na ceste -> predpoveď jazdy
    let cam_h = args
        .dewarp
        .as_deref()
        .map(|d| std::path::Path::new(d).with_file_name("camera_model.json"))
        .and_then(|p| GroundModel::load(p.to_str()?).ok())
        .map(|m| m.h);
    if args.follow {
        match cam_h {
            Some(h) => println!("sledovanie: predpoveď jazdy po ceste (kamera {h:.2} m nad zemou)"),
            None => println!("sledovanie: bez modelu cesty (chýba camera_model.json), len podľa uhla"),
        }
    }

    loop {
        match video_io::open_live_input(&args.input, args.codec, args.detect_width) {
            Ok((pipeline, sink)) => {
                eprintln!("zdroj pripojený");
                let (mut window_start, mut window_frames) = (Instant::now(), 0u32);
                // oneskorenie snímky za reálnym časom (ms), na kontrolu, či nič nezaostáva
                let (mut lag_sum, mut lag_max) = (0.0f64, 0.0f64);
                // čas snímky: podľa časovej značky z kamery (nie podľa toho, kedy sme ju stihli
                // spracovať – to kolíše a kazí rýchlosť), vyhladený (pozri FrameClock);
                // po opätovnom pripojení plynie ďalej
                let mut pts0: Option<(f64, f64)> = None;
                let mut clock = object_detect::speed::FrameClock::new();
                let mut prof = [0.0f64; 6];

                while let Ok(sample) = sink.pull_sample() {
                    let pulled = Instant::now();
                    let buffer = sample.buffer().ok_or("snímka bez buffera")?;
                    let info = gst_video::VideoInfo::from_caps(sample.caps().ok_or("snímka bez caps")?)?;
                    let frame_hi = video_io::buffer_to_mat(buffer, &info)?;
        // rovný obraz bez fisheye: všetko ďalej (detekcia, rýchlosť, kreslenie) beží na ňom
        // (pri sledovaní nie – vtedy je `dewarp` prázdny a rovný obraz je len na zobrazenie)
        let frame_hi = match dewarp.as_mut() {
            Some(d) => d.apply(&frame_hi)?,
            None => frame_hi,
        };

                    if scene.is_none() {
                        let detector = Detector::yolo_with_classes_on(&args.model, args.conf, &COUNTED_CLASSES, args.engine)?;
                        let (sc, notes) = SceneCounter::new(detector, &cfg, &frame_hi)?;
                        notes.iter().for_each(|n| eprintln!("{n}"));
                        let output = RtspOutput::start(args.port, &args.mount, sc.info_out(), args.fps, args.bitrate)?;
                        let (r, o) = (sc.roi_static(), sc.info_out());
                        println!(
                            "RTSP server beží: rtsp://<ip-tohto-macu>:{}{}  (záber {}x{}, detekcia na {}x{} px, čiara pri {:.0} % šírky, ukotvenie {})",
                            args.port, args.mount, o.width(), o.height(), r.width, r.height, line * 100.0,
                            if sc.anchor().is_some() { "zapnuté" } else { "vypnuté" }
                        );
                        println!("Počítanie beží stále; záznam prechodov: {}", log.csv_path);
                        log.write_counts(sc.counter())?;
                        scene = Some((sc, output));
                    }
                    let (sc, output) = scene.as_mut().unwrap();

                    // 0) + 1) ukotvenie, detekcia na výreze, počítanie (vždy, aj keď sa nik nepozerá)
                    let frame_idx = sc.frames();
                    let now_s = start.elapsed().as_secs_f64();
                    let time_s = match buffer.pts() {
                        Some(pts) => {
                            let p = pts.nseconds() as f64 / 1e9;
                            let (base, p0) = *pts0.get_or_insert((now_s, p));
                            clock.next(base + (p - p0))
                        }
                        None => now_s,
                    };
                    // otočená kamera: sledovanie objektov v súradniciach "ako keby kamera stála"
                    if let (Some(ptz), Some(p)) = (ptz.as_ref(), dw_params.as_ref()) {
                        let px_per_deg = p.lens_f / p.width * sc.out_size().width as f64 * std::f64::consts::PI / 180.0;
                        let pan = ptz.pan_from_home_deg(FollowConfig::default().deg_per_unit).map(|(d, _)| d).unwrap_or(0.0);
                        sc.set_ref_shift(pan * px_per_deg);
                    }
                    let t_det0 = Instant::now();
                    let mut step = sc.step(&frame_hi, time_s)?;
                    prof[1] += t_det0.elapsed().as_secs_f64();
                    step.notes.iter().for_each(|n| println!("{n}"));
                    if let Some(photo) = &step.reference_photo {
                        let path = format!("{}/anchor_reference.jpg", args.out_dir);
                        opencv::imgcodecs::imwrite(&path, photo, &opencv::core::Vector::new())?;
                        println!("referenčná fotka: {path}");
                    }
                    if let (Some(f), true, Some(a)) = (anchor_log.as_mut(), step.anchor_updated, sc.anchor()) {
                        let line_ref = sc.line_ref();
                        let (t, bt) = (a.to_current(line_ref.0), a.to_current(line_ref.1));
                        // podpis zobrazených bodov: ak sa nemení, body sa nehýbu
                        let shown = a.points(40);
                        let sig: f64 = shown.iter().map(|p| (p.x + p.y) as f64).sum();
                        writeln!(
                            f,
                            "{frame_idx},{:.2},{:?},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{:.3},{},{}",
                            start.elapsed().as_secs_f64(), a.mode(), a.tracking(), a.inliers(), t.0, t.1, bt.0, bt.1, sig, shown.len(),
                            a.keyframes(), a.active_key(), a.in_fallback(), a.motion(), a.camera_static(), a.frozen()
                        )?;
                    }
                    for ev in &step.events {
                        log.record(ev, sc.counter())?;
                        println!("{} {}{}  (autá {}, ľudia {})", ev.group.name(), ev.direction.name(), ev.speed_text(),
                            sc.counter().total(Group::Vehicle), sc.counter().total(Group::Person));
                    }

                    // sledovanie auta: uhol každého auta z fisheye, príkaz kamere, rámčeky do rovného obrazu
                    let mut follow_target = None;
                    let mut follow_dir = 0;
                    let mut frame_view: Option<opencv::core::Mat> = None;
                    if let (Some(ptz), Some(p)) = (ptz.as_ref(), dw_params.as_ref()) {
                        let k = p.width / sc.out_size().width as f64; // px záberu -> px modelu (3840)
                        let (ow, oh) = (sc.out_size().width as f64, sc.out_size().height as f64);
                        let mut seen = Vec::with_capacity(step.items.len());
                        let mut visible = Vec::with_capacity(step.items.len());
                        for mut it in std::mem::take(&mut step.items) {
                            let r = it.rect;
                            // dokreslený rámček (sieť objekt v tejto snímke nenašla) nereaguje na
                            // otáčanie kamery – riadenie ho nepoužije, len sa nakreslí
                            if !step.detected.contains(&it.id) {
                                if let Some(m) = map_rect_to_view(p, r, k, ow, oh) {
                                    it.rect = m;
                                    visible.push(it);
                                }
                                continue;
                            }
                            let az = p.azimuth_deg((r.x as f64 + r.width as f64 / 2.0) * k, (r.y as f64 + r.height as f64 / 2.0) * k);
                            // auto na kraji fisheye, ktoré v rovnom obraze nie je: sleduje sa, ale nekreslí
                            let view = map_rect_to_view(p, r, k, ow, oh);
                            // mimo rovného obrazu: na zoom sa použije okraj na tej strane
                            let edge = opencv::core::Rect::new(if az < 0.0 { 0 } else { (ow as i32 - 120).max(0) }, (oh as i32 / 2 - 60).max(0), 120, 120);
                            // poloha na ceste: stred spodku rámčeka (kolesá) cez model objektívu
                            let ground = cam_h.and_then(|h| p.ground_point((r.x as f64 + r.width as f64 / 2.0) * k, (r.y + r.height) as f64 * k, h));
                            seen.push(Seen { id: it.id, group: it.group, rect: view.unwrap_or(edge), az, src_rect: r, ground });
                            if let Some(m) = view {
                                it.rect = m;
                                visible.push(it);
                            }
                        }
                        step.items = visible;
                        let fol = follower.get_or_insert_with(|| Follower::new(FollowConfig::from_env()));
                        // skutočná poloha kamery (hlásená cez ONVIF) namiesto odhadu z príkazov
                        fol.set_measured_pan(ptz.pan_from_home_deg(FollowConfig::default().deg_per_unit));
                        // oneskorenie obrazu: kamera + sieť + dekódovanie (~0,3 s, `ptz_lag`, PTZ_CAM_LAG)
                        // + čas od prevzatia snímky (detekcia)
                        fol.set_lag(cam_lag + pulled.elapsed().as_secs_f64());
                        // kamera nepozerá na ulicu (stratila polohu): nesleduje sa, kým sa to nenapraví
                        if home_blocked {
                            seen.clear();
                        }
                        let fs = fol.update(&seen, time_s);
                        // v ďalšej snímke detekcia aj na výreze okolo auta v plnom rozlíšení (vzdialené auto)
                        sc.set_focus(fs.focus);
                        if let Some(cmd) = fs.command.clone() {
                            ptz.send(cmd);
                        }
                        if fs.state != follow_state {
                            match &fs.state {
                                FollowState::Tracking { id: u32::MAX, .. } => println!("číslo auta prešlo na iný objekt – hľadám sledované auto podľa jazdy"),
                                FollowState::Tracking { id, dir } => {
                                    println!("sledujem auto #{id} ({})", if *dir > 0 { "zľava doprava" } else { "sprava doľava" })
                                }
                                FollowState::Returning { .. } => println!("auto preč, kamera sa vracia domov"),
                                FollowState::Waiting => println!("čakám na auto"),
                            }
                            follow_state = fs.state.clone();
                        }
                        // test EČV (OCR_DIR): každá snímka sledovaného auta v plnom rozlíšení do
                        // <OCR_DIR>/<čas začiatku>_auto<id>/ (číslo snímky, natočenie kamery, šírka auta)
                        if let (Some(dir), FollowState::Tracking { id, .. }) = (ocr_dir.as_ref(), &fs.state) {
                            if let Some(sn) = seen.iter().find(|s| s.id == *id) {
                                let folder = ocr_pass.get_or_insert_with(|| (*id, format!("{dir}/{}_auto{id}", chrono_now())));
                                if folder.0 != *id && !folder.1.contains(&format!("auto{id}")) {
                                    folder.1 = format!("{}_auto{id}", folder.1);
                                    folder.0 = *id;
                                }
                                let _ = std::fs::create_dir_all(&folder.1);
                                // rámček je v súradniciach záberu (out_size) -> plné rozlíšenie snímky
                                let kx = frame_hi.cols() as f64 / sc.out_size().width as f64;
                                let ky = frame_hi.rows() as f64 / sc.out_size().height as f64;
                                let r0 = sn.src_rect;
                                let r = opencv::core::Rect::new((r0.x as f64 * kx) as i32, (r0.y as f64 * ky) as i32, (r0.width as f64 * kx) as i32, (r0.height as f64 * ky) as i32);
                                let pad = (r.width / 8).max(16);
                                let c = opencv::core::Rect::new(r.x - pad, r.y - pad, r.width + 2 * pad, r.height + 2 * pad)
                                    & opencv::core::Rect::new(0, 0, frame_hi.cols(), frame_hi.rows());
                                if c.width > 32 && c.height > 32 {
                                    if let Ok(crop) = opencv::core::Mat::roi(&frame_hi, c).and_then(|m| m.try_clone()) {
                                        let f = format!("{}/f{:05}_pan{:+04.0}_w{}.jpg", folder.1, sc.frames(), fol.pan_deg(), r.width);
                                        let _ = opencv::imgcodecs::imwrite(&f, &crop, &opencv::core::Vector::from_slice(&[opencv::imgcodecs::IMWRITE_JPEG_QUALITY, 97]));
                                    }
                                }
                            }
                        } else if let Some((_, folder)) = ocr_pass.take() {
                            // prejazd skončil: EČV z jeho záberov (spredu aj zozadu) v pozadí,
                            // výsledok sa pripíše do <OCR_DIR>/ecv_zoznam.csv
                            if let Some(dir) = ocr_dir.as_ref() {
                                let base = folder.split("_auto").next().unwrap_or(&folder).to_string();
                                let mut dirs: Vec<String> = std::fs::read_dir(dir)
                                    .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path().to_string_lossy().to_string())).filter(|p| p.starts_with(&base) && !p.ends_with("_ecv")).collect())
                                    .unwrap_or_default();
                                dirs.sort();
                                if !dirs.is_empty() {
                                    let exe = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("plate_read")));
                                    if let Some(exe) = exe {
                                        let _ = std::process::Command::new(exe)
                                            .arg(format!("{base}_ecv"))
                                            .args(&dirs)
                                            .env("ECV_CSV", format!("{dir}/ecv_zoznam.csv"))
                                            .stdout(std::process::Stdio::null())
                                            .stderr(std::process::Stdio::null())
                                            .spawn();
                                    }
                                }
                            }
                        }
                        // mobil: fotka, keď je sledované auto v jeho zornom poli; po prejazde EČV z fotiek
                        if let Some(ph) = phone.as_ref() {
                            let tracked = match &fs.state {
                                FollowState::Tracking { id, .. } if *id != u32::MAX => seen.iter().find(|s| s.id == *id).map(|s| (*id, fol.pan_deg() + s.az)),
                                _ => None,
                            };
                            let active = matches!(fs.state, FollowState::Tracking { .. });
                            if let Some((id, waz)) = tracked {
                                if object_detect::phone::should_shoot(ph, phone_pass.as_ref(), waz, time_s) {
                                    let p = phone_pass.get_or_insert_with(|| object_detect::phone::PhonePass {
                                        id,
                                        folder: format!("{}/{}_auto{id}", ph.dir, chrono_now()),
                                        last_t: f64::MIN,
                                        n: 0,
                                    });
                                    let _ = std::fs::create_dir_all(&p.folder);
                                    p.n += 1;
                                    p.last_t = time_s;
                                    let f = format!("{}/f{:05}_n{:02}_az{:+04.0}.jpg", p.folder, sc.frames(), p.n, waz + ph.offset);
                                    ph.shoot(&f);
                                    println!("mobil: fotka {} (auto #{id}, uhol {:+.0}°)", p.n, waz + ph.offset);
                                }
                            } else if !active {
                                if let Some(p) = phone_pass.take() {
                                    // EČV z fotiek mobilu (počká, kým sa stiahnu) – výsledok do <PHONE_DIR>/ecv_mobil.csv
                                    if let Some(exe) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("phone_plates"))) {
                                        println!("mobil: prejazd hotový ({} fotiek), vyhodnocujem EČV", p.n);
                                        let _ = std::process::Command::new(exe)
                                            .arg(&p.folder)
                                            .env("ECV_CSV", format!("{}/ecv_mobil.csv", ph.dir))
                                            .stdout(std::process::Stdio::null())
                                            .stderr(std::process::Stdio::null())
                                            .spawn();
                                    }
                                }
                            }
                        }
                        follow_target = fs.target;
                        follow_dir = fs.dir;
                        // rýchlosť sledovaného auta z jeho jazdy po ceste (aj keď sa kamera otáča)
                        if let (FollowState::Tracking { id, .. }, Some(v)) = (&fs.state, fs.speed_kmh) {
                            if let Some(it) = step.items.iter_mut().find(|it| it.id == *id) {
                                it.speed_kmh = Some(v);
                            }
                        }
                        // záznam riadenia (na ladenie): čas, auto, jeho uhol (°), príkaz, natočenie kamery (°)
                        if let FollowState::Tracking { id, .. } = &fs.state {
                            let az = seen.iter().find(|s| s.id == *id).map(|s| format!("{:.1}", s.az)).unwrap_or_default();
                            let cmd = match &fs.command { Some(object_detect::follow::PtzCommand::Rate(r)) => format!("{r:.3}"), _ => String::new() };
                            let v = fs.speed_kmh.map(|v| format!("{v:.1}")).unwrap_or_default();
                            let line = format!("{time_s:.3},{id},{az},{cmd},{:.1},{:.1},{v}\n", fol.pan_deg(), fol.omega());
                            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{}/follow_log.csv", args.out_dir)) {
                                let _ = f.write_all(line.as_bytes());
                            }
                        }
                        if let Some(d) = display_dw.as_mut() {
                            let t0 = Instant::now();
                            frame_view = Some(d.apply(&frame_hi)?);
                            prof[2] += t0.elapsed().as_secs_f64();
                        }
                        // kontrola domova podľa obrazu: kamera čaká doma aspoň 2 s, každých 8 s
                        if matches!(follow_state, FollowState::Waiting) {
                            if waiting_since == 0.0 {
                                waiting_since = time_s;
                            }
                        } else {
                            waiting_since = 0.0;
                        }
                        if let (Some(r), Some(v), true) = (home_ref.as_ref(), frame_view.as_ref(), waiting_since > 0.0 && time_s - waiting_since > 2.0 && time_s - last_home_check > 8.0) {
                            last_home_check = time_s;
                            let mut small = opencv::core::Mat::default();
                            opencv::imgproc::resize(v, &mut small, opencv::core::Size::new(1280, 720), 0.0, 0.0, opencv::imgproc::INTER_AREA)?;
                            let mut gray = opencv::core::Mat::default();
                            opencv::imgproc::cvt_color_def(&small, &mut gray, opencv::imgproc::COLOR_BGR2GRAY)?;
                            // PTZ_SAVE_HOME=<súbor>: uloží tento obraz domova ako ďalšiu referenciu (napr. v snehu)
                            if let Ok(path) = std::env::var("PTZ_SAVE_HOME") {
                                if !saved_home && !path.is_empty() {
                                    saved_home = true;
                                    opencv::imgcodecs::imwrite(&path, &gray, &opencv::core::Vector::new())?;
                                    println!("snímka domova uložená: {path}");
                                }
                            }
                            // najlepšia zhoda (najviac spoločných bodov) zo všetkých snímok domova
                            let mut found: Option<(object_detect::anchor::Homography, usize)> = None;
                            for rf in r {
                                if let Some(m) = object_detect::anchor::align_images(&gray, rf, 6000, 25)? {
                                    if found.as_ref().map_or(true, |f| m.1 > f.1) {
                                        found = Some(m);
                                    }
                                }
                            }
                            match found {
                                Some((hm, inliers)) => {
                                    home_fails = 0;
                                    if home_blocked {
                                        println!("kamera opäť pozerá na ulicu – sledovanie zapnuté");
                                        home_blocked = false;
                                    }
                                    // kam padne stred záberu v snímke ulice -> o koľko je kamera vedľa
                                    let (rx, _) = hm.apply((640.0, 360.0));
                                    let f = p.out_f / p.width * 1280.0;
                                    let off_deg = ((rx - 640.0) / f).atan().to_degrees();
                                    // doladenie len pri istej zhode (v snehu/daždi je zhoda slabá a posun nepresný)
                                    if off_deg.abs() > 1.0 && inliers >= 60 {
                                        println!("domov podľa obrazu: kamera je vedľa o {off_deg:+.1}°, dolaďujem");
                                        ptz.send(object_detect::follow::PtzCommand::Nudge(-off_deg));
                                    }
                                }
                                None if ptz.pan_from_home_deg(FollowConfig::default().deg_per_unit).is_some_and(|(d, _)| d.abs() < 2.0) => {
                                    // obraz nesedí (sneh, dážď, tma), ale kamera hlási domovskú polohu: sledovanie
                                    // pokračuje (vypne sa len, keď kamera zároveň nehlási domov)
                                    if !home_weather_note {
                                        home_weather_note = true;
                                        println!("obraz sa nezhoduje so snímkami domova (počasie?), kamera však hlási domov – sledovanie pokračuje");
                                    }
                                    if home_blocked {
                                        home_blocked = false;
                                        println!("sledovanie opäť zapnuté");
                                    }
                                }
                                None => {
                                    home_fails += 1;
                                    if home_fails >= 2 && !home_blocked {
                                        println!("UPOZORNENIE: kamera nepozerá na ulicu (obraz nesedí so snímkou z kalibrácie) – sledovanie vypnuté, posielam ju domov");
                                        home_blocked = true;
                                        ptz.send(object_detect::follow::PtzCommand::GoHome);
                                    }
                                }
                            }
                        }
                    }
                    let frame_draw = frame_view.as_ref().unwrap_or(&frame_hi);

                    if let Some(h) = history.as_mut() {
                        let t0 = Instant::now();
                        h.observe(frame_draw, sc.out_size(), &step.items, time_s)?;
                        prof[3] += t0.elapsed().as_secs_f64();
                        step.events.iter().for_each(|ev| h.record_cross(ev));
                        for s in h.finish(&step.ended, time_s)? {
                            let v = s.speed_kmh.map(|v| format!(" {v:.0} km/h")).unwrap_or_default();
                            println!("objekt: {} #{}{v} -> {}", s.label, s.id, s.image);
                        }
                    }

                    // 2) kreslenie a vysielanie len ak sa niekto pozerá
                    let t_out0 = Instant::now();
                    let watching = output.has_client();
                    if watching {
                        prof[5] += 1.0;
                    }
                    if !watching {
                        session = None; // všetci odišli: ďalší divák začne od nuly
                    } else if session.is_none() {
                        session = Some(Session::start(sc.counter()));
                    }
                    if let (true, Some(sess)) = (watching, session.as_mut()) {
                        let mut all = std::mem::take(&mut step.items);
                        // počas sledovania len rámček sledovaného auta (ostatné rušia)
                        if let FollowState::Tracking { id, .. } = &follow_state {
                            all.retain(|it| it.id == *id);
                        }
                        if ptz.is_some() {
                            if matches!(follow_state, FollowState::Waiting) {
                                let min_move = 0.025 * sc.out_size().width as f64;
                                for it in &all {
                                    let c = (it.rect.x as f64 + it.rect.width as f64 / 2.0, it.rect.y as f64 + it.rect.height as f64 / 2.0);
                                    let f = *first_pos.entry(it.id).or_insert(c);
                                    if (c.0 - f.0).hypot(c.1 - f.1) > min_move {
                                        moved_ids.insert(it.id);
                                    }
                                }
                                // len práve nájdené (nie dokreslené) a idúce
                                all.retain(|it| step.detected.contains(&it.id) && moved_ids.contains(&it.id));
                                if first_pos.len() > 2000 {
                                    first_pos.clear();
                                    moved_ids.clear();
                                }
                            } else {
                                // kamera sa otáča: polohy v obraze neplatia
                                first_pos.clear();
                                moved_ids.clear();
                                // návrat domov: žiadne rámčeky (v otáčajúcom sa obraze len rušia)
                                if matches!(follow_state, FollowState::Returning { .. }) {
                                    all.clear();
                                }
                            }
                        }
                        let items = sess.relabel(all);
                        let view = sess.view(sc.counter());
                        let out = if ptz.is_some() {
                            // digitálne priblíženie z rovného obrazu v plnom rozlíšení (ostrejšie než
                            // zväčšenie už zmenšeného záberu), rámčeky sa prepočítajú do výrezu
                            let osz = sc.out_size();
                            let (w, h) = (osz.width as f64, osz.height as f64);
                            let crop = zoom.get_or_insert_with(|| DigitalZoom::new(w, h)).update(follow_target, follow_dir, w, h);
                            let k = frame_draw.cols() as f64 / w;
                            let hi = opencv::core::Rect::new(
                                (crop.x as f64 * k) as i32,
                                (crop.y as f64 * k) as i32,
                                (crop.width as f64 * k) as i32,
                                (crop.height as f64 * k) as i32,
                            ) & opencv::core::Rect::new(0, 0, frame_draw.cols(), frame_draw.rows());
                            let mut z = opencv::core::Mat::default();
                            opencv::imgproc::resize(&opencv::core::Mat::roi(frame_draw, hi)?, &mut z, osz, 0.0, 0.0, opencv::imgproc::INTER_AREA)?;
                            let sx = w / crop.width as f64;
                            let sbox = zoom.as_ref().and_then(|z| z.smoothed_box());
                            let tracking_one = matches!(follow_state, FollowState::Tracking { .. });
                            let zitems: Vec<_> = items
                                .iter()
                                .map(|it| {
                                    let mut it = it.clone();
                                    // sledované auto: vyhladený rámček (neskáče)
                                    let r = match (tracking_one, sbox) {
                                        (true, Some(b)) => b,
                                        _ => it.rect,
                                    };
                                    it.rect = opencv::core::Rect::new(
                                        ((r.x - crop.x) as f64 * sx) as i32,
                                        ((r.y - crop.y) as f64 * sx) as i32,
                                        (r.width as f64 * sx) as i32,
                                        (r.height as f64 * sx) as i32,
                                    );
                                    it
                                })
                                .collect();
                            object_detect::draw::draw_objects(&mut z, &zitems)?;
                            let _ = view;
                            z
                        } else {
                            sc.render(frame_draw, &mut step, &items, view)?
                        };
                        output.push(video_io::mat_to_untimed_buffer(&out, sc.info_out())?)?;
                    }

                    // odhad oneskorenia obrazu: kamera + sieť + dekódovanie (PTZ_CAM_LAG) + naše spracovanie snímky
                    let lag = (cam_lag + pulled.elapsed().as_secs_f64()) * 1e3;
                    lag_sum += lag;
                    lag_max = lag_max.max(lag);
                    prof[4] += t_out0.elapsed().as_secs_f64();
                    prof[0] += pulled.elapsed().as_secs_f64();
                    window_frames += 1;
                    if window_start.elapsed() >= Duration::from_secs(10) {
                        let fps = window_frames as f64 / window_start.elapsed().as_secs_f64();
                        let c = sc.counter();
                        println!(
                            "{fps:.1} fps | oneskorenie vstupu {:.0} ms (max {:.0}) | autá {} | ľudia {}",
                            lag_sum / window_frames.max(1) as f64, lag_max, c.total(Group::Vehicle), c.total(Group::Person)
                        );
                        // kde ide čas (ms na snímku): spracovanie spolu, detekcia, rovný obraz, história, výstup
                        let nf = window_frames.max(1) as f64;
                        println!(
                            "  čas/snímku: spolu {:.0} ms | detekcia {:.0} | rovný obraz {:.0} | história {:.0} | výstup {:.0} | divák {}",
                            prof[0] / nf * 1e3, prof[1] / nf * 1e3, prof[2] / nf * 1e3, prof[3] / nf * 1e3, prof[4] / nf * 1e3,
                            if prof[5] > 0.0 { "áno" } else { "nie" }
                        );
                        prof = [0.0; 6];
                        (window_start, window_frames, lag_sum, lag_max) = (Instant::now(), 0, 0.0, 0.0);
                    }
                }
                let _ = pipeline.set_state(gst::State::Null);
                eprintln!("zdroj sa prerušil");
            }
            Err(e) => eprintln!("zdroj sa nepodarilo otvoriť ({e})"),
        }
        retry_pause();
    }
}

/// Nastavenie počítania z argumentov.
fn scene_config(args: &LiveArgs, line: f64) -> Result<SceneConfig> {
    let ground = args.speed_model.as_deref().map(GroundModel::load).transpose()?;
    Ok(SceneConfig {
        line,
        line_span: args.line_span,
        roi: args.roi,
        out_width: args.width,
        margin: args.margin,
        max_missed: args.max_missed,
        anchor: args.anchor.then_some(AnchorConfig {
            features: args.anchor_features,
            min_inliers: args.anchor_min_inliers,
            points: args.anchor_points,
            calib_frames: args.anchor_calib,
            deadband: args.anchor_deadband,
        }),
        anchor_every: args.anchor_every,
        ground,
        clean: args.clean,
    })
}

/// Rámček z fisheye záberu (px záberu) -> rámček v rovnom obraze (px záberu): obvod rámčeka sa
/// prepočíta cez model objektívu a vezme sa obalový obdĺžnik. `k` = px modelu na 1 px záberu.
fn map_rect_to_view(p: &DewarpParams, r: opencv::core::Rect, k: f64, w: f64, h: f64) -> Option<opencv::core::Rect> {
    let (x0, y0, x1, y1) = (r.x as f64, r.y as f64, (r.x + r.width) as f64, (r.y + r.height) as f64);
    let mut pts = vec![];
    for i in 0..=4 {
        let f = i as f64 / 4.0;
        for (u, v) in [(x0 + f * (x1 - x0), y0), (x0 + f * (x1 - x0), y1), (x0, y0 + f * (y1 - y0)), (x1, y0 + f * (y1 - y0))] {
            let (ou, ov) = p.to_output(u * k, v * k)?;
            pts.push((ou / k, ov / k));
        }
    }
    let (mut a, mut b, mut c, mut d) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (u, v) in pts {
        a = a.min(u);
        b = b.min(v);
        c = c.max(u);
        d = d.max(v);
    }
    let (a, b, c, d) = (a.max(0.0), b.max(0.0), c.min(w - 1.0), d.min(h - 1.0));
    (c - a >= 2.0 && d - b >= 2.0).then(|| opencv::core::Rect::new(a.round() as i32, b.round() as i32, (c - a).round() as i32, (d - b).round() as i32))
}

/// Čas ako RRRRMMDD_HHMMSS (miestny), na názvy priečinkov.
fn chrono_now() -> String {
    let out = std::process::Command::new("date").arg("+%Y%m%d_%H%M%S").output().ok();
    out.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_else(|| "nezname".into())
}
