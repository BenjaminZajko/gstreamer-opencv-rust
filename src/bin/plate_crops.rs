//! Test EČV, krok 1: z nahrávok kamery (plné 4K) vyreže každé vozidlo v každej spracovanej snímke
//! a uloží výrezy na OCR. Vozidlá sa spájajú do prejazdov jednoduchým trackerom (prekryv rámčekov).
//!
//!   plate_crops <výstupný priečinok> <video.mp4>...
//!
//! Výrezy: <out>/<video>_t<prejazd>_f<snímka>_w<šírka auta px>.jpg, súhrn v <out>/crops.csv.

use std::io::Write;

use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use object_detect::{
    counter::{group_of, Group, COUNTED_CLASSES},
    detector::Detector,
    live_count::detect_in_roi,
    video_io,
    yolox::Engine,
};
use opencv::{core::Rect, core::Vector, imgcodecs, prelude::*};

struct Track {
    id: u32,
    rect: Rect,
    last: u64,
    /// stred pri prvom výskyte (zaparkované auto sa nepohne – jeho výrezy sa neukladajú)
    first: (i32, i32),
}

fn main() -> object_detect::Result<()> {
    gst::init()?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("použitie: plate_crops <výstup> <video.mp4>...".into());
    }
    let out = &args[0];
    std::fs::create_dir_all(out)?;
    let mut csv = std::fs::File::create(format!("{out}/crops.csv"))?;
    writeln!(csv, "subor,video,prejazd,snimka,x,y,w,h,typ,istota")?;
    let mut det = Detector::yolo_with_classes_on("models/yolox_s.onnx", 0.3, &COUNTED_CLASSES, Engine::CoreMl)?;
    let step: u64 = std::env::var("STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let mut next_id = 1u32;
    for path in &args[1..] {
        let name = std::path::Path::new(path).file_stem().unwrap().to_string_lossy().to_string();
        let desc = format!(
            "filesrc location=\"{path}\" ! qtdemux ! h265parse ! avdec_h265 max-threads=8 ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink sync=false max-buffers=4 drop=false"
        );
        let pipeline = gst::parse::launch(&desc)?.downcast::<gst::Pipeline>().map_err(|_| "pipeline")?;
        let sink = pipeline.by_name("sink").ok_or("appsink")?.downcast::<gst_app::AppSink>().map_err(|_| "appsink")?;
        pipeline.set_state(gst::State::Playing)?;
        let mut tracks: Vec<Track> = vec![];
        let mut n: u64 = 0;
        let mut saved = 0;
        while let Ok(sample) = sink.pull_sample() {
            n += 1;
            if n % step != 0 {
                continue;
            }
            let buffer = sample.buffer().ok_or("buffer")?;
            let info = gst_video::VideoInfo::from_caps(sample.caps().ok_or("caps")?)?;
            let frame = video_io::buffer_to_mat(buffer, &info)?;
            let (w, h) = (frame.cols(), frame.rows());
            // pás s ulicou (ako pri živom počítaní na fisheye)
            // (iný pohľad: ROI="x,y,w,h" v zlomkoch záberu)
            let f: Vec<f64> = std::env::var("ROI").unwrap_or("0,0.24,1,0.5".into()).split(',').filter_map(|v| v.parse().ok()).collect();
            let roi = Rect::new((w as f64 * f[0]) as i32, (h as f64 * f[1]) as i32, (w as f64 * f[2]) as i32, (h as f64 * f[3]) as i32) & Rect::new(0, 0, w, h);
            let dets = detect_in_roi(&mut det, &frame, roi, 1.0)?;
            for d in dets.into_iter().filter(|d| group_of(&d.label) == Some(Group::Vehicle)) {
                let r = d.rect;
                // prejazd: najväčší prekryv s nedávnym rámčekom
                let best = tracks
                    .iter_mut()
                    .filter(|t| n - t.last <= step * 4)
                    .map(|t| {
                        let ov = (t.rect & r).area() as f64 / (t.rect.area().min(r.area()).max(1)) as f64;
                        (ov, t)
                    })
                    .filter(|(ov, _)| *ov > 0.2)
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                let cx = (r.x + r.width / 2, r.y + r.height / 2);
                let (id, moved) = match best {
                    Some((_, t)) => {
                        t.rect = r;
                        t.last = n;
                        (t.id, (cx.0 - t.first.0).abs() > 40)
                    }
                    None => {
                        let id = next_id;
                        next_id += 1;
                        tracks.push(Track { id, rect: r, last: n, first: cx });
                        (id, false)
                    }
                };
                if r.width < 120 || !moved {
                    continue;
                }
                // výrez s okrajom
                let pad = (r.width / 10).max(10);
                let c = Rect::new(r.x - pad, r.y - pad, r.width + 2 * pad, r.height + 2 * pad) & Rect::new(0, 0, w, h);
                let crop = Mat::roi(&frame, c)?.try_clone()?;
                let file = format!("{name}_t{id}_f{n}_w{}.jpg", r.width);
                imgcodecs::imwrite(&format!("{out}/{file}"), &crop, &Vector::from_slice(&[imgcodecs::IMWRITE_JPEG_QUALITY, 95]))?;
                writeln!(csv, "{file},{name},{id},{n},{},{},{},{},{},{:.2}", r.x, r.y, r.width, r.height, d.label, d.score.unwrap_or(0.0))?;
                saved += 1;
            }
            tracks.retain(|t| n - t.last <= step * 20);
        }
        pipeline.set_state(gst::State::Null)?;
        println!("{name}: {n} snímok, {saved} výrezov");
    }
    Ok(())
}
