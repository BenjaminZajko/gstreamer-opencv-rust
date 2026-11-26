//! EČV z fotiek mobilu jedného prejazdu (`live.sh mobil`):
//!  1. počká, kým sa fotky stiahnu (súbory .part),
//!  2. na každej fotke (4K) hľadá značky po dieloch 1280x720 (malé značky by sa pri zmenšení
//!     celej fotky na 640 px stratili),
//!  3. značky, ktoré sú na viacerých fotkách na tom istom mieste, patria zaparkovaným autám – vyhodia sa,
//!  4. výrezy okolo pohyblivých značiek sa uložia a prečíta ich `plate_read` (priemer, zloženie, CSV).
//!
//!   phone_plates <priečinok prejazdu>
//!
//! Výstup: <priečinok>/prehlad.jpg (fotky so značkami), <priečinok>/<názov>/ (výrezy),
//! <priečinok>/ecv/ (znacky.jpg, vysledok.txt)

use object_detect::plates::{PlateDetector, PlateOcr};
use opencv::{
    core::{self, Mat, Point, Rect, Scalar, Size, Vector},
    imgcodecs, imgproc,
    prelude::*,
};

const DET: &str = "models/plates/yolo-v9-t-640-license-plates-end2end.onnx";
const OCR: &str = "models/plates/european_mobile_vit_v2_ocr.onnx";

fn iou(a: Rect, b: Rect) -> f64 {
    let i = a & b;
    let ia = (i.width.max(0) * i.height.max(0)) as f64;
    ia / ((a.width * a.height + b.width * b.height) as f64 - ia).max(1.0)
}

/// Značky na celej fotke po dieloch (prekrývajúcich sa), bez duplikátov.
fn detect_tiled(det: &mut PlateDetector, img: &Mat) -> object_detect::Result<Vec<(Rect, f32)>> {
    let (w, h) = (img.cols(), img.rows());
    let ts: i32 = std::env::var("PLATE_TILE").ok().and_then(|s| s.parse().ok()).unwrap_or(640);
    let (tw, th) = ((ts * 16 / 9).min(w), ts.min(h));
    let starts = |len: i32, t: i32| -> Vec<i32> {
        let n = ((len - t) as f64 / (t as f64 * 0.67)).ceil().max(0.0) as i32;
        (0..=n).map(|k| if n == 0 { 0 } else { (len - t) * k / n }).collect()
    };
    let mut all: Vec<(Rect, f32)> = vec![];
    for y in starts(h, th) {
        for x in starts(w, tw) {
            let tile = Mat::roi(img, Rect::new(x, y, tw, th))?.try_clone()?;
            for (r, c) in det.detect(&tile, 0.3)? {
                all.push((Rect::new(r.x + x, r.y + y, r.width, r.height), c));
            }
        }
    }
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut keep: Vec<(Rect, f32)> = vec![];
    for (r, c) in all {
        // značka je plochá (aj šikmo aspoň 1,6 : 1)
        if (r.width as f64) < 1.6 * r.height as f64 {
            continue;
        }
        if keep.iter().all(|(k, _)| iou(*k, r) < 0.3) {
            keep.push((r, c));
        }
    }
    Ok(keep)
}

fn main() -> object_detect::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = a.first().ok_or("použitie: phone_plates <priečinok prejazdu>")?.trim_end_matches('/').to_string();
    let list = |ext: &str| -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&dir)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().to_string())).filter(|f| f.starts_with('f') && f.ends_with(ext)).collect())
            .unwrap_or_default();
        v.sort();
        v
    };
    // 1) počkať na sťahovanie (najviac 5 min)
    let t0 = std::time::Instant::now();
    while !list(".part").is_empty() && t0.elapsed().as_secs() < 300 {
        std::thread::sleep(std::time::Duration::from_secs(2));
    }
    let files = list(".jpg");
    if files.is_empty() {
        println!("žiadne fotky");
        return Ok(());
    }
    let mut det = PlateDetector::new(DET)?;
    let mut imgs = vec![];
    let mut dets = vec![];
    for f in &files {
        let img = imgcodecs::imread(&format!("{dir}/{f}"), imgcodecs::IMREAD_COLOR)?;
        if img.empty() {
            continue;
        }
        // mobil občas vráti ten istý snímok dvakrát (nestihne nový) – duplikát sa vynechá,
        // inak by sa značka idúceho auta brala ako zaparkovaná (rovnaké miesto)
        if let Some((_, prev)) = imgs.last() {
            let small = |m: &Mat| -> opencv::Result<Mat> {
                let mut s = Mat::default();
                imgproc::resize(m, &mut s, Size::new(480, 270), 0.0, 0.0, imgproc::INTER_AREA)?;
                Ok(s)
            };
            let mut d = Mat::default();
            core::absdiff(&small(prev)?, &small(&img)?, &mut d)?;
            let m = core::mean(&d, &core::no_array())?;
            if (m[0] + m[1] + m[2]) / 3.0 < 0.8 {
                println!("{f}: rovnaký snímok ako predchádzajúci – vynechaný");
                continue;
            }
        }
        dets.push(detect_tiled(&mut det, &img)?);
        imgs.push((f.clone(), img));
    }
    // 3) zaparkované: rovnaké miesto aj veľkosť na inej fotke
    let center = |r: Rect| ((r.x + r.width / 2) as f64, (r.y + r.height / 2) as f64);
    let is_static = |i: usize, r: Rect| -> bool {
        dets.iter().enumerate().any(|(j, d)| {
            j != i
                && d.iter().any(|(q, _)| {
                    let (a, b) = (center(r), center(*q));
                    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt() < 15.0 && (q.width as f64 / r.width as f64 - 1.0).abs() < 0.25
                })
        })
    };
    let name = std::path::Path::new(&dir).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or("prejazd".into());
    // (fotka, poradie, istota detektora, výrez, čítanie)
    let mut crops: Vec<(usize, usize, f32, Mat, String)> = vec![];
    let mut ocr = PlateOcr::new(OCR)?;
    let mut thumbs = Vector::<Mat>::new();
    for (i, (f, img)) in imgs.iter().enumerate() {
        let mut vis = img.clone();
        for (k, (r, c)) in dets[i].iter().enumerate() {
            let st = imgs.len() > 1 && is_static(i, *r);
            let color = if st { Scalar::new(150.0, 150.0, 150.0, 0.0) } else { Scalar::new(60.0, 255.0, 60.0, 0.0) };
            imgproc::rectangle(&mut vis, Rect::new(r.x - 6, r.y - 6, r.width + 12, r.height + 12), color, 4, imgproc::LINE_8, 0)?;
            if st {
                continue;
            }
            // výrez značky s malým okrajom (plate_read ho číta priamo, PLATE_CROPPED=1)
            let (px, py) = ((r.height / 5).max(2), (r.height / 5).max(2));
            let cr = Rect::new(r.x - px, r.y - py, r.width + 2 * px, r.height + 2 * py) & Rect::new(0, 0, img.cols(), img.rows());
            let m = Mat::roi(img, cr)?.try_clone()?;
            let t = ocr.read(&m)?.text;
            crops.push((i, k, *c, m, t));
        }
        let mut t = Mat::default();
        imgproc::resize(&vis, &mut t, Size::new(960, 540), 0.0, 0.0, imgproc::INTER_AREA)?;
        imgproc::put_text(&mut t, f, Point::new(10, 30), imgproc::FONT_HERSHEY_SIMPLEX, 0.8, Scalar::new(0.0, 255.0, 255.0, 0.0), 2, imgproc::LINE_AA, false)?;
        thumbs.push(t);
    }
    // prehľad: fotky po dvoch vedľa seba
    let mut rows = Vector::<Mat>::new();
    let blank = Mat::new_rows_cols_with_default(540, 960, core::CV_8UC3, Scalar::all(30.0))?;
    let v: Vec<Mat> = thumbs.iter().collect();
    for pair in v.chunks(2) {
        let mut row = Mat::default();
        let b = pair.get(1).cloned().unwrap_or(blank.clone());
        core::hconcat(&Vector::<Mat>::from_iter([pair[0].clone(), b]), &mut row)?;
        rows.push(row);
    }
    let mut sheet = Mat::default();
    core::vconcat(&rows, &mut sheet)?;
    imgcodecs::imwrite(&format!("{dir}/prehlad.jpg"), &sheet, &Vector::from_slice(&[imgcodecs::IMWRITE_JPEG_QUALITY, 88]))?;
    println!("fotiek {}, pohyblivých značiek {}", imgs.len(), crops.len());
    // 4) rozdelenie podľa áut: podobné čítanie (najviac 3 rozdielne znaky) = to isté auto
    let mut clusters: Vec<Vec<usize>> = vec![];
    for (j, c) in crops.iter().enumerate() {
        match clusters.iter_mut().find(|cl| cl.iter().any(|&o| lev(&crops[o].4, &c.4) <= 3)) {
            Some(cl) => cl.push(j),
            None => clusters.push(vec![j]),
        }
    }
    // väčšie skupiny prvé; jednotlivý výrez len ak je jediný
    clusters.sort_by_key(|c| std::cmp::Reverse(c.len()));
    let exe = std::env::current_exe()?.parent().map(|p| p.join("plate_read")).ok_or("plate_read nenájdený")?;
    for (n, cl) in clusters.iter().enumerate() {
        if cl.len() < 2 && n > 0 {
            continue;
        }
        // 5) čítanie a priemer pre každé auto (plate_read); priečinok <prejazd>/<názov>_z<n> -> CSV
        let crops_dir = format!("{dir}/{name}_z{}", n + 1);
        std::fs::create_dir_all(&crops_dir)?;
        for &j in cl {
            let (i, k, c, m, _) = &crops[j];
            // číslo fotky ako „snímka“ (plate_read skupinuje po sebe idúce)
            let out = format!("{crops_dir}/f{:05}_{k}_c{:.0}.jpg", i, c * 100.0);
            imgcodecs::imwrite(&out, m, &Vector::from_slice(&[imgcodecs::IMWRITE_JPEG_QUALITY, 98]))?;
        }
        let st = std::process::Command::new(&exe).arg(format!("{dir}/ecv_z{}", n + 1)).arg(&crops_dir).env("PLATE_CROPPED", "1").status()?;
        if !st.success() {
            return Err("plate_read zlyhal".into());
        }
    }
    Ok(())
}

/// Počet úprav (vloženie, zmazanie, zmena znaku) medzi dvoma textami.
fn lev(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
        prev = cur;
    }
    prev[b.len()]
}
