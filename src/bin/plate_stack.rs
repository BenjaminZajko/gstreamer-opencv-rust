//! Test EČV: zloží jednu značku z viacerých snímok (prejazd z OCR_DIR). Značka sa vyhľadá na
//! susedných záberoch (porovnanie so šablónou, aj pri inej mierke), každý výrez sa zväčší,
//! presne zarovná na referenciu (ECC, afinná transformácia) a všetky sa spriemerujú – náhodný šum
//! z kompresie sa potlačí, detail, ktorý sa opakuje, ostane.
//!
//!   plate_stack <priečinok prejazdu> <referenčný záber.jpg> <x,y,w,h značky v ňom> <výstup.jpg> [počet záberov okolo]
//!
//! Výstup: pod sebou referenčný výrez (len zväčšený), zložený a zložený doostrený.

use opencv::{
    core::{self, Mat, Point, Rect, Scalar, Size, TermCriteria, Vector},
    imgcodecs, imgproc,
    prelude::*,
    video,
};

const UP: i32 = 4; // zväčšenie

fn gray_f(m: &Mat) -> opencv::Result<Mat> {
    let mut g = Mat::default();
    imgproc::cvt_color_def(m, &mut g, imgproc::COLOR_BGR2GRAY)?;
    let mut f = Mat::default();
    g.convert_to(&mut f, core::CV_32F, 1.0 / 255.0, 0.0)?;
    Ok(f)
}

/// Nájde `templ` (sivá) v `img` (sivá) pri mierkach 0,8–1,2; vráti (skóre, obdĺžnik).
fn find(img: &Mat, templ: &Mat) -> opencv::Result<Option<(f64, Rect)>> {
    let mut best: Option<(f64, Rect)> = None;
    for k in 0..9 {
        let s = 0.8 + 0.05 * k as f64;
        let (w, h) = ((templ.cols() as f64 * s).round() as i32, (templ.rows() as f64 * s).round() as i32);
        if w < 8 || h < 4 || w >= img.cols() || h >= img.rows() {
            continue;
        }
        let mut t = Mat::default();
        imgproc::resize(templ, &mut t, Size::new(w, h), 0.0, 0.0, imgproc::INTER_LINEAR)?;
        let mut res = Mat::default();
        imgproc::match_template(img, &t, &mut res, imgproc::TM_CCOEFF_NORMED, &core::no_array())?;
        let (mut maxv, mut maxl) = (0.0, Point::default());
        core::min_max_loc(&res, None, Some(&mut maxv), None, Some(&mut maxl), &core::no_array())?;
        if best.as_ref().map_or(true, |b| maxv > b.0) {
            best = Some((maxv, Rect::new(maxl.x, maxl.y, w, h)));
        }
    }
    Ok(best)
}

fn main() -> object_detect::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 4 {
        return Err("použitie: plate_stack <priečinok> <záber.jpg> <x,y,w,h> <výstup.jpg> [počet]".into());
    }
    let dir = &a[0];
    let n_side: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(10);
    let v: Vec<i32> = a[2].split(',').filter_map(|x| x.parse().ok()).collect();
    let plate = Rect::new(v[0], v[1], v[2], v[3]);
    let mut files: Vec<String> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().to_string()))
        .filter(|f| f.ends_with(".jpg"))
        .collect();
    files.sort();
    let ri = files.iter().position(|f| f == &a[1]).ok_or("referenčný záber nie je v priečinku")?;
    let load = |f: &str| imgcodecs::imread(&format!("{dir}/{f}"), imgcodecs::IMREAD_COLOR);
    let ref_img = load(&files[ri])?;
    // okolie značky (šablóna je o niečo väčšia ako značka – kus nárazníka pomáha pri hľadaní)
    let m = (plate.width / 4).max(4);
    let ctx = Rect::new(plate.x - m, plate.y - m, plate.width + 2 * m, plate.height + 2 * m) & Rect::new(0, 0, ref_img.cols(), ref_img.rows());
    let out_size = Size::new(ctx.width * UP, ctx.height * UP);
    let up = |img: &Mat, r: Rect| -> opencv::Result<Mat> {
        let mut o = Mat::default();
        imgproc::resize(&Mat::roi(img, r)?, &mut o, out_size, 0.0, 0.0, imgproc::INTER_CUBIC)?;
        Ok(o)
    };
    let ref_up = up(&ref_img, ctx)?;
    let ref_g = gray_f(&ref_up)?;
    let mut acc = Mat::zeros(out_size.height, out_size.width, core::CV_32FC3)?.to_mat()?;
    let mut used = 0;
    // od referencie dozadu aj dopredu; šablóna sa priebežne posúva (auto sa pohybuje, mení sa uhol)
    for dirn in [-1i64, 1] {
        let mut templ = {
            let mut g = Mat::default();
            imgproc::cvt_color_def(&Mat::roi(&ref_img, ctx)?, &mut g, imgproc::COLOR_BGR2GRAY)?;
            g
        };
        for step in 0..=n_side as i64 {
            if dirn == 1 && step == 0 {
                continue;
            }
            let i = ri as i64 + dirn * step;
            if i < 0 || i >= files.len() as i64 {
                break;
            }
            let img = load(&files[i as usize])?;
            let mut g = Mat::default();
            imgproc::cvt_color_def(&img, &mut g, imgproc::COLOR_BGR2GRAY)?;
            let Some((score, r)) = find(&g, &templ)? else { continue };
            if score < 0.5 {
                eprintln!("{}: značka nenájdená (zhoda {score:.2})", files[i as usize]);
                continue;
            }
            let patch = up(&img, r)?;
            templ = Mat::roi(&g, r)?.try_clone()?;
            // presné zarovnanie na referenciu
            let mut warp = Mat::eye(2, 3, core::CV_32F)?.to_mat()?;
            let crit = TermCriteria::new(core::TermCriteria_COUNT + core::TermCriteria_EPS, 100, 1e-5)?;
            let pg = gray_f(&patch)?;
            let cc = match video::find_transform_ecc(&ref_g, &pg, &mut warp, video::MOTION_AFFINE, crit, &core::no_array(), 5) {
                Ok(c) => c,
                Err(_) => {
                    eprintln!("{}: zarovnanie zlyhalo", files[i as usize]);
                    continue;
                }
            };
            if cc < 0.6 {
                eprintln!("{}: zarovnanie slabé ({cc:.2})", files[i as usize]);
                continue;
            }
            let mut aligned = Mat::default();
            imgproc::warp_affine(&patch, &mut aligned, &warp, out_size, imgproc::INTER_LINEAR | imgproc::WARP_INVERSE_MAP, core::BORDER_REPLICATE, Scalar::default(), core::AlgorithmHint::ALGO_HINT_DEFAULT)?;
            let mut f = Mat::default();
            aligned.convert_to(&mut f, core::CV_32FC3, 1.0, 0.0)?;
            let mut sum = Mat::default();
            core::add(&acc, &f, &mut sum, &core::no_array(), -1)?;
            acc = sum;
            used += 1;
            eprintln!("{}: zhoda {score:.2}, zarovnanie {cc:.2}", files[i as usize]);
        }
    }
    if used == 0 {
        return Err("nepodarilo sa zložiť ani jeden záber".into());
    }
    let mut avg = Mat::default();
    acc.convert_to(&mut avg, core::CV_8UC3, 1.0 / used as f64, 0.0)?;
    // doostrenie (unsharp mask)
    let mut blur = Mat::default();
    imgproc::gaussian_blur_def(&avg, &mut blur, Size::new(0, 0), 3.0)?;
    let mut sharp = Mat::default();
    core::add_weighted(&avg, 1.8, &blur, -0.8, 0.0, &mut sharp, -1)?;
    let mut rows = Vector::<Mat>::new();
    rows.push(ref_up);
    rows.push(avg.clone());
    rows.push(sharp.clone());
    let mut out = Mat::default();
    core::vconcat(&rows, &mut out)?;
    imgcodecs::imwrite(&a[3], &out, &Vector::new())?;
    let base = a[3].trim_end_matches(".jpg");
    imgcodecs::imwrite(&format!("{base}_zlozene.jpg"), &sharp, &Vector::new())?;
    println!("zložených záberov: {used} -> {}", a[3]);
    Ok(())
}
