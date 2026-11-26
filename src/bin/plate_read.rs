//! EČV jedného auta zo všetkých jeho záberov (spredu aj zozadu – značky sú rovnaké):
//!  1. na každom zábere detektor nájde značku,
//!  2. čítačka ju prečíta (pravdepodobnosti každého znaku na 9 pozíciách),
//!  3. pravdepodobnosti zo všetkých záberov sa spriemerujú (váha = istota) -> výsledná značka,
//!  4. navyše sa výrezy značiek zarovnajú a zložia do jedného obrazu, ktorý sa tiež prečíta.
//!
//!   plate_read <výstupný priečinok> <priečinok s zábermi auta>...
//!
//! Výstup: <out>/znacky.jpg (výrezy s čítaním), <out>/zlozena.jpg, <out>/vysledok.txt

use std::io::Write;

use object_detect::plates::{average, sk_decode, PlateDetector, PlateOcr, PlateRead};
use opencv::{
    core::{self, Mat, Point, Rect, Scalar, Size, TermCriteria, Vector},
    imgcodecs, imgproc,
    prelude::*,
    video,
};

const DET: &str = "models/plates/yolo-v9-t-640-license-plates-end2end.onnx";
const OCR: &str = "models/plates/european_mobile_vit_v2_ocr.onnx";

fn sk_format(t: &str) -> bool {
    let c: Vec<char> = t.chars().collect();
    c.len() == 7 && c[..2].iter().all(|x| x.is_ascii_uppercase()) && c[2..5].iter().all(|x| x.is_ascii_digit()) && c[5..].iter().all(|x| x.is_ascii_uppercase())
}

fn main() -> object_detect::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        return Err("použitie: plate_read <výstup> <priečinok>...".into());
    }
    let out = &a[0];
    std::fs::create_dir_all(out)?;
    let mut det = PlateDetector::new(DET)?;
    let mut ocr = PlateOcr::new(OCR)?;
    let cropped = std::env::var("PLATE_CROPPED").map(|v| v == "1").unwrap_or(false);
    let mut files = vec![];
    for d in &a[1..] {
        let mut f: Vec<String> = std::fs::read_dir(d)?
            .filter_map(|e| e.ok().map(|e| e.path().to_string_lossy().to_string()))
            .filter(|f| f.ends_with(".jpg"))
            .collect();
        f.sort();
        files.extend(f);
    }
    let mut log = std::fs::File::create(format!("{out}/vysledok.txt"))?;
    // (výrez značky, čítanie, istota detektora, súbor)
    let mut found: Vec<(Mat, PlateRead, f32, String)> = vec![];
    for f in &files {
        let img = imgcodecs::imread(f, imgcodecs::IMREAD_COLOR)?;
        if img.empty() {
            continue;
        }
        // PLATE_CROPPED=1: zábery sú už výrezy značiek (napr. z phone_plates) – bez detektora
        let plates = if cropped { vec![(Rect::new(0, 0, img.cols(), img.rows()), 1.0)] } else { det.detect(&img, 0.25)? };
        // značka je plochá (aj šikmo aspoň 1,8 : 1) – svetlomet a pod. sa vyhodí
        let Some(&(r, dc)) = plates.iter().find(|(r, c)| cropped || (*c >= 0.35 && r.width as f64 >= 1.8 * r.height as f64)) else { continue };
        // značka s malým okrajom
        let m = if cropped { 0 } else { (r.height / 5).max(2) };
        let c = Rect::new(r.x - m, r.y - m, r.width + 2 * m, r.height + 2 * m) & Rect::new(0, 0, img.cols(), img.rows());
        let crop = Mat::roi(&img, c)?.try_clone()?;
        let rd = ocr.read(&crop)?;
        let name = std::path::Path::new(f).file_name().unwrap().to_string_lossy().to_string();
        writeln!(log, "{name}: značka {}x{} px, detektor {dc:.2}, čítanie '{}' istota {:.2}", r.width, r.height, rd.text, rd.mean_conf())?;
        found.push((crop, rd, dc, name));
    }
    writeln!(log, "záberov {}, značka nájdená na {}", files.len(), found.len())?;
    if found.is_empty() {
        println!("značka sa nenašla na žiadnom zábere");
        return Ok(());
    }
    // 3) priemer pravdepodobností (väčšie a istejšie výrezy majú vyššiu váhu)
    let reads: Vec<(PlateRead, f32)> = found
        .iter()
        .map(|(m, r, dc, _)| (r.clone(), dc * r.mean_conf() * (m.cols() as f32 / 40.0).min(2.0)))
        .collect();
    let avg = average(&reads).unwrap();
    // skupiny záberov (predná / zadná značka): medzera v číslach snímok > 6
    let frame_no = |n: &str| n.trim_start_matches('f').split('_').next().and_then(|x| x.parse::<i64>().ok()).unwrap_or(0);
    let mut groups: Vec<Vec<usize>> = vec![];
    for (i, (_, _, _, name)) in found.iter().enumerate() {
        let fno = frame_no(name);
        match groups.last_mut() {
            Some(g) if fno - frame_no(&found[*g.last().unwrap()].3) <= 6 => g.push(i),
            _ => groups.push(vec![i]),
        }
    }
    // 4) zložený obraz pre každú skupinu (predná / zadná značka zvlášť – iný uhol pohľadu):
    //    výrezy zväčšené na 280x140, zarovnané na najlepší v skupine a spriemerované
    let sz = Size::new(280, 140);
    let up = |m: &Mat| -> opencv::Result<Mat> {
        let mut o = Mat::default();
        imgproc::resize(m, &mut o, sz, 0.0, 0.0, imgproc::INTER_CUBIC)?;
        Ok(o)
    };
    let gray_f = |m: &Mat| -> opencv::Result<Mat> {
        let mut g = Mat::default();
        imgproc::cvt_color_def(m, &mut g, imgproc::COLOR_BGR2GRAY)?;
        let mut f = Mat::default();
        g.convert_to(&mut f, core::CV_32F, 1.0 / 255.0, 0.0)?;
        Ok(f)
    };
    // (zložený obraz, jeho čítanie, počet výrezov)
    let mut stacks: Vec<(Mat, PlateRead, usize)> = vec![];
    for g in groups.iter().filter(|g| g.len() >= 2) {
        let best = *g.iter().max_by(|a, b| reads[**a].1.total_cmp(&reads[**b].1)).unwrap();
        let refg = gray_f(&up(&found[best].0)?)?;
        let mut acc = Mat::zeros(sz.height, sz.width, core::CV_32FC3)?.to_mat()?;
        let mut used = 0;
        for &i in g {
            let p = up(&found[i].0)?;
            let mut warp = Mat::eye(2, 3, core::CV_32F)?.to_mat()?;
            let crit = TermCriteria::new(core::TermCriteria_COUNT + core::TermCriteria_EPS, 80, 1e-5)?;
            let Ok(cc) = video::find_transform_ecc(&refg, &gray_f(&p)?, &mut warp, video::MOTION_AFFINE, crit, &core::no_array(), 5) else { continue };
            if cc < 0.5 {
                continue;
            }
            let mut al = Mat::default();
            imgproc::warp_affine(&p, &mut al, &warp, sz, imgproc::INTER_LINEAR | imgproc::WARP_INVERSE_MAP, core::BORDER_REPLICATE, Scalar::default(), core::AlgorithmHint::ALGO_HINT_DEFAULT)?;
            let mut f = Mat::default();
            al.convert_to(&mut f, core::CV_32FC3, 1.0, 0.0)?;
            let mut sm = Mat::default();
            core::add(&acc, &f, &mut sm, &core::no_array(), -1)?;
            acc = sm;
            used += 1;
        }
        if used < 2 {
            continue;
        }
        let mut stacked = Mat::default();
        acc.convert_to(&mut stacked, core::CV_8UC3, 1.0 / used as f64, 0.0)?;
        let rd = ocr.read(&stacked)?;
        imgcodecs::imwrite(&format!("{out}/zlozena_{}.jpg", stacks.len() + 1), &stacked, &Vector::new())?;
        stacks.push((stacked, rd, used));
    }
    // 5) výsledok v slovenskom formáte: priemer jednotlivých záberov + zložených obrazov (tie majú
    //    väčšiu váhu – sú bez šumu)
    let mut all: Vec<(PlateRead, f32)> = reads.clone();
    for (_, rd, used) in &stacks {
        all.push((rd.clone(), rd.mean_conf() * (*used as f32).sqrt()));
    }
    let combined = average(&all).unwrap();
    let (sk, sk_conf) = sk_decode(&combined.probs);

    // prehľad: výrezy (zväčšené) s čítaním, zložená značka a výsledok
    let cell = Size::new(280, 170);
    let cols = 4;
    let n = found.len().min(24) + stacks.len().max(1);
    let rows = (n as i32 + cols - 1) / cols;
    let mut sheet = Mat::new_rows_cols_with_default(rows * cell.height + 60, cols * cell.width, core::CV_8UC3, Scalar::all(30.0))?;
    let step = (found.len() as f64 / 24.0).max(1.0);
    let mut k = 0;
    let put = |sheet: &mut Mat, img: &Mat, label: &str, color: Scalar, k: i32| -> opencv::Result<()> {
        let (cx, cy) = ((k % cols) * cell.width, (k / cols) * cell.height);
        let p = up(img)?;
        let mut roi = Mat::roi_mut(sheet, Rect::new(cx, cy, sz.width, sz.height))?;
        p.copy_to(&mut roi)?;
        imgproc::put_text(sheet, label, Point::new(cx + 6, cy + sz.height + 22), imgproc::FONT_HERSHEY_SIMPLEX, 0.6, color, 1, imgproc::LINE_AA, false)?;
        Ok(())
    };
    let mut i = 0.0;
    while (i as usize) < found.len() && k < 24 {
        let (m, r, _, name) = &found[i as usize];
        let fr = name.split('_').next().unwrap_or("");
        put(&mut sheet, m, &format!("{fr} {} ({:.0}%)", r.text, r.mean_conf() * 100.0), Scalar::new(220.0, 220.0, 220.0, 0.0), k)?;
        k += 1;
        i += step;
    }
    for (j, (st, rd, used)) in stacks.iter().enumerate() {
        put(&mut sheet, st, &format!("ZLOZENA {} ({used}x): {} ({:.0}%)", j + 1, rd.text, rd.mean_conf() * 100.0), Scalar::new(80.0, 220.0, 255.0, 0.0), k)?;
        k += 1;
    }
    let skm = sk_conf.iter().sum::<f32>() / sk_conf.len().max(1) as f32;
    let verdict = format!(
        "ODHAD (format SK): {sk}  istota {:.0}%  | priemer bez formatu: {} ({:.0}%)",
        skm * 100.0,
        avg.text,
        avg.mean_conf() * 100.0
    );
    let h = sheet.rows();
    imgproc::put_text(&mut sheet, &verdict, Point::new(10, h - 20), imgproc::FONT_HERSHEY_SIMPLEX, 0.8, Scalar::new(80.0, 255.0, 120.0, 0.0), 2, imgproc::LINE_AA, false)?;
    imgcodecs::imwrite(&format!("{out}/znacky.jpg"), &sheet, &Vector::new())?;
    for (j, (_, rd, used)) in stacks.iter().enumerate() {
        writeln!(log, "zložená {} ({used} výrezov): '{}' istota {:.2}", j + 1, rd.text, rd.mean_conf())?;
    }
    writeln!(log, "{verdict}")?;
    let per: Vec<String> = sk.chars().zip(sk_conf.iter()).map(|(c, p)| format!("{c}:{:.0}%", p * 100.0)).collect();
    writeln!(log, "znaky odhadu: {}", per.join(" "))?;
    let st: Vec<String> = stacks.iter().map(|(_, r, u)| format!("{}({u}x)", r.text)).collect();
    println!("{verdict}; zložené: {}; značka na {} z {} záberov, skupín {}", st.join(" "), found.len(), files.len(), groups.len());
    // zoznam prejazdov (ECV_CSV): čas, auto (priečinok), odhad EČV, istota, záberov so značkou
    if let Ok(csv) = std::env::var("ECV_CSV") {
        let new = !std::path::Path::new(&csv).exists();
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&csv) {
            if new {
                let _ = writeln!(f, "cas,auto,ecv_odhad,istota_pct,zaberov_so_znackou,priecinok");
            }
            let name = std::path::Path::new(&a[1]).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            let cas = name.get(..15).unwrap_or("").to_string();
            let auto = name.split("_auto").nth(1).unwrap_or("").to_string();
            let _ = writeln!(f, "{cas},{auto},{sk},{:.0},{},{out}", skm * 100.0, found.len());
        }
    }
    let _ = sk_format;
    Ok(())
}
