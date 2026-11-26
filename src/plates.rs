//! Rozpoznávanie EČV: detektor značiek (YOLOv9, open-image-models) a čítačka európskych značiek
//! (fast-plate-ocr, MobileViT). Oba modely bežia cez ONNX Runtime na CPU (sú malé).
//!
//! Čítačka vracia pre každú z 9 pozícií pravdepodobnosti všetkých znakov – tie sa dajú spriemerovať
//! cez viac snímok (spredu aj zozadu toho istého auta), čo je spoľahlivejšie než hlasovať o textoch.

use opencv::{
    core::{self, Mat, Rect, Scalar, Size},
    imgproc,
    prelude::*,
};

use crate::Result;

pub const ALPHABET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_";
pub const SLOTS: usize = 9;
const NCH: usize = 37;

fn session(path: &str) -> Result<ort::session::Session> {
    // len procesor (Core ML nepodporuje tvary týchto modelov)
    let s = ort::session::Session::builder(crate::yolox::ort_env()?)
        .map_err(|e| format!("ONNX Runtime: {e}"))?
        // ONNX Runtime by na macOS sám zapol Core ML (AutoDevicePolicy::MaxEfficiency)
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(|e| format!("ONNX Runtime: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("model '{path}' sa nepodarilo načítať: {e}"))?;
    Ok(s)
}

/// Detektor značiek; vstup 640x640 (letterbox), výstup [n, 7] = (dávka, x1, y1, x2, y2, trieda, istota).
pub struct PlateDetector {
    s: ort::session::Session,
}

impl PlateDetector {
    pub fn new(path: &str) -> Result<Self> {
        Ok(Self { s: session(path)? })
    }

    /// Značky na obraze (BGR): rámček v pixeloch obrazu a istota, od najistejšej.
    pub fn detect(&mut self, bgr: &Mat, min_conf: f32) -> Result<Vec<(Rect, f32)>> {
        const N: i32 = 640;
        let (w, h) = (bgr.cols(), bgr.rows());
        let r = (N as f64 / w as f64).min(N as f64 / h as f64);
        let (nw, nh) = (((w as f64 * r).round() as i32).max(1), ((h as f64 * r).round() as i32).max(1));
        let (px, py) = ((N - nw) / 2, (N - nh) / 2);
        let mut small = Mat::default();
        imgproc::resize(bgr, &mut small, Size::new(nw, nh), 0.0, 0.0, imgproc::INTER_LINEAR)?;
        let mut boxed = Mat::default();
        core::copy_make_border(&small, &mut boxed, py, N - nh - py, px, N - nw - px, core::BORDER_CONSTANT, Scalar::all(114.0))?;
        let mut rgb = Mat::default();
        imgproc::cvt_color_def(&boxed, &mut rgb, imgproc::COLOR_BGR2RGB)?;
        let data = rgb.data_bytes()?;
        let n = (N * N) as usize;
        let mut chw = vec![0f32; 3 * n];
        for i in 0..n {
            for c in 0..3 {
                chw[c * n + i] = data[i * 3 + c] as f32 / 255.0;
            }
        }
        let input = ort::value::Tensor::from_array(([1usize, 3, N as usize, N as usize], chw)).map_err(|e| format!("ONNX Runtime: {e}"))?;
        let out = self.s.run(ort::inputs![input]).map_err(|e| format!("ONNX Runtime: {e}"))?;
        let (shape, v) = out[0].try_extract_tensor::<f32>().map_err(|e| format!("ONNX Runtime: {e}"))?;
        let rows = shape[0].max(0) as usize;
        let mut res = vec![];
        for k in 0..rows {
            let d = &v[k * 7..k * 7 + 7];
            let conf = d[6];
            if conf < min_conf {
                continue;
            }
            let x1 = ((d[1] as f64 - px as f64) / r).max(0.0);
            let y1 = ((d[2] as f64 - py as f64) / r).max(0.0);
            let x2 = ((d[3] as f64 - px as f64) / r).min(w as f64);
            let y2 = ((d[4] as f64 - py as f64) / r).min(h as f64);
            if x2 - x1 >= 4.0 && y2 - y1 >= 2.0 {
                res.push((Rect::new(x1 as i32, y1 as i32, (x2 - x1) as i32, (y2 - y1) as i32), conf));
            }
        }
        res.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(res)
    }
}

/// Čítačka značiek: sivý obraz 140x70 (uint8, NHWC), výstup 9 pozícií x 37 znakov.
pub struct PlateOcr {
    s: ort::session::Session,
}

/// Výsledok čítania: text (bez výplne), pravdepodobnosti [pozícia][znak].
#[derive(Debug, Clone)]
pub struct PlateRead {
    pub text: String,
    pub conf: Vec<f32>,
    pub probs: Vec<[f32; NCH]>,
}

impl PlateRead {
    /// Text a istoty z (prípadne spriemerovaných) pravdepodobností.
    pub fn from_probs(probs: Vec<[f32; NCH]>) -> Self {
        let chars: Vec<char> = ALPHABET.chars().collect();
        let mut text = String::new();
        let mut conf = vec![];
        for p in &probs {
            let (i, c) = p.iter().enumerate().fold((0, f32::MIN), |b, (i, &c)| if c > b.1 { (i, c) } else { b });
            conf.push(c);
            if chars[i] != '_' {
                text.push(chars[i]);
            }
        }
        Self { text, conf, probs }
    }

    /// Priemerná istota znakov (bez výplne).
    pub fn mean_conf(&self) -> f32 {
        let chars: Vec<char> = ALPHABET.chars().collect();
        let v: Vec<f32> = self
            .probs
            .iter()
            .zip(&self.conf)
            .filter(|(p, _)| {
                let i = p.iter().enumerate().fold((0, f32::MIN), |b, (i, &c)| if c > b.1 { (i, c) } else { b }).0;
                chars[i] != '_'
            })
            .map(|(_, c)| *c)
            .collect();
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f32>() / v.len() as f32
        }
    }
}

/// Spriemeruje pravdepodobnosti viacerých čítaní (váha = istota čítania) – výsledná značka.
pub fn average(reads: &[(PlateRead, f32)]) -> Option<PlateRead> {
    if reads.is_empty() {
        return None;
    }
    let mut acc = vec![[0f32; NCH]; SLOTS];
    let mut wsum = 0.0;
    for (r, w) in reads {
        for (s, p) in r.probs.iter().enumerate() {
            for c in 0..NCH {
                acc[s][c] += w * p[c];
            }
        }
        wsum += w;
    }
    for s in acc.iter_mut() {
        for c in s.iter_mut() {
            *c /= wsum.max(1e-6);
        }
    }
    Some(PlateRead::from_probs(acc))
}

impl PlateOcr {
    pub fn new(path: &str) -> Result<Self> {
        Ok(Self { s: session(path)? })
    }

    /// Prečíta výrez značky (BGR alebo sivý).
    pub fn read(&mut self, plate: &Mat) -> Result<PlateRead> {
        let mut g = Mat::default();
        if plate.channels() == 3 {
            imgproc::cvt_color_def(plate, &mut g, imgproc::COLOR_BGR2GRAY)?;
        } else {
            g = plate.try_clone()?;
        }
        let mut s = Mat::default();
        imgproc::resize(&g, &mut s, Size::new(140, 70), 0.0, 0.0, imgproc::INTER_LINEAR)?;
        let input = ort::value::Tensor::from_array(([1usize, 70, 140, 1], s.data_bytes()?.to_vec())).map_err(|e| format!("ONNX Runtime: {e}"))?;
        let out = self.s.run(ort::inputs![input]).map_err(|e| format!("ONNX Runtime: {e}"))?;
        let (_, v) = out[0].try_extract_tensor::<f32>().map_err(|e| format!("ONNX Runtime: {e}"))?;
        let mut probs = vec![[0f32; NCH]; SLOTS];
        for sl in 0..SLOTS {
            for c in 0..NCH {
                probs[sl][c] = v[sl * NCH + c];
            }
            // pre istotu znormovať (ak výstup nie je softmax)
            let sum: f32 = probs[sl].iter().sum();
            if (sum - 1.0).abs() > 0.05 {
                let m = probs[sl].iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = probs[sl].iter().map(|x| (x - m).exp()).collect();
                let es: f32 = e.iter().sum();
                for c in 0..NCH {
                    probs[sl][c] = e[c] / es;
                }
            }
        }
        Ok(PlateRead::from_probs(probs))
    }
}

/// Slovenský formát (2 písmená, 3 číslice, 2 písmená): na každej pozícii sa vyberie najpravdepodobnejší
/// povolený znak. Vráti text a istotu každého znaku.
pub fn sk_decode(probs: &[[f32; NCH]]) -> (String, Vec<f32>) {
    let chars: Vec<char> = ALPHABET.chars().collect();
    let mut text = String::new();
    let mut conf = vec![];
    for (i, p) in probs.iter().take(7).enumerate() {
        let letter = matches!(i, 0 | 1 | 5 | 6);
        let (bi, bc) = p
            .iter()
            .enumerate()
            .filter(|(k, _)| if letter { chars[*k].is_ascii_uppercase() } else { chars[*k].is_ascii_digit() })
            .fold((0, f32::MIN), |b, (k, &c)| if c > b.1 { (k, c) } else { b });
        // istota v rámci povolených znakov
        let sum: f32 = p.iter().enumerate().filter(|(k, _)| if letter { chars[*k].is_ascii_uppercase() } else { chars[*k].is_ascii_digit() }).map(|(_, c)| c).sum();
        text.push(chars[bi]);
        conf.push(if sum > 0.0 { bc / sum } else { 0.0 });
    }
    (text, conf)
}
