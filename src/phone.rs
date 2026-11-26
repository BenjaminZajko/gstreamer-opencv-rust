//! Mobil ako druhá kamera na EČV (aplikácia „IP Webcam“ v Android mobile).
//!
//! Tapo kamera sleduje auto; keď je auto v zornom poli mobilu (uhol od domovskej polohy Tapo
//! v rozsahu PHONE_AZ), mobil dostane príkaz odfotiť (`/shot.jpg` – snímka 4K z jeho kamery v čase
//! požiadavky). Fotky sa sťahujú na pozadí (Wi‑Fi mobilu býva pomalá) – najprv do `.part`, po
//! dokončení sa premenujú. Po prejazde sa spustí `phone_plates` (EČV z fotiek).
//!
//! Nastavenie (premenné prostredia, `live.sh mobil` ich berie z GStream_configuration/phone.conf):
//!   PHONE_URL   adresa aplikácie, napr. http://<ip-mobilu>:8080
//!   PHONE_USER, PHONE_PASS   prihlásenie (posiela sa curl-u cez stdin, nie v argumentoch)
//!   PHONE_DIR   kam ukladať (priečinok pre každý prejazd)
//!   PHONE_AZ    rozsah uhla auta (°, od domovskej polohy Tapo), napr. "-14,35"
//!   PHONE_EVERY najmenší odstup fotiek (s), PHONE_MAX najviac fotiek na prejazd
//!   PHONE_ZOOM  priblíženie mobilu (napr. 2.0; nastaví sa pri štarte)

use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Clone, Debug)]
pub struct PhoneConfig {
    pub url: String,
    pub user: String,
    pub pass: String,
    pub dir: String,
    pub az: (f64, f64),
    pub every: f64,
    pub max: usize,
    pub zoom: Option<f64>,
    /// posun uhla: PHONE_AZ je zadaný pre Tapo natočenú na PHONE_REF_PAN (jednotky ONVIF),
    /// sledovanie počíta od PTZ_HOME – rozdiel v stupňoch
    pub offset: f64,
}

impl PhoneConfig {
    pub fn from_env() -> Option<Self> {
        let v = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        let url = v("PHONE_URL")?.trim_end_matches('/').to_string();
        let az = v("PHONE_AZ")
            .and_then(|s| {
                let p: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (p.len() == 2).then(|| (p[0].min(p[1]), p[0].max(p[1])))
            })
            .unwrap_or((-14.0, 35.0));
        Some(Self {
            url,
            user: v("PHONE_USER").unwrap_or_default(),
            pass: v("PHONE_PASS").unwrap_or_default(),
            dir: v("PHONE_DIR").unwrap_or_else(|| "recordings/mobil".into()),
            az,
            every: v("PHONE_EVERY").and_then(|s| s.parse().ok()).unwrap_or(0.35),
            max: v("PHONE_MAX").and_then(|s| s.parse().ok()).unwrap_or(8),
            zoom: v("PHONE_ZOOM").and_then(|s| s.parse().ok()),
            offset: {
                let home = v("PTZ_HOME").and_then(|s| s.split(',').next().and_then(|x| x.trim().parse::<f64>().ok()));
                let r = v("PHONE_REF_PAN").and_then(|s| s.parse::<f64>().ok());
                match (home, r) {
                    (Some(h), Some(r)) => (r - h) * 180.0,
                    _ => 0.0,
                }
            },
        })
    }

    /// curl s prihlásením cez stdin (heslo nie je vidno v zozname procesov).
    fn curl(&self, args: &[&str]) -> std::io::Result<std::process::Child> {
        let mut c = Command::new("curl")
            .args(["-s", "-K", "-"])
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        if let Some(mut si) = c.stdin.take() {
            if !self.user.is_empty() {
                let u = format!("{}:{}", self.user, self.pass).replace('\\', "\\\\").replace('"', "\\\"");
                let _ = writeln!(si, "user = \"{u}\"");
            }
        }
        Ok(c)
    }

    /// Priblíženie mobilu (index v zozname hodnôt aplikácie: 100, 109, … = 1,00×, 1,09×, …).
    pub fn set_zoom(&self, zoom: f64) {
        let idx = (((zoom * 100.0 - 100.0) / 9.0).round().max(0.0)) as i64;
        if let Ok(mut c) = self.curl(&["-m", "5", "-X", "POST", &format!("{}/ptz?zoom={idx}", self.url)]) {
            let _ = c.wait();
        }
    }

    /// Fotka na pozadí do `path` (počas sťahovania `path.part`).
    pub fn shoot(&self, path: &str) {
        let part = format!("{path}.part");
        if let Ok(c) = self.curl(&["-m", "180", "-o", &part, &format!("{}/shot.jpg", self.url)]) {
            let (part, path) = (part.clone(), path.to_string());
            std::thread::spawn(move || {
                let mut c = c;
                let ok = c.wait().map(|s| s.success()).unwrap_or(false);
                if ok {
                    let _ = std::fs::rename(&part, &path);
                } else {
                    let _ = std::fs::remove_file(&part);
                }
            });
        }
    }
}

/// Jeden prejazd: komu sa fotí, kam, kedy naposledy, koľko fotiek.
#[derive(Debug)]
pub struct PhonePass {
    pub id: u32,
    pub folder: String,
    pub last_t: f64,
    pub n: usize,
}

/// Rozhodnutie o fotke: auto (uhol od domova) v zornom poli mobilu, odstup a počet.
pub fn should_shoot(cfg: &PhoneConfig, pass: Option<&PhonePass>, world_az: f64, t: f64) -> bool {
    let world_az = world_az + cfg.offset;
    if world_az < cfg.az.0 || world_az > cfg.az.1 {
        return false;
    }
    match pass {
        None => true,
        Some(p) => p.n < cfg.max && t - p.last_t >= cfg.every,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PhoneConfig {
        PhoneConfig { url: "http://x".into(), user: String::new(), pass: String::new(), dir: "d".into(), az: (-10.0, 30.0), every: 0.5, max: 3, zoom: None, offset: 0.0 }
    }

    #[test]
    fn fotky_len_v_zornom_poli_s_odstupom_a_limitom() {
        let c = cfg();
        assert!(!should_shoot(&c, None, -20.0, 0.0));
        assert!(should_shoot(&c, None, 0.0, 0.0));
        let mut p = PhonePass { id: 1, folder: "f".into(), last_t: 0.0, n: 1 };
        assert!(!should_shoot(&c, Some(&p), 5.0, 0.3));
        assert!(should_shoot(&c, Some(&p), 5.0, 0.6));
        p.n = 3;
        assert!(!should_shoot(&c, Some(&p), 5.0, 2.0));
        assert!(!should_shoot(&c, Some(&p), 31.0, 2.0));
    }
}
