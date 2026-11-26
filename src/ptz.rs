//! Otáčanie kamery cez ONVIF (PTZ) – tenký obal nad knižnicou `oxvif`.
//!
//! ONVIF je štandard na ovládanie IP kamier; kamera (Tapo: port 2020) prijíma príkazy ako
//! "otáčaj sa touto rýchlosťou", "zastav", "choď domov". Rýchlosti aj polohy sú normalizované
//! na -1..1 (kladný pan = doprava, kladný tilt = hore).

use std::collections::HashMap;

use oxvif::OnvifSession;

use crate::Result;

/// Údaje ku kamere (z `camera.conf`).
#[derive(Debug, Clone)]
pub struct CameraConf {
    pub ip: String,
    pub user: String,
    pub pass: String,
    pub onvif_port: u16,
}

impl CameraConf {
    pub fn device_url(&self) -> String {
        format!("http://{}:{}/onvif/device_service", self.ip, self.onvif_port)
    }
}

/// Riadky `KEY=VALUE` (ako `camera.conf` pre bash), komentáre a prázdne riadky sa preskočia.
pub fn parse_conf(text: &str) -> HashMap<String, String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            let v = v.trim().trim_matches('"').trim_matches('\'');
            Some((k.trim().trim_start_matches("export ").to_string(), v.to_string()))
        })
        .collect()
}

/// Načíta `CAM_CONF` (predvolene `../GStream_configuration/camera.conf`).
pub fn load_camera_conf() -> Result<CameraConf> {
    let path = std::env::var("CAM_CONF").unwrap_or_else(|_| "../GStream_configuration/camera.conf".into());
    let text = std::fs::read_to_string(&path).map_err(|e| format!("'{path}': {e}"))?;
    let m = parse_conf(&text);
    let get = |k: &str| m.get(k).cloned().ok_or_else(|| format!("v '{path}' chýba {k}"));
    let port = std::env::var("CAM_ONVIF_PORT").ok().or_else(|| m.get("CAM_ONVIF_PORT").cloned());
    Ok(CameraConf {
        ip: get("CAM_IP")?,
        user: get("CAM_USER")?,
        pass: get("CAM_PASS")?,
        onvif_port: port.map(|p| p.parse()).transpose()?.unwrap_or(2020),
    })
}

/// Pripojená kamera s PTZ.
pub struct Ptz {
    session: OnvifSession,
    /// profil, cez ktorý sa ovláda otáčanie (prvý s PTZ konfiguráciou)
    pub profile: String,
}

impl Ptz {
    pub async fn connect(conf: &CameraConf) -> Result<Self> {
        let session = OnvifSession::builder(conf.device_url())
            .with_credentials(conf.user.clone(), conf.pass.clone())
            .with_clock_sync()
            .build()
            .await
            .map_err(|e| format!("ONVIF pripojenie na {} zlyhalo: {e}", conf.device_url()))?;
        let profiles = session.get_profiles().await.map_err(|e| format!("ONVIF profily: {e}"))?;
        let profile = profiles
            .iter()
            .find(|p| p.ptz_config_token.is_some())
            .or(profiles.first())
            .map(|p| p.token.clone())
            .ok_or("kamera nemá žiadny ONVIF profil")?;
        Ok(Self { session, profile })
    }

    /// Plynulé otáčanie rýchlosťou -1..1 (beží, kým nepríde `stop` alebo iný príkaz).
    pub async fn continuous(&self, pan: f32, tilt: f32) -> Result<()> {
        self.session
            .ptz_continuous_move(&self.profile, pan.clamp(-1.0, 1.0), tilt.clamp(-1.0, 1.0), 0.0)
            .await
            .map_err(|e| format!("PTZ pohyb: {e}").into())
    }

    pub async fn stop(&self) -> Result<()> {
        self.session.ptz_stop(&self.profile).await.map_err(|e| format!("PTZ stop: {e}").into())
    }

    pub async fn home(&self) -> Result<()> {
        self.session.ptz_goto_home_position(&self.profile, None).await.map_err(|e| format!("PTZ domov: {e}").into())
    }

    pub async fn goto(&self, pan: f32, tilt: f32) -> Result<()> {
        self.session
            .ptz_absolute_move(&self.profile, pan.clamp(-1.0, 1.0), tilt.clamp(-1.0, 1.0), 0.0)
            .await
            .map_err(|e| format!("PTZ poloha: {e}").into())
    }

    /// Otočenie o kúsok od aktuálnej polohy (jednotky ako poloha; kladný pan = pohľad doľava).
    /// Nezáleží na tom, kde si kamera myslí, že je (žiadne pretečenie cez -1/+1).
    pub async fn relative(&self, pan: f32, tilt: f32) -> Result<()> {
        self.session.ptz_relative_move(&self.profile, pan, tilt, 0.0).await.map_err(|e| format!("PTZ relatívny pohyb: {e}").into())
    }

    pub async fn status(&self) -> Result<oxvif::types::PtzStatus> {
        self.session.ptz_get_status(&self.profile).await.map_err(|e| format!("PTZ stav: {e}").into())
    }

    /// Nastaví bitrate (kbit/s) hlavného streamu (4K); ostatné nastavenia ostanú. Vráti pôvodný.
    pub async fn set_main_bitrate(&self, kbps: u32) -> Result<u32> {
        let mut c = self.session.get_video_encoder_configuration("main").await.map_err(|e| format!("ONVIF video: {e}"))?;
        let rc = c.rate_control.as_mut().ok_or("kamera nemá nastavenie bitrate")?;
        let old = rc.bitrate_limit;
        rc.bitrate_limit = kbps;
        self.session.set_video_encoder_configuration(&c).await.map_err(|e| format!("ONVIF nastavenie videa: {e}"))?;
        Ok(old)
    }

    /// Nastavenia videa kamery (rozlíšenie, bitrate, fps) a čo kamera dovolí – cez ONVIF.
    pub async fn video_text(&self) -> Result<String> {
        let mut out = String::new();
        let confs = self.session.get_video_encoder_configurations().await.map_err(|e| format!("ONVIF video: {e}"))?;
        for c in &confs {
            out += &format!("{c:#?}\n");
            match self.session.get_video_encoder_configuration_options(&c.token).await {
                Ok(o) => out += &format!("možnosti {}: {o:#?}\n", c.token),
                Err(e) => out += &format!("možnosti {}: chyba {e}\n", c.token),
            }
        }
        for p in self.session.get_profiles().await.map_err(|e| format!("ONVIF profily: {e}"))? {
            if let Ok(u) = self.session.get_stream_uri(&p.token).await {
                // adresa bez prihlasovacích údajov
                out += &format!("stream {} -> {}\n", p.token, u.uri);
            }
            if let Ok(u) = self.session.get_snapshot_uri(&p.token).await {
                out += &format!("snímka {} -> {}\n", p.token, u.uri);
            }
        }
        Ok(out)
    }

    pub async fn status_text(&self) -> Result<String> {
        let s = self.status().await?;
        let f = |v: Option<f32>| v.map(|v| format!("{v:+.3}")).unwrap_or("-".into());
        Ok(format!("pan {} tilt {} zoom {} ({})", f(s.pan), f(s.tilt), f(s.zoom), s.pan_tilt_status))
    }

    /// Prehľad: model, profily, PTZ uzly (rozsahy, domovská poloha).
    pub async fn describe(&self) -> Result<String> {
        let mut out = String::new();
        if let Ok(d) = self.session.get_device_info().await {
            out += &format!("kamera: {} {} (firmvér {})\n", d.manufacturer, d.model, d.firmware_version);
        }
        if let Ok(ps) = self.session.get_profiles().await {
            for p in ps {
                out += &format!("profil {} '{}' PTZ: {}\n", p.token, p.name, p.ptz_config_token.as_deref().unwrap_or("nie"));
            }
        }
        match self.session.ptz_get_nodes().await {
            Ok(nodes) => {
                for n in nodes {
                    out += &format!("PTZ uzol '{}': domovská poloha {}, presetov max {}\n", n.name, if n.home_supported { "áno" } else { "nie" }, n.max_presets);
                    for s in n.pan_tilt_spaces {
                        out += &format!("  {}  x {:?} y {:?}\n", s.uri.rsplit('/').next().unwrap_or(&s.uri), s.x_range, s.y_range);
                    }
                }
            }
            Err(e) => out += &format!("PTZ uzly: {e}\n"),
        }
        out += &format!("aktuálne: {}\n", self.status_text().await.unwrap_or_else(|e| e.to_string()));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn citanie_camera_conf() {
        let m = parse_conf("# kamera\nCAM_IP=192.168.0.100\nexport CAM_USER=\"admin\"\nCAM_PASS='a=b'\n\n");
        assert_eq!(m["CAM_IP"], "192.168.0.100");
        assert_eq!(m["CAM_USER"], "admin");
        assert_eq!(m["CAM_PASS"], "a=b");
    }

    #[test]
    fn adresa_onvif() {
        let c = CameraConf { ip: "10.0.0.5".into(), user: "u".into(), pass: "p".into(), onvif_port: 2020 };
        assert_eq!(c.device_url(), "http://10.0.0.5:2020/onvif/device_service");
    }
}

/// Ovládanie kamery v samostatnom vlákne (ONVIF volania trvajú desiatky ms a nesmú brzdiť video).
/// Posiela sa len najnovší príkaz; pri ukončení sa kamera zastaví.
pub struct PtzWorker {
    tx: std::sync::mpsc::Sender<crate::follow::PtzCommand>,
    /// pôvodná poloha (pan, tilt), do ktorej sa kamera vracia
    pub home: (f32, f32),
    /// domov, ako ho priebežne dolaďuje kontrola podľa obrazu (spoločný s vláknom)
    home_now: std::sync::Arc<std::sync::Mutex<(f32, f32)>>,
    /// posledná skutočná poloha pan (jednotky) hlásená kamerou a kedy bola zmeraná
    position: std::sync::Arc<std::sync::Mutex<Option<(std::time::Instant, f32)>>>,
}

/// O koľko sa pri návrate kamera najprv otočí za domov (prevody majú vôľu ~2,5°: návrat z jednej
/// strany je presný na pár px, z druhej je vedľa o ~130 px).
const HOME_APPROACH: f32 = 0.08;

impl PtzWorker {
    /// Pripojí sa ku kamere. Domov je `home` (pan, tilt) – kamera sa tam pri štarte natočí;
    /// bez neho sa domovom stane aktuálna poloha.
    pub fn start(conf: CameraConf, home: Option<(f32, f32)>) -> Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<crate::follow::PtzCommand>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<std::result::Result<(f32, f32), String>>();
        let position = std::sync::Arc::new(std::sync::Mutex::new(None));
        let home_now = std::sync::Arc::new(std::sync::Mutex::new((0.0f32, 0.0f32)));
        let home_shared = home_now.clone();
        // čítanie polohy v samostatnom vlákne s vlastným pripojením: volanie občas trvá aj 0,4 s
        // (kamera v pohybe) a nesmie zdržať príkazy na otáčanie
        {
            let pos = position.clone();
            let conf = conf.clone();
            std::thread::spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else { return };
                rt.block_on(async move {
                    let Ok(ptz) = Ptz::connect(&conf).await else { return };
                    loop {
                        // poloha platí pre stred volania; pomalá odpoveď (kamera v pohybe občas
                        // odpovedá aj 0,4 s) je nepresná – pri 80°/s by bola vedľa aj o 30°
                        let t0 = std::time::Instant::now();
                        if let Ok(st) = ptz.status().await {
                            let took = t0.elapsed();
                            if let (Some(p), true) = (st.pan, took.as_millis() <= 150) {
                                *pos.lock().unwrap() = Some((t0 + took / 2, p));
                            }
                        }
                        // koniec, keď hlavné vlákno PtzWorker zrušilo (zostal len tento odkaz)
                        if std::sync::Arc::strong_count(&pos) <= 1 {
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                    }
                });
            });
        }
        std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };
            rt.block_on(async move {
                let ptz = match Ptz::connect(&conf).await {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                let home = match home {
                    Some(h) => {
                        // na domov zľava (vôľa prevodov)
                        let _ = ptz.goto(h.0 - HOME_APPROACH, h.1).await;
                        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
                        let _ = ptz.goto(h.0, h.1).await;
                        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
                        h
                    }
                    None => match ptz.status().await {
                        Ok(s) => (s.pan.unwrap_or(0.0), s.tilt.unwrap_or(0.0)),
                        Err(e) => {
                            let _ = ready_tx.send(Err(e.to_string()));
                            return;
                        }
                    },
                };
                let _ = ready_tx.send(Ok(home));
                let mut home = home;
                let mut last_cmd: f32 = 0.0;
                let mut last_sent = std::time::Instant::now();
                loop {
                    // poistka: keď spracovanie obrazu zamrzne (príkazy neprichádzajú), kamera by
                    // sa otáčala ďalej poslednou rýchlosťou až na doraz – po 0,4 s bez príkazu stop
                    let mut cmd = match rx.recv_timeout(std::time::Duration::from_millis(400)) {
                        Ok(c) => c,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            if last_cmd != 0.0 {
                                let _ = ptz.stop().await;
                                last_cmd = 0.0;
                                last_sent = std::time::Instant::now();
                                eprintln!("PTZ: príkazy neprichádzajú – kamera zastavená");
                            }
                            continue;
                        }
                        Err(_) => break,
                    };
                    // nahromadené príkazy: posledný Rate vyhráva, GoHome sa nestratí
                    // doladenie domova podľa obrazu: relatívny pohyb (nezáleží na tom, kde si
                    // kamera myslí, že je), potom je nové miesto domovom
                    if let crate::follow::PtzCommand::Nudge(deg) = cmd {
                        let _ = ptz.relative((-deg / 180.0) as f32, 0.0).await;
                        tokio::time::sleep(std::time::Duration::from_millis(800)).await;
                        if let Ok(st) = ptz.status().await {
                            if let Some(p) = st.pan {
                                home.0 = p;
                                *home_shared.lock().unwrap() = home;
                            }
                        }
                        continue;
                    }
                    let mut home_req = matches!(cmd, crate::follow::PtzCommand::GoHome);
                    while let Ok(next) = rx.try_recv() {
                        home_req |= matches!(next, crate::follow::PtzCommand::GoHome);
                        cmd = next;
                    }
                    if home_req {
                        let _ = ptz.stop().await;
                        last_cmd = 0.0;
                        // za domov "zľava" (menší pan = pohľad viac vpravo), potom domov
                        let _ = ptz.goto(home.0 - HOME_APPROACH, home.1).await;
                        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
                        let _ = ptz.goto(home.0, home.1).await;
                        continue;
                    }
                    if let crate::follow::PtzCommand::Rate(r) = cmd {
                        let c = crate::follow::rate_to_command(r);
                        // nová rýchlosť len pri citeľnej zmene (motor sa pri každej zmene prispôsobuje
                        // a pohyb je trhaný); zastavenie a zmena smeru vždy hneď
                        let small = (c - last_cmd).abs() < 0.08 && c.signum() == last_cmd.signum() && c != 0.0;
                        if (c == last_cmd || small) && last_sent.elapsed().as_millis() < 1000 {
                            continue;
                        }
                        let res = if c == 0.0 { ptz.stop().await } else { ptz.continuous(c, 0.0).await };
                        if let Err(e) = res {
                            eprintln!("PTZ: {e}");
                        }
                        last_cmd = c;
                        last_sent = std::time::Instant::now();
                    }
                }
                let _ = ptz.stop().await;
            });
        });
        let home = ready_rx.recv().map_err(|_| "PTZ vlákno skončilo")??;
        *home_now.lock().unwrap() = home;
        Ok(Self { tx, home, home_now, position })
    }

    /// Skutočné otočenie kamery od domova (°, kladné = pohľad doprava) a vek merania (s), ak je
    /// čerstvé (< 0,3 s). Kladný pan v jednotkách ONVIF otáča pohľad doľava, preto znamienko.
    pub fn pan_from_home_deg(&self, deg_per_unit: f64) -> Option<(f64, f64)> {
        let p = *self.position.lock().unwrap();
        let home = self.home_now.lock().unwrap().0;
        p.map(|(t, pan)| ((home - pan) as f64 * deg_per_unit, t.elapsed().as_secs_f64())).filter(|(_, age)| *age < 0.3)
    }

    pub fn send(&self, cmd: crate::follow::PtzCommand) {
        let _ = self.tx.send(cmd);
    }
}

impl Drop for PtzWorker {
    fn drop(&mut self) {
        let _ = self.tx.send(crate::follow::PtzCommand::Rate(0.0));
    }
}
