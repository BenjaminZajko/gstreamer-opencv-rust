//! Ovládanie otáčania kamery cez ONVIF (PTZ = pan/tilt/zoom), knižnica `oxvif`.
//!
//!   ptz discover             # nájde ONVIF kamery v sieti (WS-Discovery)
//!   ptz info                 # model, profily, PTZ schopnosti a rozsahy
//!   ptz status               # aktuálna poloha (pan/tilt -1..1) a či sa hýbe
//!   ptz move <pan> <tilt> [s]# plynulé otáčanie rýchlosťou -1..1 na `s` sekúnd (predvolene 1), potom stop
//!   ptz stop                 # zastaví
//!   ptz home                 # domovská poloha
//!   ptz goto <pan> <tilt>    # presná poloha (-1..1)
//!   ptz test                 # zmeria oneskorenie reakcie a rýchlosť otáčania
//!   ptz video                # nastavenia videa kamery (rozlíšenie, bitrate) a adresy streamov
//!   ptz bitrate <kbit/s>     # bitrate 4K streamu (kamera dovolí 1024–4096, pôvodne 2560)
//!
//! Kamera sa berie z CAM_CONF (predvolene ../GStream_configuration/camera.conf: CAM_IP, CAM_USER,
//! CAM_PASS); ONVIF port je CAM_ONVIF_PORT alebo 2020 (Tapo).

use std::time::{Duration, Instant};

use object_detect::ptz::{load_camera_conf, Ptz};

#[tokio::main]
async fn main() -> object_detect::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("info");
    if cmd == "discover" {
        println!("hľadám ONVIF kamery v sieti (3 s)...");
        let found = oxvif::discovery::probe(Duration::from_secs(3)).await;
        if found.is_empty() {
            println!("nič sa nenašlo (kamera vypnutá, iná sieť, alebo ONVIF vypnutý)");
        }
        for d in found {
            println!("- {}  {}", d.xaddrs.join(" "), d.scopes.iter().filter(|s| s.contains("/name/") || s.contains("/hardware/")).cloned().collect::<Vec<_>>().join(" "));
        }
        return Ok(());
    }
    let conf = load_camera_conf()?;
    let num = |i: usize, default: f32| -> object_detect::Result<f32> {
        match args.get(i) {
            Some(s) => Ok(s.parse::<f32>().map_err(|e| format!("'{s}': {e}"))?),
            None => Ok(default),
        }
    };
    let ptz = Ptz::connect(&conf).await?;
    match cmd {
        "info" => print!("{}", ptz.describe().await?),
        "status" => println!("{}", ptz.status_text().await?),
        "video" => print!("{}", ptz.video_text().await?),
        "bitrate" => {
            let k = num(1, 4096.0)? as u32;
            let old = ptz.set_main_bitrate(k).await?;
            println!("bitrate 4K streamu: {old} -> {k} kbit/s");
        }
        "stop" => ptz.stop().await?,
        "home" => ptz.home().await?,
        "goto" => ptz.goto(num(1, 0.0)?, num(2, 0.0)?).await?,
        "rel" => {
            ptz.relative(num(1, 0.0)?, num(2, 0.0)?).await?;
            tokio::time::sleep(Duration::from_millis(1500)).await;
            println!("{}", ptz.status_text().await?);
        }
        "move" => {
            let (pan, tilt, secs) = (num(1, 0.0)?, num(2, 0.0)?, num(3, 1.0)?);
            ptz.continuous(pan, tilt).await?;
            tokio::time::sleep(Duration::from_secs_f32(secs.clamp(0.0, 10.0))).await;
            ptz.stop().await?;
            println!("{}", ptz.status_text().await?);
        }
        "test" => test(&ptz).await?,
        "profile" => profile(&ptz).await?,
        "twosess" => twosess(&ptz, &conf).await?,
        other => return Err(format!("neznámy príkaz '{other}' (discover, info, status, move, stop, home, goto, test)").into()),
    }
    Ok(())
}

/// Poloha hlásená počas otáčania z dvoch spojení naraz (hlavné posiela príkazy, druhé len číta).
async fn twosess(ptz: &Ptz, conf: &object_detect::ptz::CameraConf) -> object_detect::Result<()> {
    let other = Ptz::connect(conf).await?;
    let home = ptz.status().await?.pan.unwrap_or(0.0);
    let t = Instant::now();
    ptz.continuous(-0.6, 0.0).await?;
    let mut lines = vec![];
    while t.elapsed() < Duration::from_millis(1500) {
        let a = other.status().await?.pan.unwrap_or(0.0);
        let ta = t.elapsed().as_secs_f64();
        let b = ptz.status().await?.pan.unwrap_or(0.0);
        let tb = t.elapsed().as_secs_f64();
        lines.push(format!("{ta:.3} druhé {:+.1}°   {tb:.3} hlavné {:+.1}°", (a - home) * 180.0, (b - home) * 180.0));
    }
    ptz.stop().await?;
    for l in lines {
        println!("{l}");
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    ptz.goto(-0.021 - 0.08, -0.714).await?;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    ptz.goto(-0.021, -0.714).await?;
    Ok(())
}

/// Správanie motora: pre rôzne rýchlosti príkazu sa 1,2 s zapisuje poloha (čo najčastejšie),
/// potom stop a ešte 0,8 s dobeh. Vypíše oneskorenie rozbehu, ustálenú rýchlosť (°/s), dobeh.
async fn profile(ptz: &Ptz) -> object_detect::Result<()> {
    let home = ptz.status().await?.pan.unwrap_or(0.0);
    let mut out = String::from("prikaz,cas_s,pan\n");
    for (k, c) in [0.05f32, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].iter().enumerate() {
        let dir = if k % 2 == 0 { -1.0 } else { 1.0 }; // striedavo doprava/doľava, aby sa nevzďaľovala
        let start = ptz.status().await?.pan.unwrap_or(0.0);
        let t = Instant::now();
        ptz.continuous(c * dir, 0.0).await?;
        let mut samples = vec![];
        let mut stopped_at = None;
        while t.elapsed() < Duration::from_millis(2000) {
            if stopped_at.is_none() && t.elapsed() >= Duration::from_millis(1200) {
                ptz.stop().await?;
                stopped_at = Some(t.elapsed().as_secs_f64());
            }
            let p = ptz.status().await?.pan.unwrap_or(start);
            samples.push((t.elapsed().as_secs_f64(), p - start));
        }
        for (ts, p) in &samples {
            out += &format!("{},{ts:.3},{p:.4}\n", c * dir);
        }
        let first = samples.iter().find(|s| s.1.abs() > 0.003).map(|s| s.0);
        let mid: Vec<&(f64, f32)> = samples.iter().filter(|s| s.0 > 0.6 && s.0 < 1.2).collect();
        let steady = if mid.len() > 2 { (mid[mid.len() - 1].1 - mid[0].1) as f64 / (mid[mid.len() - 1].0 - mid[0].0) } else { 0.0 };
        let at_stop = samples.iter().filter(|s| s.0 <= 1.2).last().map(|s| s.1).unwrap_or(0.0);
        let end = samples.last().map(|s| s.1).unwrap_or(0.0);
        println!(
            "príkaz {:+.2}: pohyb od {} ms, ustálená rýchlosť {:+6.1}°/s, dobeh po stope {:+.1}°, vzoriek {}",
            c * dir,
            first.map(|f| format!("{:.0}", f * 1e3)).unwrap_or("-".into()),
            steady * 180.0,
            (end - at_stop) as f64 * 180.0,
            samples.len()
        );
        // späť domov zľava (vôľa prevodov)
        ptz.goto(home - 0.08, -0.714).await?;
        tokio::time::sleep(Duration::from_millis(1500)).await;
        ptz.goto(home, -0.714).await?;
        tokio::time::sleep(Duration::from_millis(1500)).await;
    }
    std::fs::write("out/ptz_profile.csv", out)?;
    println!("priebeh: out/ptz_profile.csv");
    Ok(())
}

/// Oneskorenie a rýchlosť: krátke otočenie doprava a späť pri rôznych rýchlostiach.
async fn test(ptz: &Ptz) -> object_detect::Result<()> {
    let t = Instant::now();
    let s0 = ptz.status().await?;
    println!("dotaz na polohu trvá {:.0} ms; poloha pan {:?} tilt {:?}", t.elapsed().as_secs_f64() * 1e3, s0.pan, s0.tilt);
    for speed in [0.25f32, 0.5, 1.0] {
        for dir in [1.0f32, -1.0] {
            let start = ptz.status().await?.pan.unwrap_or(0.0);
            let t = Instant::now();
            ptz.continuous(speed * dir, 0.0).await?;
            let cmd_ms = t.elapsed().as_secs_f64() * 1e3;
            // kedy sa poloha prvýkrát zmení
            let mut first_move = None;
            while t.elapsed() < Duration::from_millis(1500) {
                let p = ptz.status().await?.pan.unwrap_or(start);
                if first_move.is_none() && (p - start).abs() > 0.002 {
                    first_move = Some(t.elapsed().as_secs_f64());
                }
            }
            ptz.stop().await?;
            tokio::time::sleep(Duration::from_millis(600)).await;
            let end = ptz.status().await?.pan.unwrap_or(start);
            println!(
                "rýchlosť {:+.2}: príkaz {:.0} ms, pohyb začal po {}, za 1,5 s posun pan {:+.3} (≈ {:+.3}/s)",
                speed * dir,
                cmd_ms,
                first_move.map(|s| format!("{:.0} ms", s * 1e3)).unwrap_or("-".into()),
                end - start,
                (end - start) / 1.5
            );
        }
    }
    Ok(())
}
