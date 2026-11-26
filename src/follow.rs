//! Sledovanie jedného auta otáčaním kamery (PTZ).
//!
//! Stavy: čaká (kamera v strede ulice) -> sleduje prvé auto, ktoré sa objaví (zľava aj sprava;
//! ďalšie autá ignoruje) až kým sa nestratí -> vracia sa domov -> čaká.
//!
//! Všetko je v stupňoch: poloha auta je vodorovný uhol (azimut) od smeru kamery, ktorý sa počíta
//! z pôvodného fisheye obrazu (vidí celý záber vrátane okrajov) cez model objektívu. Obraz chodí
//! s oneskorením `lag_s` – riadenie si pamätá, kam mierila kamera vtedy, a polohu auta prepočíta
//! na "teraz" (poloha + uhlová rýchlosť × oneskorenie). Kamera sa otáča uhlovou rýchlosťou auta
//! a k tomu malou korekciou smerom k nemu.
//!
//! Keď auto na chvíľu zmizne (múr, oblúk, strom), kamera ešte `coast_s` pokračuje odhadovanou
//! rýchlosťou auta; ak sa auto (aj pod novým číslom od trackera) ukáže na očakávanom mieste,
//! sledovanie pokračuje. Inak kamera zastane, chvíľu počká a vráti sa domov.

use std::collections::{HashMap, VecDeque};

use opencv::core::Rect;

use crate::counter::Group;

/// Objekt v jednej snímke: číslo, skupina, rámček na zobrazenie a azimut (°, kladný = vpravo).
#[derive(Debug, Clone)]
pub struct Seen {
    pub id: u32,
    pub group: Group,
    pub rect: Rect,
    pub az: f64,
    /// rámček v pôvodnom (fisheye) zábere – na výrez na detekciu v plnom rozlíšení
    pub src_rect: Rect,
    /// poloha na zemi (m) v súradniciach kamery v tej chvíli (x doprava, y v smere kamery),
    /// ak je známy model kamery – umožní predpovedať jazdu po ceste
    pub ground: Option<(f64, f64)>,
}

/// Nastavenie sledovania.
#[derive(Debug, Clone)]
pub struct FollowConfig {
    /// stupňov na 1 jednotku pan (Tapo C260: ~180)
    pub deg_per_unit: f64,
    /// ako rýchlo sa dorovná odchýlka od stredu (1/s)
    pub gain: f64,
    /// auto sa začne sledovať, len ak ide aspoň touto uhlovou rýchlosťou (°/s)
    pub min_start_deg_s: f64,
    /// koľko s po strate auta kamera pokračuje jeho rýchlosťou (zakrytie múrom)
    pub coast_s: f64,
    /// koľko s potom ešte stojí a čaká, či sa auto ukáže
    pub wait_s: f64,
    /// najďalej o koľko ° sa kamera otočí od domova doprava / doľava (ďalej sú už steny domov)
    pub max_right_deg: f64,
    pub max_left_deg: f64,
    /// koľko s trvá návrat domov (potom sa čaká na ďalšie auto)
    pub return_s: f64,
    /// najvyššia rýchlosť otáčania (°/s)
    pub max_rate_deg: f64,
    /// oneskorenie obrazu (s)
    pub lag_s: f64,
    /// auto pod iným číslom sa prevezme, ak je najviac toľko ° od očakávanej polohy
    pub reacquire_deg: f64,
    /// predvídanie: auto môže od stredu utiecť najviac o toľko stupňov (kamera sa rozbehne vopred)
    pub lead_err: f64,
    /// sledovať len autá idúce týmto smerom (+1 zľava doprava, -1 sprava doľava, 0 = oba)
    pub only_dir: i8,
}

impl FollowConfig {
    /// Predvolené nastavenie, prípadne upravené premennými prostredia:
    /// FOLLOW_DIR (1 / -1 / 0), FOLLOW_MAX_RIGHT, FOLLOW_MAX_LEFT (° od domova), FOLLOW_COAST, FOLLOW_WAIT (s).
    pub fn from_env() -> Self {
        let mut c = Self::default();
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
        if let Some(d) = num("FOLLOW_DIR") {
            c.only_dir = d.signum() as i8;
        }
        if let Some(v) = num("FOLLOW_MAX_RIGHT") {
            c.max_right_deg = v;
        }
        if let Some(v) = num("FOLLOW_MAX_LEFT") {
            c.max_left_deg = v;
        }
        // FOLLOW_COAST / FOLLOW_WAIT (s): ako dlho kamera po strate auta ide ďalej / čaká (dlhšie = auto
        // za kríkom alebo ďaleko sa nepustí tak skoro)
        if let Some(v) = num("FOLLOW_COAST") {
            c.coast_s = v;
        }
        if let Some(v) = num("FOLLOW_WAIT") {
            c.wait_s = v;
        }
        c
    }
}

impl Default for FollowConfig {
    fn default() -> Self {
        Self {
            deg_per_unit: 180.0,
            gain: 1.5,
            min_start_deg_s: 4.0,
            coast_s: 1.5,
            wait_s: 1.5,
            max_right_deg: 72.0,
            max_left_deg: 80.0,
            return_s: 4.0,
            max_rate_deg: 81.0,
            lag_s: 0.4,
            reacquire_deg: 12.0,
            lead_err: 14.0,
            only_dir: 0,
        }
    }
}

/// Čo treba spraviť s kamerou.
#[derive(Debug, Clone, PartialEq)]
pub enum PtzCommand {
    /// otáčať rýchlosťou (jednotky pan/s, kladná = doprava); 0 = stáť
    Rate(f64),
    /// zastaviť a vrátiť sa do pôvodnej polohy
    GoHome,
    /// doladiť domov podľa obrazu: otočiť o tento uhol (°, kladný = doprava) a nové miesto
    /// je domov
    Nudge(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub enum FollowState {
    Waiting,
    /// sleduje auto `id`, ktoré ide smerom `dir` (+1 doprava, -1 doľava)
    Tracking { id: u32, dir: i8 },
    Returning { until: f64 },
}

/// Výsledok jednej snímky.
#[derive(Debug, Clone)]
pub struct FollowStep {
    pub command: Option<PtzCommand>,
    /// sledované auto (na kreslenie a digitálny zoom) a smer jeho pohybu
    pub target: Option<Rect>,
    pub dir: i8,
    pub state: FollowState,
    /// rýchlosť sledovaného auta (km/h) z jeho pohybu po ceste, ak je známa
    pub speed_kmh: Option<f64>,
    /// výrez pôvodného záberu okolo auta: tam sa v ďalšej snímke detekuje v plnom rozlíšení
    pub focus: Option<Rect>,
}

pub struct Follower {
    cfg: FollowConfig,
    state: FollowState,
    /// pozorovania áut (stojaca kamera): id -> (čas, azimut, počet, uhlová rýchlosť)
    seen: HashMap<u32, (f64, f64, u32, f64)>,
    /// koľko snímok po sebe sa auto pohlo tým istým smerom (znamienko, počet)
    run: HashMap<u32, (f64, u32)>,
    /// sledované auto: absolútny azimut (od domova, °) v čase obrazu a uhlová rýchlosť (°/s)
    abs_az: f64,
    abs_t: f64,
    omega: f64,
    /// prikázaná rýchlosť (°/s) a odhad natočenia kamery od domova (°)
    rate: f64,
    pan: f64,
    hist: VecDeque<(f64, f64, f64)>,
    now: f64,
    last_t: Option<f64>,
    track_t0: f64,
    last_seen_t: f64,
    measured: Option<f64>,
    /// polohy sledovaného auta na ceste (čas obrazu, x, y v súradniciach domova, m)
    road_pts: VecDeque<(f64, f64, f64)>,
    /// priamka jazdy: (čas, x, y, vx, vy) – poloha v čase a rýchlosť (m/s)
    road: Option<(f64, f64, f64, f64, f64)>,
    /// vyhladená rýchlosť sledovaného auta (km/h) na zobrazenie
    speed_kmh: Option<f64>,
    /// posledný rámček sledovaného auta (zobrazenie a fisheye) – drží sa aj keď je chvíľu zakryté
    last_rect: Option<Rect>,
    last_src: Option<Rect>,
    /// od kedy kamera čaká (po návrate sa chvíľu ustáli, kým sa vyberie ďalšie auto)
    waiting_since: f64,
    /// prvý azimut každého auta (stojace autá sa nevyberú)
    first_az: HashMap<u32, f64>,
    /// kedy sa ktoré auto prvýkrát objavilo (prevziať sa dá len auto, ktoré sa objavilo až po
    /// strate sledovaného – to isté auto spoza kríka, nie iné, ktoré tam bolo celý čas)
    born: HashMap<u32, f64>,
    /// od kedy ide sledované auto opačným smerom (zámena áut pri míňaní)
    wrong_way_since: Option<f64>,
    /// koľko hlásení polohy za sebou nesedelo s odhadom
    rejected: u32,
    /// kandidát na prevzatie (číslo, koľko snímok po sebe sedí s predpoveďou, prvá poloha, čas)
    reacq: Option<(u32, u32, Option<(f64, f64)>, f64)>,
    /// koľko snímok po sebe poloha sledovaného čísla nesedí s predpoveďou jazdy
    mismatch: u32,
    /// integrál odchýlky (°·s) a čas posledného výpočtu
    integ: f64,
    integ_t: f64,
    /// od kedy sledované auto stojí
    stopped_since: Option<f64>,
    /// rýchlosť auta (m/s), pomaly sledovaná – na odhalenie zámeny za stojace auto
    ref_speed: Option<f64>,
    /// smer jazdy po zemi (m/s), pomaly sledovaný – v zákrute sa stáča, pri zámene za auto oproti sa otočí
    ref_vel: Option<(f64, f64)>,
    /// číslo, ktoré sa pustilo pre nesúlad s jazdou (môže sa vrátiť, ak znova sedí)
    released: Option<u32>,
}

impl Follower {
    pub fn new(cfg: FollowConfig) -> Self {
        Self {
            cfg,
            state: FollowState::Waiting,
            seen: HashMap::new(),
            run: HashMap::new(),
            abs_az: 0.0,
            abs_t: 0.0,
            omega: 0.0,
            rate: 0.0,
            pan: 0.0,
            hist: VecDeque::new(),
            now: 0.0,
            last_t: None,
            track_t0: 0.0,
            last_seen_t: 0.0,
            measured: None,
            road_pts: VecDeque::new(),
            road: None,
            speed_kmh: None,
            last_rect: None,
            last_src: None,
            waiting_since: f64::NEG_INFINITY,
            first_az: HashMap::new(),
            born: HashMap::new(),
            wrong_way_since: None,
            rejected: 0,
            reacq: None,
            mismatch: 0,
            integ: 0.0,
            integ_t: 0.0,
            stopped_since: None,
            ref_speed: None,
            ref_vel: None,
            released: None,
        }
    }

    pub fn state(&self) -> &FollowState {
        &self.state
    }

    /// Odhad otočenia kamery od domova (°, kladné = doprava).
    pub fn pan_deg(&self) -> f64 {
        self.pan
    }

    /// Odhad uhlovej rýchlosti sledovaného auta (°/s).
    pub fn omega(&self) -> f64 {
        self.omega
    }

    /// Natočenie kamery v čase `t` (z histórie).
    fn pan_at(&self, t: f64) -> f64 {
        self.hist.iter().rev().find(|h| h.0 <= t).or(self.hist.front()).map(|h| h.1).unwrap_or(0.0)
    }

    /// Skutočné natočenie kamery od domova (°), ak ho kamera hlási. Bez neho sa natočenie len
    /// odhaduje z príkazov – to sa však od skutočnosti vzďaľuje (kamera zrýchľuje pomalšie).
    /// `deg` = (natočenie, vek merania v s); medzi meraniami sa dopočíta z rýchlosti otáčania.
    pub fn set_measured_pan(&mut self, deg: Option<(f64, f64)>) {
        self.measured = deg.map(|(d, age)| d + self.rate * age);
    }

    /// Oneskorenie obrazu tejto snímky (s): kamera + sieť + dekódovanie (~0,3 s, merané `ptz_lag`)
    /// + naše spracovanie (merané pri každej snímke). Riadenie musí vedieť
    /// presne, kam mierila kamera v čase snímky, inak auto pri prejazde "uteká".
    pub fn set_lag(&mut self, lag_s: f64) {
        if lag_s.is_finite() {
            self.cfg.lag_s = lag_s.clamp(0.1, 2.5);
        }
    }

    pub fn update(&mut self, items: &[Seen], t: f64) -> FollowStep {
        let dt = self.last_t.map(|l| (t - l).clamp(0.0, 0.5)).unwrap_or(0.0);
        self.last_t = Some(t);
        self.now = t;
        // odhad natočenia z príkazov, opravený hlásenou polohou kamery; hlásená poloha občas
        // počas otáčania skočí (aj o 30° späť) – taká sa zahodí, inak sa s odhadom zmieša
        let predicted = self.pan + self.rate * dt;
        self.pan = match self.measured.take() {
            Some(m) if !matches!(self.state, FollowState::Waiting) => {
                if (m - predicted).abs() <= 15.0 {
                    self.rejected = 0;
                    predicted + 0.5 * (m - predicted)
                } else {
                    // jedno ujeté hlásenie sa zahodí, ale ak kamera nesúhlasí opakovane, mýli sa
                    // odhad (napr. motor po "stop" ešte dobehol) – platí hlásená poloha
                    self.rejected += 1;
                    if self.rejected >= 2 {
                        self.rejected = 0;
                        m
                    } else {
                        predicted
                    }
                }
            }
            _ => predicted,
        };
        self.hist.push_back((t, self.pan, self.rate));
        while self.hist.len() > 2 && t - self.hist[1].0 > self.cfg.lag_s + 1.0 {
            self.hist.pop_front();
        }
        let t_img = t - self.cfg.lag_s;
        let pan_then = self.pan_at(t_img);
        let cars: Vec<&Seen> = items.iter().filter(|s| s.group == Group::Vehicle).collect();
        for c in &cars {
            self.born.entry(c.id).or_insert(t);
        }
        if self.born.len() > 500 {
            self.born.retain(|_, b| t - *b < 120.0);
        }

        let mut command = None;
        let mut target = None;
        let mut dir = 0;
        {
            // pohyb áut (°/s, uhol od domova – platí aj keď sa kamera otáča)
            for c in &cars {
                let a = pan_then + c.az;
                let e = self.seen.entry(c.id).or_insert((t, a, 0, 0.0));
                let d = t - e.0;
                if d > 1e-3 {
                    let w = (a - e.1) / d;
                    e.3 = if e.2 <= 1 { w } else { 0.6 * e.3 + 0.4 * w };
                }
                e.0 = t;
                let step = a - e.1;
                if e.2 > 0 && step.abs() >= 0.3 {
                    let r = self.run.entry(c.id).or_insert((0.0, 0));
                    *r = if step.signum() == r.0 { (r.0, r.1 + 1) } else { (step.signum(), 1) };
                } else if e.2 > 0 && step.abs() < 0.1 {
                    self.run.remove(&c.id);
                }
                e.1 = a;
                e.2 += 1;
            }
            self.seen.retain(|_, e| t - e.0 < 1.5);
            let seen_ids = &self.seen;
            self.run.retain(|id, _| seen_ids.contains_key(id));
            for c in &cars {
                self.first_az.entry(c.id).or_insert(pan_then + c.az);
            }
            let seen = &self.seen;
            self.first_az.retain(|id, _| seen.contains_key(id));
        }
        match self.state.clone() {
            FollowState::Waiting => {
                // prvé auto, ktoré sa hýbe (najnižšie číslo = najskôr objavené); ostatné sa ignorujú
                // naozaj idúce auto: aspoň 5 snímok, uhlová rýchlosť a celkový posun aspoň 2,5°
                // (stojace auto má len chvejúci sa rámček); po návrate sa kamera chvíľu ustáli
                let settled = t - self.waiting_since > 1.0;
                let pick = cars
                    .iter()
                    .filter(|c| {
                        settled
                            && (self.cfg.only_dir == 0 || self.seen.get(&c.id).is_some_and(|e| e.3.signum() as i8 == self.cfg.only_dir))
                            && self.first_az.get(&c.id).is_some_and(|a0| {
                                let e = &self.seen[&c.id];
                                let moved = (pan_then + c.az) - a0;
                                // stojace auto so skákajúcim rámčekom sa nepohne plynulo jedným smerom
                                let run = self.run.get(&c.id).filter(|r| r.0 == moved.signum()).map_or(0, |r| r.1);
                                moved.signum() == e.3.signum()
                                    && run >= 2
                                    && ((e.2 >= 5 && e.3.abs() >= self.cfg.min_start_deg_s && moved.abs() >= 2.5)
                                        // rýchle auto blízko (prejde záber za ~1 s): stačia 3 snímky
                                        || (e.2 >= 3 && e.3.abs() >= 15.0 && moved.abs() >= 4.0))
                            })
                    })
                    .min_by_key(|c| c.id);
                if let Some(c) = pick {
                    let c = *c;
                    let d = self.start_track(c, pan_then, t_img, t);
                    target = Some(c.rect);
                    dir = d;
                    command = Some(self.control(d));
                }
            }
            FollowState::Tracking { id, dir: d } => {
                dir = d;
                // sledované auto; ak zmizlo, auto pod novým číslom na očakávanom mieste a s rovnakým smerom
                let expected = self.road_az(t_img).unwrap_or(self.abs_az + self.omega * (t_img - self.abs_t));
                // predpovedaná poloha auta na ceste (domov, m) v čase obrazu
                let road_pos = self.road.map(|(t0, x0, y0, vx, vy)| (x0 + vx * (t_img - t0), y0 + vy * (t_img - t0)));
                let off_road = |c: &Seen| -> Option<f64> {
                    let (rx, ry) = road_pos?;
                    let (x, y) = Self::to_home(pan_then, c.ground?);
                    Some((x - rx).hypot(y - ry))
                };
                // to isté číslo, ale poloha nesedí s predpoveďou jazdy (tracker preniesol číslo na
                // iné auto, napr. zaparkované): 3 snímky po sebe = auto sa berie ako stratené
                let mut same = cars.iter().find(|c| c.id == id).copied();
                if let Some(c) = same {
                    // poloha nesedí s doterajšou jazdou (tolerancia rastie so vzdialenosťou):
                    // táto snímka sa nepoužije – predpoveď sa nesmie "presunúť" na iné auto
                    // (napr. zaparkované, na ktoré tracker preniesol číslo pri míňaní)
                    let tol = road_pos.map(|(x, y)| 2.5 + 0.1 * x.hypot(y)).unwrap_or(f64::MAX);
                    if off_road(c).is_some_and(|d| d > tol) {
                        self.mismatch += 1;
                        same = None;
                        // 3x po sebe nesedí: toto číslo už patrí inému autu – pustí sa a skutočné
                        // auto (po zámene má nové číslo) sa prevezme podľa predpovede jazdy
                        if self.mismatch >= 3 {
                            self.released = Some(id);
                            self.state = FollowState::Tracking { id: u32::MAX, dir: d };
                            self.mismatch = 0;
                        }
                    } else {
                        self.mismatch = 0;
                    }
                }
                // auto, ktoré doteraz išlo, za posledných 0,4 s zrazu skoro stojí: tracker preniesol
                // číslo na stojace (zaparkované) auto pri míňaní. Číslo sa pustí, body jazdy od zámeny
                // sa zahodia a skutočné auto (už pod novým číslom) sa prevezme podľa predpovede.
                if let (Some(c), Some(v)) = (same, self.ref_speed) {
                    if let Some(g) = c.ground {
                        let (x, y) = Self::to_home(pan_then, g);
                        let back = self.road_pts.iter().rev().find(|p| t_img - p.0 >= 0.4).copied();
                        if let Some((tb, xb, yb)) = back {
                            let need = v * (t_img - tb);
                            if need > 2.0 && (x - xb).hypot(y - yb) < 0.35 * need {
                                self.road_pts.retain(|p| p.0 <= tb);
                                self.fit_road();
                                self.last_seen_t = tb + self.cfg.lag_s;
                                self.released = Some(id);
                                self.state = FollowState::Tracking { id: u32::MAX, dir: d };
                                self.mismatch = 0;
                                same = None;
                            }
                        }
                    }
                }
                let lost_at = self.last_seen_t;
                let road_pos = self.road.map(|(t0, x0, y0, vx, vy)| (x0 + vx * (t_img - t0), y0 + vy * (t_img - t0)));
                let off_road = |c: &Seen| -> Option<f64> {
                    let (rx, ry) = road_pos?;
                    let (x, y) = Self::to_home(pan_then, c.ground?);
                    Some((x - rx).hypot(y - ry))
                };
                // prevzatie po strate: auto, ktoré sa objavilo až po strate, na očakávanom mieste
                // – s modelom cesty do 3 m od predpovede, a to 3 snímky po sebe (zaparkované auto
                // stojí, kým predpoveď ide ďalej, takže sa neprevezme)
                let born = &self.born;
                let seen = &self.seen;
                let released = self.released;
                // očakávaná uhlová rýchlosť sledovaného auta teraz (°/s, kladná v smere jazdy)
                let w_exp = match (self.road_az(t_img + 0.15), self.road_az(t_img - 0.15)) {
                    (Some(a), Some(b)) => ((a - b) / 0.3 * d as f64).max(0.0),
                    _ => (self.omega * d as f64).max(0.0),
                };
                let candidate = if same.is_none() {
                    cars.iter()
                        // nové číslo po strate, alebo práve pustené číslo (veľký rámček nákladiaku
                        // poskočil a číslo sa pustilo, hoci patrí stále tomu istému autu)
                        .filter(|c| c.id != id && (released == Some(c.id) || born.get(&c.id).is_some_and(|b| *b >= lost_at - 0.3)))
                        // kandidát sa musí sám hýbať v smere jazdy (uhol od domova): zaparkované auto,
                        // ktoré pri otáčaní dostalo nové číslo, stojí
                        // a aspoň zhruba takou uhlovou rýchlosťou, akou by išlo sledované auto
                        .filter(|c| seen.get(&c.id).is_some_and(|e| e.2 >= 2 && e.3 * d as f64 >= (0.4 * w_exp).max(4.0)))
                        .filter(|c| (pan_then + c.az - expected).abs() <= self.cfg.reacquire_deg)
                        .filter(|c| match off_road(c) {
                            // pri dlhšom zakrytí (strom, kôš, kríky) sa predpoveď môže odchýliť:
                            // tolerancia rastie s dĺžkou straty (3 m + 1,5 m za každú sekundu)
                            Some(dist) => dist <= 3.0 + 1.5 * (t - lost_at).clamp(0.0, 2.0),
                            None => road_pos.is_none(),
                        })
                        .min_by(|a, b| (pan_then + a.az - expected).abs().total_cmp(&(pan_then + b.az - expected).abs()))
                        .copied()
                } else {
                    None
                };
                let found = match (same, candidate) {
                    (Some(c), _) => Some(c),
                    (None, Some(c)) => {
                        // kandidát sa musí za tie 3 snímky aj pohnúť približne tak ako predpoveď
                        // (zaparkované auto pri predpovedanom mieste stojí – to sa neprevezme)
                        let pos = c.ground.map(|g| Self::to_home(pan_then, g));
                        let (n, p0, t0) = match self.reacq {
                            Some((cid, n, p0, t0)) if cid == c.id => (n + 1, p0, t0),
                            _ => (1, pos, t_img),
                        };
                        self.reacq = Some((c.id, n, p0, t0));
                        let moved_ok = match (p0, pos, self.road) {
                            (Some(a), Some(b), Some((_, _, _, vx, vy))) => {
                                let need = vx.hypot(vy) * (t_img - t0);
                                (b.0 - a.0).hypot(b.1 - a.1) >= 0.5 * need && t_img - t0 >= 0.12
                            }
                            _ => true,
                        };
                        if n >= 3 && moved_ok {
                            self.reacq = None;
                            self.mismatch = 0;
                            Some(c)
                        } else {
                            None
                        }
                    }
                    (None, None) => None,
                };
                match found {
                    Some(c) => {
                        if c.id != id {
                            self.state = FollowState::Tracking { id: c.id, dir: d };
                        }
                        let az_abs = pan_then + c.az;
                        let dtm = t_img - self.abs_t;
                        if dtm > 1e-3 {
                            let w = (az_abs - self.abs_az) / dtm;
                            // auto zreteľne ide opačným smerom (zámena áut): po 0,6 s sa sledovanie ukončí
                            // ulica sa na oboch koncoch stáča, takže auto (najmä dlhý autobus) sa
                            // ďaleko vpravo/vľavo v obraze vracia, hoci ide ďalej: tam rozhoduje
                            // smer po zemi (pri zámene za auto oproti sa otočí naopak)
                            let reversed_on_ground = match (self.road, self.ref_vel) {
                                (Some((_, _, _, vx, vy)), Some((rx, ry))) => vx * rx + vy * ry < 0.0,
                                _ => false,
                            };
                            if w * (d as f64) < -8.0 && (self.abs_az.abs() < 40.0 || reversed_on_ground) {
                                self.wrong_way_since.get_or_insert(t);
                            } else if w * (d as f64) > 0.0 {
                                self.wrong_way_since = None;
                            }
                            // pri prejazde blízko kamery auto uhlovo zrýchľuje: rýchle prispôsobenie
                            // vyhladené (meranie polohy aj rámčeky trochu skáču); pri prejazde
                            // blízko kamery auto uhlovo zrýchľuje, preto nie príliš pomaly
                            self.omega = 0.75 * self.omega + 0.25 * w.clamp(-150.0, 150.0);
                        }
                        self.abs_az = az_abs;
                        self.abs_t = t_img;
                        self.last_seen_t = t;
                        self.last_rect = Some(c.rect);
                        self.last_src = Some(c.src_rect);
                        if let Some(g) = c.ground {
                            let (x, y) = Self::to_home(pan_then, g);
                            self.road_pts.push_back((t_img, x, y));
                            while self.road_pts.front().is_some_and(|p| t_img - p.0 > 1.0) {
                                self.road_pts.pop_front();
                            }
                            self.fit_road();
                            if let Some((_, _, _, vx, vy)) = self.road {
                                let v = vx.hypot(vy);
                                self.ref_speed = Some(self.ref_speed.map_or(v, |r| 0.85 * r + 0.15 * v));
                                self.ref_vel = match self.ref_vel {
                                    None => Some((vx, vy)),
                                    Some((rx, ry)) if vx * rx + vy * ry > 0.0 => Some((0.8 * rx + 0.2 * vx, 0.8 * ry + 0.2 * vy)),
                                    keep => keep,
                                };
                            }
                        }
                        target = Some(c.rect);
                        command = Some(self.control(d));
                    }
                    None => {
                        let lost = t - self.last_seen_t;
                        if lost <= self.cfg.coast_s {
                            // zakryté (múr, oblúk): ďalej podľa predpovede jazdy (alebo rýchlosťou auta)
                            let w = match (self.road_az(t + 0.15), self.road_az(t - 0.15)) {
                                (Some(a), Some(b)) => (a - b) / 0.3,
                                _ => self.omega,
                            };
                            self.rate = w.clamp(-self.cfg.max_rate_deg, self.cfg.max_rate_deg);
                            command = Some(PtzCommand::Rate(self.rate / self.cfg.deg_per_unit));
                        } else if lost <= self.cfg.coast_s + self.cfg.wait_s {
                            if self.rate != 0.0 {
                                self.rate = 0.0;
                                command = Some(PtzCommand::Rate(0.0));
                            }
                        } else {
                            command = Some(self.go_home(t));
                        }
                    }
                }
                // sledovaný objekt takmer stojí (pomalé auto ďaleko, chodec, chybná detekcia), ale
                // objavilo sa naozaj idúce auto v smere sledovania: kamera prepne naň (inak by ho
                // prepásla, kým čaká na pomalý objekt)
                let slow_target = self.omega.abs() < 8.0 && self.speed_kmh.map_or(true, |v| v < 20.0);
                if t - self.track_t0 > 0.8 && slow_target {
                    let dd = d as f64;
                    let better = cars
                        .iter()
                        .filter(|c| c.id != id)
                        .filter(|c| {
                            let run = self.run.get(&c.id).filter(|r| r.0 == dd).map_or(0, |r| r.1);
                            self.seen.get(&c.id).is_some_and(|e| e.2 >= 3 && e.3 * dd >= 15.0) && run >= 2
                        })
                        .max_by(|a, b| (self.seen[&a.id].3 * dd).total_cmp(&(self.seen[&b.id].3 * dd)))
                        .copied();
                    if let Some(c) = better {
                        let nd = self.start_track(c, pan_then, t_img, t);
                        dir = nd;
                        target = Some(c.rect);
                        command = Some(self.control(nd));
                    }
                }
                // na hranici (ďalej sú steny domov) kamera len zastane a auto sa sleduje ďalej v zábere
                // (priblíženie ide za ním); domov až keď sa auto stratí alebo je to zámena áut
                let wrong_way = self.wrong_way_since.is_some_and(|s0| t - s0 > 0.6);
                // auto zastalo / zaparkovalo (pod 4 km/h dlhšie než 3 s): sledovanie končí,
                // inak by kamera na stojace auto pozerala donekonečna
                let slow = self.road.map(|(_, _, _, vx, vy)| vx.hypot(vy) * 3.6 < 6.0).unwrap_or(self.omega.abs() < 2.0);
                if slow && t - self.track_t0 > 1.0 {
                    self.stopped_since.get_or_insert(t);
                } else {
                    self.stopped_since = None;
                }
                let parked = self.stopped_since.is_some_and(|s0| t - s0 > 1.5);
                if let Some(PtzCommand::Rate(r)) = command {
                    let r = self.limit_rate(r * self.cfg.deg_per_unit);
                    self.rate = r;
                    command = Some(PtzCommand::Rate(r / self.cfg.deg_per_unit));
                }
                if wrong_way || parked {
                    self.stopped_since = None;
                    self.wrong_way_since = None;
                    command = Some(self.go_home(t));
                    target = None;
                }
            }
            FollowState::Returning { until } => {
                if t >= until {
                    self.state = FollowState::Waiting;
                    self.waiting_since = t;
                    self.first_az.clear();
                    self.pan = 0.0;
                    self.hist.clear();
                    self.seen.clear();
                    self.run.clear();
                }
            }
        }
        // počas sledovania sa drží posledný rámček (aj keď je auto chvíľu zakryté): priblíženie
        // ostáva, kým sa auto naozaj nestratí
        let tracking = matches!(self.state, FollowState::Tracking { .. });
        if tracking && target.is_none() {
            target = self.last_rect;
        }
        if !tracking {
            target = None;
            self.last_rect = None;
            self.last_src = None;
        }
        // výrez na detekciu v plnom rozlíšení: okolo auta, aspoň 240 px (pri zakrytí väčší)
        let focus = self.last_src.filter(|_| tracking).map(|r| {
            let lost = t - self.last_seen_t > 0.2;
            let k = if lost { 4.0 } else { 2.5 };
            let w = (r.width as f64 * k).max(240.0);
            let h = (r.height as f64 * k).max(240.0);
            let (cx, cy) = (r.x as f64 + r.width as f64 / 2.0, r.y as f64 + r.height as f64 / 2.0);
            Rect::new((cx - w / 2.0) as i32, (cy - h / 2.0) as i32, w as i32, h as i32)
        });
        // rýchlosť na zobrazenie: vyhladená (rámčeky skáču, číslo by preskakovalo)
        if let (FollowState::Tracking { .. }, Some((_, _, _, vx, vy))) = (&self.state, self.road) {
            let v = vx.hypot(vy) * 3.6;
            self.speed_kmh = Some(match self.speed_kmh {
                Some(old) => 0.85 * old + 0.15 * v,
                None => v,
            });
        }
        let speed_kmh = if matches!(self.state, FollowState::Tracking { .. }) { self.speed_kmh } else { None };
        FollowStep { command, target, dir, state: self.state.clone(), speed_kmh, focus }
    }

    /// Bod na zemi z kamery natočenej o `pan` (°) do súradníc domova.
    fn to_home(pan: f64, (gx, gy): (f64, f64)) -> (f64, f64) {
        let (s, c) = pan.to_radians().sin_cos();
        (gx * c + gy * s, -gx * s + gy * c)
    }

    /// Priamka jazdy z posledných polôh auta (najmenšie štvorce, odľahlé body nad 1 m preč).
    /// Začne sledovať auto `c` (prvé idúce, alebo prepnutie z takmer stojaceho objektu).
    fn start_track(&mut self, c: &Seen, pan_then: f64, t_img: f64, t: f64) -> i8 {
        self.omega = self.seen.get(&c.id).map_or(0.0, |e| e.3);
        self.abs_az = pan_then + c.az;
        self.abs_t = t_img;
        let d = if self.omega >= 0.0 { 1 } else { -1 };
        self.state = FollowState::Tracking { id: c.id, dir: d };
        self.track_t0 = t;
        self.road_pts.clear();
        self.road = None;
        self.ref_speed = None;
        self.ref_vel = None;
        self.released = None;
        self.speed_kmh = None;
        self.wrong_way_since = None;
        self.stopped_since = None;
        self.reacq = None;
        self.mismatch = 0;
        self.integ = 0.0;
        self.integ_t = t;
        self.last_rect = Some(c.rect);
        self.last_src = Some(c.src_rect);
        if let Some(g) = c.ground {
            let (x, y) = Self::to_home(pan_then, g);
            self.road_pts.push_back((t_img, x, y));
        }
        self.last_seen_t = t;
        d
    }

    fn fit_road(&mut self) {
        let pts: Vec<(f64, f64, f64)> = self.road_pts.iter().copied().collect();
        if pts.len() < 5 || pts.last().unwrap().0 - pts[0].0 < 0.3 {
            self.road = None;
            return;
        }
        let fit = |p: &[(f64, f64, f64)]| {
            let n = p.len() as f64;
            let mt = p.iter().map(|q| q.0).sum::<f64>() / n;
            let mx = p.iter().map(|q| q.1).sum::<f64>() / n;
            let my = p.iter().map(|q| q.2).sum::<f64>() / n;
            let stt: f64 = p.iter().map(|q| (q.0 - mt).powi(2)).sum();
            let vx = p.iter().map(|q| (q.0 - mt) * (q.1 - mx)).sum::<f64>() / stt;
            let vy = p.iter().map(|q| (q.0 - mt) * (q.2 - my)).sum::<f64>() / stt;
            (mt, mx, my, vx, vy)
        };
        let (mut mt, mut mx, mut my, mut vx, mut vy) = fit(&pts);
        let kept: Vec<(f64, f64, f64)> = pts
            .iter()
            .copied()
            .filter(|q| ((q.1 - mx - vx * (q.0 - mt)).powi(2) + (q.2 - my - vy * (q.0 - mt)).powi(2)).sqrt() < 1.0)
            .collect();
        if kept.len() >= 4 && kept.len() < pts.len() {
            (mt, mx, my, vx, vy) = fit(&kept);
        }
        // nereálna rýchlosť (nad 90 km/h) = chybná poloha (rámček, natočenie): predpoveď sa nepoužije
        self.road = (vx.hypot(vy) < 25.0).then_some((mt, mx, my, vx, vy));
    }

    /// Predpovedaný azimut auta (° od domova) v čase `t` podľa priamky jazdy.
    fn road_az(&self, t: f64) -> Option<f64> {
        let (t0, x0, y0, vx, vy) = self.road?;
        let (x, y) = (x0 + vx * (t - t0), y0 + vy * (t - t0));
        Some(x.atan2(y).to_degrees())
    }

    /// Rýchlosť (°/s) obmedzená pri hraniciach otáčania: kamera pred hranicou spomaľuje (motor
    /// po zastavení ešte dobehne a príkaz "stop" kamera občas vykoná až po 0,4 s), za hranicu
    /// sa neotočí.
    fn limit_rate(&mut self, r: f64) -> f64 {
        // rýchlosti motora (°/s); pred hranicou sa vyberie najvyššia, ktorá ju neprekročí
        // (motor po zastavení ešte dobieha a "stop" môže prísť až o 0,4 s)
        const LEVELS: [f64; 5] = [18.5, 28.0, 41.0, 55.0, 82.0];
        let room = if r > 0.0 { self.cfg.max_right_deg - self.pan } else { self.pan + self.cfg.max_left_deg }.max(0.0);
        // úroveň L sa smie, ak motor stihne zastať: "stop" zvyčajne do ~0,45 s, dobeh ~3°, a odhad natočenia môže o pár stupňov zaostávať
        let fits = |l: f64| 0.5 * l + 3.0 <= room;
        if LEVELS.iter().any(|l| *l >= r.abs() && fits(*l)) || (r.abs() > 82.0 && fits(82.0)) {
            return r;
        }
        // brzdí sa: integrál ďalej nerastie
        self.integ = 0.0;
        let allowed = LEVELS.iter().rev().find(|l| **l <= r.abs() && fits(**l)).copied().unwrap_or(0.0);
        allowed * r.signum()
    }

    fn go_home(&mut self, t: f64) -> PtzCommand {
        self.state = FollowState::Returning { until: t + self.cfg.return_s };
        self.rate = 0.0;
        PtzCommand::GoHome
    }

    /// Rýchlosť otáčania (príkaz v jednotkách/s) podľa odhadu polohy auta teraz.
    fn control(&mut self, dir: i8) -> PtzCommand {
        // s modelom cesty: poloha a uhlová rýchlosť auta teraz z predpovede jazdy (zahŕňa aj
        // uhlové zrýchlenie pri prejazde blízko kamery); inak z posledného uhla a jeho zmeny
        let (az_now, w_now) = match (self.road_az(self.now), self.road_az(self.now + 0.15), self.road_az(self.now - 0.15)) {
            (Some(a), Some(p), Some(m)) => (a, (p - m) / 0.3),
            _ => (self.abs_az + self.omega * (self.now - self.abs_t), self.omega),
        };
        let err = az_now - self.pan;
        // integračná zložka: dorovná trvalé zaostávanie (motor má len pár pevných rýchlostí)
        let dt = (self.now - self.integ_t).clamp(0.0, 0.2);
        self.integ_t = self.now;
        // integrál len v smere jazdy (zaostávanie), nie kým auto ešte ide k stredu
        self.integ = (self.integ + err * dt).clamp(-15.0, 15.0);
        if self.integ * (dir as f64) < 0.0 {
            self.integ = 0.0;
        }
        let mut rate = w_now + self.cfg.gain * err + 0.8 * self.integ;
        let d = dir as f64;
        // predvídanie ako kameraman: auto blízko kamery prejde uhlovo rýchlejšie, než sa motor
        // otočí (82°/s), preto sa kamera rozbehne vopred – tak, aby auto v najbližších ~2 s
        // neutieklo od stredu o viac než `lead_err` (predpoveď len po hranicu otáčania)
        // len ak auto naozaj bude rýchlejšie než motor; inak by kamera zbytočne predbiehala
        let peak = (0..20)
            .filter_map(|k| {
                let s = 0.1 * k as f64;
                Some((self.road_az(self.now + s + 0.1)? - self.road_az(self.now + s)?) / 0.1)
            })
            .fold(0.0f64, |m, w| m.max(d * w));
        if self.road.is_some() && peak > 0.9 * 82.0 {
            let (lo, hi) = (-self.cfg.max_left_deg, self.cfg.max_right_deg);
            let mut need = 0.0f64;
            for k in 1..=20 {
                let s = 0.1 * k as f64;
                if let Some(a) = self.road_az(self.now + s) {
                    let a = a.clamp(lo, hi);
                    need = need.max((d * (a - self.pan) - self.cfg.lead_err) / s);
                }
            }
            if need > d * rate {
                rate = d * need;
            }
        }
        // ako kameraman: len smerom jazdy, nikdy späť; kým je auto ešte pred stredom, kamera
        // stojí alebo sa jemne rozbieha (rýchlosť auta mínus odchýlka), takže ho nepredbehne
        // a nezastavuje sa uprostred (to bolo trhané)
        rate = d * (d * rate).max(0.0);
        self.rate = rate.clamp(-self.cfg.max_rate_deg, self.cfg.max_rate_deg);
        PtzCommand::Rate(self.rate / self.cfg.deg_per_unit)
    }
}

/// Prepočet želanej rýchlosti otáčania (jednotky/s) na rýchlosť v príkaze ONVIF (-1..1)
/// podľa nameraného správania Tapo C260 (`ptz profile`): motor má len pár rýchlostí
/// (0,3 -> 18°/s, 0,4 -> 28°/s, 0,5 -> 41°/s, 0,7 -> 55°/s, 0,85 -> 82°/s), pod 0,3 sa
/// nepohne. Vyberie sa rýchlosť najbližšia želanej; pod ~9°/s = stáť.
pub fn rate_to_command(rate: f64) -> f32 {
    const DEG_PER_UNIT: f64 = 180.0;
    const LEVELS: [(f64, f64); 5] = [(18.5, 0.3), (28.0, 0.4), (41.0, 0.5), (55.0, 0.7), (82.0, 0.85)];
    let r = rate.abs() * DEG_PER_UNIT;
    if r < 9.0 {
        return 0.0;
    }
    let c = LEVELS.iter().min_by(|a, b| (a.0 - r).abs().total_cmp(&(b.0 - r).abs())).unwrap().1;
    (c * rate.signum()) as f32
}

/// Digitálny zoom na sledované auto: plynulý výrez okolo neho (pomer strán záberu), bez auta
/// sa plynulo vráti na celý záber. Stred výrezu sleduje polohu aj rýchlosť auta (alfa-beta
/// filter): nezaostáva za idúcim autom a netrasie sa so skákajúcim rámčekom. Veľkosť sa mení pomaly.
#[derive(Debug, Clone)]
pub struct DigitalZoom {
    cx: f64,
    cy: f64,
    vx: f64,
    vy: f64,
    w: f64,
    /// vyhladený rámček auta (x, y, w, h) na kreslenie
    sbox: Option<(f64, f64, f64, f64)>,
    /// výrez má šírku aspoň `factor`-násobok šírky auta (a najviac celý záber)
    pub factor: f64,
    /// najväčšie priblíženie (1/zlomok šírky záberu)
    pub max_zoom: f64,
}

impl DigitalZoom {
    pub fn new(frame_w: f64, frame_h: f64) -> Self {
        Self { cx: frame_w / 2.0, cy: frame_h / 2.0, vx: 0.0, vy: 0.0, w: frame_w, sbox: None, factor: 1.7, max_zoom: 6.0 }
    }

    /// Vyhladený rámček sledovaného auta (na kreslenie namiesto skákajúceho).
    pub fn smoothed_box(&self) -> Option<Rect> {
        self.sbox.map(|(x, y, w, h)| Rect::new(x.round() as i32, y.round() as i32, w.round() as i32, h.round() as i32))
    }

    /// Výrez (x, y, w, h) pre túto snímku. `dir` je smer jazdy auta (+1 doprava, -1 doľava,
    /// 0 neznámy): výrez sa posunie mierne pred auto, aby nebolo odrezané pri okraji.
    pub fn update(&mut self, target: Option<Rect>, dir: i8, frame_w: f64, frame_h: f64) -> Rect {
        match target {
            Some(r) => {
                let (bx, by, bw, bh) = (r.x as f64, r.y as f64, r.width as f64, r.height as f64);
                // rámček auta: vyhladený (poloha rýchlejšie, veľkosť pomalšie)
                self.sbox = Some(match self.sbox {
                    Some((x, y, w, h)) => (x + 0.5 * (bx - x), y + 0.5 * (by - y), w + 0.25 * (bw - w), h + 0.25 * (bh - h)),
                    None => (bx, by, bw, bh),
                });
                let tw = (bw * self.factor).clamp(frame_w / self.max_zoom, frame_w);
                let tx = bx + bw / 2.0 + dir as f64 * 0.15 * tw;
                let ty = by + bh / 2.0;
                // alfa-beta: predikcia polohy podľa rýchlosti, potom oprava meraním
                self.cx += self.vx;
                self.cy += self.vy;
                let (rx, ry) = (tx - self.cx, ty - self.cy);
                self.cx += 0.25 * rx;
                self.cy += 0.25 * ry;
                self.vx += 0.04 * rx;
                self.vy += 0.04 * ry;
                // priblíženie rýchlejšie, oddialenie pomaly (rámček niekedy na chvíľu narastie)
                let k = if tw < self.w { 0.08 } else { 0.03 };
                self.w += k * (tw - self.w);
            }
            None => {
                self.sbox = None;
                self.vx *= 0.8;
                self.vy *= 0.8;
                self.cx += 0.06 * (frame_w / 2.0 - self.cx) + self.vx;
                self.cy += 0.06 * (frame_h / 2.0 - self.cy) + self.vy;
                self.w += 0.06 * (frame_w - self.w);
            }
        }
        let w = self.w.clamp(frame_w / self.max_zoom, frame_w);
        let h = w * frame_h / frame_w;
        let x = (self.cx - w / 2.0).clamp(0.0, frame_w - w);
        let y = (self.cy - h / 2.0).clamp(0.0, frame_h - h);
        Rect::new(x.round() as i32, y.round() as i32, w.round() as i32, h.round() as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn car(id: u32, az: f64) -> Seen {
        Seen { id, group: Group::Vehicle, rect: Rect::new(600, 300, 120, 60), az, src_rect: Rect::new(600, 300, 120, 60), ground: None }
    }

    /// Simulácia: auto ide stálou uhlovou rýchlosťou `w` (°/s) od `start` (°), medzi `wall`
    /// (°) je zakryté; obraz chodí s oneskorením `lag`; kamera vidí ±46°.
    /// Vráti odchýlky auta od stredu (°) počas sledovania, max. otočenie a či sa vrátila domov.
    fn simulate(w: f64, start: f64, lag: f64, wall: Option<(f64, f64)>) -> (Vec<f64>, f64, bool) {
        let cfg = FollowConfig { lag_s: lag, ..FollowConfig::default() };
        let mut fol = Follower::new(cfg);
        let fps = 15.0;
        let mut cam = 0.0f64;
        let mut rate = 0.0f64; // °/s
        let mut hist: Vec<(f64, f64)> = vec![];
        let (mut errs, mut max_pan, mut home) = (vec![], 0.0f64, false);
        for i in 0..(fps as usize * 15) {
            let t = i as f64 / fps;
            hist.push((t, cam));
            let tl = t - lag;
            let cam_then = hist.iter().rev().find(|h| h.0 <= tl).map(|h| h.1).unwrap_or(0.0);
            let car_then = start + w * tl.max(0.0);
            let rel = car_then - cam_then;
            let hidden = wall.is_some_and(|(a, b)| car_then > a && car_then < b);
            let items = if rel.abs() < 46.0 && !hidden && car_then.abs() < 150.0 { vec![car(1, rel)] } else { vec![] };
            let st = fol.update(&items, t);
            match st.command {
                Some(PtzCommand::Rate(r)) => rate = r * 180.0,
                Some(PtzCommand::GoHome) => {
                    home = true;
                    rate = 0.0;
                    cam = 0.0;
                }
                Some(PtzCommand::Nudge(_)) | None => {}
            }
            // na hranici otáčania kamera stojí a auto z nej uteká – to sa do odchýlky nepočíta
            if matches!(st.state, FollowState::Tracking { .. }) && !items.is_empty() && cam.abs() < 35.0 {
                errs.push(start + w * t - cam);
            }
            cam += rate / fps;
            max_pan = max_pan.max(cam.abs());
        }
        (errs, max_pan, home)
    }

    fn steady(errs: &[f64]) -> (f64, f64) {
        let tail = &errs[errs.len() / 3..];
        let mean = tail.iter().map(|e| e.abs()).sum::<f64>() / tail.len().max(1) as f64;
        (mean, tail.iter().fold(0.0f64, |m, e| m.max(e.abs())))
    }

    #[test]
    fn prepocet_rychlosti_na_prikaz() {
        let u = |deg: f64| deg / 180.0;
        assert_eq!(rate_to_command(0.0), 0.0);
        assert_eq!(rate_to_command(u(5.0)), 0.0, "mŕtve pásmo: stáť");
        assert!((rate_to_command(u(12.0)) - 0.3).abs() < 1e-6, "najpomalšia funkčná");
        assert!((rate_to_command(u(-41.0)) + 0.5).abs() < 1e-6);
        assert!((rate_to_command(u(33.0)) - 0.4).abs() < 1e-6, "najbližšia rýchlosť motora");
        assert!((rate_to_command(u(200.0)) - 0.85).abs() < 1e-6);
    }

    #[test]
    fn auto_ostava_blizko_stredu_z_oboch_stran() {
        for (w, start) in [(10.0, -44.0), (25.0, -44.0), (40.0, -44.0), (-25.0, 44.0), (-40.0, 44.0)] {
            let (errs, _, _) = simulate(w, start, 0.4, None);
            assert!(errs.len() > 10, "{w}°/s: sledovanie nezačalo");
            let (mean, max) = steady(&errs);
            println!("{w:+}°/s: odchýlka od stredu priemer {mean:.1}°, max {max:.1}°");
            assert!(mean < 6.0 && max < 15.0, "{w}°/s: priemer {mean:.1}°, max {max:.1}°");
        }
    }

    /// Simulácia s cestou: auto ide po priamke y = `dist` m rýchlosťou `v` m/s; kamera má model
    /// cesty (poloha na zemi), obraz s oneskorením `lag`. Vráti odchýlky od stredu (°) a rýchlosť.
    fn simulate_road(v: f64, dist: f64, lag: f64) -> (Vec<f64>, Option<f64>) {
        let mut fol = Follower::new(FollowConfig { lag_s: lag, ..FollowConfig::default() });
        let fps = 13.0;
        let (mut cam, mut rate) = (0.0f64, 0.0f64);
        let mut hist: Vec<(f64, f64)> = vec![];
        let (mut errs, mut speed) = (vec![], None);
        let x0 = -dist * 1.1; // začína ~48° vľavo
        for i in 0..(fps as usize * 12) {
            let t = i as f64 / fps;
            hist.push((t, cam));
            let tl = (t - lag).max(0.0);
            let cam_then = hist.iter().rev().find(|h| h.0 <= t - lag).map(|h| h.1).unwrap_or(0.0);
            let (cx, cy) = (x0 + v * tl, dist);
            let az_abs = cx.atan2(cy).to_degrees();
            let rel = az_abs - cam_then;
            // poloha na zemi v súradniciach kamery natočenej o cam_then
            let (s, c) = cam_then.to_radians().sin_cos();
            let g = (cx * c - cy * s, cx * s + cy * c);
            let items = if rel.abs() < 46.0 && az_abs.abs() < 100.0 {
                vec![Seen { id: 1, group: Group::Vehicle, rect: Rect::new(600, 300, 120, 60), az: rel, src_rect: Rect::new(600, 300, 120, 60), ground: Some(g) }]
            } else {
                vec![]
            };
            let st = fol.update(&items, t);
            if let Some(PtzCommand::Rate(r)) = st.command {
                rate = r * 180.0;
            }
            if matches!(st.command, Some(PtzCommand::GoHome)) {
                rate = 0.0;
            }
            if matches!(st.state, FollowState::Tracking { .. }) && !items.is_empty() && cam.abs() < 35.0 {
                let now_az = (x0 + v * t).atan2(dist).to_degrees();
                errs.push(now_az - cam);
                speed = st.speed_kmh.or(speed);
            }
            // motor: najviac 82°/s
            cam += rate.clamp(-82.0, 82.0) / fps;
        }
        (errs, speed)
    }

    #[test]
    fn predpoved_jazdy_drzi_auto_v_strede_aj_pri_prejazde_blizko_kamery() {
        for (kmh, dist) in [(30.0, 12.0), (50.0, 12.0), (40.0, 8.0)] {
            let (errs, speed) = simulate_road(kmh / 3.6, dist, 0.3);
            assert!(errs.len() > 3, "{kmh} km/h: nesledovalo");
            let (mean, max) = steady(&errs);
            println!("{kmh} km/h, {dist} m od kamery: odchýlka priemer {mean:.1}°, max {max:.1}°, rýchlosť {:.1} km/h", speed.unwrap_or(0.0));
            assert!(mean < 7.0, "{kmh} km/h: priemer {mean:.1}°");
            assert!((speed.unwrap() - kmh).abs() < 3.0, "rýchlosť {:?}", speed);
        }
    }

    #[test]
    fn auto_za_murom_sa_sleduje_dalej() {
        // auto zmizne za múrom medzi 30° a 40° (0,4 s pri 25°/s), potom ide ďalej
        let (errs, max_pan, home) = simulate(25.0, -44.0, 0.4, Some((30.0, 40.0)));
        assert!(max_pan > 45.0, "kamera sa za autom otočila len o {max_pan:.0}°");
        assert!(home, "nakoniec sa vráti domov");
        let (mean, _) = steady(&errs);
        assert!(mean < 6.0, "{mean}");
    }

    #[test]
    fn po_strate_auta_sa_kamera_vrati_domov() {
        // auto ide doľava a zmizne za 100° (koniec ulice)
        let (_, _, home) = simulate(-30.0, 44.0, 0.4, Some((-200.0, -100.0)));
        assert!(home);
    }

    #[test]
    fn sleduje_len_prve_auto() {
        let mut fol = Follower::new(FollowConfig::default());
        for i in 0..6 {
            let t = i as f64 / 15.0;
            fol.update(&[car(7, 40.0 - 1.0 * i as f64), car(3, -40.0 + 1.0 * i as f64), car(5, -30.0 + 1.0 * i as f64)], t);
        }
        assert_eq!(fol.state(), &FollowState::Tracking { id: 3, dir: 1 });
        for i in 6..20 {
            let t = i as f64 / 15.0;
            let st = fol.update(&[car(3, 0.0), car(5, 8.0), car(7, -20.0)], t);
            assert_eq!(st.state, FollowState::Tracking { id: 3, dir: 1 }, "snímka {i}");
        }
    }

    #[test]
    fn auto_sprava_sa_sleduje_dolava() {
        let mut fol = Follower::new(FollowConfig::default());
        let mut any_left = false;
        for i in 0..40 {
            let st = fol.update(&[car(2, 40.0 - 1.5 * i as f64 - fol.pan_deg())], i as f64 / 15.0);
            any_left |= matches!(st.command, Some(PtzCommand::Rate(r)) if r < 0.0);
            assert!(!matches!(st.command, Some(PtzCommand::Rate(r)) if r > 0.0), "nikdy opačne");
        }
        assert!(matches!(fol.state(), FollowState::Tracking { id: 2, dir: -1 }));
        assert!(any_left, "kamera sa za autom otočila doľava");
    }

    #[test]
    fn po_zakryti_sa_neprevezme_auto_iduce_oproti() {
        let mut fol = Follower::new(FollowConfig::default());
        // auto 1 ide doľava (sprava), auto 2 ide oproti doprava – je tam od začiatku
        let mut t = 0.0;
        for i in 0..12 {
            t = i as f64 / 15.0;
            fol.update(&[car(1, 30.0 - 1.5 * i as f64), car(2, -35.0 + 1.0 * i as f64)], t);
        }
        assert_eq!(fol.state(), &FollowState::Tracking { id: 1, dir: -1 });
        // auto 1 zmizne za kríkom presne tam, kde je teraz auto 2: auto 2 sa nesmie prevziať
        for i in 12..40 {
            t = i as f64 / 15.0;
            let st = fol.update(&[car(2, -35.0 + 1.0 * i as f64)], t);
            assert!(!matches!(st.state, FollowState::Tracking { id: 2, .. }), "snímka {i}: prevzaté auto oproti");
        }
        let _ = t;
    }

    #[test]
    fn zamena_auta_za_opacne_iduce_ukonci_sledovanie() {
        let mut fol = Follower::new(FollowConfig::default());
        for i in 0..10 {
            fol.update(&[car(1, -30.0 + 1.5 * i as f64)], i as f64 / 15.0);
        }
        assert!(matches!(fol.state(), FollowState::Tracking { id: 1, dir: 1 }));
        // to isté číslo zrazu ide doľava (tracker zamenil autá)
        let mut home = false;
        for i in 10..40 {
            let st = fol.update(&[car(1, -15.0 - 1.5 * (i - 10) as f64)], i as f64 / 15.0);
            home |= matches!(st.command, Some(PtzCommand::GoHome));
        }
        assert!(home);
    }

    #[test]
    fn na_hranici_kamera_zastane_a_auto_sleduje_dalej() {
        // nízka hranica, aby ju kamera v teste rýchlo dosiahla
        let cfg = FollowConfig { max_right_deg: 3.0, ..FollowConfig::default() };
        let mut fol = Follower::new(cfg.clone());
        let mut st = None;
        for i in 0..40 {
            let t = i as f64 / 15.0;
            st = Some(fol.update(&[car(1, (-20.0 + 2.0 * i as f64 - fol.pan_deg()).min(40.0))], t));
        }
        let st = st.unwrap();
        assert!(fol.pan_deg() <= 3.0 + 6.0, "kamera ostala pri hranici: {}", fol.pan_deg());
        assert!(matches!(st.state, FollowState::Tracking { .. }), "sledovanie pokračuje");
        assert!(matches!(st.command, Some(PtzCommand::Rate(r)) if r.abs() < 0.01), "{:?}", st.command);
        assert!(st.target.is_some());
    }

    #[test]
    fn auto_ktore_zaparkuje_sa_prestane_sledovat() {
        let mut fol = Follower::new(FollowConfig::default());
        let mut home = false;
        for i in 0..150 {
            let t = i as f64 / 15.0;
            // ide doprava 1,5 s, potom stojí (zaparkovalo)
            let az = if i < 22 { -30.0 + 1.5 * i as f64 } else { 3.0 };
            let st = fol.update(&[car(1, az - fol.pan_deg())], t);
            home |= matches!(st.command, Some(PtzCommand::GoHome));
        }
        assert!(home, "kamera sa od zaparkovaného auta vrátila domov");
    }

    #[test]
    fn stojace_auto_sa_nesleduje() {
        let mut fol = Follower::new(FollowConfig::default());
        for i in 0..30 {
            let st = fol.update(&[car(1, -20.0 + 0.01 * i as f64)], i as f64 / 15.0);
            assert!(st.command.is_none());
        }
    }

    #[test]
    fn pomaly_objekt_neblokuje_skutocne_auto() {
        // sprava sa pomaly hýbe objekt (5°/s) – kamera ho začne sledovať; o chvíľu ide skutočné
        // auto rovnakým smerom 40°/s: kamera musí prepnúť naň
        let mut fol = Follower::new(FollowConfig { lag_s: 0.0, ..FollowConfig::default() });
        let fps = 15.0;
        let mut switched = false;
        for i in 0..(fps as usize * 6) {
            let t = i as f64 / fps;
            let pan = fol.pan_deg();
            let mut items = vec![car(1, 30.0 - 5.0 * t - pan)];
            if t > 2.0 {
                items.push(car(2, 45.0 - 40.0 * (t - 2.0) - pan));
            }
            let st = fol.update(&items, t);
            if matches!(st.state, FollowState::Tracking { id: 2, .. }) {
                switched = true;
                break;
            }
        }
        assert!(switched, "kamera ostala na pomalom objekte");
    }
}

#[cfg(test)]
mod tests_zoom {
    use super::*;

    #[test]
    fn zoom_sa_priblizi_k_autu_a_vrati_sa() {
        let mut z = DigitalZoom::new(1280.0, 720.0);
        let car = Rect::new(800, 300, 120, 60);
        let mut r = Rect::default();
        for _ in 0..120 {
            r = z.update(Some(car), 0, 1280.0, 720.0);
        }
        assert!(r.width < 600 && r.x <= 800 && r.x + r.width >= 920, "{r:?}");
        assert!((r.width as f64 / r.height as f64 - 1280.0 / 720.0).abs() < 0.02);
        // auto ide doprava: výrez je posunutý pred neho (auto je v ľavej polovici výrezu)
        for _ in 0..60 {
            r = z.update(Some(car), 1, 1280.0, 720.0);
        }
        let car_c = 860.0;
        assert!((r.x as f64 + r.width as f64 / 2.0) > car_c, "{r:?}");
        for _ in 0..150 {
            r = z.update(None, 0, 1280.0, 720.0);
        }
        assert!(r.width > 1250, "{r:?}");
        assert!(r.x >= 0 && r.y >= 0 && r.x + r.width <= 1280 && r.y + r.height <= 720);
    }
}

/// Realistická simulácia podľa nameraného správania Tapo C260 a živého obrazu: motor so
/// skokovými rýchlosťami a mŕtvym pásmom, oneskorené (občas veľmi) vykonanie príkazu, hlásenie
/// polohy s oneskorením, obraz s oneskorením, šum a výpadky detekcie, zaparkované autá, ktoré
/// pri otáčaní dostávajú nové čísla, múr, druhé auto oproti.
#[cfg(test)]
mod tests_realistic {
    use super::*;

    /// Skutočná rýchlosť motora (°/s) pre príkaz ONVIF (`ptz profile`).
    fn motor_speed(cmd: f32) -> f64 {
        let c = cmd.abs() as f64;
        let v = if c < 0.3 {
            0.0
        } else if c < 0.4 {
            18.5
        } else if c < 0.5 {
            28.0
        } else if c < 0.7 {
            41.0
        } else if c < 0.8 {
            55.0
        } else {
            82.0
        };
        v * cmd.signum() as f64
    }

    struct Scenario {
        /// km/h, vzdialenosť cesty (m), smer (+1 zľava doprava), x začiatku (m)
        kmh: f64,
        dist: f64,
        dir: f64,
        /// múr: auto je zakryté medzi týmito azimutmi (°, od domova)
        wall: Option<(f64, f64)>,
        /// druhé auto oproti (km/h, vzdialenosť)
        oncoming: Option<(f64, f64)>,
        /// zámena čísla: keď auto prejde okolo zaparkovaného auta s týmto indexom, tracker
        /// prenesie jeho číslo na zaparkované auto (sledované auto dostane nové číslo)
        hijack: Option<usize>,
    }

    struct Outcome {
        wrong_target: bool,
        max_pan: f64,
        min_pan: f64,
        centered: Vec<f64>,
        tracked_frames: usize,
        went_home: bool,
    }

    fn rng(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed % 10_000) as f64 / 10_000.0
    }

    fn run(sc: &Scenario, seed0: u64) -> Outcome {
        let cfg = FollowConfig::default();
        let mut fol = Follower::new(cfg.clone());
        let mut seed = seed0.max(1);
        let fps = 14.0;
        // skutočné oneskorenie obrazu (ptz_lag): ~0,3 s kamera + dekódovanie, + detekcia, kolíše
        let lag_base = 0.4;
        let v = sc.kmh / 3.6;
        let x0 = -sc.dir * sc.dist * 1.6; // začína za okrajom záberu
        // zaparkované autá: (x, y) na zemi, od domova
        let parked = [(-6.0, 9.0), (14.0, 15.0), (-20.0, 16.0), (25.0, 18.0)];
        let mut parked_ids = [100u32, 200, 300, 400];
        let mut next_id = 1000u32;
        let mut target_id = 1u32;
        let oncoming_id = 2u32;
        let (mut theta, mut motor_cmd) = (0.0f64, 0.0f32);
        let mut pending: Vec<(f64, f32)> = vec![]; // (kedy sa vykoná, príkaz)
        let mut hist: Vec<(f64, f64)> = vec![];
        let mut last_meas = -1.0;
        let mut out = Outcome { wrong_target: false, max_pan: 0.0, min_pan: 0.0, centered: vec![], tracked_frames: 0, went_home: false };
        let mut was_hidden = false;
        let mut last_sent: f32 = 0.0;
        let mut caught = false;
        let mut first_kind: Option<u8> = None;
        let mut hijacked = false;
        let mut on_parked = 0usize;
        for i in 0..(fps as usize * 22) {
            let t = i as f64 / fps;
            // motor
            pending.retain(|(at, c)| {
                if *at <= t {
                    motor_cmd = *c;
                    false
                } else {
                    true
                }
            });
            theta += motor_speed(motor_cmd) / fps;
            hist.push((t, theta));
            // hlásenie polohy každých ~60 ms, s oneskorením a šumom
            if t - last_meas >= 0.06 {
                last_meas = t;
                let at = (t - 0.03).max(0.0);
                let th = hist.iter().rev().find(|h| h.0 <= at).map(|h| h.1).unwrap_or(0.0);
                fol.set_measured_pan(Some((th + (rng(&mut seed) - 0.5) * 0.6, 0.03)));
            }
            // obraz z času t - lag (oneskorenie kolíše; riadenie ho pozná s malou chybou)
            let lag = lag_base + (rng(&mut seed) - 0.5) * 0.2;
            fol.set_lag(lag + (rng(&mut seed) - 0.5) * 0.08);
            let tl = (t - lag).max(0.0);
            let cam = hist.iter().rev().find(|h| h.0 <= t - lag).map(|h| h.1).unwrap_or(0.0);
            let mut items = vec![];
            let mut add = |id: u32, x: f64, y: f64, items: &mut Vec<Seen>, seed: &mut u64| {
                let az_abs = x.atan2(y).to_degrees();
                let rel = az_abs - cam + (rng(seed) - 0.5) * 2.0;
                if rel.abs() > 46.0 {
                    return;
                }
                let (s, c) = cam.to_radians().sin_cos();
                let g = (x * c - y * s + (rng(seed) - 0.5) * 0.6, x * s + y * c + (rng(seed) - 0.5) * 0.6);
                let px = 640 + (rel * 13.0) as i32;
                let r = Rect::new(px - 50, 300, 100, 50);
                items.push(Seen { id, group: Group::Vehicle, rect: r, az: rel, src_rect: r, ground: Some(g) });
            };
            // sledované auto (výpadky detekcie 15 %, múr)
            let (tx, ty) = (x0 + sc.dir * v * tl, sc.dist);
            let az_t = tx.atan2(ty).to_degrees();
            let hidden = sc.wall.is_some_and(|(a, b)| az_t > a && az_t < b);
            if hidden {
                was_hidden = true;
            } else if was_hidden {
                was_hidden = false;
                next_id += 1;
                target_id = next_id; // spoza múru s novým číslom
            }
            // ďalej než ~35 m do strany zmizne (ulica zatáča, domy)
            if !hidden && rng(&mut seed) > 0.15 && tx.abs() < 35.0 {
                add(target_id, tx, ty, &mut items, &mut seed);
            }
            // auto oproti
            if let Some((okmh, od)) = sc.oncoming {
                let ox = sc.dir * od * 1.6 - sc.dir * okmh / 3.6 * tl;
                if rng(&mut seed) > 0.15 {
                    add(oncoming_id, ox, od, &mut items, &mut seed);
                }
            }
            // zámena čísla pri míňaní zaparkovaného auta
            if let Some(k) = sc.hijack {
                if !hijacked && (tx - parked[k].0).abs() < 1.5 {
                    hijacked = true;
                    parked_ids[k] = target_id; // zaparkované auto má teraz číslo sledovaného
                    next_id += 1;
                    target_id = next_id;
                }
            }
            // zaparkované autá; pri otáčaní kamery (rýchlo) občas dostanú nové číslo
            let turning = motor_speed(motor_cmd).abs() > 10.0;
            for (k, &(x, y)) in parked.iter().enumerate() {
                if turning && rng(&mut seed) < 0.1 {
                    next_id += 1;
                    parked_ids[k] = next_id;
                }
                if rng(&mut seed) > 0.1 {
                    add(parked_ids[k], x, y, &mut items, &mut seed);
                }
            }
            let st = fol.update(&items, t);
            // pracovník PTZ: príkaz len pri citeľnej zmene, vykoná sa po 80 ms (10 % po 400 ms)
            match st.command {
                Some(PtzCommand::Rate(r)) => {
                    let c = rate_to_command(r);
                    let small = (c - last_sent).abs() < 0.08 && c.signum() == last_sent.signum() && c != 0.0;
                    if !(c == last_sent || small) {
                        // príkazy idú jedným spojením za sebou: pomalý zdrží aj nasledujúce
                        let delay = if rng(&mut seed) < 0.1 { 0.4 } else { 0.08 };
                        let after = pending.last().map(|p| p.0).unwrap_or(0.0);
                        pending.push(((t + delay).max(after + 0.02), c));
                        last_sent = c;
                    }
                }
                Some(PtzCommand::GoHome) => {
                    out.went_home = true;
                    pending.clear();
                    motor_cmd = 0.0;
                    last_sent = 0.0;
                    theta = 0.0;
                }
                Some(PtzCommand::Nudge(_)) | None => {}
            }
            if std::env::var("SIM_TRACE").is_ok() && (theta.abs() > 70.0 || std::env::var("SIM_ALL").is_ok()) {
                let ids: Vec<String> = items.iter().map(|it| format!("{}:{:.0}", it.id, it.az)).collect();
                eprintln!("t={t:5.2} stav={:?} kamera={theta:6.1} auto={target_id}@{az_t:6.1} odhad_pan={:6.1} videné=[{}]", st.state, fol.pan_deg(), ids.join(" "));
            }
            if let FollowState::Tracking { id, .. } = &st.state {
                // chyba = zaparkované auto, alebo prechod z jedného idúceho auta na druhé
                // (začať sledovať auto oproti, ak sa objavilo ako prvé, je v poriadku)
                let parked_now = parked_ids.contains(id) || (*id >= 100 && *id < 1000);
                let moving_kind = if *id == oncoming_id { 2 } else { 1 };
                // na zaparkovanom aute (aj po zámene čísla) nesmie zostať dlhšie než ~1 s
                on_parked = if parked_now { on_parked + 1 } else { 0 };
                if on_parked as f64 > fps * 1.0 || first_kind.is_some_and(|k| k != moving_kind) {
                    out.wrong_target = true;
                }
                if !parked_now {
                    first_kind.get_or_insert(moving_kind);
                }
                if *id == target_id {
                    out.tracked_frames += 1;
                    let now_az = (x0 + sc.dir * v * t).atan2(ty).to_degrees();
                    // odchýlka sa meria, až keď kamera auto raz "chytila" (bolo do 5° od stredu);
                    // predtým auto len prichádza k stredu a kamera naň zámerne čaká
                    if (now_az - theta).abs() < 5.0 {
                        caught = true;
                    }
                    if caught && theta.abs() < 40.0 && !hidden {
                        out.centered.push(now_az - theta);
                    }
                }
            }
            out.max_pan = out.max_pan.max(theta);
            out.min_pan = out.min_pan.min(theta);
        }
        out
    }

    fn check(name: &str, sc: &Scenario) {
        check_max(name, sc, 8.0)
    }

    /// `max_med`: najväčší dovolený medián odchýlky od stredu (°)
    fn check_max(name: &str, sc: &Scenario, max_med: f64) {
        let cfg = FollowConfig::default();
        let (mut wrong, mut maxp, mut minp, mut errs, mut frames, mut not_home) = (0, 0.0f64, 0.0f64, vec![], 0, 0);
        let only: Option<u64> = std::env::var("SIM_SEED").ok().and_then(|v| v.parse().ok());
        for seed in 1..=20u64 {
            if only.is_some_and(|o| o != seed * 7919) {
                continue;
            }
            let o = run(sc, seed * 7919);
            wrong += o.wrong_target as usize;
            if o.wrong_target {
                println!("   zlé auto: seed {}", seed * 7919);
            }
            maxp = maxp.max(o.max_pan);
            minp = minp.min(o.min_pan);
            frames += o.tracked_frames;
            errs.extend(o.centered.iter().map(|e| e.abs()));
            if !(o.went_home || o.tracked_frames == 0) {
                not_home += 1;
            }
        }
        errs.sort_by(f64::total_cmp);
        let med = errs.get(errs.len() / 2).copied().unwrap_or(f64::NAN);
        let p90 = errs.get(errs.len() * 9 / 10).copied().unwrap_or(f64::NAN);
        println!("{name}: zlé auto {wrong}/20, nevrátila sa {not_home}/20, natočenie {minp:.0}..{maxp:.0}°, odchýlka medián {med:.1}°, 90 % do {p90:.1}°, sledovaných snímok {frames}");
        if only.is_some() {
            return; // ladenie jedného prípadu: bez súhrnných kontrol
        }
        assert_eq!(not_home, 0, "{name}: kamera sa nevrátila domov");
        assert_eq!(wrong, 0, "{name}: sledovalo zlé auto");
        assert!(maxp <= cfg.max_right_deg + 8.0 && minp >= -cfg.max_left_deg - 8.0, "{name}: prekročená hranica {minp:.0}..{maxp:.0}");
        assert!(frames > 20 * 15, "{name}: takmer nesledovalo ({frames})");
        assert!(med < max_med, "{name}: medián {med:.1}°");
    }

    #[test]
    fn realisticky_zlava_doprava() {
        check("30 km/h zľava, 12 m", &Scenario { kmh: 30.0, dist: 12.0, dir: 1.0, wall: None, oncoming: None, hijack: None });
        check("50 km/h zľava, 12 m", &Scenario { kmh: 50.0, dist: 12.0, dir: 1.0, wall: None, oncoming: None, hijack: None });
    }

    /// Skutočná ulica: cesta ~9 m od kamery (blízky pruh ~7 m), ~50 km/h – uhlovo až 90–130°/s,
    /// rýchlejšie než motor (82°/s); kamera sa musí rozbehnúť vopred.
    #[test]
    fn realisticky_blizka_cesta() {
        // auto je uhlovo rýchlejšie než motor a obraz mešká ~0,4 s: presne v strede sa udržať nedá
        check_max("50 km/h zľava, 9 m", &Scenario { kmh: 50.0, dist: 9.0, dir: 1.0, wall: None, oncoming: None, hijack: None }, 13.0);
        check_max("50 km/h sprava, 9 m", &Scenario { kmh: 50.0, dist: 9.0, dir: -1.0, wall: None, oncoming: None, hijack: None }, 13.0);
        check_max("40 km/h zľava, 7 m", &Scenario { kmh: 40.0, dist: 7.0, dir: 1.0, wall: None, oncoming: None, hijack: None }, 13.0);
    }

    #[test]
    fn realisticky_sprava_dolava() {
        check("30 km/h sprava, 14 m", &Scenario { kmh: 30.0, dist: 14.0, dir: -1.0, wall: None, oncoming: None, hijack: None });
        check("45 km/h sprava, 14 m", &Scenario { kmh: 45.0, dist: 14.0, dir: -1.0, wall: None, oncoming: None, hijack: None });
    }

    #[test]
    fn realisticky_za_murom() {
        check("30 km/h zľava, múr 20–30°", &Scenario { kmh: 30.0, dist: 12.0, dir: 1.0, wall: Some((20.0, 30.0)), oncoming: None, hijack: None });
        check("30 km/h sprava, krík -35..-25°", &Scenario { kmh: 30.0, dist: 14.0, dir: -1.0, wall: Some((-35.0, -25.0)), oncoming: None, hijack: None });
    }

    #[test]
    fn realisticky_zamena_cisla_pri_zaparkovanom_aute() {
        // zaparkované auto vpravo (14, 15) – pri míňaní tracker prenesie číslo naň
        check("40 km/h zľava, zámena za zaparkované", &Scenario { kmh: 40.0, dist: 12.0, dir: 1.0, wall: None, oncoming: None, hijack: Some(1) });
        check("30 km/h sprava, zámena za zaparkované", &Scenario { kmh: 30.0, dist: 14.0, dir: -1.0, wall: None, oncoming: None, hijack: Some(2) });
    }

    #[test]
    fn realisticky_auto_oproti() {
        check("30 km/h zľava + auto oproti", &Scenario { kmh: 30.0, dist: 12.0, dir: 1.0, wall: None, oncoming: Some((30.0, 14.0)), hijack: None });
        check("30 km/h zľava + múr + auto oproti", &Scenario { kmh: 30.0, dist: 12.0, dir: 1.0, wall: Some((20.0, 30.0)), oncoming: Some((35.0, 14.0)), hijack: None });
    }
}
