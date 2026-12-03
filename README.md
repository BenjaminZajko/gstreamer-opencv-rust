# gstreamer-opencv-rust

Detekcia objektov vo videu: **GStreamer** dekóduje a zakóduje video (HW enkodér VideoToolbox na macOS), **OpenCV** detekuje objekty. Napísané v Ruste.

## Rýchly štart (živá kamera -> VLC)
1. Nainštaluj požiadavky a stiahni model (pozri nižšie), potom `cargo build --release`.
2. Vytvor súbor s údajmi ku kamere `../GStream_configuration/camera.conf` (mimo repozitára, nikdy ho nenahrávaj):
   ```bash
   CAM_IP=192.168.0.100
   CAM_USER=pouzivatel
   CAM_PASS=heslo
   ```
   (alebo cestu zadaj premennou `CAM_CONF=/cesta/camera.conf`). Kamera musí mať zapnutý RTSP (Tapo: účet kamery v aplikácii).
3. `./live.sh count` a vo VLC *Médiá → Otvoriť sieťový stream* → adresa, ktorú vypíše (`rtsp://<ip-macu>:8554/detect`).
4. `./live.sh stop` zastaví.

Bez kalibrácie (`calib/`) beží detekcia a počítanie na pôvodnom (fisheye) obraze bez rýchlosti. S kalibráciou
(pozri „Kalibrácia kamery“) je obraz rovný a pri autách aj ľuďoch sa ukazuje rýchlosť v km/h.

## Požiadavky (macOS)
```bash
brew install gstreamer opencv
```
Rust (cargo) a Xcode Command Line Tools (kvôli libclang).

Pre režimy `people` a `objects` treba model YOLOX (35,9 MB, licencia Apache-2.0):
```bash
mkdir -p models
curl -L -o models/yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
```
(Model sa do gitu nenahráva, je v `.gitignore`.)

## Použitie
```bash
./run.sh video.mp4 motion    # pohybujúce sa objekty (MOG2, bez modelu)
./run.sh video.mp4 people    # len ľudia (YOLOX)
./run.sh video.mp4 objects   # všetkých 80 tried COCO (YOLOX)
```
Výsledok sa uloží ako `motion.mp4` / `people.mp4` / `objects.mp4`.

Priamo (viac možností):
```bash
./target/release/object_detect video.mp4 --mode people --output vysledok.mp4 --width 1280 --conf 0.5
```
- `--conf` minimálna istota detekcie 0–1 (predvolené 0.4); vyššia = menej falošných detekcií
- `--model` cesta k ONNX modelu (predvolené `models/yolox_s.onnx`)

## Živá detekcia (kamera -> vlastný RTSP server -> VLC)
Program sa pripojí na kameru, detekuje ľudí naživo a výsledok vysiela ako RTSP stream. Nič sa neukladá.
Beží v pozadí; detekcia sa robí len kým sa niekto pozerá.
```bash
./live.sh start      # spustí (údaje ku kamere berie z ../GStream_configuration/camera.conf)
./live.sh status     # beží? + adresa
./live.sh logs       # log
./live.sh stop
```
Potom vo VLC: *Médiá → Otvoriť sieťový stream* → `rtsp://<ip-macu>:8554/detect`.
Prepínače sa dajú dať za `start`, napr. `./live.sh start --mode objects --conf 0.5`.
Bez kamery sa dá vyskúšať umelý zdroj: `object_detect_live --input test:ball --mode motion`.

## Živé počítanie áut a ľudí (kamera -> server -> VLC)
Server sa spustí jedným príkazom a stále počíta, koľko áut a ľudí prešlo cez zvislú čiaru. Vo VLC je
vidieť **celý záber** s čiarou, rámčekmi, ID a počtami. Počíta sa aj vtedy, keď sa nik nepozerá.
```bash
./live.sh count      # spustí počítanie (údaje ku kamere z ../GStream_configuration/camera.conf)
./live.sh counts     # vypíše aktuálne počty
./live.sh status     # beží? + adresa pre VLC
./live.sh stop
```
Vo VLC: *Médiá → Otvoriť sieťový stream* → `rtsp://localhost:8554/detect`.

Poloha čiary a výrez sa menia premennými (zlomky záberu):
`LINE=0.3 SPAN=0.5,0.9 ROI=0,0.5,0.5,0.4 ./live.sh count` (predvolene `LINE=0.3 SPAN=0.5,0.85 ROI=0,0.5,1,0.35`, `ENGINE=coreml`, `CONF=0.25`)
- `LINE` poloha zvislej čiary (zlomok šírky), `SPAN` pásmo výšky, v ktorom sa počíta,
- `ROI` výrez, na ktorom beží detekcia (zobrazuje sa celý záber, ale YOLOX vidí len výrez – vďaka tomu
  nestratí detaily, keď sa 4K zmenší na 640 px).

**Počty vo VLC sú „od zapnutia“:** panel aj čísla pri objektoch (`car #1`, `car #2`, `person #1`...) začínajú od nuly, keď sa pripojí
divák (a znova od nuly, keď odídu všetci a niekto sa pripojí znova). Celkové počty od spustenia servera sa neukazujú, ale
ukladajú sa na pozadí (`out/`).

**Ukotvenie čiary k scéne:** čiara a výrez sú pripnuté k ulici, nie k obrazovke. Keď sa kamera posunie alebo
pootočí, posunú sa spolu so scénou.
- Pri štarte sa uloží referenčný záber a z neho sa vyberie **pevná sada 10 stabilných bodov** (rohy okien, striech,
  plot...). Počas krátkej kalibrácie (~2 s) sa z ~48 kandidátov vyradia tie, ktoré sa hýbu alebo menia vzhľad
  (ľudia, autá, časová pečiatka kamery) a zvyšok sa rozloží po celom zábere. Referenčnú fotku s očíslovanými
  bodmi, čiarou a výrezom nájdeš v `out/anchor_reference.jpg`.
- Potom sa sledujú **stále tie isté body** voči referenčnej fotke (Lucas-Kanade, presnosť na zlomky pixela),
  nie nové v každej snímke. Pri stojacej kamere sa preto nehýbu ani body, ani čiara. Čiara sa posunie až keď sa
  kamera pohne aspoň o `--anchor-deadband` (1 px).
- **Keď kamera stojí, čiara stojí.** Program meria priamo z obrazu, či sa kamera hýbe (medián pohybu bodov
  medzi snímkami; chodci a autá ho neovplyvnia). Keď kamera stojí, poloha čiary sa po krátkom dorovnaní
  **zmrazí** a nezmení sa, nech odhad kolíše akokoľvek. Zmení sa až pri skutočnom pohybe kamery (alebo ak by sa
  kamera veľmi pomaly posúvala a rozdiel by pretrval).
- **Keď kameru pootočíš a nechaš stáť na novom mieste**, program to zistí (poloha sa ustáli ďaleko od aktívneho
  záberu) a urobí si **nový referenčný záber v tej polohe** s novými stabilnými bodmi. Dôvod: objektív kamery
  skresľuje obraz a jedna transformácia voči pôvodnej fotke to nevie opísať, takže sledovanie voči nej kolíše
  (čiara preblikáva). Voči záberu urobenému na tom istom mieste je sledovanie pokojné. Pamätá sa až 6 záberov;
  po návrate na pôvodné miesto sa zasa použije pôvodný. V konzole je správa o novom zábere a v paneli
  `REF nastavujem` počas nastavovania. Nový záber vznikne po asi 1–2 s státia.
- Ak sa kamera pohne príliš prudko a body sa stratia, poloha sa nájde znova cez ORB (globálne hľadanie).
- Vo videu je v paneli `REF 10/10` (sledované body); body sú malé azúrové krúžky. Keď sa poloha stratí úplne,
  ukáže sa červené `REF STRATENE` a počítanie sa pozastaví (aby sa nezrátalo nič nesprávne).
- Ak chceš kameru otočiť natrvalo, reštartuj server (`./live.sh stop`, `./live.sh count`): nový referenčný záber
  bude to, čo kamera vidí po štarte.
- Voľby: `--anchor on|off`, `--anchor-points 10` (0 = len ORB), `--anchor-calib 12` (dĺžka kalibrácie),
  `--anchor-deadband 1.0`, `--anchor-every 2`, `--anchor-features 1500`, `--anchor-min-inliers 20`, a
  `--anchor-log` (zapisuje polohu čiary do `out/anchor_log.csv`, na meranie stability).
- Obmedzenia: pri veľkej zmene svetla (noc, infračervený režim) sa obraz líši od dennej referencie, takže sa
  ukotvenie môže stratiť.

Prechody sa ukladajú do `out/`: `live_<čas>_events.csv` (každý prechod) a `live_counts.txt` (aktuálne počty).
Bez kamery sa dá vyskúšať na videu v reálnom tempe: `object_detect_live --input file:/cesta/video.mp4 --line 0.235 ...`.
Počítanie je náročné na CPU (beží stále, asi 4 jadrá).

## Počítanie zo súboru s ukotvenou čiarou (`video_count`)
To isté ako živé počítanie, ale vstupom je video a výsledok sa uloží. Celý záber, detekcia na výreze, čiara
ukotvená k scéne – ak sa v zázname zmení uhol kamery, čiara ostane na tom istom mieste ulice.
```bash
./target/release/video_count video.mp4 --line 0.235 --line-span 0.52,0.85 --roi 0,0.52,0.47,0.33
```
Výsledky v `out/`: `<názov>_counted.mp4` (video s čiarou, rámčekmi a počtami), `<názov>_events.csv`,
`<názov>_summary.txt` a `<názov>_reference.jpg` (vybrané referenčné body). Voľby sú rovnaké ako pri živom
počítaní (`--conf`, `--anchor on|off`, `--width`, `--detect-width`...), navyše `--output cesta/video.mp4`.

## Rýchlosť áut a ľudí (`--speed`)
Model kamery prevádza polohu v obraze na metre na zemi, takže z pohybu sledovaného objektu
sa dá vypočítať rýchlosť v km/h. Zobrazí sa pri rámčeku a pri každom prechode cez čiaru
sa zapíše do CSV (stĺpec `speed_kmh` / `rychlost_kmh`) a do súhrnu (priemer, min, max).
```bash
./target/release/video_count video.mp4 --line 0.5 --line-span 0.5,0.85 --roi 0,0.5,1,0.35 --speed calib/camera_model.json
./live.sh count      # live.sh pridá --speed sám, ak existuje calib/camera_model.json
```
Model sa počíta z meraní na mieste (`tools/calib/calibrate.py`, pozri „Kalibrácia kamery“: vzdialenosti referenčných bodov od kamery,
výška kamery a pár vzdialeností medzi bodmi) a platí len pre tú polohu kamery, v ktorej sa merala.
Ak sa kamera od merania pootočila, záber sa pri štarte sám zarovná so snímkou z merania
(`calib/snapshot_4k.jpg`) a počas behu pohyb kamery vyrovnáva ukotvenie – čiara, referenčné body 1–8
(žlté krúžky s číslami) aj model rýchlosti ostávajú na tom istom mieste ulice.
Poloha objektu na zemi je stred spodnej hrany rámčeka (kolesá, chodidlá); rýchlosť je sklon priamky
cez polohy za posledných 1,2 s. Priečinok `calib/` je v `.gitignore` (obsahuje fotky okolia).

## Rovný obraz (`--dewarp`) a čistý pohľad (`--clean`)
`live.sh count` predvolene zapne obe, ak existuje `calib/dewarp/dewarp.json`:
- **Rovný obraz:** každá snímka sa hneď na vstupe prevedie z fisheye na rovný obraz (bez skreslenia, vyrovnaný
  náklon, orezaný tak, aby nemal čierne okraje). Detekcia, sledovanie, rýchlosť aj kreslenie bežia na ňom.
  Prevod je predpočítaná tabuľka (`cv::remap`), stojí pár ms na snímku.
- **Čistý pohľad:** v obraze sú len rámčeky áut a ľudí s rýchlosťou – bez čiary, panelu a bodov.
  Prechody sa ďalej zapisujú do `out/`.
- Vypnutie: `DEWARP= ./live.sh count` (pôvodný obraz), `CLEAN=0 ./live.sh count` (čiara a počty v obraze).
- Pri rovnom obraze sú predvolené `ROI=0,0.36,1,0.42` a pásmo čiary `0.5,0.78` (dá sa zmeniť premennými
  `ROI` a `SPAN_DW`).
- Obrázok sa dá previesť aj ručne: `cargo run --release --example dewarp_image -- calib/dewarp/dewarp.json vstup.jpg vystup.jpg`.

Čo sa kreslí: objekt až po 3 detekciách (jednorazové omyly siete sa neukážu), „vozidlo“, ktoré sa nepohlo,
sa po 2 s skryje (skrinka, zaparkované auto) a „človek“ sa ukáže až keď sa pohne (ozdoby brány).
Jazdec na motorke / mopede je jeden objekt „motorka“ (sieť nájde človeka aj motorku – spoja sa, a keď
motorku na chvíľu zakryje múr, jazdec ostane tou istou motorkou); rýchlosť sa meria od kolies, nie od nôh
jazdca (tie sú ~30 cm nad zemou, čo by rýchlosť zvýšilo o ~7 %). Pomalé objekty (pod 15 km/h) majú rýchlosť
z dlhšieho okna (2,4 s) a skoky rámčeka sa pri výpočte vynechajú. Popisy sú po slovensky na tmavom podklade.
Kúsky jedného vozidla z rôznych častí výrezu sa spájajú aj keď ich sieť nazve inak (bus/truck) a menšie rámčeky
vnútri väčšieho vozidla (okná autobusu ako „car“) sa zahodia.

**História objektov (`--history`, v `live.sh` zapnutá):** pre každý objekt (auto, motorka, človek) sa po jeho
odchode zo záberu uloží jeden JPG – najlepší záber (celý v obraze, čo najväčší) so zvýrazneným rámčekom a okienkom
vľavo hore (typ, číslo, rýchlosť, smer, čas) – a riadok do `historia.csv` (typ, začiatok, koniec, smer, rýchlosť pri
čiare, medián a maximum rýchlosti, názov obrázka). Živý server ukladá do `out/objekty/`, `video_count` do
`out/<video>_objekty/`. Stopa prerušená zakrytím (oblúk, strom) sa spojí do jedného objektu; stojace objekty a
omyly (kratšie než 0,5 s alebo bez pohybu) sa neukladajú. Vypnutie: `HISTORY=0 ./live.sh count`.
Jeden obrázok má ~100–150 kB.

Časy snímok: kamera posiela snímky v zhlukoch s rovnakou časovou značkou; časy sa vyhladia (`FrameClock`),
inak by rýchlosť pri zhluku vyskočila.

## Kalibrácia kamery (rýchlosť a rovný obraz)
Robí sa raz pre danú kameru a miesto. Skripty sú v `tools/calib/`, výsledky a merania v `calib/`
(ten je v `.gitignore` – fotky okolia a merania sa nenahrávajú). Treba Python 3 s `numpy`, `scipy`, `Pillow`
(`pip3 install numpy scipy pillow`) a `ffmpeg`.

**1. Skreslenie objektívu z mriežky.** Pred kameru daj mriežkovaný papier (čo najväčší, rovný, cez celý záber
aj rohy; ideálne šachovnica alebo výrazné čiary). Kamera musí ostať na mieste.
```bash
tools/calib/capture.sh calib/grid 10
python3 tools/calib/grid_distortion.py calib/grid/g_*.png --out calib/grid
# dva hárky vedľa seba: pridaj --seam x_hore,x_dole (poloha spoja v px)
```
Skontroluj `calib/grid/grid_curves.jpg` (čiary musia sedieť na mriežke). Hľadá sa korekcia, po ktorej sú
čiary rovné (nezáleží na sklone papiera); dobrý výsledok je pár px (bez korekcie ~20 px).

**2. Snímka z merania a body.** Papier daj preč, nasnímaj ulicu a ulož ju ako `calib/snapshot_4k.jpg`:
```bash
tools/calib/capture.sh calib 1 snapshot && ffmpeg -i calib/snapshot_01.png -q:v 2 calib/snapshot_4k.jpg
```
Na snímke vyber 6–8 bodov na zemi (rohy obrubníkov, päty stĺpikov...) – blízko aj na druhej strane ulice,
vľavo aj vpravo – a zapíš ich pixely.

**3. Merania laserom** zapíš do `calib/measurements.json` (vzor `tools/calib/measurements.example.json`):
vzdialenosť po zemi od päty kamery (bod pod kamerou) ku každému bodu, výšku kamery (`camera_height`) a 1–2 vzdialenosti
medzi bodmi. Potom:
```bash
python3 tools/calib/calibrate.py calib/measurements.json --grid calib/grid/grid_result.json --out calib/camera_model.json
```
Vypíše ohnisko, sklon, náklon, výšku a odchýlku každého merania (meranie s odchýlkou nad 15 % je označené –
pravdepodobne je zle zmerané, vyhoď ho). Bez `--grid` sa skreslenie odhadne len z meraní (na okrajoch menej presné).

**4. Kontrola sklonu z obrazu a rovný obraz:**
```bash
python3 tools/calib/rectify.py calib/camera_model.json calib/snapshot_4k.jpg calib/kontrola   # sklon zo zvislých hrán
python3 tools/calib/make_dewarp.py calib/camera_model.json calib/dewarp                       # pre live.sh
```
`rectify.py` nájde zvislé hrany (domy, stĺpy), z ich úbežníka vypočíta sklon a náklon kamery a porovná ich
s meraním (pri nás zhoda do 0,3°); uloží aj vyrovnaný obraz. `make_dewarp.py` pripraví `calib/dewarp/`
(prevod na rovný obraz bez čiernych okrajov, model rýchlosti, snímka a body), ktorý `live.sh count` použije sám.

Koľko meraní treba (overené na 4 autách a mopede): 6–8 meraní po zemi + výška dáva odchýlku rýchlosti
do ~1–4 %; 4 merania ~8 %; 1–3 merania sú nespoľahlivé (môžu náhodou sedieť na jednom mieste, inde nie).
Laser priamo z kamery a vzdialenosti medzi vzdialenými bodmi pomáhajú najmenej.

Overenie: moped s tachometrom, 7 prejazdov pri 10–26 km/h (kamera vo výške 4,57 m) – rýchlosť z kamery je
pri všetkých rýchlostiach 94 % ± 2 % hodnoty na tachometri (tachometre ukazujú typicky o 5–10 % viac),
dĺžka áut z modelu 4,5–5,4 m. Bez novej kalibrácie po posunutí kamery by rýchlosti boli o 13 % vyššie.
Bez korekcie fisheye bola chyba na okrajoch záberu až −50 %, s korekciou len z meraní laserom −6,5 %.

## Počítanie prechodov cez čiaru zo súboru s pevným orezaním (`line_count`)
Z videa sa orezá zadaná časť záberu (napr. len cesta), YOLOX nájde autá a ľudí, tracker im pridelí ID
a program počíta, koľkí prešli cez zvislú čiaru, zvlášť podľa smeru.
```bash
./target/release/line_count street.mp4 --crop 0,0.52,0.47,0.33 --line 0.5 --name street
```
- `--crop x,y,w,h` – ktorá časť pôvodného záberu (zlomky 0–1: ľavý horný roh a rozmery)
- `--line 0.5` – poloha čiary ako zlomok šírky orezaného záberu
- `--margin 12` – pásmo okolo čiary (px), v ktorom sa strana nemení (proti chveniu)
- `--every 2` – spracuje sa len každá 2. snímka (rýchlejšie; pozri nižšie)
- `--out-dir out` – kam sa uložia výsledky

Výstup: `<názov>_counted.mp4` (video s čiarou, rámčekmi a počtami), `<názov>_events.csv`
(každý prechod: čas, ID, skupina, smer) a `<názov>_summary.txt` (súhrn).

## Rýchlosť vs. presnosť pri počítaní zo súboru
Na videu `8xPresielSom.mp4` (osoba prešla cez čiaru 8-krát, 12 fps, 4K) som namerané (stroj bol pritom vyťažený,
takže čísla kolíšu):

| `--every` | spracovaných snímok za s videa | výsledok | rýchlosť spracovania |
|---|---|---|---|
| 1 (všetky) | 12 | 8 (správne) | ~9 fps zdroja |
| 2 | 6 | 8 (správne) | ~21 fps |
| 3 | 4 | 8 (správne) | ~30–36 fps |
| 4 | 3 | 8 (správne) | ~32–41 fps |
| 6 | 2 | 6 (zle) | |
| 8 a viac | ≤1,5 | 1–5 (zle) | |

Istota `--conf` od 0,25 do 0,85 aj šírka `--width` od 640 do 1920 dávali pri tomto videu stále 8, takže vplyv
na presnosť je malý. Hlavná záťaž je samotná sieť YOLOX (~84 ms na snímku na CPU, GPU cez OpenCL to nezrýchli):
`cargo run --release --example bench_dnn -- obrazok.jpg`. Rýchle objekty (autá) potrebujú menšie `--every` než chodec.

## Sledovanie auta otáčaním kamery (`./live.sh follow`, ONVIF PTZ)
Kamera (Tapo C260) sa cez **ONVIF** otáča za autom, kým nezmizne, a v obraze ho priblíži (digitálny zoom).
ONVIF je spoločný „diaľkový ovládač“ IP kamier (otáčanie, poloha, nastavenia); obraz ide zvlášť cez RTSP.

- uhol každého auta sa počíta z modelu objektívu (`calib/dewarp/dewarp.json`), riadenie je v `src/follow.rs`
  (predpoveď jazdy, oneskorenie obrazu ~0,3 s, obmedzenie rýchlosti motora 82 °/s, návrat domov),
- ak príkazy prestanú chodiť (zaseknutý obraz), kamera sa po 0,4 s sama zastaví,
- nastavenie premennými: `FOLLOW_DIR` (1 = len zľava doprava, -1 = sprava doľava), `FOLLOW_MAX_LEFT/RIGHT` (°),
  `FOLLOW_COAST`, `FOLLOW_WAIT` (s), `PTZ_HOME` (domovská poloha), `PTZ_HOME_CHECK=0` (bez kontroly polohy podľa obrazu),
- ručné ovládanie a meranie: `target/release/ptz status | home | video | bitrate <kbps>`, `target/release/ptz_lag`.

## EČV – rozpoznávanie značiek
Dva malé modely (ONNX, bežia na CPU), stiahnuť do `models/plates/` (priečinok sa nenahráva):

| model | veľkosť | zdroj |
|---|---|---|
| `yolo-v9-t-640-license-plates-end2end.onnx` – nájde značku | 7,8 MB | [open-image-models](https://github.com/ankandrew/open-image-models) (releases) |
| `european_mobile_vit_v2_ocr.onnx` (+ `_config.yaml`) – prečíta európsku značku | 5,0 MB | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (releases) |

`plate_read <výstup> <priečinky so zábermi auta>` nájde značku na každom zábere, prečíta ju (pravdepodobnosť
každého znaku na 9 pozíciách), pravdepodobnosti zo všetkých záberov spriemeruje (spredu aj zozadu), zábery
zarovná a zloží do ostrejšieho obrazu a výsledok vypíše v slovenskom formáte (LL DDD LL) s istotou.
Výstup: `znacky.jpg`, `vysledok.txt`, riadok v CSV (`ECV_CSV`).

`./live.sh ecv` – Tapo sleduje autá sprava doľava, ukladá ich zábery v 4K a po prejazde odhadne EČV
(`recordings/ocr_sledovanie/ecv/ecv_zoznam.csv`). Z Tapo kamery je však značka len ~50 px a silne
skomprimovaná – istota len 14–34 %, preto vznikol režim s mobilom.

## Mobil ako druhá kamera na EČV (`./live.sh mobil`)
Android mobil s aplikáciou **IP Webcam** fotí autá, ktoré Tapo práve sleduje:

1. Tapo čaká natočená doľava a sleduje autá zľava doprava (otáča sa s nimi),
2. keď je auto v zornom poli mobilu (uhol `PHONE_AZ`), mobil dostane príkaz odfotiť (`/shot.jpg`, 4K,
   priblíženie `PHONE_ZOOM`, krátka uzávierka) – každých `PHONE_EVERY` s, najviac `PHONE_MAX` fotiek,
3. po prejazde `phone_plates` počká na stiahnutie fotiek, vynechá rovnaké snímky, nájde značky po dieloch fotky,
   vyhodí značky zaparkovaných áut (rovnaké miesto na viacerých fotkách), rozdelí značky podľa áut a každé
   auto prečíta cez `plate_read`,
4. výsledok: `recordings/mobil/ecv_mobil.csv` (čas, auto, EČV, istota), pri každom prejazde `prehlad.jpg` a `ecv_z*/znacky.jpg`.

Údaje k mobilu sú v `../GStream_configuration/phone.conf` (mimo repozitára, nikdy ho nenahrávaj):
```bash
PHONE_URL=http://<ip-mobilu>:8080
PHONE_USER=pouzivatel
PHONE_PASS=heslo
```
S mobilom pri 3× zoome bola istota čítania väčšinou 75–90 % (Tapo samotná 14–34 %). IP Webcam používa len
hlavný objektív (zoom je digitálny). Ak sa mobil pootočí, treba upraviť `PHONE_AZ` (uhly auta v obraze Tapo
natočenej na `PHONE_REF_PAN`). EČV sú osobné údaje – fotky a zoznamy ostávajú len lokálne (`recordings/` sa nenahráva).

## Vlastný model pre túto ulicu (`tools/train/`)
Všeobecný model (COCO) doladený na snímky z našej kamery. Postup (Python 3.12, `uv venv .venv` +
`uv pip install ultralytics`; tréning na GPU Macu cez MPS):

1. `select_frames.py` – z 4K nahrávok vyberie rozmanité snímky, vyreže pásik ROI a rozdelí ho na diely
   2700x1080 presne ako v živom režime (`dataset/images`),
2. `auto_label.py` – model‑učiteľ YOLO11x (vo vyššom rozlíšení 1920) navrhne rámčeky,
3. `label_server.py` + `label.html` – lokálna stránka (http://127.0.0.1:8765) na kontrolu a opravu rámčekov
   (Enter = OK, ťahanie = nový rámček, Delete, 1–6 = druh, koliesko = zoom); najprv najneistejšie snímky,
4. `prepare_dataset.py` – rozdelenie podľa videí (validácia = celé videá, ktoré model nevidel),
5. `train.py` – doladenie YOLO11s (triedy COCO ostávajú → výstup [1, 84, 8400], v Ruste bez zmeny),
6. `compare.py`, `eval_simple.py`, `ab_video.py` – porovnanie modelov (na ručných rámčekoch aj na videu).

Výsledok (500 ručne skontrolovaných snímok): na snímkach z videí, ktoré model nevidel, našiel **91 % vozidiel**
oproti 60 % pri YOLOX‑s; na 10‑min. živom videu v priemere 3,1 vs 2,1 vozidla na snímku (hlavne vzdialené
a čiastočne zakryté autá). Export: `yolo export model=best.pt format=onnx imgsz=640`, spustenie
`./live.sh count --model models/ulica_v1.onnx`. Snímky, popisy a modely (`dataset/`, `runs/`, `models/`)
sa nenahrávajú. Ultralytics má licenciu AGPL‑3.0.

## Testy
```bash
cargo test --release
```
Unit testy (292 vrátane sledovania, PTZ a mobilu), testy počítania (10) a e2e testy: súbory (8), živý server a počítanie (13), `line_count` (8), ukotvenie (5), `video_count` (5). Testy s modelom sa bez neho preskočia.

Poznámka: projekt používa OpenCV 5 (crate `opencv` 0.101), kde sú niektoré funkcie v iných moduloch než v OpenCV 4.
