#!/bin/bash
# Živá detekcia z kamery cez vlastný RTSP server, beží v pozadí.
#   ./live.sh count [prepínače]   # spustí POČÍTANIE áut a ľudí cez čiaru (celý záber vo VLC)
#   ./live.sh follow              # kamera sa otáča za autom (z oboch strán) + digitálny zoom
#   ./live.sh ecv                 # sledovanie sprava doľava kvôli EČV, odhad značky do ecv_zoznam.csv
#   ./live.sh mobil               # sledovanie zľava doprava, mobil (IP Webcam) fotí EČV, odhad do ecv_mobil.csv
#   ./live.sh counts              # vypíše aktuálne počty
#   ./live.sh start [prepínače]   # spustí detekciu s rámčekmi (napr. ./live.sh start --mode objects)
#   ./live.sh stop                # zastaví
#   ./live.sh status              # beží? + adresa pre VLC
#   ./live.sh logs                # sleduje log (Ctrl+C = koniec sledovania, server beží ďalej)
#
# Kamera sa berie z CAM_CONF (predvolene ../GStream_configuration/camera.conf: CAM_IP, CAM_USER,
# CAM_PASS). Heslo sa posiela cez premennú prostredia, nie cez argumenty (nie je vidno v `ps`).

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
CAM_CONF="${CAM_CONF:-$DIR/../GStream_configuration/camera.conf}"
STREAM="${STREAM:-stream1}"
PORT="${PORT:-8554}"
MOUNT="${MOUNT:-/detect}"
# nastavenie počítania pre aktuálny záber (zlomky obrazu); dá sa prepísať premennými prostredia
LINE="${LINE:-0.3}"             # poloha zvislej čiary (zlomok šírky záberu)
SPAN="${SPAN:-0.5,0.85}"        # pásmo výšky, v ktorom sa počíta
# rovný obraz bez fisheye (calib/make_dewarp.py); DEWARP= (prázdne) = pôvodný fisheye obraz
DEWARP="${DEWARP-$DIR/calib/dewarp/dewarp.json}"
if [ -n "$DEWARP" ] && [ -f "$DEWARP" ]; then
  ROI="${ROI:-0,0.36,1,0.42}"   # výrez v rovnom obraze: pás s ulicou (aj strecha autobusu)
  SPAN="${SPAN_DW:-0.5,0.78}"   # pásmo čiary v rovnom obraze (cesta)
  SPEED_MODEL="${SPEED_MODEL:-$(dirname "$DEWARP")/camera_model.json}"
else
  DEWARP=""
  ROI="${ROI:-0,0.5,1,0.35}"    # výrez, na ktorom beží detekcia: x,y,w,h (pás s ulicou)
fi
HISTORY="${HISTORY:-1}"         # 1 = história objektov: JPG každého objektu + out/objekty/historia.csv
CLEAN="${CLEAN:-1}"             # 1 = v obraze len autá a ľudia s rýchlosťou (bez čiary, panelu, bodov)
CONF="${CONF:-0.25}"            # minimálna istota detekcie (nižšie = menej blikania, viac objektov)
ENGINE="${ENGINE:-coreml}"      # na čom beží sieť: coreml (GPU, ~4x rýchlejšie) alebo opencv (CPU)
SPEED_MODEL="${SPEED_MODEL:-$DIR/calib/camera_model_grid.json}"  # model kamery (skreslenie z mriežky + laser) = rýchlosť v km/h
PIDFILE="$DIR/live.pid"
LOG="$DIR/live.log"
BIN="$DIR/target/release/object_detect_live"
export DYLD_FALLBACK_LIBRARY_PATH=/Library/Developer/CommandLineTools/usr/lib

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }
my_ip()   { ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo "<ip-macu>"; }
url()     { echo "rtsp://$(my_ip):$PORT$MOUNT"; }

# "ecv" = sledovanie áut sprava doľava kvôli EČV: kamera čaká natočená 40° doprava (autá zo zákruty
# idú čelom = predná značka), ide za autom až doľava (zadná značka); zábery každého auta v 4K do
# recordings/ocr_sledovanie/ecv/, po prejazde sa EČV odhadne a zapíše do ecv_zoznam.csv
if [ "$1" = ecv ]; then
  shift
  export PTZ_HOME="${PTZ_HOME:--0.243,-0.714}" FOLLOW_DIR="${FOLLOW_DIR:--1}" FOLLOW_MAX_RIGHT="${FOLLOW_MAX_RIGHT:-32}" \
    FOLLOW_MAX_LEFT="${FOLLOW_MAX_LEFT:-120}" FOLLOW_COAST="${FOLLOW_COAST:-4}" FOLLOW_WAIT="${FOLLOW_WAIT:-3}" \
    PTZ_HOME_CHECK=0 OCR_DIR="${OCR_DIR:-recordings/ocr_sledovanie/ecv}"
  mkdir -p "$OCR_DIR"
  set -- follow --detect-width 3840 "$@"
fi

# "mobil" = Tapo sleduje autá zľava doprava a keď je auto v zornom poli mobilu (aplikácia IP Webcam),
# mobil ho odfotí (4K, priblíženie PHONE_ZOOM); po prejazde sa EČV odhadne z fotiek mobilu
# (recordings/mobil/, zoznam ecv_mobil.csv). Mobil: ../GStream_configuration/phone.conf
# (PHONE_URL, PHONE_USER, PHONE_PASS). Domovská poloha -0.243 = mobil a Tapo pozerajú na to isté.
if [ "$1" = mobil ]; then
  shift
  PHONE_CONF="${PHONE_CONF:-$DIR/../GStream_configuration/phone.conf}"
  [ -f "$PHONE_CONF" ] || { echo "chýba $PHONE_CONF (PHONE_URL, PHONE_USER, PHONE_PASS)"; exit 1; }
  set -a; source "$PHONE_CONF"; set +a
  # PHONE_AZ: kde mobil vidí autá – uhol auta (°) v obraze Tapo natočenej na PHONE_REF_PAN;
  # Tapo čaká natočená viac doľava (PTZ_HOME), aby auto videla skôr, a ide s ním doprava
  export PHONE_DIR="${PHONE_DIR:-recordings/mobil}" \
    PHONE_AZ="${PHONE_AZ:--15,45}" PHONE_REF_PAN="${PHONE_REF_PAN:--0.243}" PHONE_ZOOM="${PHONE_ZOOM:-3}" \
    PHONE_EVERY="${PHONE_EVERY:-0.25}" PHONE_MAX="${PHONE_MAX:-14}" \
    PTZ_HOME="${PTZ_HOME:--0.021,-0.714}" FOLLOW_DIR="${FOLLOW_DIR:-1}" FOLLOW_MAX_RIGHT="${FOLLOW_MAX_RIGHT:-75}" \
    FOLLOW_MAX_LEFT="${FOLLOW_MAX_LEFT:-40}" FOLLOW_COAST="${FOLLOW_COAST:-2}" FOLLOW_WAIT="${FOLLOW_WAIT:-2}" PTZ_HOME_CHECK=0
  mkdir -p "$PHONE_DIR"
  set -- follow --detect-width 3840 "$@"
fi

# "follow" = počítanie + kamera sa otáča za prvým autom (zľava aj sprava) až kým nezmizne (ONVIF PTZ);
# meranie rýchlosti a ukotvenie čiary sú pri otáčaní vypnuté
if [ "$1" = follow ]; then
  shift
  # domovská poloha kamery = poloha, v ktorej je spravená kalibrácia (stred ulice)
  set -- count --follow --anchor off --ptz-home "${PTZ_HOME:--0.021,-0.714}" "$@"
  SPEED_MODEL=/nonexistent
  # detekcia na celom fisheye zábere (pás s ulicou cez celú šírku), rovný obraz len na zobrazenie
  ROI="${ROI_FISH:-0,0.24,1,0.50}"
  SPAN="${SPAN_FISH:-0.4,0.74}"
fi

# "count" = "start" so zapnutým počítaním
if [ "$1" = count ]; then
  shift
  set -- start --line "$LINE" --line-span "$SPAN" --roi "$ROI" --engine "$ENGINE" --conf "$CONF" "$@"
  # rýchlosť sa meria, ak existuje model kamery (calib/camera_model.json)
  [ -f "$SPEED_MODEL" ] && set -- "$@" --speed "$SPEED_MODEL"
  [ -n "$DEWARP" ] && set -- "$@" --dewarp "$DEWARP"
  [ "$CLEAN" = 1 ] && set -- "$@" --clean
  [ "$HISTORY" = 1 ] && set -- "$@" --history
fi

case "$1" in
  counts)
    cat "$DIR/out/live_counts.txt" 2>/dev/null || echo "zatiaľ nič (spusti ./live.sh count)"
    ;;
  start)
    shift
    if running; then echo "už beží (pid $(cat "$PIDFILE"))"; echo "VLC: $(url)"; exit 0; fi
    [ -f "$CAM_CONF" ] || { echo "chýba $CAM_CONF (CAM_IP, CAM_USER, CAM_PASS)"; exit 1; }
    source "$CAM_CONF"
    cargo build --release --bin object_detect_live 2>&1 | grep -E "^(error|warning)" -A6
    [ -x "$BIN" ] || { echo "build zlyhal"; exit 1; }
    LIVE_INPUT="rtsp://${CAM_USER}:${CAM_PASS}@${CAM_IP}:554/${STREAM}" \
      nohup "$BIN" --port "$PORT" --mount "$MOUNT" "$@" > "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    # počkáme, kým sa server rozbehne (alebo spadne)
    for _ in $(seq 1 20); do
      sleep 1
      if ! running; then echo "spadol pri štarte:"; grep -v -E "objc|GLib|NSApplication" "$LOG" | tail -5; rm -f "$PIDFILE"; exit 1; fi
      grep -q "RTSP server beží" "$LOG" && { echo "beží (pid $(cat "$PIDFILE"))"; echo "VLC: Médiá -> Otvoriť sieťový stream -> $(url)"; exit 0; }
    done
    echo "štartuje sa dlho, pozri ./live.sh logs"
    ;;
  stop)
    if running; then kill "$(cat "$PIDFILE")"; rm -f "$PIDFILE"; echo "zastavené"; else echo "nebeží"; rm -f "$PIDFILE"; fi
    ;;
  status)
    if running; then echo "beží (pid $(cat "$PIDFILE"))"; echo "VLC: $(url)"; else echo "nebeží"; fi
    ;;
  logs)
    tail -f "$LOG" | grep --line-buffered -v -E "objc|GLib|NSApplication"
    ;;
  *)
    echo "použitie: $0 count | counts | start [prepínače] | stop | status | logs"
    ;;
esac
