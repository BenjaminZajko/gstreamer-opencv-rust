"""Výber rozmanitých snímok na tréning z pásikov ROI (dataset/raw_band, 3840x1080, 1 snímka / 3 s).

Každý pásik sa rozdelí na dva diely 2700x1080 – presne ako ich dostáva model v živom režime
(live_count::tiles). Prednosť majú diely s pohybom (rozdiel oproti predchádzajúcej snímke
z toho istého videa); takmer rovnaké diely (len zaparkované autá) sa berú len občas.

  .venv/bin/python tools/train/select_frames.py [počet=500]
Výstup: dataset/images/<video>_<snímka>_t<0|1>.jpg (ak už nejaké sú, doplní ďalších `počet`)
"""
import os, random, sys, re
from collections import defaultdict
import cv2, numpy as np

SRC, DST = "dataset/raw_band", "dataset/images"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
TILES = [(0, 2700), (1140, 3840)]  # live_count::tiles pre šírku 3840, výšku 1080
random.seed(7)
os.makedirs(DST, exist_ok=True)

videos = defaultdict(list)
for f in sorted(os.listdir(SRC)):
    m = re.match(r"(.*)_(\d{4})\.jpg$", f)
    if m:
        videos[m.group(1)].append(f)

cands = []  # (skóre pohybu, video, súbor, diel)
for v, files in videos.items():
    prev = None
    for f in files:
        img = cv2.imread(os.path.join(SRC, f), cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(img, (384, 108), interpolation=cv2.INTER_AREA).astype(np.float32)
        for t, (x0, x1) in enumerate(TILES):
            a, b = x0 // 10, x1 // 10
            score = 0.0 if prev is None else float(np.mean(np.abs(small[:, a:b] - prev[:, a:b]) > 18))
            cands.append((score, v, f, t))
        prev = small

# už vybrané diely sa preskočia (doplnenie datasetu)
have = set(os.listdir(DST))
cands = [c for c in cands if f"{c[2][:-4]}_t{c[3]}.jpg" not in have]
moving = [c for c in cands if c[0] > 0.004]
still = [c for c in cands if c[0] <= 0.004]
print(f"videí {len(videos)}, dielov {len(cands)}, s pohybom {len(moving)}")
# rovnomerne cez videá: z každého videa najviac pohyblivých, potom náhodne pokoj
per_v = defaultdict(list)
for c in sorted(moving, reverse=True):
    per_v[c[1]].append(c)
pick, k = [], 0
while len(pick) < int(N * 0.8) and any(per_v.values()):
    for v in list(per_v):
        if per_v[v] and len(pick) < int(N * 0.8):
            pick.append(per_v[v].pop(0))
random.shuffle(still)
pick += still[: N - len(pick)]
for _, v, f, t in pick:
    img = cv2.imread(os.path.join(SRC, f))
    x0, x1 = TILES[t]
    cv2.imwrite(os.path.join(DST, f"{f[:-4]}_t{t}.jpg"), img[:, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"vybraných {len(pick)} -> {DST}")
