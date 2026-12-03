"""Automatické označenie snímok modelom-učiteľom (YOLO11x vo vysokom rozlíšení).

Pre každý obrázok v dataset/images vznikne dataset/labels/<meno>.txt vo formáte YOLO
(trieda cx cy w h, relatívne 0–1, triedy COCO: 0 človek, 1 bicykel, 2 auto, 3 motorka, 5 autobus,
7 nákladné) a dataset/teacher.json s istotou každého rámčeka (stránka na opravy ukazuje najprv
snímky, kde si učiteľ nie je istý).

  .venv/bin/python tools/train/auto_label.py
"""
import json, os
from ultralytics import YOLO

IMG, LAB = "dataset/images", "dataset/labels"
CLASSES = [0, 1, 2, 3, 5, 7]
os.makedirs(LAB, exist_ok=True)
model = YOLO("models/train/yolo11x.pt")
# len snímky bez návrhu (doplnenie); staré návrhy ostanú
meta = json.load(open("dataset/teacher.json")) if os.path.exists("dataset/teacher.json") else {}
files = sorted(f for f in os.listdir(IMG) if f.endswith(".jpg") and f not in meta)
for i in range(0, len(files), 8):
    batch = [os.path.join(IMG, f) for f in files[i : i + 8]]
    for f, r in zip(files[i : i + 8], model.predict(batch, imgsz=1920, conf=0.2, classes=CLASSES, device="mps", verbose=False)):
        boxes = []
        with open(os.path.join(LAB, f[:-4] + ".txt"), "w") as out:
            for (cx, cy, w, h), c, p in zip(r.boxes.xywhn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                out.write(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                boxes.append(round(p, 3))
        meta[f] = boxes
    print(f"{min(i + 8, len(files))}/{len(files)}", flush=True)
json.dump(meta, open("dataset/teacher.json", "w"))
n = sum(len(b) for b in meta.values())
print(f"hotovo: {len(files)} snímok, {n} rámčekov, neistých (<0,5): {sum(1 for b in meta.values() for p in b if p < 0.5)}")
