"""A/B test na videu: starý model (YOLOX-s) a nový (náš) na tých istých snímkach.

Pásik ROI (y 24–74 %) sa rozdelí na dva diely 2700x1080 ako v živom režime, oba modely bežia na
oboch dieloch. Výstup: video (hore starý, dole nový, 3 snímky/s) a počty nájdených vozidiel a ľudí.

  .venv/bin/python tools/train/ab_video.py <video.mp4> <výstup.mp4> [stary.onnx] [novy.pt]
"""
import sys, os
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from eval_simple import Yolox, Ultra, GROUP, nms

src, out = sys.argv[1], sys.argv[2]
old = Yolox(sys.argv[3] if len(sys.argv) > 3 else "models/yolox_s.onnx")
new = Ultra(sys.argv[4] if len(sys.argv) > 4 else "runs/detect/runs/clovek/weights/best.pt")
TILES = [(0, 2700), (1140, 3840)]
COL = {"vozidlo": (60, 220, 60), "človek": (255, 200, 60), "bicykel": (0, 200, 255)}
cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS) or 15
step = max(1, round(fps / 3))
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), 3, (1920, 1080))
stats = {"stary": {"vozidlo": 0, "človek": 0}, "novy": {"vozidlo": 0, "človek": 0}}
more = {"novy": 0, "stary": 0}
n = k = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    k += 1
    if k % step:
        continue
    band = fr[518:1598]
    panels, cnt = [], {}
    for name, model in (("stary", old), ("novy", new)):
        dets = []
        for x0, x1 in TILES:
            for d in model(np.ascontiguousarray(band[:, x0:x1])):
                dets.append([d[0] + x0, d[1], d[2] + x0, d[3], d[4], d[5]])
        dets = nms(dets)
        vis = band.copy()
        c = {"vozidlo": 0, "človek": 0}
        for d in dets:
            g = GROUP[d[4]]
            c[g] = c.get(g, 0) + 1
            cv2.rectangle(vis, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), COL.get(g, (255, 255, 255)), 6)
        for g in ("vozidlo", "človek"):
            stats[name][g] += c[g]
        cnt[name] = c["vozidlo"] + c["človek"]
        label = ("STARY (YOLOX-s)" if name == "stary" else "NOVY (nas model)") + f"   vozidla {c['vozidlo']}  ludia {c['človek']}"
        vis = cv2.resize(vis, (1920, 540))
        cv2.putText(vis, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 8)
        cv2.putText(vis, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        panels.append(vis)
    if cnt["novy"] > cnt["stary"]:
        more["novy"] += 1
    elif cnt["stary"] > cnt["novy"]:
        more["stary"] += 1
    vw.write(np.vstack(panels))
    n += 1
    if n % 100 == 0:
        print(f"{n} snímok", flush=True)
vw.release()
print(f"snímok {n} (3/s)")
for name in ("stary", "novy"):
    s = stats[name]
    print(f"{name}: vozidiel spolu {s['vozidlo']} (priemer {s['vozidlo'] / max(n, 1):.2f}/snímku), ľudí {s['človek']} ({s['človek'] / max(n, 1):.2f}/snímku)")
print(f"snímok, kde nový našiel viac: {more['novy']}, kde starý viac: {more['stary']}")
