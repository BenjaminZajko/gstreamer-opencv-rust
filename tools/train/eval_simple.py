"""Jednoduché a zrozumiteľné porovnanie modelov na validačných snímkach s ručnými rámčekmi:
koľko áut / ľudí model našiel, koľko prehliadol a koľko falošných rámčekov pridal.

Vozidlá (auto, autobus, nákladné, motorka) sa berú ako jedna skupina – zámena auto/dodávka nie je chyba
pre sledovanie. Zhoda = prekrytie IoU >= 0,5. Istota modelu >= 0,3 (ako v živom režime).

  .venv/bin/python tools/train/eval_simple.py názov=model.pt|model.onnx [...] [--images out_dir]
Pri --images uloží pre každú snímku obrázok: zelená = našiel, červená = prehliadol, žltá = falošný.
"""
import os, sys
import cv2, numpy as np

VAL = "dataset/yolo_clovek/val"
GROUP = {0: "človek", 1: "bicykel", 2: "vozidlo", 3: "vozidlo", 5: "vozidlo", 7: "vozidlo"}
CONF, IOU = 0.3, 0.5


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def nms(boxes, thr=0.5):
    boxes = sorted(boxes, key=lambda b: -b[5])
    keep = []
    for b in boxes:
        if all(GROUP[k[4]] != GROUP[b[4]] or iou(k, b) < thr for k in keep):
            keep.append(b)
    return keep


class Yolox:
    """YOLOX-s cez OpenCV DNN (rovnako ako v Ruste: BGR 0–255, letterbox vľavo hore, dekódovanie mriežky)."""

    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(path)
        grids, strides = [], []
        for s in (8, 16, 32):
            n = 640 // s
            gy, gx = np.mgrid[0:n, 0:n]
            grids.append(np.stack([gx.ravel(), gy.ravel()], 1))
            strides.append(np.full(n * n, s))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)[:, None]

    def __call__(self, img):
        h, w = img.shape[:2]
        r = min(640 / w, 640 / h)
        pad = np.full((640, 640, 3), 114, np.uint8)
        pad[: int(h * r), : int(w * r)] = cv2.resize(img, (int(w * r), int(h * r)))
        self.net.setInput(cv2.dnn.blobFromImage(pad, 1.0, (640, 640), swapRB=False))
        o = self.net.forward()[0]
        xy = (o[:, :2] + self.grid) * self.stride
        wh = np.exp(o[:, 2:4]) * self.stride
        cls = o[:, 5:].argmax(1)
        sc = o[:, 4] * o[np.arange(len(o)), 5 + cls]
        out = []
        for i in np.where(sc >= CONF)[0]:
            if cls[i] in GROUP:
                cx, cy, bw, bh = *xy[i], *wh[i]
                out.append([(cx - bw / 2) / r, (cy - bh / 2) / r, (cx + bw / 2) / r, (cy + bh / 2) / r, int(cls[i]), float(sc[i])])
        return nms(out)


class Ultra:
    def __init__(self, path, imgsz=640):
        from ultralytics import YOLO
        self.m, self.imgsz = YOLO(path), imgsz

    def __call__(self, img):
        r = self.m.predict(img, imgsz=self.imgsz, conf=CONF, classes=list(GROUP), device="mps", verbose=False)[0]
        return nms([[*b, int(c), float(p)] for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())])


def truth(name, w, h):
    out = []
    for line in open(os.path.join(VAL, "labels", name[:-4] + ".txt")):
        c, cx, cy, bw, bh = line.split()
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, int(c)])
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    img_dir = sys.argv[sys.argv.index("--images") + 1] if "--images" in sys.argv else None
    if img_dir:
        args = [a for a in args if a != img_dir]
    files = sorted(f for f in os.listdir(os.path.join(VAL, "images")) if f.endswith(".jpg"))
    print(f"validačných snímok {len(files)}")
    for arg in args:
        name, path = arg.split("=", 1)
        model = Yolox(path) if path.endswith(".onnx") else Ultra(path, 1920 if "yolo11x" in path else 640)
        stat = {}
        for f in files:
            img = cv2.imread(os.path.join(VAL, "images", f))
            gt, pr = truth(f, img.shape[1], img.shape[0]), model(img)
            used = set()
            vis = img.copy() if img_dir else None
            for g in gt:
                grp = GROUP.get(g[4], "iné")
                s = stat.setdefault(grp, [0, 0, 0])  # našiel, prehliadol, falošné
                best = max(((iou(g, p), j) for j, p in enumerate(pr) if j not in used and GROUP[p[4]] == grp), default=(0, -1))
                if best[0] >= IOU:
                    used.add(best[1]); s[0] += 1; col = (60, 220, 60)
                else:
                    s[1] += 1; col = (40, 40, 255)
                if img_dir:
                    cv2.rectangle(vis, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), col, 5)
            for j, p in enumerate(pr):
                if j not in used:
                    stat.setdefault(GROUP[p[4]], [0, 0, 0])[2] += 1
                    if img_dir:
                        cv2.rectangle(vis, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 220, 255), 5)
            if img_dir:
                os.makedirs(os.path.join(img_dir, name), exist_ok=True)
                cv2.imwrite(os.path.join(img_dir, name, f), cv2.resize(vis, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
        parts = []
        for grp in ("vozidlo", "človek"):
            a, b, c = stat.get(grp, [0, 0, 0])
            parts.append(f"{grp}: našiel {a}/{a + b} ({100 * a / max(a + b, 1):.0f} %), falošných {c}")
        print(f"{name:22s} " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
