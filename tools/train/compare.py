"""Porovnanie modelov na validačných snímkach s ručne opravenými rámčekmi (dataset/yolo_clovek/val).

  .venv/bin/python tools/train/compare.py názov=cesta.pt [...]
"""
import sys
from ultralytics import YOLO

for arg in sys.argv[1:]:
    name, w = arg.split("=", 1)
    imgsz = 1920 if "yolo11x" in w else 640
    m = YOLO(w).val(data="dataset/yolo_clovek/data.yaml", imgsz=imgsz, device="mps", verbose=False, plots=False,
                    project="runs/compare", name=name, exist_ok=True, classes=[0, 1, 2, 3, 5, 7])
    print(f"{name:28s} presnosť {m.box.mp:.2f}  nájde {m.box.mr:.2f}  mAP50 {m.box.map50:.3f}  mAP50-95 {m.box.map:.3f}", flush=True)
