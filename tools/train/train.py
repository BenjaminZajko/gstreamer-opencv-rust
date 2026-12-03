"""Doladenie YOLO11s na snímky z našej ulice (GPU Macu, MPS).

  .venv/bin/python tools/train/train.py <názov datasetu> [epochy=60]
Výsledok: runs/<názov>/weights/best.pt (+ grafy a metriky v runs/<názov>/)
"""
import sys
from ultralytics import YOLO

name = sys.argv[1]
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 60
model = YOLO("models/train/yolo11s.pt")
model.train(
    data=f"dataset/yolo_{name}/data.yaml", epochs=epochs, imgsz=640, batch=16, device="mps", workers=4,
    project="runs", name=name, exist_ok=True, seed=1, patience=25,
    lr0=0.002, cos_lr=True, warmup_epochs=2,  # doladenie: menší krok, nech nezabudne, čo vie
    hsv_v=0.5, fliplr=0.5, mosaic=1.0, close_mosaic=10, plots=True, verbose=False,
)
