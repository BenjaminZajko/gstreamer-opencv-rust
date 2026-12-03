"""Pripraví dataset pre Ultralytics: dataset/yolo_<názov>/{train,val}/{images,labels} + data.yaml.

Rozdelenie podľa videí (celé videá do validácie), aby sa model nehodnotil na takmer rovnakých
snímkach, aké videl pri tréningu. Triedy ostávajú COCO (80 mien) – doladený model má rovnaký
výstup [1, 84, 8400] ako pôvodný yolo11s a v Ruste sa dá použiť bez zmeny.

  .venv/bin/python tools/train/prepare_dataset.py <názov> [--labels teacher|ok|ok_else_teacher]
"""
import argparse, hashlib, os, re, shutil

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"]

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--labels", default="ok_else_teacher", choices=["teacher", "ok", "ok_else_teacher"])
a = ap.parse_args()

root = os.path.abspath(f"dataset/yolo_{a.name}")
shutil.rmtree(root, ignore_errors=True)
video = lambda f: re.sub(r"_\d{4}_t\d\.jpg$", "", f)
is_val = lambda f: int(hashlib.md5(video(f).encode()).hexdigest(), 16) % 5 == 0  # ~20 % videí
n = {"train": 0, "val": 0}
for f in sorted(os.listdir("dataset/images")):
    if not f.endswith(".jpg"):
        continue
    ok = f"dataset/labels_ok/{f[:-4]}.txt"
    teacher = f"dataset/labels/{f[:-4]}.txt"
    if a.labels == "teacher":
        lab = teacher
    elif a.labels == "ok":
        lab = ok if os.path.exists(ok) else None
    else:
        lab = ok if os.path.exists(ok) else teacher
    if lab is None:
        continue
    split = "val" if is_val(f) else "train"
    for d in ("images", "labels"):
        os.makedirs(f"{root}/{split}/{d}", exist_ok=True)
    os.symlink(os.path.abspath(f"dataset/images/{f}"), f"{root}/{split}/images/{f}")
    shutil.copy(lab, f"{root}/{split}/labels/{f[:-4]}.txt")
    n[split] += 1
with open(f"{root}/data.yaml", "w") as y:
    y.write(f"path: {root}\ntrain: train/images\nval: val/images\nnames:\n")
    for i, c in enumerate(COCO):
        y.write(f"  {i}: {c}\n")
print(f"{root}: train {n['train']}, val {n['val']} (popisy: {a.labels})")
