# -*- coding: utf-8 -*-
"""图像生成数据集格式检测与统一格式说明

推荐统一结构（自定义数据集应遵循）：

无条件生成：
    dataset/
      images/                 # 任意层级图片
        xxx.png

有条件生成（二选一）：
    dataset/
      images/
        classA/*.png
        classB/*.png
    或
    dataset/
      images/*.png
      labels.csv              # filename,label

图像翻译 / 超分：
    paired/cycle:  A/  B/（或 trainA/ trainB/）
    sr:            HR/  可选 LR/
"""
from pathlib import Path

from PIL import Image

from app.services.datasets import _image_files


def _read_meta(root):
    import json
    try:
        return json.loads((root / "meta.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _first_image(root):
    files = _image_files(root)
    return files[0] if files else None


def _image_shape(path):
    try:
        with Image.open(path) as im:
            ch = 1 if im.mode in ("L", "1", "I;16") else 3
            return ch, int(im.size[0]), int(im.size[1])
    except Exception:
        return 0, 0, 0


def _labels_csv(root, base):
    for p in (root / "labels.csv", base / "labels.csv"):
        if p.is_file():
            return p
    return None


def _class_dirs(base):
    if not base.is_dir():
        return []
    out = []
    for p in sorted(base.iterdir()):
        if p.is_dir() and _image_files(p):
            out.append(p)
    return out


def _spec(task):
    if task == "conditional":
        return {
            "required": ["images/<class_name>/*.png",
                         "或 images/*.png + labels.csv(filename,label)"],
            "note": "类别子目录名会作为类别名；labels.csv 的 label 可为类别名或序号。",
        }
    if task == "unconditional":
        return {
            "required": ["images/**/*.png"],
            "note": "所有图片递归读取；不需要标签，文件名任意。",
        }
    if task == "cycle":
        return {
            "required": ["A/*.png", "B/*.png（或 trainA/trainB）"],
            "note": "两个无配对域；A→B、B→A 双向转换。",
        }
    if task == "paired":
        return {
            "required": ["A/*.png + B/*.png", "或 单张左右/上下拼接图"],
            "note": "A 为输入、B 为目标，文件名按顺序配对。",
        }
    if task == "sr":
        return {
            "required": ["HR/*.png", "可选 LR/*.png"],
            "note": "只有 HR 时训练会在线下采样生成 LR；尺寸自动对齐到 scale 倍数。",
        }
    return {"required": [], "note": ""}


def analyze_dataset(root):
    root = Path(root).resolve()
    base = root / "images" if (root / "images").is_dir() else root
    meta = _read_meta(root)
    labels_csv = _labels_csv(root, base)
    class_dirs = _class_dirs(base)
    all_images = _image_files(root)
    ch, w, h = _image_shape(_first_image(base) or _first_image(root))

    task = str(meta.get("task") or "").lower()
    if task in ("cgan",):
        task = "conditional"
    if not task:
        if (root / "HR").is_dir() or (root / "hr").is_dir():
            task = "sr"
        elif (root / "A").is_dir() and (root / "B").is_dir() or \
                ((root / "trainA").is_dir() and (root / "trainB").is_dir()):
            task = "cycle"
        elif labels_csv or class_dirs:
            task = "conditional"
        else:
            task = "unconditional"

    classes = []
    if task == "conditional":
        if labels_csv:
            import csv
            try:
                with open(labels_csv, newline="", encoding="utf-8-sig") as f:
                    rows = [r for r in csv.reader(f) if len(r) >= 2]
                if rows and rows[0][0].strip().lower() in (
                        "filename", "file", "path", "image", "img"):
                    rows = rows[1:]
                classes = sorted({r[1].strip() for r in rows if r[1].strip()})
            except Exception:
                classes = []
        elif class_dirs:
            classes = [p.name for p in class_dirs]

    if task == "conditional":
        unified = bool(labels_csv or (base == root / "images" and class_dirs))
        if not classes and class_dirs:
            classes = [p.name for p in class_dirs]
    elif task == "unconditional":
        unified = (root / "images").is_dir()
    elif task in ("cycle", "paired"):
        unified = ((root / "A").is_dir() and (root / "B").is_dir()) or \
            ((root / "trainA").is_dir() and (root / "trainB").is_dir())
    elif task == "sr":
        unified = (root / "HR").is_dir() or (root / "hr").is_dir()
    else:
        unified = False

    spec = _spec(task)
    notes = []
    if task == "unconditional" and not unified:
        notes.append("图片未放在 images/ 下；框架会递归读取，但建议改为 images/ 统一结构。")
    if task == "conditional" and not unified:
        notes.append("条件数据集建议使用 images/<类别>/ 或 images + labels.csv。")
    if task == "conditional" and len(classes) <= 1:
        notes.append("检测到的类别数 ≤ 1，条件 GAN 将退化为单类别。")
    if task in ("cycle", "paired") and not unified:
        notes.append("请使用 A/B（或 trainA/trainB）目录；Pix2Pix 也支持上下/左右拼接图。")
    if task == "sr" and not unified:
        notes.append("请将高分辨率图片放在 HR/ 目录（或直接给 HR 图片目录）。")

    return {
        "root": str(root),
        "task": task,
        "layout": ("images" if (root / "images").is_dir()
                   else "root" if base == root else str(base.name)),
        "unified": unified,
        "num_images": len(all_images),
        "num_classes": len(classes) if task == "conditional" else 0,
        "classes": classes,
        "channels": ch,
        "image_size": [w, h],
        "labels_csv": str(labels_csv) if labels_csv else "",
        "class_dirs": [p.name for p in class_dirs][:50],
        "meta": meta,
        "expected": spec,
        "notes": notes,
    }

