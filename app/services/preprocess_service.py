# -*- coding: utf-8 -*-
"""数据读取预处理：目录浏览、缩略图预览、格式/尺寸/通道转换、
成对数据拆分、超分 HR/LR 构建、训练/验证集划分"""
import base64
import io
import re
from pathlib import Path

from PIL import Image

from app.services.datasets import resolve_dataset_path
from config import IMAGE_EXTS, UPLOAD_DATASET_DIR


def _safe_name(name):
    s = re.sub(r"[^\w\-]+", "_", str(name or "")).strip("_")
    return s or "preprocessed"


def unique_output_dir(name):
    base = UPLOAD_DATASET_DIR / _safe_name(name)
    i = 1
    while True:
        dest = UPLOAD_DATASET_DIR / (base.name if i == 1
                                     else f"{base.name}_{i - 1}")
        try:
            dest.mkdir(parents=True)
            return dest
        except FileExistsError:
            i += 1


def _images(root):
    root = Path(root)
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def dataset_tree(root, rel=""):
    root = Path(root).resolve()
    rel = (rel or "").replace("\\", "/").strip("/")
    target = (root / rel).resolve() if rel else root
    if target != root and root not in target.parents:
        raise ValueError("非法路径")
    if not target.exists():
        raise FileNotFoundError(f"路径不存在: {rel}")
    if target.is_file():
        return {"type": "file", "path": rel, "entries": []}
    children = sorted(target.iterdir(),
                      key=lambda p: (not p.is_dir(), p.name.lower()))
    entries = []
    for p in children[:3000]:
        entries.append({
            "name": p.name,
            "path": str(p.relative_to(root)).replace("\\", "/"),
            "type": "dir" if p.is_dir() else "file",
            "size": 0 if p.is_dir() else p.stat().st_size,
            "ext": "" if p.is_dir() else p.suffix.lower(),
        })
    return {"type": "dir", "path": rel, "total": len(children),
            "entries": entries}


def preview_gallery(root, n=24, size=140):
    out = []
    for p in _images(root)[:int(n)]:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((size, size))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
            out.append({
                "name": p.name,
                "path": str(p.relative_to(Path(root))).replace("\\", "/"),
                "b64": "data:image/png;base64," + base64.b64encode(
                    buf.getvalue()).decode("ascii")})
        except Exception:
            continue
    return out


def _save_image(im, dest, fmt, fallback=""):
    dest.parent.mkdir(parents=True, exist_ok=True)
    ext = (fmt or fallback or "png").lower().lstrip(".")
    if ext in ("jpg", "jpeg"):
        ext = "jpg"
    dest = dest.with_suffix("." + ext)
    if ext == "png":
        im.save(dest, format="PNG")
    elif ext in ("jpg", "jpeg"):
        im.convert("RGB").save(dest, format="JPEG", quality=95)
    else:
        im.save(dest)
    return dest


def run_preprocess(task, params):
    src = resolve_dataset_path(params.get("source"))
    out = unique_output_dir(params.get("name") or (Path(src).name + "_prep"))
    files = _images(src)
    if not files:
        raise ValueError("源目录中没有图片")
    resize = int(params.get("resize") or 0)
    gray = bool(params.get("grayscale"))
    fmt = str(params.get("format") or "").lower()
    split_paired = bool(params.get("split_paired"))
    make_sr = bool(params.get("make_sr"))
    sr_scale = max(2, int(params.get("sr_scale") or 4))
    split_val = float(params.get("split_val") or 0.0)
    task.log(f"源数据 {src} | {len(files)} 张 → {out}")

    def prep(im):
        if gray:
            im = im.convert("L")
        if resize:
            im = im.resize((resize, resize), Image.BICUBIC)
        return im

    counts = {"total": len(files)}
    if split_paired:
        a_dir, b_dir = out / "A", out / "B"
        for i, p in enumerate(files):
            with Image.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
                if w >= h:
                    a = im.crop((0, 0, w // 2, h))
                    b = im.crop((w // 2, 0, w, h))
                else:
                    a = im.crop((0, 0, w, h // 2))
                    b = im.crop((0, h // 2, w, h))
                # 先拆分再统一尺寸/灰度，避免把 2:1 成对图先缩成方形导致半图变小
                a, b = prep(a), prep(b)
                stem = p.stem[:60]
                _save_image(a, a_dir / f"{i:05d}_{stem}", fmt,
                            p.suffix.lstrip("."))
                _save_image(b, b_dir / f"{i:05d}_{stem}", fmt,
                            p.suffix.lstrip("."))
            if i % 20 == 0:
                task.log(f"拆分进度 {i + 1}/{len(files)}")
        counts.update({"A": len(list(a_dir.iterdir())),
                       "B": len(list(b_dir.iterdir()))})
    elif make_sr:
        hr_dir, lr_dir = out / "HR", out / "LR"
        for i, p in enumerate(files):
            with Image.open(p) as im:
                im = im.convert("RGB")
                if resize:
                    im = im.resize((resize, resize), Image.BICUBIC)
                w, h = im.size
                lr = im.resize((max(4, w // sr_scale), max(4, h // sr_scale)),
                               Image.BICUBIC)
                stem = p.stem[:60]
                _save_image(im, hr_dir / f"{i:05d}_{stem}", fmt,
                            p.suffix.lstrip("."))
                _save_image(lr, lr_dir / f"{i:05d}_{stem}", fmt,
                            p.suffix.lstrip("."))
            if i % 20 == 0:
                task.log(f"超分对生成进度 {i + 1}/{len(files)}")
        counts.update({"HR": len(list(hr_dir.iterdir())),
                       "LR": len(list(lr_dir.iterdir())),
                       "scale": sr_scale})
    else:
        val_count = int(len(files) * split_val)
        for i, p in enumerate(files):
            with Image.open(p) as im:
                im = prep(im)
                if split_val > 0:
                    sub = "val" if i < val_count else "train"
                    dest = out / sub / p.relative_to(src)
                else:
                    dest = out / p.relative_to(src)
                _save_image(im, dest, fmt)
            if i % 50 == 0:
                task.log(f"处理进度 {i + 1}/{len(files)}")
        counts["converted"] = len(files)
        if split_val > 0:
            counts["train"] = len(files) - val_count
            counts["val"] = val_count

    counts["output"] = str(out)
    task.result = {"ok": True, "output": str(out), "name": out.name,
                   "counts": counts}
    task.log("预处理完成: " + str(counts))
    return task.result
