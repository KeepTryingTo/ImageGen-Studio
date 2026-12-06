# -*- coding: utf-8 -*-
"""单张 / 文件夹图像可视化，支持结果保存与下载。"""
import io
from pathlib import Path

from PIL import Image

from app.services.builtin_registry import get_spec, load_dataset
from app.services.datasets import resolve_dataset_path
from app.services.visual_io import save_images
from config import IMAGE_EXTS

MAX_FOLDER_IMAGES = 5


def _data_uri(im, max_side=2048):
    im = im.convert("RGB")
    if max_side and max(im.size) > int(max_side):
        im = im.copy()
        im.thumbnail((int(max_side), int(max_side)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    import base64
    return "data:image/png;base64," + base64.b64encode(
        buf.getvalue()).decode("ascii")


def _from_file(path, max_side=2048):
    with Image.open(path) as im:
        return _data_uri(im, max_side)


def _from_b64(b64, max_side=2048):
    import base64
    raw = str(b64 or "").split(",", 1)[-1]
    with Image.open(io.BytesIO(base64.b64decode(raw))) as im:
        return _data_uri(im, max_side)


def _builtin_images(name, n):
    spec = get_spec(name)
    if not spec:
        raise ValueError(f"未知内置数据集: {name}")
    try:
        ds = load_dataset(name, None, download=False)
    except Exception as e:
        raise RuntimeError(
            f"{spec['label']} 尚未下载或文件损坏，请先在训练页使用该数据集: {e}")
    out = []
    for i in range(min(int(n), len(ds))):
        try:
            img, label = ds[i]
            out.append({
                "name": f"{name}_{i + 1:02d}.png",
                "path": f"{name}/train/{i:05d}",
                "label": int(label),
                "b64": _data_uri(img),
            })
        except Exception:
            continue
    return out


def _folder_images(root, n):
    root = Path(root)
    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    out = []
    for p in files[:int(n)]:
        try:
            out.append({
                "name": p.name,
                "path": str(p) if root.is_file() else
                str(p.relative_to(root)).replace("\\", "/"),
                "b64": _from_file(p),
            })
        except Exception:
            continue
    return out


def visualize(mode="folder", path="", image_b64=None, n=MAX_FOLDER_IMAGES,
              save=False, output_dir=None):
    mode = "single" if str(mode).lower() == "single" else "folder"
    if mode == "single":
        if not image_b64:
            raise ValueError("请选择单张图像")
        images = [{"name": "single.png", "path": "single.png",
                   "b64": _from_b64(image_b64)}]
    else:
        raw = str(path or "").strip()
        if not raw:
            raise ValueError("请选择文件夹或填写服务器目录")
        if raw.startswith("builtin:"):
            images = _builtin_images(raw.split(":", 1)[1],
                                     min(MAX_FOLDER_IMAGES, max(1, int(n))))
        else:
            root = resolve_dataset_path(raw)
            images = _folder_images(
                root, min(MAX_FOLDER_IMAGES, max(1, int(n))))
        if not images:
            raise ValueError("文件夹中没有可读取的图片")
    saved_dir = None
    if save:
        saved_dir, _ = save_images(
            images, output_dir=output_dir, prefix="visualizations")
    return {"ok": True, "mode": mode, "count": len(images),
            "images": images, "saved_dir": saved_dir}
