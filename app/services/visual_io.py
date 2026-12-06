# -*- coding: utf-8 -*-
"""Shared helpers for visualization / inference image saving and zip download."""
import base64
import io
import re
import zipfile
from datetime import datetime
from pathlib import Path

from config import BASE_DIR, RESULTS_DIR


def decode_data_uri(value):
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("缺少图像数据")
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[-1]
    try:
        data = base64.b64decode(raw, validate=False)
    except Exception as e:
        raise ValueError(f"图像 base64 解码失败: {e}")
    if not data:
        raise ValueError("图像数据为空")
    return data


def encode_data_uri(data, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _safe_stem(name, fallback="image"):
    stem = Path(str(name or "")).stem
    stem = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("._")
    return stem or fallback


def resolve_output_dir(raw, prefix="visualizations"):
    raw = str(raw or "").strip()
    if raw:
        out = Path(raw).expanduser()
        if not out.is_absolute():
            out = BASE_DIR / out
        out = out.resolve()
        if out.exists() and not out.is_dir():
            raise ValueError(f"保存路径不是目录: {out}")
        out.mkdir(parents=True, exist_ok=True)
        return out
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = RESULTS_DIR / prefix
    candidate, i = base / stamp, 1
    while candidate.exists():
        candidate = base / f"{stamp}_{i}"
        i += 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def save_images(items, output_dir=None, prefix="visualizations"):
    out = resolve_output_dir(output_dir, prefix)
    saved = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            item = {"b64": item}
        data = decode_data_uri(item.get("b64") or "")
        stem = _safe_stem(item.get("name"), f"image_{i + 1:02d}")
        path = out / f"{i + 1:03d}_{stem}.png"
        path.write_bytes(data)
        item["saved"] = str(path)
        saved.append(str(path))
    return str(out), saved


def zip_images(items):
    items = list(items or [])
    if not items:
        raise ValueError("没有可打包的图像")
    if len(items) > 100:
        raise ValueError("单次最多打包 100 张图像")
    buf = io.BytesIO()
    used = set()
    total = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                item = {"b64": item}
            data = decode_data_uri(item.get("b64") or "")
            total += len(data)
            if total > 100 * 1024 * 1024:
                raise ValueError("图像总大小超过 100 MB")
            stem = _safe_stem(item.get("name"), f"image_{i + 1:02d}")
            name = f"{i + 1:03d}_{stem}.png"
            if name in used:
                name = f"{i + 1:03d}_{stem}_{i}.png"
            used.add(name)
            zf.writestr(name, data)
    return buf.getvalue()
