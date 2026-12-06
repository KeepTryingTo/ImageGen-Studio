# -*- coding: utf-8 -*-
"""内置常用图像生成数据集：状态、目录树、样本预览

覆盖 torchvision 中适合图像生成的常用训练集（MNIST 系列、CIFAR、SVHN、
STL-10、USPS、Flowers-102、Oxford Pets、Caltech-101、DTD）。
它们在 data/ 下以原始格式保存，由框架统一解码为图像 + 类别标签。
"""
import base64
import io

from config import DATA_DIR
from app.services.builtin_registry import SPECS, get_spec, load_dataset

KNOWN_CLASSES = {
    "mnist": [str(i) for i in range(10)],
    "qmnist": [str(i) for i in range(10)],
    "usps": [str(i) for i in range(10)],
    "svhn": [str(i) for i in range(10)],
    "emnist": [str(i) for i in range(47)],
    "kmnist": [str(i) for i in range(10)],
    "fashionmnist": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                     "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog",
                "frog", "horse", "ship", "truck"],
    "stl10": ["airplane", "bird", "car", "cat", "deer", "dog", "horse",
              "monkey", "ship", "truck"],
}


def builtin_names():
    return list(SPECS)


def builtin_root(name):
    spec = get_spec(name)
    if not spec:
        raise KeyError(f"未知内置数据集: {name}")
    return DATA_DIR / spec["folder"]


def _is_available(name, spec):
    root = DATA_DIR / spec["folder"]
    try:
        return root.is_dir() and any(p.is_file() for p in root.rglob("*"))
    except OSError:
        return False


def builtin_info(name):
    key = str(name).lower()
    spec = get_spec(key)
    if not spec:
        raise KeyError(f"未知内置数据集: {name}")
    available = _is_available(key, spec)
    return {
        "key": key,
        "name": key,
        "label": spec["label"],
        "builtin": True,
        "available": available,
        "downloaded": available,
        "root": str(builtin_root(key)),
        "channels": spec["channels"],
        "img_size": spec["img_size"],
        "num_classes": spec["num_classes"],
        "classes": KNOWN_CLASSES.get(key, []),
        "num_images": spec.get("num_images"),
        "format": "torchvision 原生格式（框架自动归一化）",
        "task": "conditional",
        "note": spec.get("note", ""),
    }


def list_builtins():
    return [builtin_info(k) for k in SPECS]


def _dataset(name):
    spec = get_spec(name)
    if not spec:
        raise KeyError(f"未知内置数据集: {name}")
    return load_dataset(name, None, download=False)


def builtin_preview(name, n=24, size=140):
    """解码前 N 张样本为 base64 缩略图（不落盘）"""
    spec = get_spec(name)
    if not spec:
        raise KeyError(f"未知内置数据集: {name}")
    out = []
    try:
        ds = _dataset(name)
    except Exception as e:
        raise RuntimeError(
            f"{spec['label']} 尚未下载或文件损坏，请先在训练页加载一次数据集：{e}")
    classes = list(getattr(ds, "classes", []) or KNOWN_CLASSES.get(
        str(name).lower(), []))
    for i in range(min(int(n), len(ds))):
        img, label = ds[i]
        try:
            img = img.convert("RGB")
            img.thumbnail((int(size), int(size)))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            label = int(label)
            out.append({
                "name": f"{i:05d}",
                "path": f"{name}/train/{i:05d}",
                "label": label,
                "class_name": (classes[label] if label < len(classes)
                               else str(label)),
                "b64": "data:image/png;base64," + base64.b64encode(
                    buf.getvalue()).decode("ascii"),
            })
        except Exception:
            continue
    return out
