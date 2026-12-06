# -*- coding: utf-8 -*-
"""数据集构建：内置数据集、图片文件夹、成对/无配对翻译、超分辨率

统一输出张量 [N, C, H, W]，像素范围 [-1, 1]。
不同算法族返回：
  - 无条件/自编码： (img, label)
  - 条件 GAN：      (img, label)    label 参与 G/D 前向
  - pix2pix：       (input, target)
  - cyclegan：      (img_a, img_b)  两个域无配对
  - srgan：         (lr, hr)
"""
import csv
import random
import re
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from app.services.builtin_registry import get_spec, load_dataset
from app.services.dataset_download import ensure_builtin_dataset
from config import DATA_DIR, IMAGE_EXTS, UPLOAD_DATASET_DIR


# ---------------------------------------------------------------------------
# 基础数据集
# ---------------------------------------------------------------------------
class FlatImageDataset(Dataset):
    """递归扫描目录中的图片（无需 ImageFolder 的类名子目录）"""

    def __init__(self, root, transform=None, exts=None):
        self.root = Path(root)
        self.transform = transform
        self.exts = set(exts or IMAGE_EXTS)
        self.files = sorted(
            p for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in self.exts)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with Image.open(self.files[idx]) as im:
            img = im.convert("RGB")
        return (self.transform(img) if self.transform else img), 0


class CSVImageDataset(Dataset):
    """labels.csv（filename,label）条件数据集"""

    def __init__(self, root, csv_path, transform=None):
        self.root = Path(root)
        self.base = self.root / "images" if (self.root / "images").is_dir() \
            else self.root
        self.transform = transform
        rows = []
        try:
            with open(csv_path, newline="", encoding="utf-8-sig") as f:
                rows = [r for r in csv.reader(f) if r]
        except OSError:
            rows = []
        if rows:
            first = [c.strip().lower() for c in rows[0]]
            if first[0] in ("filename", "file", "path", "image", "img") or \
                    (len(first) > 1 and
                     first[1] in ("label", "class", "target")):
                rows = rows[1:]
        labels = []
        valid = []
        for row in rows:
            if len(row) < 2:
                continue
            name, label = row[0].strip(), row[1].strip()
            p = None
            for cand in (self.root / name, self.base / name,
                         self.root / Path(name).name,
                         self.base / Path(name).name):
                if cand.is_file():
                    p = cand
                    break
            if p is None:
                continue
            valid.append((p, label))
            labels.append(label)
        classes = sorted(set(labels))
        numeric = all(l.isdigit() for l in labels)
        if numeric and classes:
            classes = [str(i) for i in range(max(int(l) for l in labels) + 1)]
        self.classes = classes
        idx = {c: i for i, c in enumerate(classes)}
        self.items = [(p, idx[label]) for p, label in valid]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return (self.transform(img) if self.transform else img), label


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize_text(text):
    return _TOKEN_RE.findall(str(text or "").lower())


def build_text_vocab(captions, max_size=10000):
    from collections import Counter
    counts = Counter()
    for text in captions:
        counts.update(tokenize_text(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counts.most_common(max(0, int(max_size) - 2)):
        vocab[word] = len(vocab)
    return vocab


def encode_text(text, vocab, max_words=32):
    """Text → (token ids, length) tensors for inference."""
    import torch as _torch
    unk = vocab.get("<unk>", 1)
    ids = [vocab.get(w, unk) for w in tokenize_text(text)][:int(max_words)]
    if not ids:
        ids = [unk]
    return (_torch.tensor([ids], dtype=_torch.long),
            _torch.tensor([len(ids)], dtype=_torch.long))


class TextImageDataset(Dataset):
    """Image + caption dataset: root/captions.csv(filename,text) + images."""

    def __init__(self, root, img_size=128, channels=3, augment=False,
                 max_words=32):
        self.root = Path(root)
        self.base = self.root / "images" if (self.root / "images").is_dir() \
            else self.root
        self.img_size = int(img_size)
        self.channels = int(channels)
        self.augment = bool(augment)
        cap = self._find_captions()
        if cap is None:
            raise ValueError(
                "文本数据集需要 captions.csv / captions.txt"
                "（两列：filename,text；或 filename<TAB>text）")
        rows = self._read_captions(cap)
        by_name = {p.name: p for p in _image_files(self.root)}
        self.items = []
        texts = []
        for name, text in rows:
            if not name or not str(text).strip():
                continue
            cands = [self.root / name, self.base / name,
                     self.root / Path(name).name, self.base / Path(name).name]
            path = next((p for p in cands if p.is_file()), None)
            if path is None:
                path = by_name.get(Path(name).name)
            if path is None:
                continue
            self.items.append((path, str(text).strip()))
            texts.append(str(text).strip())
        if not self.items:
            raise ValueError(
                "captions 未匹配到图片：filename 需与图片文件名一致")
        self.vocab = build_text_vocab(texts)
        if not max_words:
            longest = max(len(tokenize_text(t)) for t in texts)
            max_words = min(64, max(8, longest))
        self.max_words = int(max_words)
        self.tf = _build_transform(self.channels, self.img_size, 0,
                                   self.augment, self.augment)

    def _find_captions(self):
        for name in ("captions.csv", "captions.txt", "texts.csv",
                     "texts.txt"):
            for base in (self.root, self.root / "images"):
                p = base / name
                if p.is_file():
                    return p
        return None

    @staticmethod
    def _read_captions(path):
        rows = []
        path = Path(path)
        if path.suffix.lower() == ".csv":
            try:
                with open(path, newline="", encoding="utf-8-sig") as f:
                    for row in csv.reader(f):
                        if len(row) < 2:
                            continue
                        name, text = row[0].strip(), ",".join(row[1:]).strip()
                        if name.lower() in ("filename", "file", "image",
                                            "img", "path"):
                            continue
                        rows.append((name, text))
            except OSError:
                return []
            return rows
        try:
            lines = Path(path).read_text(
                encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = None
            for sep in ("\t", "|"):
                if sep in line:
                    parts = line.split(sep, 1)
                    break
            if parts is None:
                parts = line.split(",", 1) if "," in line else (line, "")
            if len(parts) == 2 and parts[1].strip():
                rows.append((parts[0].strip(), parts[1].strip()))
        return rows

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, text = self.items[idx]
        with Image.open(path) as im:
            img = im.convert("L" if self.channels == 1 else "RGB")
        ids = [self.vocab.get(w, self.vocab.get("<unk>", 1))
               for w in tokenize_text(text)][:self.max_words]
        if not ids:
            ids = [self.vocab.get("<unk>", 1)]
        return (self.tf(img), torch.tensor(ids, dtype=torch.long),
                len(ids))


def text_collate(batch):
    imgs, tokens, lengths = zip(*batch)
    max_len = max(1, max(t.numel() for t in tokens))
    padded = torch.zeros(len(tokens), max_len, dtype=torch.long)
    for i, t in enumerate(tokens):
        padded[i, :t.numel()] = t[:max_len]
    return (torch.stack(imgs, 0), padded,
            torch.tensor(lengths, dtype=torch.long))


def _folder_labeled_dataset(root, transform):
    """检测文件夹数据集的条件标签：labels.csv 或 class 子目录"""
    root = Path(root)
    base = root / "images" if (root / "images").is_dir() else root
    for csv_path in (root / "labels.csv", base / "labels.csv"):
        if csv_path.is_file():
            ds = CSVImageDataset(root, csv_path, transform)
            if len(ds) > 0:
                return ds, list(ds.classes)
    subs = [p for p in base.iterdir()
            if p.is_dir() and _image_files(p)] if base.is_dir() else []
    conditional_hint = False
    try:
        import json
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        conditional_hint = str(meta.get("task") or "").lower() in (
            "conditional", "cgan")
    except Exception:
        pass
    if subs and (len(subs) >= 2 or base != root or conditional_hint):
        try:
            ds = datasets.ImageFolder(root=str(base), transform=transform)
            if len(ds) > 0 and len(ds.classes) > 0:
                return ds, list(ds.classes)
        except Exception:
            pass
    return None, []


def _image_files(root):
    root = Path(root)
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _load_image(path, channels):
    with Image.open(path) as im:
        return im.convert("L" if int(channels) == 1 else "RGB")


def _open_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


class PairedDataset(Dataset):
    """pix2pix 成对数据：A/B 目录，或左右/上下拼接的单张图片"""

    def __init__(self, root, img_size, channels, augment=False):
        self.root = Path(root)
        self.img_size = int(img_size)
        self.channels = int(channels)
        self.augment = augment
        self.mode = "concat"
        self.files_a = self.files_b = []
        for a, b in (("A", "B"), ("input", "target"), ("trainA", "trainB"),
                     ("images", "labels")):
            pa, pb = self.root / a, self.root / b
            if pa.is_dir() and pb.is_dir():
                fa, fb = _image_files(pa), _image_files(pb)
                if fa and fb:
                    self.mode = "dirs"
                    self.files_a, self.files_b = fa, fb
                    break
        if self.mode == "concat":
            self.files_a = _image_files(self.root)
        self.tf = _build_transform(self.channels, self.img_size, 0, False,
                                   False)

    def __len__(self):
        if self.mode == "dirs":
            return max(1, max(len(self.files_a), len(self.files_b)))
        return len(self.files_a)

    def _load(self, path):
        return _load_image(path, self.channels).resize(
            (self.img_size, self.img_size), Image.BICUBIC)

    def __getitem__(self, idx):
        if self.mode == "dirs":
            a = self._load(self.files_a[idx % len(self.files_a)])
            b = self._load(self.files_b[idx % len(self.files_b)])
        else:
            im = _open_rgb(self.files_a[idx])
            w, h = im.size
            if w >= 2 * h:
                left = im.crop((0, 0, w // 2, h))
                right = im.crop((w // 2, 0, w, h))
            else:
                left = im.crop((0, 0, w, h // 2))
                right = im.crop((0, h // 2, w, h))
            a = left.convert("L" if self.channels == 1 else "RGB").resize(
                (self.img_size, self.img_size), Image.BICUBIC)
            b = right.convert("L" if self.channels == 1 else "RGB").resize(
                (self.img_size, self.img_size), Image.BICUBIC)
        if self.augment and random.random() < 0.5:
            a, b = a.transpose(Image.FLIP_LEFT_RIGHT), \
                b.transpose(Image.FLIP_LEFT_RIGHT)
        return self.tf(a), self.tf(b)


class UnpairedDataset(Dataset):
    """CycleGAN 无配对数据：A/B 两个目录，按索引循环配对"""

    def __init__(self, root, img_size, channels, root_b=None, augment=False):
        self.root = Path(root)
        self.root_b = Path(root_b) if root_b else None
        self.img_size = int(img_size)
        self.channels = int(channels)
        self.augment = augment
        pa = self.root
        pb = self.root_b
        if pb is None:
            for a, b in (("A", "B"), ("trainA", "trainB"),
                         ("domainA", "domainB")):
                if (self.root / a).is_dir() and (self.root / b).is_dir():
                    pa, pb = self.root / a, self.root / b
                    break
            else:
                subs = [p for p in sorted(self.root.iterdir())
                        if p.is_dir()]
                if len(subs) < 2:
                    raise ValueError(
                        "CycleGAN 需要 A/B 两个域目录（或填写第二个目录）")
                pa, pb = subs[0], subs[1]
        self.files_a = _image_files(pa)
        self.files_b = _image_files(pb)
        if not self.files_a or not self.files_b:
            raise ValueError("CycleGAN 的 A/B 目录中至少各需要一张图片")
        self.tf = _build_transform(self.channels, self.img_size, 0, False,
                                   False)

    def __len__(self):
        return max(len(self.files_a), len(self.files_b))

    def _load(self, path):
        return _load_image(path, self.channels).resize(
            (self.img_size, self.img_size), Image.BICUBIC)

    def __getitem__(self, idx):
        a = self._load(self.files_a[idx % len(self.files_a)])
        b = self._load(self.files_b[idx % len(self.files_b)])
        if self.augment and random.random() < 0.5:
            a, b = a.transpose(Image.FLIP_LEFT_RIGHT), \
                b.transpose(Image.FLIP_LEFT_RIGHT)
        return self.tf(a), self.tf(b)


class SRDataset(Dataset):
    """超分辨率数据：HR/LR 目录，或只给 HR 目录在线下采样生成 LR"""

    def __init__(self, root, img_size, channels, scale=4, augment=False):
        self.root = Path(root)
        self.img_size = int(img_size)
        self.channels = int(channels)
        self.scale = max(1, int(scale))
        self.lr_size = max(4, self.img_size // self.scale)
        self.hr_dir = self.lr_dir = None
        for h, l in (("HR", "LR"), ("hr", "lr"), ("highres", "lowres"),
                     ("high", "low")):
            if (self.root / h).is_dir():
                self.hr_dir = self.root / h
                if (self.root / l).is_dir():
                    self.lr_dir = self.root / l
                break
        self.files = _image_files(self.hr_dir or self.root)
        self.size = self.img_size
        self.tf = _build_transform(self.channels, self.size, 0, False, False)
        self.tf_lr = _build_transform(self.channels, self.lr_size, 0,
                                      False, False)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hr_im = _load_image(self.files[idx], self.channels)
        hr = hr_im.resize((self.img_size, self.img_size), Image.BICUBIC)
        if self.lr_dir is not None:
            name = self.files[idx].name
            lr_path = self.lr_dir / name
            if lr_path.is_file():
                lr = _load_image(lr_path, self.channels).resize(
                    (self.lr_size, self.lr_size), Image.BICUBIC)
            else:
                lr = hr.resize((self.lr_size, self.lr_size), Image.BICUBIC)
        else:
            lr = hr.resize((self.lr_size, self.lr_size), Image.BICUBIC)
        return self.tf_lr(lr), self.tf(hr)


# ---------------------------------------------------------------------------
# 变换与路径
# ---------------------------------------------------------------------------
def _build_transform(channels, img_size, native_size, augment, flip):
    ops = []
    if int(channels) == 1:
        ops.append(transforms.Grayscale(num_output_channels=1))
    if img_size and int(img_size) != int(native_size):
        ops.append(transforms.Resize(
            (int(img_size), int(img_size)),
            interpolation=transforms.InterpolationMode.BICUBIC))
    if augment and flip:
        ops.append(transforms.RandomHorizontalFlip())
    channels = 1 if int(channels) == 1 else 3
    ops += [transforms.ToTensor(),
            transforms.Normalize([0.5] * channels, [0.5] * channels)]
    return transforms.Compose(ops)


def _first_image(root):
    files = _image_files(root)
    return files[0] if files else None


def _detect_channels(root, default=3):
    p = _first_image(root)
    if p is None:
        return default
    try:
        with Image.open(p) as im:
            return 1 if im.mode in ("L", "1", "I;16") else 3
    except Exception:
        return default


def resolve_dataset_path(path_or_name):
    """绝对路径优先，否则按上传数据集名解析"""
    raw = str(path_or_name or "").strip()
    if not raw:
        raise ValueError("需要提供 dataset_path（服务器路径或已上传数据集名）")
    p = Path(raw)
    if p.is_dir():
        return p
    candidate = (UPLOAD_DATASET_DIR / raw).resolve()
    if candidate.parent == UPLOAD_DATASET_DIR.resolve() and candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"数据集目录不存在: {raw}")


# 兼容旧调用
resolve_folder_path = resolve_dataset_path


def _progress(progress, pct, msg):
    if progress is not None:
        try:
            progress(pct, msg)
        except Exception:
            pass


def build_dataloader(params, progress=None):
    """构建 DataLoader + info（训练/测试共用）

    progress(percent, message) 用于把下载/解压/索引进度回传任务日志。
    percent=-1 表示大小未知；percent=100 表示数据准备完成。
    """
    name = str(params.get("dataset") or "mnist").lower()
    augment = bool(params.get("augment", True))
    req_img = int(params.get("img_size") or 0)
    req_ch = int(params.get("channels") or 0)
    batch_size = int(params.get("batch_size") or 64)

    spec = get_spec(name)
    if spec:
        native = int(spec.get("native_size", spec["img_size"]))
        channels = int(spec["channels"])
        img_size = req_img or int(spec["img_size"])
        transform = _build_transform(channels, img_size, native, False, False)
        ensured = False
        if name in ("mnist", "cifar10"):
            try:
                ensure_builtin_dataset(name, DATA_DIR, progress)
                ensured = True
            except Exception as e:
                _progress(progress, -1, f"{name} 内置下载失败: {e}")
        _progress(progress, 100, f"加载 {spec['label']} 训练集 ...")
        try:
            train = load_dataset(name, transform, download=not ensured)
        except Exception:
            _progress(progress, -1, f"{name} 本地数据异常，尝试重新下载 ...")
            try:
                train = load_dataset(name, transform, download=True)
            except Exception as e2:
                raise RuntimeError(
                    f"{name} 数据集加载失败：{e2}。请检查网络/代理，或手动"
                    f"准备数据到 {DATA_DIR}") from e2
        _progress(progress, 100,
                  f"{spec['label']} 就绪（{len(train)} 张）")
        info = {"dataset": name, "source": str(DATA_DIR),
                "channels": channels, "img_size": img_size,
                "num_images": len(train),
                "num_classes": int(spec["num_classes"]),
                "class_names": list(getattr(train, "classes", []) or [])}
    elif name == "text2img":
        root = resolve_dataset_path(params.get("dataset_path"))
        channels = req_ch or _detect_channels(root)
        img_size = req_img or 64
        train = TextImageDataset(root, img_size, channels, augment,
                                 int(params.get("max_words") or 0))
        info = {"dataset": "text2img", "source": str(root),
                "channels": channels, "img_size": img_size,
                "num_images": len(train), "num_classes": 0,
                "class_names": [], "vocab": train.vocab,
                "max_words": train.max_words}
    elif name == "folder":
        root = resolve_dataset_path(params.get("dataset_path"))
        channels = req_ch or _detect_channels(root)
        img_size = req_img or 64
        transform = _build_transform(channels, img_size, 0, augment, True)
        train, class_names = _folder_labeled_dataset(root, transform)
        labeled = train is not None
        if not labeled:
            train = FlatImageDataset(root, transform=transform)
        if len(train) == 0:
            raise ValueError(f"数据集中没有图片: {root}")
        info = {"dataset": "folder", "source": str(root),
                "channels": channels, "img_size": img_size,
                "num_images": len(train), "num_classes":
                    max(1, len(class_names)),
                "class_names": list(class_names),
                "labeled": labeled}
    elif name == "paired":
        root = resolve_dataset_path(params.get("dataset_path"))
        channels = req_ch or _detect_channels(root)
        img_size = req_img or 128
        train = PairedDataset(root, img_size, channels, augment)
        if len(train) == 0:
            raise ValueError(f"成对数据集中没有图片: {root}")
        info = {"dataset": "paired", "source": str(root),
                "channels": channels, "img_size": img_size,
                "num_images": len(train), "num_classes": 0,
                "class_names": [], "paired": True, "mode": train.mode}
    elif name == "cycle":
        root = resolve_dataset_path(params.get("dataset_path"))
        root_b = params.get("dataset_path_b")
        if root_b:
            root_b = str(resolve_dataset_path(root_b))
        channels = req_ch or _detect_channels(root)
        img_size = req_img or 128
        train = UnpairedDataset(root, img_size, channels, root_b, augment)
        info = {"dataset": "cycle", "source": str(root),
                "channels": channels, "img_size": img_size,
                "num_images": len(train), "num_classes": 0,
                "class_names": [], "unpaired": True}
    elif name == "sr":
        root = resolve_dataset_path(params.get("dataset_path"))
        channels = req_ch or _detect_channels(root)
        scale = int(params.get("scale") or 4)
        img_size = req_img or 96
        if img_size % scale:
            img_size = max(scale, (img_size // scale) * scale)
        train = SRDataset(root, img_size, channels, scale, augment)
        if len(train) == 0:
            raise ValueError(f"超分数据集中没有图片: {root}")
        info = {"dataset": "sr", "source": str(root),
                "channels": channels, "img_size": img_size,
                "num_images": len(train), "num_classes": 0,
                "class_names": [], "scale": scale,
                "lr_size": img_size // scale}
    else:
        raise ValueError(
            f"未知数据集: {name}（可选 mnist / cifar10 / folder / paired / "
            f"cycle / sr）")

    _progress(progress, 100,
              f"数据集 {info['dataset']} 就绪：{info['num_images']} 个样本，"
              f"正在构建 DataLoader ...")
    loader = DataLoader(
        train, batch_size=batch_size, shuffle=True,
        num_workers=int(params.get("num_workers") or 0),
        pin_memory=torch.cuda.is_available(),
        drop_last=max(1, len(train)) > batch_size,
        collate_fn=text_collate if name == "text2img" else None)
    return loader, info


def dataset_stats(root):
    root = Path(root)
    imgs = [p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    dirs = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    return {"num_images": len(imgs),
            "num_files": sum(1 for p in root.rglob("*") if p.is_file()),
            "subdirs": [p.name for p in dirs][:50]}


def preview_image_b64(root, size=160):
    import base64
    import io
    p = _first_image(Path(root))
    if p is None:
        return ""
    try:
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(
            buf.getvalue()).decode("ascii")
    except Exception:
        return ""
