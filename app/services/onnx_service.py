# -*- coding: utf-8 -*-
"""ONNX 部署模式：生成器导出、校验、ONNX Runtime 推理与部署片段代码"""
import json
import math
import re
from collections import namedtuple
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from app.services.gan_generate import (_find_role_weight, _to01,
                                       decode_image_b64,
                                       ensure_generative_role, load_bundle)
ONNX_DIR = Path(__file__).resolve().parents[2] / "runs" / "onnx"
ONNX_DIR.mkdir(parents=True, exist_ok=True)

ExportInfo = namedtuple("ExportInfo", "wrapper input_names input_shapes "
                                      "output_shape meta")


class _ZWrap(nn.Module):
    def __init__(self, gen, steps=None):
        super().__init__()
        self.gen = gen
        self.steps = steps

    def forward(self, z):
        if self.steps is None:
            return self.gen(z)
        return self.gen(z, 1.0, self.steps)


class _ZLabelWrap(nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, z, labels):
        return self.gen(z, labels.long())


class _ImageWrap(nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, x):
        return self.gen(x)


class _ImageLabelWrap(nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, x, labels):
        return self.gen(x, labels.long())


class _StyleImageLabelWrap(nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, x, labels):
        z = torch.zeros(x.size(0), self.gen.latent_dim, device=x.device)
        return self.gen(x, labels.long(), z)


class _CoganWrap(nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, z):
        return self.gen(z)[0]


class _TextWrap(nn.Module):
    def __init__(self, gen, text):
        super().__init__()
        self.gen = gen
        self.text = text

    def forward(self, tokens, lengths, z):
        sent, words, mask = self.text(tokens.long(), lengths.long())
        return self.gen(z, sent, words, mask)


def _sanitize(name):
    return re.sub(r"[^\w\-]+", "_", str(name or "")).strip("_") or "model"


def _make_wrapper(bundle, steps_override=0):
    cfg = bundle["cfg"]
    family = cfg.get("family")
    gen = bundle["gen"]
    if family in ("cgan_fc", "cgan_cnn"):
        return ExportInfo(_ZLabelWrap(gen), ["z", "labels"],
                          [(1, cfg["latent_dim"]), (1,)], None, {})
    if family in ("progan", "stylegan"):
        if int(steps_override or 0) > 0:
            steps = min(8, int(steps_override))
        else:
            steps = int(round(math.log2(cfg["img_size"] / 4)))
        return ExportInfo(_ZWrap(gen, steps), ["z"],
                          [(1, cfg["latent_dim"])], None,
                          {"steps": steps})
    if cfg.get("kind") == "diffusion":
        raise ValueError(
            "Diffusion 模型需要多步迭代采样，暂不支持直接导出单张 ONNX；"
            "请在推理页或「Diffusion 加噪/去噪演变」中运行")
    if cfg.get("kind") == "text2img":
        text = (bundle.get("model") or {}).get("modules", {}).get("text")
        if text is None:
            raise ValueError("文本生成图像导出需要文本编码器权重")
        max_words = int(cfg.get("max_words") or 32)
        return ExportInfo(_TextWrap(gen, text),
                          ["tokens", "lengths", "z"],
                          [(1, max_words), (1,), (1, cfg["latent_dim"])],
                          None, {})
    if family in ("stargan", "starganv2"):
        wrap = (_StyleImageLabelWrap(gen) if family == "starganv2"
                else _ImageLabelWrap(gen))
        return ExportInfo(wrap, ["input", "labels"],
                          [(1, cfg["channels"], cfg["img_size"],
                            cfg["img_size"]), (1,)], None, {})
    if family == "cogan":
        return ExportInfo(_CoganWrap(gen), ["z"],
                          [(1, cfg["latent_dim"])], None,
                          {"note": "CoGAN 导出第一个域的生成器"})
    if cfg.get("kind") in ("img2img", "superres"):
        return ExportInfo(_ImageWrap(gen), ["input"],
                          [(1, cfg["channels"], cfg["img_size"] //
                            (cfg.get("scale", 4) if family == "srgan"
                             else 1),
                            cfg["img_size"] //
                            (cfg.get("scale", 4) if family == "srgan"
                             else 1))], None, {})
    return ExportInfo(_ZWrap(gen), ["z"], [(1, cfg["latent_dim"])], None, {})


def export_onnx(params):
    """导出 ONNX（默认导出生成器；CycleGAN 可指定 G_AB/G_BA）"""
    weight = params["weight_path"]
    bundle = load_bundle(weight, "cpu",
                         {"model": params.get("model") or None})
    ensure_generative_role(bundle)
    cfg = bundle["cfg"]
    family = cfg.get("family")
    if cfg.get("kind") == "text2img":
        p = _find_role_weight(bundle["dir"], cfg["name"], "text")
        if p is None:
            raise ValueError("未找到文本编码器权重（*_text_best/last.pth）")
        tb = load_bundle(str(p), "cpu", {"model": cfg["name"]})
        text = (tb.get("model") or {}).get("modules", {}).get("text")
        if text is not None:
            bundle["model"]["modules"]["text"] = text
    if family in ("cyclegan", "dualgan", "discogan") and \
            str(params.get("which", "G_AB")).upper() == \
            "G_BA":
        w = params.get("weight_path_b")
        if not w:
            p = _find_role_weight(bundle["dir"], cfg["name"], "gen_ba")
            if p is None:
                raise ValueError("未找到 G_BA 权重")
            w = str(p)
        bundle = load_bundle(w, "cpu",
                             {"model": params.get("model") or cfg["name"]})
        bundle["cfg"]["name"] = cfg["name"]
    info = _make_wrapper(bundle, params.get("steps", 0))
    wrapper = info.wrapper.eval()
    cfg = bundle["cfg"]
    run_name = params.get("run_name") or (
        f"{_sanitize(cfg.get('name'))}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    out_dir = ONNX_DIR / _sanitize(run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model.onnx"

    dummy = []
    for name, shape in zip(info.input_names, info.input_shapes):
        if name == "labels":
            dummy.append(torch.randint(0, cfg.get("num_classes", 10),
                                       (1,), dtype=torch.long))
        elif name in ("tokens", "input_ids"):
            dummy.append(torch.randint(
                2, max(3, int(cfg.get("vocab_size") or 3)),
                (1, shape[-1]), dtype=torch.long))
        elif name == "lengths":
            dummy.append(torch.tensor([shape[-1] if len(shape) else 1],
                                      dtype=torch.long))
        else:
            dummy.append(torch.randn(*shape))
    dynamic = {}
    if params.get("dynamic_batch", True):
        for name in info.input_names:
            dynamic[name] = {0: "batch"}
        dynamic[info.input_names[0]] = {0: "batch"}
    kwargs = dict(
        input_names=info.input_names, output_names=["image"],
        opset_version=int(params.get("opset") or 13),
        dynamic_axes=dynamic or None, do_constant_folding=True)
    try:
        torch.onnx.export(wrapper, tuple(dummy), str(out_path),
                          dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(wrapper, tuple(dummy), str(out_path), **kwargs)

    verify = {"ok": False, "message": "onnxruntime 未安装"}
    if params.get("verify", True):
        try:
            import numpy as np
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out_path),
                                        providers=["CPUExecutionProvider"])
            feed = {}
            for name, shape in zip(info.input_names, info.input_shapes):
                if name == "labels":
                    feed[name] = np.random.randint(
                        0, cfg.get("num_classes", 10), (1,)).astype(np.int64)
                elif name in ("tokens", "input_ids"):
                    feed[name] = np.random.randint(
                        2, max(3, int(cfg.get("vocab_size") or 3)),
                        (1, shape[-1])).astype(np.int64)
                elif name == "lengths":
                    feed[name] = np.array([shape[-1]], dtype=np.int64)
                else:
                    feed[name] = np.random.randn(*shape).astype(np.float32)
            out = sess.run(None, feed)[0]
            verify = {"ok": True, "message": "onnxruntime 校验通过",
                      "output_shape": list(out.shape)}
        except Exception as e:
            verify = {"ok": False, "message": f"{type(e).__name__}: {e}"}

    meta = {
        "model": cfg.get("name"), "family": family, "kind": cfg.get("kind"),
        "input_names": info.input_names, "input_shapes": info.input_shapes,
        "latent_dim": cfg.get("latent_dim"),
        "img_size": cfg.get("img_size"), "channels": cfg.get("channels"),
        "scale": cfg.get("scale"), "num_classes": cfg.get("num_classes"),
        "vocab": cfg.get("vocab"), "max_words": cfg.get("max_words"),
        "which": params.get("which", "G_AB"),
        "steps": info.meta.get("steps"), "opset": params.get("opset", 13),
        "dynamic_batch": bool(params.get("dynamic_batch", True)),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "verify": verify,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "deploy_snippet.py").write_text(
        _snippet(meta), encoding="utf-8")
    return {"ok": True, "path": str(out_path),
            "url": f"/runs/onnx/{out_dir.name}/model.onnx",
            "dir": str(out_dir), "size_mb": round(
                out_path.stat().st_size / 1048576, 2),
            "meta": meta, "verify": verify,
            "snippet": _snippet(meta)}


def _snippet(meta):
    if meta["kind"] in ("img2img", "superres"):
        prep = (
            "from PIL import Image\n"
            "from torchvision import transforms\n"
            "tf = transforms.Compose([\n"
            "    transforms.Resize((%d, %d)),\n"
            "    transforms.ToTensor(),\n"
            "    transforms.Normalize([0.5]*%d, [0.5]*%d)])\n"
            "x = tf(Image.open('input.png').convert('%s'))"
            ".unsqueeze(0).numpy()\n" % (
                meta["input_shapes"][0][2], meta["input_shapes"][0][3],
                meta["channels"], meta["channels"],
                "L" if meta["channels"] == 1 else "RGB"))
        feed = "feed = {'input': x}"
    else:
        prep = ("z = np.random.randn(1, %d).astype(np.float32)\n" %
                meta["latent_dim"])
        if "labels" in meta["input_names"]:
            prep += ("labels = np.array([0], dtype=np.int64)\n")
            feed = "feed = {'z': z, 'labels': labels}"
        else:
            feed = "feed = {'z': z}"
    return (
        "import numpy as np\n"
        "import onnxruntime as ort\n"
        "%s"
        "sess = ort.InferenceSession('%s', "
        "providers=['CPUExecutionProvider'])\n"
        "%s\n"
        "image = sess.run(None, feed)[0]  # [N, %d, H, W], 范围 [-1,1]\n"
        "image = (np.clip(image, -1, 1) + 1) / 2\n" %
        (prep, "model.onnx", feed, meta["channels"]))


def list_onnx_models():
    out = []
    for meta_f in sorted(ONNX_DIR.glob("*/meta.json"),
                         key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
        except Exception:
            continue
        onnx = meta_f.parent / "model.onnx"
        out.append({"name": meta_f.parent.name,
                    "path": str(onnx) if onnx.is_file() else "",
                    "url": f"/runs/onnx/{meta_f.parent.name}/model.onnx",
                    "model": meta.get("model"), "family": meta.get("family"),
                    "kind": meta.get("kind"),
                    "size_mb": round(onnx.stat().st_size / 1048576, 2)
                    if onnx.is_file() else 0,
                    "created_at": meta.get("created_at"),
                    "verify": meta.get("verify")})
    return out


def onnx_infer(params):
    path = Path(params["onnx_path"])
    if not path.is_file():
        raise FileNotFoundError(f"ONNX 文件不存在: {path}")
    meta = {}
    meta_f = path.parent / "meta.json"
    if meta_f.is_file():
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
    try:
        import numpy as np
        import onnxruntime as ort
    except Exception as e:
        raise RuntimeError(f"需要安装 onnxruntime: {e}")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    n = int(params.get("n") or 4)
    if not meta.get("dynamic_batch", True):
        n = 1   # 静态 batch 模型只能一次推理 1 张
    seed = params.get("seed")
    if seed is not None:
        np.random.seed(int(seed))

    feed = {}
    tok_len = None
    for name, shape in zip(meta.get("input_names", []),
                           meta.get("input_shapes", [])):
        if name in ("labels", "label"):
            feed[name] = np.random.randint(
                0, meta.get("num_classes", 10), (n,)).astype(np.int64)
        elif name in ("tokens", "input_ids"):
            from app.services.datasets import encode_text
            tok, ln = encode_text(params.get("text") or "a photo of an object",
                                  meta.get("vocab") or {},
                                  int(meta.get("max_words") or 32))
            feed[name] = tok.numpy().repeat(n, axis=0)
            tok_len = ln.numpy().repeat(n)
        elif name == "lengths":
            feed[name] = (tok_len if tok_len is not None else
                          np.full((n,), shape[-1], dtype=np.int64))
        elif name == "z":
            feed[name] = np.random.randn(n, int(meta["latent_dim"])
                                         ).astype(np.float32)
        else:
            if not params.get("image_b64"):
                raise ValueError("该 ONNX 模型需要输入图片")
            x = decode_image_b64(params["image_b64"],
                                 int(meta.get("channels", 3)),
                                 int(shape[-1]))
            feed[name] = x.numpy().repeat(n, axis=0)
    out = sess.run(None, feed)[0]
    imgs = torch.from_numpy(out)
    if imgs.dim() == 3:
        imgs = imgs.unsqueeze(1)
    imgs = _to01(imgs)
    from torchvision.utils import make_grid, save_image
    from config import RESULTS_DIR
    grid = make_grid(imgs, nrow=max(1, int(math.sqrt(n))), padding=2)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = RESULTS_DIR / f"onnx_{stamp}.png"
    save_image(grid, str(out_path))
    import base64
    import io
    from torchvision.transforms.functional import to_pil_image
    buf = io.BytesIO()
    to_pil_image(grid.clamp(0, 1)).save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(
        buf.getvalue()).decode("ascii")
    return {"ok": True, "url": f"/results/{out_path.name}", "grid_b64": b64,
            "shape": list(out.shape), "meta": meta}
