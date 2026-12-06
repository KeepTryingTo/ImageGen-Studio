# -*- coding: utf-8 -*-
"""推理服务：38 种算法的采样 / 重构 / 翻译 / 超分 / 文生图 / Diffusion

模式：
  sample      噪声 → 图像（无条件 / 条件 / CoGAN / ProGAN / StyleGAN / 文生图 / Diffusion）
  reconstruct 图像 → 编码 → 解码（AE / VAE / AAE）
  translate   图像 → 图像（pix2pix / CycleGAN / DualGAN / DiscoGAN / StarGAN / StarGANv2）
  superres    LR → HR（SRGAN）
"""
import base64
import io
import math
import os
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

from app.core.registry import (build_model, canonical_model_name,
                               get_algorithm_meta)
from app.services.datasets import encode_text, resolve_dataset_path
from app.services.diffusion import DiffusionSchedule, make_control
from app.services.train_common import pick_device, torch_load_compat
from app.services.visual_io import save_images
from config import IMAGE_EXTS, RESULTS_DIR


# ---------------------------------------------------------------------------
# 权重加载
# ---------------------------------------------------------------------------
def _infer_from_state(state):
    """从纯 state_dict 推断旧版 FC/DCGAN 结构（兼容参考工程）"""
    state = {k[7:] if k.startswith("module.") else k: v
             for k, v in state.items()}
    if not state:
        raise ValueError("空权重")

    def idx(key):
        part = key.split(".")[1] if "." in key else ""
        return int(part) if part.isdigit() else 0

    convs = sorted((k for k, v in state.items()
                    if k.endswith(".weight") and v.dim() == 4), key=idx)
    if convs:
        four = [k for k in convs if state[k].shape[-1] == 4]
        three = [k for k in convs if state[k].shape[-1] == 3]
        base = four or convs
        first = state[base[0]]
        latent = int(first.shape[0])          # ConvTranspose2d [in,out,k,k]
        n_convt = max(1, len(four) if four else len(base) - 1)
        img_size = 4 * (2 ** max(0, n_convt - 1))
        if three:
            channels = int(state[three[-1]].shape[0])
            ngf = int(state[three[-1]].shape[1])
        else:
            last = state[base[-1]]
            channels = int(last.shape[1])
            mult = max(1, 8 // (2 ** max(0, n_convt - 2)))
            ngf = max(1, int(last.shape[0]) // mult)
        if channels not in (1, 3, 4):
            channels = 3
        return ("dcgan", latent, img_size, channels, max(8, ngf))

    fcs = sorted((k for k, v in state.items()
                  if k.endswith(".weight") and v.dim() == 2), key=idx)
    if not fcs:
        raise ValueError("无法从权重推断模型结构")
    latent = int(state[fcs[0]].shape[1])
    out_dim = int(state[fcs[-1]].shape[0])
    for c in (1, 3, 4):
        if out_dim % c:
            continue
        side = math.isqrt(out_dim // c)
        if side * side * c == out_dim:
            return ("gan", latent, side, c, 64)
    raise ValueError(f"无法推断图像分辨率（输出维度 {out_dim}）")


def _find_role_weight(directory, algo, role, prefer="best"):
    directory = Path(directory)
    pats = [f"{algo}_{role}_{prefer}.pth"]
    if prefer != "last":
        pats.append(f"{algo}_{role}_last.pth")
    pats += [f"*_{role}_{prefer}.pth", f"*_{role}_last.pth"]
    for pat in pats:
        hits = [p for p in directory.glob(pat) if p.is_file()]
        if hits:
            return max(hits, key=lambda p: p.stat().st_mtime)
    return None


def load_bundle(weight_path, device="cpu", overrides=None):
    """加载权重 → {model, cfg, role, dir, weight_path}"""
    overrides = overrides or {}
    device = pick_device(device)
    ckpt = torch_load_compat(weight_path, map_location="cpu")
    path = Path(weight_path)
    cfg = {}
    role = "gen"
    if isinstance(ckpt, torch.nn.Module):
        # 参考工程 torch.save(model)：旧版全连接生成器
        latent = int(overrides.get("latent_dim") or 100)
        probe = torch.randn(1, latent, device=device)
        with torch.no_grad():
            out = ckpt.to(device).eval()(probe)
        ch = int(out.shape[1]) if out.dim() == 4 else 1
        cfg = {"name": "gan", "model": "gan", "family": "adv_fc",
               "kind": "unconditional", "latent_dim": latent,
               "img_size": int(out.shape[-1]), "channels": ch}
        return {"gen": ckpt.to(device).eval(), "model": None, "cfg": cfg,
                "role": "gen", "dir": path.parent, "weight_path": str(path),
                "legacy": True}
    if not isinstance(ckpt, dict):
        raise ValueError("无法识别的权重格式")
    if ckpt.get("role") == "discriminator":
        raise ValueError("所选权重是判别器，请选择生成器权重")
    role = {"generator": "gen", "discriminator": "dis",
            "encoder": "enc"}.get(ckpt.get("role"), ckpt.get("role")) or "gen"
    raw_cfg = ckpt.get("config") or {}
    state = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    if state is None:
        state = {k: v for k, v in ckpt.items() if torch.is_tensor(v)}
    state = {k[7:] if k.startswith("module.") else k: v
             for k, v in state.items()}

    # 优先从 state_dict 推断结构（上传的纯权重通常没有 config）；
    # 用户选择的算法 model 覆盖推断结果，但 latent/尺寸/通道仍从权重推断，
    # 避免只选算法后仍使用错误默认尺寸。
    inferred = None
    if not (raw_cfg.get("latent_dim") and raw_cfg.get("img_size") and
            raw_cfg.get("channels")):
        try:
            inferred = _infer_from_state(state)
        except Exception:
            inferred = None
    if inferred:
        cfg.update({"name": inferred[0], "model": inferred[0],
                    "family": "adv_conv" if inferred[0] == "dcgan"
                    else "adv_fc", "kind": "unconditional",
                    "latent_dim": inferred[1], "img_size": inferred[2],
                    "channels": inferred[3], "ngf": inferred[4],
                    "ndf": inferred[4]})
    if raw_cfg:
        cfg.update(raw_cfg)
    name = overrides.get("model") or cfg.get("name") or cfg.get("model")
    if not name and inferred:
        name = inferred[0]
    if not name:
        raise ValueError("无法从权重识别算法，请在推理页手动选择算法")
    name = canonical_model_name(name)
    meta = get_algorithm_meta(name)
    name = meta.get("name") or name   # 统一为算法注册表的标准名
    cfg["name"] = name
    cfg["model"] = name
    cfg["family"] = meta["family"]
    cfg["kind"] = meta["kind"]
    for key in ("latent_dim", "img_size", "channels"):
        if int(overrides.get(key) or 0):
            cfg[key] = int(overrides[key])
    cfg["latent_dim"] = int(cfg.get("latent_dim") or 100)
    cfg["img_size"] = int(cfg.get("img_size") or
                          meta.get("defaults", {}).get("img_size", 28))
    cfg["channels"] = int(cfg.get("channels") or 1)
    if isinstance(cfg.get("vocab"), dict) and not cfg.get("vocab_size"):
        cfg["vocab_size"] = len(cfg["vocab"])
    cfg["max_words"] = int(cfg.get("max_words") or 32)

    model = build_model(name, cfg)
    modules = model["modules"]
    net = modules.get(role) or model["gen"]
    try:
        net.load_state_dict(state, strict=True)
    except Exception as e:
        raise ValueError(
            f"权重与模型结构不匹配（{name}/{role}, latent={cfg['latent_dim']},"
            f" size={cfg['img_size']}, channels={cfg['channels']}）：{e}")
    for m in modules.values():
        if m is not None:
            m.to(device)
    # role=gen_ba 时主网络取反向生成器；其它角色仍以正向 decoder 为 gen
    main_gen = modules.get("gen_ba") if role == "gen_ba" else model["gen"]
    return {"gen": main_gen.to(device).eval(), "model": model,
            "cfg": cfg, "role": role, "dir": path.parent,
            "weight_path": str(path), "legacy": False}


def load_generator(weight_path, device="cpu", model=None, latent_dim=0,
                   img_size=0, channels=0):
    """兼容旧接口：返回 (generator, config)"""
    overrides = {"model": model, "latent_dim": latent_dim, "img_size": img_size,
                 "channels": channels}
    bundle = load_bundle(weight_path, device, overrides)
    return bundle["gen"], bundle["cfg"]


def ensure_generative_role(bundle):
    """推理/测试/部署的主权重必须是正向生成器/解码器（role=gen）

    CycleGAN 的 B→A 方向由 which=G_BA 自动从同目录加载 gen_ba，
    避免误把判别器/编码器/反向生成器当作主生成器导致随机初始化。
    """
    role = bundle.get("role") or "gen"
    if role != "gen":
        raise ValueError(
            f"所选权重角色为 {role}，请选择正向生成器/解码器权重"
            f"（*_gen_best.pth / *_gen_last.pth）；CycleGAN B→A 请使用"
            f" which=G_BA 自动加载 gen_ba")


def normalize_weight_file(path):
    """把 torch.save(model) 的完整模块转存为可移植 state_dict checkpoint"""
    p = Path(path)
    try:
        ckpt = torch_load_compat(p, map_location="cpu")
    except Exception:
        return None
    if not isinstance(ckpt, torch.nn.Module):
        return None
    state = {k[7:] if k.startswith("module.") else k: v
             for k, v in ckpt.state_dict().items()}
    try:
        name, latent, img_size, channels, ngf = _infer_from_state(state)
        cfg = {"name": name, "model": name, "latent_dim": latent,
               "img_size": img_size, "channels": channels,
               "ngf": ngf, "ndf": ngf}
        model = build_model(name, cfg)
        model["gen"].load_state_dict(state, strict=True)
    except Exception:
        return None
    payload = {"state_dict": state, "config": cfg, "epoch": 0,
               "best_metric": {}, "role": "gen",
               "converted_from_module": True}
    tmp = str(p) + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, str(p))
    return cfg


# ---------------------------------------------------------------------------
# 图像编解码
# ---------------------------------------------------------------------------
def decode_image_b64(b64, channels=3, size=128):
    if not b64:
        raise ValueError("该模式需要上传输入图片")
    raw = b64.split(",", 1)[-1]
    try:
        data = base64.b64decode(raw)
        im = Image.open(io.BytesIO(data))
    except Exception as e:
        raise ValueError(f"无法解析输入图片: {e}")
    im = im.convert("L" if int(channels) == 1 else "RGB")
    im = im.resize((int(size), int(size)), Image.BICUBIC)
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * (1 if int(channels) == 1 else 3),
                             [0.5] * (1 if int(channels) == 1 else 3))])
    return tf(im).unsqueeze(0)


def _png_bytes(tensor):
    from torchvision.transforms.functional import to_pil_image
    buf = io.BytesIO()
    to_pil_image(tensor.detach().cpu().clamp(0, 1)).save(buf, format="PNG")
    return buf.getvalue()


def _b64(tensor):
    return "data:image/png;base64," + base64.b64encode(
        _png_bytes(tensor)).decode("ascii")


def _to01(imgs):
    if imgs.dim() == 3:
        imgs = imgs.unsqueeze(1)
    x = imgs.detach().float().cpu()
    if x.min() < -0.05:
        x = (x + 1.0) / 2.0
    return x.clamp(0, 1)


def _save_result(tensors, nrow, prefix):
    from torchvision.utils import make_grid
    grid = make_grid(torch.cat([_to01(t) for t in tensors], dim=0),
                     nrow=nrow, padding=2)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = RESULTS_DIR / f"{prefix}_{stamp}.png"
    path.write_bytes(_png_bytes(grid))
    return grid, f"/results/{path.name}"


# ---------------------------------------------------------------------------
# 生成主入口
# ---------------------------------------------------------------------------
def generate_images(weight_path, n=16, seed=None, device="cpu", grid_cols=4,
                    truncation=1.0, model=None, latent_dim=0, img_size=0,
                    channels=0, mode="auto", labels=None, which="G_AB",
                    image_b64=None, weight_path_b=None, text=None):
    bundle = load_bundle(weight_path, device, {
        "model": model, "latent_dim": latent_dim, "img_size": img_size,
        "channels": channels})
    ensure_generative_role(bundle)
    cfg = bundle["cfg"]
    family = cfg.get("family")
    kind = cfg.get("kind")
    dev = pick_device(device)
    if seed is not None:
        torch.manual_seed(int(seed))
    if mode in ("auto", "", None):
        if kind == "autoencoder":
            mode = "reconstruct" if image_b64 else "sample"
        elif kind in ("img2img", "multidomain"):
            mode = "translate"
        elif kind == "superres":
            mode = "superres"
        else:
            mode = "sample"
    if mode == "reconstruct" and kind != "autoencoder":
        raise ValueError("重构模式仅适用于 AE / VAE / AAE")
    if mode in ("translate", "superres") and kind not in (
            "img2img", "superres", "multidomain"):
        raise ValueError("图像翻译/超分模式仅适用于 pix2pix / cyclegan / "
                         "dualgan / discogan / stargan / srgan")
    if mode == "sample" and kind in ("img2img", "superres", "multidomain"):
        raise ValueError("该算法需要输入图片，请选择翻译或超分模式")

    gen = bundle["gen"]
    model_obj = bundle.get("model")
    modules = (model_obj or {}).get("modules", {}) if model_obj else {}
    inputs, outputs, extra = [], [], {}

    if mode == "sample":
        n = int(n)
        z = torch.randn(n, cfg["latent_dim"], device=dev)
        if truncation and float(truncation) != 1.0:
            z = z * float(truncation)
        with torch.no_grad():
            if kind == "text2img":
                text_net = modules.get("text")
                tw = _find_role_weight(bundle["dir"], cfg["name"], "text")
                if tw is not None:
                    tb = load_bundle(str(tw), dev)
                    text_net = (tb.get("model") or {}).get(
                        "modules", {}).get("text") or text_net
                if text_net is None:
                    raise ValueError("未找到文本编码器权重（*_text_best/last.pth）")
                text_net = text_net.to(dev).eval()
                prompt = str(text or "a photo of an object").strip()
                vocab = cfg.get("vocab") or {}
                if not vocab:
                    raise ValueError("权重缺少训练时保存的文本词表，无法推理")
                tok, ln = encode_text(prompt, vocab,
                                      int(cfg.get("max_words") or 32))
                tok = tok.repeat(n, 1).to(dev)
                ln = ln.repeat(n).to(dev)
                sent, words, mask = text_net(tok, ln)
                imgs = gen(z, sent, words, mask)
                extra["text"] = prompt
            elif kind == "diffusion":
                family_cfg = cfg.get("family")
                vae = modules.get("vae")
                if vae is not None:
                    vw = _find_role_weight(bundle["dir"], cfg["name"], "vae")
                    if vw is not None:
                        vb = load_bundle(str(vw), dev)
                        vae = (vb.get("model") or {}).get(
                            "modules", {}).get("vae") or vae
                    vae = vae.to(dev).eval()
                text_net = modules.get("text")
                tw = _find_role_weight(bundle["dir"], cfg["name"], "text")
                if tw is not None:
                    tb = load_bundle(str(tw), dev)
                    text_net = (tb.get("model") or {}).get(
                        "modules", {}).get("text") or text_net
                sent = None
                if text_net is not None:
                    text_net = text_net.to(dev).eval()
                    prompt = str(text or "a photo of an object").strip()
                    vocab = cfg.get("vocab") or {}
                    if not vocab:
                        raise ValueError("权重缺少训练时保存的文本词表")
                    tok, ln = encode_text(prompt, vocab,
                                          int(cfg.get("max_words") or 32))
                    tok = tok.repeat(n, 1).to(dev)
                    ln = ln.repeat(n).to(dev)
                    sent, _, _ = text_net(tok, ln)
                    extra["text"] = prompt
                y = None
                nc = int(cfg.get("num_classes") or 0)
                if nc > 0 and sent is None:
                    if labels:
                        vals = [int(v) for v in str(labels).replace(
                            "，", ",").split(",")
                            if str(v).strip().isdigit()]
                        y = torch.tensor(vals[:n] or [0], dtype=torch.long,
                                         device=dev)
                        if y.numel() < n:
                            y = torch.cat([y, torch.randint(
                                0, nc, (n - y.numel(),), device=dev)])
                    else:
                        y = torch.randint(0, nc, (n,), device=dev)
                control = None
                if family_cfg == "diffusion_control":
                    if not image_b64:
                        raise ValueError("ControlNet 推理需要上传控制图像")
                    control = make_control(decode_image_b64(
                        image_b64, cfg["channels"],
                        cfg["img_size"]).to(dev))
                    control = control.repeat(n, 1, 1, 1)
                diff = DiffusionSchedule(int(cfg.get("T") or 1000),
                                         cfg.get("schedule") or "linear", dev)
                if family_cfg == "diffusion_latent":
                    shape = (n, int(cfg.get("latent_ch") or 4),
                             max(4, cfg["img_size"] // 8),
                             max(4, cfg["img_size"] // 8))
                else:
                    shape = (n, cfg["channels"], cfg["img_size"],
                             cfg["img_size"])

                def eps_fn(x, t):
                    return gen(x, t, y=y, text=sent, control=control)

                samples, frames = diff.sample(
                    eps_fn, shape,
                    steps=int(cfg.get("sample_steps") or 100),
                    eta=float(cfg.get("eta") or 0.0), device=dev)
                if vae is not None:
                    samples = vae.decode(samples)
                    frames = [vae.decode(f) for f in frames]
                imgs = samples
                sel = frames[::max(1, len(frames) // 12)][:12]
                extra["diffusion_frames"] = [_b64(_to01(f)[0]) for f in sel]
                extra["denoise_steps"] = len(frames)
            elif family in ("cgan_fc", "cgan_cnn"):
                if labels:
                    lab = torch.tensor([int(x) for x in str(labels).replace(
                        "，", ",").split(",") if str(x).strip()],
                        dtype=torch.long, device=dev)
                    if lab.numel() == 1:
                        lab = lab.repeat(n)
                    lab = lab[:n]
                    if lab.numel() < n:
                        lab = torch.cat([lab, torch.randint(
                            0, cfg["num_classes"], (n - lab.numel(),),
                            device=dev)])
                else:
                    lab = torch.randint(0, cfg["num_classes"], (n,),
                                        device=dev)
                imgs = gen(z, lab)
                extra["labels"] = lab.cpu().tolist()
            elif family in ("progan", "stylegan"):
                steps = int(round(math.log2(cfg["img_size"] / 4)))
                imgs = gen(z, 1.0, steps)
                extra["steps"] = steps
            elif family == "cogan":
                g1, g2 = gen(z)
                outputs = [g1, g2]
                extra["mode_note"] = "随机噪声 → 两个域的耦合图像"
            else:
                imgs = gen(z)
        if not outputs:
            outputs = [imgs[i:i + 1] for i in range(imgs.size(0))]

    elif mode == "reconstruct":
        x = decode_image_b64(image_b64, cfg["channels"],
                             cfg["img_size"]).to(dev)
        enc = modules.get("enc")
        if enc is None:
            weight = _find_role_weight(bundle["dir"], cfg["name"], "enc")
            if weight is not None:
                b2 = load_bundle(str(weight), dev)
                enc = b2["model"]["modules"].get("enc").to(dev)
        if enc is None:
            raise ValueError("未找到编码器权重（*_enc_best/last.pth），无法重构")
        enc.eval()
        with torch.no_grad():
            if family == "vae":
                mu, logvar = enc(x)
                z = mu
                recon = gen(z)
            else:
                z = enc(x)
                recon = gen(z)
        inputs = [x]
        outputs = [recon]
        extra["mode_note"] = "输入图像 → 潜在编码 → 重建图像"

    else:  # translate / superres
        if not image_b64:
            raise ValueError("图像翻译 / 多域迁移需要输入图片（image_b64）")
        scale = int(cfg.get("scale") or 4) if family == "srgan" else 1
        in_size = cfg["img_size"] // scale if family == "srgan" else \
            cfg["img_size"]
        x = decode_image_b64(image_b64, cfg["channels"], in_size).to(dev)
        target_gen = gen
        if family in ("cyclegan", "dualgan", "discogan") and \
                str(which).upper() == "G_BA":
            # 必须从 checkpoint 加载反向生成器；模型内新建的 gen_ba 是随机权重
            w = weight_path_b
            if not w:
                p = _find_role_weight(bundle["dir"], cfg["name"], "gen_ba")
                w = str(p) if p is not None else ""
            if not w:
                raise ValueError("未找到 G_BA 权重，无法执行 B→A 转换")
            target_gen = load_bundle(w, dev)["gen"]
        target_gen.eval()
        target_label = None
        if family in ("stargan", "starganv2"):
            nc = int(cfg.get("num_classes") or 10)
            if labels:
                vals = [int(v) for v in str(labels).replace(
                    "，", ",").split(",") if str(v).strip().isdigit()]
                target_label = vals[0] if vals else (1 if nc > 1 else 0)
            else:
                target_label = 1 if nc > 1 else 0
            target_label = max(0, min(nc - 1, int(target_label)))
            lab = torch.tensor([target_label], dtype=torch.long, device=dev)
            extra["target_label"] = target_label
        with torch.no_grad():
            if family in ("stargan", "starganv2"):
                out = target_gen(x, lab)
            else:
                out = target_gen(x)
        inputs = [x]
        outputs = [out]
        extra["which"] = which if family in (
            "cyclegan", "dualgan", "discogan") else ""
        extra["scale"] = scale

    # ---- 保存 + base64 ----
    if len(outputs) == 1:
        out_t = outputs[0]
        if inputs and inputs[0].shape[-2:] == out_t.shape[-2:]:
            row = torch.cat(inputs + [out_t], dim=0)
        else:
            row = out_t
        grid, url = _save_result([row], row.size(0), "infer")
    else:
        out_t = torch.cat([_to01(t) for t in outputs], dim=0)
        grid, url = _save_result([out_t], int(grid_cols), "generate")
    per_images = []
    if outputs and sum(t.size(0) for t in outputs) <= 64:
        for t in outputs:
            per_images.append(_b64(_to01(t)[0]))

    return {
        "ok": True, "mode": mode, "family": family, "kind": kind,
        "n": int(sum(t.size(0) for t in outputs)),
        "config": {k: cfg.get(k) for k in
                   ("name", "family", "kind", "latent_dim", "img_size",
                    "channels", "num_classes", "scale", "width", "ngf")},
        "grid_url": url,
        "grid_b64": _b64(grid),
        "images": per_images,
        "input_b64": _b64(_to01(inputs[0])[0]) if inputs else None,
        "weight": str(weight_path),
        "seed": seed, "extra": extra,
    }

def _load_image_tensor(path, channels, size, device):
    with Image.open(path) as im:
        im = im.convert("L" if int(channels) == 1 else "RGB")
        im = im.resize((int(size), int(size)), Image.BICUBIC)
        from torchvision import transforms
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5] * (1 if int(channels) == 1 else 3),
                                 [0.5] * (1 if int(channels) == 1 else 3))])
    return tf(im).unsqueeze(0).to(device)


def generate_images_folder(weight_path, folder_path, max_files=5, seed=None,
                           device="cpu", truncation=1.0, model=None,
                           latent_dim=0, img_size=0, channels=0, mode="auto",
                           which="G_AB", weight_path_b=None, save=False,
                           output_dir=None):
    """Run image-input inference on the first images of a server folder."""
    root = resolve_dataset_path(folder_path)
    files = [root] if root.is_file() else sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f"文件夹中没有图片: {root}")
    files = files[:max(1, min(5, int(max_files or 5)))]

    bundle = load_bundle(weight_path, device, {
        "model": model, "latent_dim": latent_dim, "img_size": img_size,
        "channels": channels})
    ensure_generative_role(bundle)
    cfg = bundle["cfg"]
    family = cfg.get("family")
    kind = cfg.get("kind")
    dev = pick_device(device)
    if seed is not None:
        torch.manual_seed(int(seed))
    if mode in ("auto", "", None):
        if kind == "autoencoder":
            mode = "reconstruct"
        elif kind in ("img2img", "multidomain"):
            mode = "translate"
        elif kind == "superres":
            mode = "superres"
        else:
            mode = "sample"
    if mode == "sample":
        raise ValueError("文件夹推理需要图像输入模型（AE/VAE/AAE、Pix2Pix、"
                         "CycleGAN、DualGAN、DiscoGAN、StarGAN、SRGAN）")
    if mode == "reconstruct" and kind != "autoencoder":
        raise ValueError("重建模式只能用于 AE / VAE / AAE")
    if mode in ("translate", "superres") and kind not in (
            "img2img", "superres", "multidomain"):
        raise ValueError("图像翻译/超分模式只能用于 pix2pix / cyclegan / "
                         "dualgan / discogan / stargan / srgan")

    gen = bundle["gen"]
    model_obj = bundle.get("model")
    modules = (model_obj or {}).get("modules", {}) if model_obj else {}
    enc = modules.get("enc")
    if mode == "reconstruct" and enc is None:
        weight = _find_role_weight(bundle["dir"], cfg["name"], "enc")
        if weight is not None:
            enc = load_bundle(str(weight), dev)["model"]["modules"].get("enc")
        if enc is None:
            raise ValueError("未找到编码器权重（*_enc_best/last.pth）")
        enc = enc.to(dev).eval()

    target_gen = gen
    if family in ("cyclegan", "dualgan", "discogan") and \
            str(which).upper() == "G_BA":
        w = weight_path_b
        if not w:
            p = _find_role_weight(bundle["dir"], cfg["name"], "gen_ba")
            w = str(p) if p is not None else ""
        if not w:
            raise ValueError("未找到 G_BA 权重，无法执行 B→A 转换")
        target_gen = load_bundle(w, dev)["gen"]

    label = None
    if family in ("stargan", "starganv2"):
        nc = int(cfg.get("num_classes") or 10)
        label = torch.tensor([1 if nc > 1 else 0], dtype=torch.long,
                             device=dev)

    scale = int(cfg.get("scale") or 4) if family == "srgan" else 1
    in_size = (cfg["img_size"] // scale if family == "srgan"
               else cfg["img_size"])
    results, errors = [], []
    for src in files:
        try:
            x = _load_image_tensor(src, cfg["channels"], in_size, dev)
            with torch.no_grad():
                if mode == "reconstruct":
                    if family == "vae":
                        mu, _ = enc(x)
                        out = gen(mu)
                    else:
                        out = gen(enc(x))
                elif family in ("stargan", "starganv2"):
                    out = target_gen(x, label)
                else:
                    out = target_gen(x)
            out01 = _to01(out)[0]
            results.append({
                "name": src.name,
                "source": str(src),
                "input_b64": _b64(_to01(x)[0]),
                "output_b64": _b64(out01),
            })
        except Exception as e:
            errors.append({"name": src.name, "error": str(e)})
    if not results:
        raise ValueError(
            f"文件夹前 {len(files)} 张图片均无法读取: "
            f"{errors[0]['error'] if errors else '未知错误'}")

    saved_dir = None
    if save:
        items = [{"name": r["name"], "b64": r["output_b64"]}
                 for r in results]
        saved_dir, saved = save_images(
            items, output_dir=output_dir, prefix="inference")
        for r, p in zip(results, saved):
            r["saved"] = p

    return {
        "ok": True, "mode": "folder", "infer_mode": mode,
        "family": family, "kind": kind, "count": len(results),
        "n": len(results), "source": str(root),
        "results": results, "images": [r["output_b64"] for r in results],
        "errors": errors, "saved_dir": saved_dir,
        "config": {k: cfg.get(k) for k in
                   ("name", "family", "kind", "latent_dim", "img_size",
                    "channels", "num_classes", "scale", "width", "ngf")},
        "weight": str(weight_path), "seed": seed,
    }


def latent_walk(weight_path, steps=8, seed=None, device="cpu", mode="linear"):
    """潜在空间插值可视化：两张噪声之间插值 → 网格"""
    import torch.nn.functional as F
    bundle = load_bundle(weight_path, device)
    ensure_generative_role(bundle)
    cfg = bundle["cfg"]
    if cfg.get("kind") in ("img2img", "superres", "cogan", "multidomain",
                           "text2img"):
        raise ValueError(
            "潜在空间插值仅适用于无条件/条件/自编码生成模型；"
            "图像翻译、多域迁移、CoGAN 与文本生成图像请使用推理页"
            "对应的图像/文本输入")
    dev = pick_device(device)
    if seed is not None:
        torch.manual_seed(int(seed))
    gen = bundle["gen"]
    z0 = torch.randn(1, cfg["latent_dim"], device=dev)
    z1 = torch.randn(1, cfg["latent_dim"], device=dev)
    steps = max(2, int(steps))
    frames = []
    with torch.no_grad():
        for i in range(steps):
            t = i / (steps - 1)
            if str(mode).lower() == "spherical":
                a = F.normalize(z0, dim=1)
                b = F.normalize(z1, dim=1)
                omega = torch.acos((a * b).sum(1, keepdim=True).clamp(-1, 1))
                z = (torch.sin((1 - t) * omega) / torch.sin(omega) * a +
                     torch.sin(t * omega) / torch.sin(omega) * b)
            else:
                z = (1 - t) * z0 + t * z1
            if cfg.get("family") in ("progan", "stylegan"):
                st = int(round(math.log2(cfg["img_size"] / 4)))
                img = gen(z, 1.0, st)
            elif cfg.get("family") in ("cgan_fc", "cgan_cnn"):
                # 潜在插值固定类别 0，仅观察噪声/风格连续变化
                lab = torch.zeros(z.size(0), dtype=torch.long, device=dev)
                img = gen(z, lab)
            else:
                img = gen(z)
            frames.append(img)
    imgs = torch.cat(frames, dim=0)
    grid, url = _save_result([imgs], steps, "latent_walk")
    return {"ok": True, "grid_b64": _b64(grid), "grid_url": url,
            "steps": steps, "config": cfg}
