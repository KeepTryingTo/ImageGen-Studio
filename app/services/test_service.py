# -*- coding: utf-8 -*-
"""测试模式：在数据集上评估生成/重构/翻译/超分/文生图/扩散，输出指标与可视化预览"""
import base64
import json
import math
from pathlib import Path

import torch
from torchvision.utils import save_image

from app.services.datasets import build_dataloader
from app.services.diffusion import DiffusionSchedule, make_control
from app.services.gan_generate import (_find_role_weight,
                                       ensure_generative_role, load_bundle)
from app.services.metrics_service import (frechet_distance, inception_score,
                                          summarize)
from app.services.train_common import pick_device, set_seed
from app.services.validation import validate_dataset_for_kind


def _to01(x):
    if x.dim() == 3:
        x = x.unsqueeze(1)
    x = x.detach().float().cpu()
    if x.min() < -0.05:
        x = (x + 1.0) / 2.0
    return x.clamp(0, 1)


def _collect(loader, n):
    """取前 n 个样本（返回两个张量：输入/目标）"""
    a_list, b_list = [], []
    total = 0
    for batch in loader:
        a = batch[0]
        b = batch[1] if len(batch) > 1 else None
        a_list.append(a)
        if b is not None:
            b_list.append(b)
        total += a.size(0)
        if total >= n:
            break
    a = torch.cat(a_list, dim=0)[:n]
    b = torch.cat(b_list, dim=0)[:n] if b_list else None
    return a, b


def _collect_text(loader, n):
    imgs, toks, lens = [], [], []
    total = 0
    for batch in loader:
        imgs.append(batch[0])
        toks.append(batch[1])
        lens.append(batch[2])
        total += batch[0].size(0)
        if total >= n:
            break
    imgs = torch.cat(imgs, dim=0)[:n]
    maxw = max(t.size(1) for t in toks)
    padded = []
    for t in toks:
        if t.size(1) == maxw:
            padded.append(t)
        else:
            p = torch.zeros(t.size(0), maxw, dtype=t.dtype)
            p[:, :t.size(1)] = t
            padded.append(p)
    return imgs, torch.cat(padded, 0)[:n], torch.cat(lens, 0)[:n]


def _save(imgs, path, nrow):
    save_image(_to01(imgs), str(path), nrow=nrow, padding=2)
    return path


def _save_previews(params, previews):
    """按需保存可视化结果（仅对比网格预览图，不保存原始张量/逐样本图像）"""
    if not params.get("save") or not previews:
        return None
    from app.services.visual_io import save_images
    items = []
    for p in previews:
        try:
            data = Path(p).read_bytes()
        except OSError:
            continue
        items.append({"name": Path(p).stem,
                      "b64": base64.b64encode(data).decode("ascii")})
    if not items:
        return None
    saved_dir, _ = save_images(items, output_dir=params.get("output_dir"),
                               prefix="gan_test")
    return saved_dir


def run_test(task, params):
    device = pick_device(params.get("device"))
    set_seed(int(params.get("seed") or 42))
    task.log("加载生成器权重 ...")
    bundle = load_bundle(params["weight_path"], device,
                         {"model": params.get("model") or None})
    ensure_generative_role(bundle)
    cfg = bundle["cfg"]
    family = cfg.get("family")
    kind = cfg.get("kind")
    validate_dataset_for_kind(kind, family, params.get("dataset"))
    model = bundle.get("model")
    modules = (model or {}).get("modules", {}) if model else {}
    gen = bundle["gen"]
    n = int(params.get("n") or 64)

    dl = dict(params)
    dl["img_size"] = int(cfg.get("img_size") or params.get("img_size") or 0)
    dl["channels"] = int(cfg.get("channels") or params.get("channels") or 0)
    dl["batch_size"] = int(params.get("batch_size") or 16)
    dl["num_workers"] = 0
    dl["augment"] = False
    if family == "srgan":
        dl["scale"] = int(cfg.get("scale") or params.get("scale") or 4)
    task.log("准备测试数据集（下载/解压/索引进度会实时写入日志）...")

    def _data_progress(pct, msg):
        try:
            pct = float(pct)
            metrics = dict(getattr(task, "metrics", None) or {})
            if pct >= 0:
                metrics["data_progress"] = round(pct, 1)
                task.progress = min(5.0, max(0.0, pct / 100.0 * 5.0))
            else:
                metrics.pop("data_progress", None)
            task.metrics = metrics
            task.log(f"[数据] {msg}")
        except Exception:
            pass

    loader, info = build_dataloader(dl, progress=_data_progress)
    task.metrics = {k: v for k, v in (getattr(task, "metrics", None) or {}).items()
                    if k != "data_progress"}
    task.progress = 5.0
    task.log(f"评估 {min(n, info['num_images'])} 个样本 | 算法 {cfg.get('name')}"
             f" ({family})")

    metrics_wanted = list(params.get("metrics") or ["psnr", "ssim"])
    metrics = {}
    previews = []
    save_dir = Path(task.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    warnings = []

    if kind == "diffusion":
        vae = modules.get("vae")
        if vae is not None:
            vw = _find_role_weight(bundle["dir"], cfg["name"], "vae")
            if vw is not None:
                vae = load_bundle(str(vw), device)["model"]["modules"].get(
                    "vae") or vae
            vae = vae.to(device).eval()
        text_net = modules.get("text")
        tw = _find_role_weight(bundle["dir"], cfg["name"], "text")
        if tw is not None:
            text_net = load_bundle(str(tw), device)["model"]["modules"].get(
                "text") or text_net
            text_net = text_net.to(device).eval()
        sent = None
        control = None
        y = None
        if info.get("dataset") == "text2img":
            real_a, tokens, lens = _collect_text(
                loader, min(n, info["num_images"]))
            real_a = real_a.to(device)
            if text_net is not None:
                sent, _, _ = text_net(tokens.to(device), lens.to(device))
        else:
            real_a, real_b = _collect(loader, min(n, info["num_images"]))
            real_a = real_a.to(device)
            if int(cfg.get("num_classes") or 0) > 0 and real_b is not None:
                y = real_b.long().to(device)
            if cfg.get("family") == "diffusion_control":
                control = make_control(real_a)
        b = real_a.size(0)
        if vae is not None:
            shape = (b, int(cfg.get("latent_ch") or 4),
                     max(4, cfg["img_size"] // 8),
                     max(4, cfg["img_size"] // 8))
        else:
            shape = (b, cfg["channels"], cfg["img_size"], cfg["img_size"])
        diff = DiffusionSchedule(int(cfg.get("T") or 1000),
                                 cfg.get("schedule") or "linear", device)

        def eps_fn(x, t):
            return gen(x, t, y=y, text=sent, control=control)

        with torch.no_grad():
            samples, _ = diff.sample(
                eps_fn, shape, steps=min(int(cfg.get("sample_steps") or 50),
                                         50),
                eta=float(cfg.get("eta") or 0.0), device=device)
            if vae is not None:
                samples = vae.decode(samples)
        metrics = summarize(real_a, samples, metrics_wanted)
        metrics["pixel_mean"] = round(float(_to01(samples).mean()), 4)
        metrics["pixel_std"] = round(float(_to01(samples).std()), 4)
        metrics = {k: (v if isinstance(v, (int, float)) and
                       math.isfinite(float(v)) else None)
                   for k, v in (metrics or {}).items()}
        p = _save(torch.cat([real_a[:16], samples[:16]], 0),
                  save_dir / "diffusion_grid.png", 8)
        previews.append(p)
        result = {
            "ok": True, "family": family, "kind": kind,
            "model": cfg.get("name"), "dataset": info["dataset"],
            "num_samples": int(b), "metrics": metrics,
            "warnings": warnings,
            "previews": [f"/runs/gan_test/{save_dir.name}/{p.name}"
                         for p in previews],
            "saved_dir": _save_previews(params, previews),
            "config": {k: v for k, v in cfg.items() if k != "vocab"},
            "weight": params["weight_path"],
        }
        (save_dir / "test_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        task.result = result
        task.log("Diffusion 测试完成: " + json.dumps(
            metrics, ensure_ascii=False))
        return result

    if kind == "text2img":
        text_net = modules.get("text")
        tw = _find_role_weight(bundle["dir"], cfg["name"], "text")
        if tw is not None:
            text_net = load_bundle(str(tw), device)["model"]["modules"].get(
                "text") or text_net
        if text_net is None:
            raise ValueError("未找到文本编码器权重（*_text_best/last.pth）")
        text_net = text_net.to(device).eval()
        real_a, tokens, lens = _collect_text(loader, min(n, info["num_images"]))
        real_a = real_a.to(device)
        tokens, lens = tokens.to(device), lens.to(device)
        bs = real_a.size(0)
        with torch.no_grad():
            sent, words, mask = text_net(tokens, lens)
            z = torch.randn(bs, cfg["latent_dim"], device=device)
            fake = gen(z, sent, words, mask)
        metrics = summarize(real_a, fake, metrics_wanted)
        metrics["pixel_mean"] = round(float(_to01(fake).mean()), 4)
        metrics["pixel_std"] = round(float(_to01(fake).std()), 4)
        p = _save(torch.cat([real_a[:16], fake[:16]], 0),
                  save_dir / "text2img_grid.png", 8)
        previews.append(p)
        metrics = {k: (v if isinstance(v, (int, float)) and
                       math.isfinite(float(v)) else None)
                   for k, v in (metrics or {}).items()}
        result = {
            "ok": True, "family": family, "kind": kind,
            "model": cfg.get("name"), "dataset": info["dataset"],
            "num_samples": int(bs), "metrics": metrics,
            "warnings": warnings,
            "previews": [f"/runs/gan_test/{save_dir.name}/{p.name}"
                         for p in previews],
            "saved_dir": _save_previews(params, previews),
            "config": {k: v for k, v in cfg.items() if k != "vocab"},
            "weight": params["weight_path"],
        }
        (save_dir / "test_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        task.result = result
        task.log("文本生成图像测试完成: " + json.dumps(
            metrics, ensure_ascii=False))
        return result

    real_a, real_b = _collect(loader, n)
    real_a = real_a.to(device)
    if real_b is not None:
        real_b = real_b.to(device)
    bs = real_a.size(0)
    with torch.no_grad():
        if kind == "autoencoder":
            enc = modules.get("enc")
            if enc is None:
                w = _find_role_weight(bundle["dir"], cfg["name"], "enc")
                if w is None:
                    raise ValueError("未找到编码器权重，无法测试重构")
                enc = load_bundle(str(w), device)["model"]["modules"]["enc"]
            enc = enc.to(device).eval()
            if family == "vae":
                mu, _ = enc(real_a)
                recon = gen(mu)
            else:
                recon = gen(enc(real_a))
            metrics = summarize(real_a, recon, metrics_wanted)
            p = _save(torch.cat([real_a[:16], recon[:16]], 0),
                      save_dir / "recon_grid.png", 8)
            previews.append(p)
            task.log("重构指标: " + json.dumps(metrics, ensure_ascii=False))

        elif kind in ("img2img", "superres"):
            if kind == "superres":
                fake = gen(real_a)
                target = real_b if real_b is not None else real_a
                metrics = summarize(target, fake, metrics_wanted)
                p = _save(torch.cat([F_up(real_a, target), fake[:16],
                                     target[:16]], 0),
                          save_dir / "sr_grid.png", 8)
                previews.append(p)
            elif family in ("cyclegan", "dualgan", "discogan"):
                # 反向生成器必须从 checkpoint 加载（模型内新建的是随机权重）
                w = params.get("weight_path_b")
                if not w:
                    p = _find_role_weight(bundle["dir"], cfg["name"], "gen_ba")
                    w = str(p) if p is not None else ""
                if not w:
                    raise ValueError("未找到 G_BA 权重，无法评估循环一致性")
                gen_ba = load_bundle(w, device)["gen"]
                fake_b = gen(real_a)
                fake_a = gen_ba(real_b if real_b is not None else real_a)
                cyc_a = gen_ba(fake_b)
                metrics = summarize(real_a, cyc_a, metrics_wanted)
                b_show = real_b[:16] if real_b is not None else real_a[:16]
                p = _save(torch.cat([real_a[:16], fake_b[:16], b_show,
                                     fake_a[:16]], 0),
                          save_dir / "cycle_grid.png", 8)
                previews.append(p)
            else:  # pix2pix
                fake = gen(real_a)
                target = real_b if real_b is not None else real_a
                metrics = summarize(target, fake, metrics_wanted)
                p = _save(torch.cat([real_a[:8], fake[:8], target[:8]], 0),
                          save_dir / "pix2pix_grid.png", 8)
                previews.append(p)
            task.log("评估指标: " + json.dumps(metrics, ensure_ascii=False))

        elif kind == "multidomain":
            nc = max(1, int(cfg.get("num_classes") or 10))
            labels = (real_b.long() if real_b is not None
                      else torch.zeros(bs, dtype=torch.long, device=device))
            target = (labels + 1) % nc
            fake = gen(real_a, target)
            metrics = summarize(real_a, fake, metrics_wanted)
            p = _save(torch.cat([real_a[:8], fake[:8]], 0),
                      save_dir / "multidomain_grid.png", 8)
            previews.append(p)
            task.log("多域迁移指标: " + json.dumps(metrics, ensure_ascii=False))

        elif kind == "cogan":
            z = torch.randn(bs, cfg["latent_dim"], device=device)
            g1, g2 = gen(z)
            fake = torch.cat([g1, g2], 0)
            metrics["pixel_mean"] = round(float(_to01(fake).mean()), 4)
            metrics["pixel_std"] = round(float(_to01(fake).std()), 4)
            p = _save(fake[:64], save_dir / "cogan_grid.png", 8)
            previews.append(p)
            task.log("CoGAN 双域生成: " + json.dumps(metrics,
                                                    ensure_ascii=False))

        else:  # 无条件 / 条件生成
            z = torch.randn(bs, cfg["latent_dim"], device=device)
            if family in ("cgan_fc", "cgan_cnn"):
                labels = torch.randint(0, cfg.get("num_classes", 10), (bs,),
                                       device=device)
                fake = gen(z, labels)
            elif family in ("progan", "stylegan"):
                steps = int(round(math.log2(cfg["img_size"] / 4)))
                fake = gen(z, 1.0, steps)
            else:
                fake = gen(z)
            p = _save(fake[:64], save_dir / "generated_grid.png", 8)
            previews.append(p)
            p2 = _save(real_a[:64], save_dir / "real_grid.png", 8)
            previews.append(p2)
            metrics["pixel_mean"] = round(float(_to01(fake).mean()), 4)
            metrics["pixel_std"] = round(float(_to01(fake).std()), 4)
            if params.get("compute_fid"):
                task.log("计算 FID（需要 Inception-V3 权重，可能联网下载）...")
                fid = frechet_distance(real_a, fake, device)
                if fid is None:
                    warnings.append("FID 计算失败（Inception 权重不可用）")
                else:
                    metrics["fid"] = round(fid, 4)
                is_score = inception_score(fake, device)
                if is_score is not None:
                    metrics["inception_score"] = round(is_score, 4)
            task.log("生成统计: " + json.dumps(metrics, ensure_ascii=False))

    metrics = {k: (v if isinstance(v, (int, float)) and
                   math.isfinite(float(v)) else None)
               for k, v in (metrics or {}).items()}
    result = {
        "ok": True, "family": family, "kind": kind,
        "model": cfg.get("name"), "dataset": info["dataset"],
        "num_samples": int(bs), "metrics": metrics,
        "warnings": warnings,
        "previews": [f"/runs/gan_test/{save_dir.name}/{p.name}"
                     for p in previews],
        "saved_dir": _save_previews(params, previews),
        "config": {k: v for k, v in cfg.items() if k != "vocab"},
        "weight": params["weight_path"],
    }
    (save_dir / "test_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    task.result = result
    task.log("测试完成: " + json.dumps(metrics, ensure_ascii=False))
    return result


def F_up(lr, hr):
    """把 LR 放大到 HR 尺寸（保持 [-1,1] 范围），仅用于预览拼接"""
    return torch.nn.functional.interpolate(
        lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
