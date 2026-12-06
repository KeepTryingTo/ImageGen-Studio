# -*- coding: utf-8 -*-
"""Unified training service for 38 GAN / generative algorithm families.

Families:
  adv      GAN / DCGAN / custom (BCE / LSGAN / Hinge)
  cgan     conditional GAN (labels in G/D)
  wgangp   Wasserstein GAN + gradient penalty
  wgan_div Wasserstein GAN + W-div gradient penalty
  softmax  Softmax GAN (partition-function discriminator)
  ae/vae   AE / DAE / DropoutAE / VAE
  aae      adversarial autoencoder
  cogan    coupled generators for two domains
  pix2pix  paired image translation
  srgan    super resolution
  cyclegan unpaired image translation
  dualgan  dual WGAN-GP unpaired translation
  discogan bidirectional cycle/pixel translation
  stargan  multi-domain translation (class labels)
  starganv2 style-based multi-domain translation
  progan/stylegan progressive generation (WGAN-GP)
"""
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from app.core.optim_builders import build_scheduler, build_torch_optimizer
from app.core.registry import build_model, get_algorithm_meta
from app.services.datasets import build_dataloader
from app.services.diffusion import DiffusionSchedule, make_control
from app.services.gan_losses import build_gan_loss
from app.services.validation import (validate_dataset_for_kind,
                                     validate_model_config)
from app.services.train_common import (load_state_dict_file, pick_device,
                                       plot_loss_curves, reload_task_history,
                                       save_checkpoint, set_seed)

ADV_FAMILIES = {"adv_fc", "adv_conv", "adv_custom"}
CGAN_FAMILIES = {"cgan_fc", "cgan_cnn"}
WGAN_FAMILIES = {"wgangp", "progan", "stylegan"}
AE_FAMILIES = {"ae", "vae", "aae"}
TRANS_FAMILIES = {"pix2pix", "srgan", "cyclegan", "dualgan", "discogan"}
TWO_DOMAIN_FAMILIES = {"cyclegan", "dualgan", "discogan"}
MULTIDOMAIN_FAMILIES = {"stargan", "starganv2"}
TEXT_FAMILIES = {"text_attn", "text_stack", "text_df", "text_style"}
DIFFUSION_FAMILIES = {"diffusion", "diffusion_latent", "diffusion_control"}


def _check_stop(task):
    if task.stop_event.is_set():
        raise StopIteration


def _nrow(n):
    return max(1, int(math.sqrt(max(1, int(n)))))


def _to01(imgs):
    if imgs.dim() == 3:
        imgs = imgs.unsqueeze(1)
    return ((imgs.clamp(-1, 1) + 1.0) / 2.0).detach().cpu()


def _finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return True


def _safe_value(value):
    if value is None:
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return value
    return round(fv, 5) if math.isfinite(fv) else None


def _safe_metrics(metrics):
    return {k: _safe_value(v) for k, v in (metrics or {}).items()}


def _warn_nan(task, message):
    if getattr(task, "_nan_warned", False):
        return
    try:
        task.log(f"[WARN] {message}；后续同类告警已省略")
        task._nan_warned = True
    except Exception:
        pass


def _save_grid(imgs, path, nrow=4):
    from torchvision.utils import save_image
    save_image(_to01(imgs), str(path), nrow=nrow, padding=2)
    return str(path)


def _save_strip(images, path):
    """Save a horizontal strip of images (N per row)."""
    from torchvision.utils import save_image
    if not images:
        return ""
    tensors = [_to01(t) for t in images]
    cols = min(t.size(0) for t in tensors)
    tensors = [t[:cols] for t in tensors]
    row = torch.cat(tensors, dim=3)
    save_image(row, str(path), nrow=1, padding=2)
    return str(path)


def _reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    return mu + torch.randn_like(std) * std


def _gradient_penalty(d_fn, real, fake, lambda_gp=10.0):
    b = real.size(0)
    alpha = torch.rand(b, 1, 1, 1, device=real.device)
    interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    out = d_fn(interp)
    grads = torch.autograd.grad(outputs=out.sum(), inputs=interp,
                                create_graph=True, retain_graph=True,
                                only_inputs=True)[0]
    gp = ((grads.flatten(1).norm(2, dim=1) - 1) ** 2).mean()
    return gp * float(lambda_gp)


def _prog_state(epoch, epochs, target_steps, enabled):
    if not enabled or target_steps <= 0:
        return target_steps, 1.0
    stages = target_steps + 1
    if epochs <= stages:
        # If epochs are fewer than stages, spread stages across epochs so the
        # final resolution is trained at least once.
        if epochs <= 1:
            return target_steps, 1.0
        stage = int(round((epoch - 1) / (epochs - 1) * target_steps))
        return min(target_steps, stage), 1.0
    per = max(1, int(math.ceil(epochs / stages)))
    stage = min(target_steps, (epoch - 1) // per)
    in_stage = ((epoch - 1) % per) + 1
    alpha = min(1.0, in_stage / per)
    return stage, alpha


def _roles_for(family):
    if family in AE_FAMILIES:
        return ["gen", "enc"] + (["dis"] if family == "aae" else [])
    if family in TWO_DOMAIN_FAMILIES:
        return ["gen", "gen_ba", "dis_a", "dis_b"]
    if family in TEXT_FAMILIES:
        return ["gen", "dis", "text"]
    if family == "diffusion_latent":
        return ["gen", "vae", "text"]
    if family in DIFFUSION_FAMILIES:
        return ["gen"]
    return ["gen", "dis"]


def _opt_for(role, opt_g, opt_d):
    if role in ("gen", "gen_ba", "enc", "text", "vae", "control"):
        return opt_g
    if role in ("dis", "dis_a", "dis_b"):
        return opt_d
    return None


def _save_roles(save_dir, cfg, tag, roles, modules, opt_g, opt_d, sched_g,
                sched_d, epoch, best_metric):
    paths = {}
    for role in roles:
        net = modules.get(role)
        if net is None:
            continue
        opt = _opt_for(role, opt_g, opt_d)
        sched = sched_g if role in ("gen", "enc") else (
            sched_d if role in ("dis", "dis_a") else None)
        path = Path(save_dir) / f"{cfg['name']}_{role}_{tag}.pth"
        save_checkpoint(path, net=net, optimizer=opt, scheduler=sched,
                        epoch=epoch, best_metric=best_metric,
                        config=cfg, role=role)
        paths[role] = str(path)
    return paths


def _fixed_batch(loader, n):
    try:
        batch = next(iter(loader))
    except StopIteration:
        return None
    out = []
    for item in batch:
        out.append(item[:n].cpu() if torch.is_tensor(item) else item)
    return tuple(out)


def _sample_adv(model, family, cfg, n, device, labels=None, alpha=1.0,
                steps=None):
    gen = model["gen"]
    z = torch.randn(n, cfg["latent_dim"], device=device)
    with torch.no_grad():
        if family in CGAN_FAMILIES:
            if labels is None:
                labels = torch.arange(n, device=device) % cfg["num_classes"]
            imgs = gen(z, labels.to(device))
        elif family in ("progan", "stylegan"):
            if steps is None:
                steps = int(round(math.log2(cfg["img_size"] / 4)))
            imgs = gen(z, float(alpha), int(steps))
        else:
            imgs = gen(z)
    return imgs


def _run_adversarial(task, params, model, cfg, family, loader, info, save_dir,
                     samples_dir, opt_g, opt_d, sched_g, sched_d, crit,
                     epochs, start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    is_cond = family in CGAN_FAMILIES
    is_prog = family in ("progan", "stylegan")
    wgan = family in WGAN_FAMILIES or str(params.get("loss")) == "wgan_gp"
    n_critic = max(1, int(params.get("n_critic") or 5))
    lambda_gp = float(params.get("lambda_gp") or 10.0)
    target_steps = int(round(math.log2(cfg["img_size"] / 4)))
    progressive = bool(params.get("progressive", True)) and is_prog

    n_show = int(params.get("num_samples") or 16)
    fixed_labels = (torch.arange(n_show, device=device) %
                    cfg["num_classes"]) if is_cond else None
    sample_files = []

    def g_fwd(z, lab, ag, st):
        if is_cond:
            return gen(z, lab)
        if is_prog:
            return gen(z, ag, st)
        return gen(z)

    def d_fwd(x, lab, ag, st):
        if is_cond:
            return dis(x, lab)
        if is_prog:
            return dis(x, ag, st)
        return dis(x)

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        steps, alpha = _prog_state(epoch, epochs, target_steps, progressive)
        stage_size = 4 * (2 ** steps)
        run_d = run_g = run_gp = 0.0
        real_ok = fake_ok = seen = 0
        nb = len(loader)

        for i, batch in enumerate(loader):
            _check_stop(task)
            real, labels = batch[0].to(device), None
            if is_cond:
                labels = batch[1].to(device)
            if progressive:
                real_s = F.interpolate(real, size=stage_size, mode="bilinear",
                                       align_corners=False)
            else:
                real_s = real
            bs = real_s.size(0)

            if wgan:
                gp_val = 0.0
                for _ in range(n_critic):
                    z = torch.randn(bs, cfg["latent_dim"], device=device)
                    with torch.no_grad():
                        fake = g_fwd(z, labels, alpha, steps)
                    opt_d.zero_grad(set_to_none=True)
                    d_real = d_fwd(real_s, labels, alpha, steps)
                    d_fake = d_fwd(fake, labels, alpha, steps)
                    gp = _gradient_penalty(
                        lambda x: d_fwd(x, labels, alpha, steps), real_s,
                        fake, lambda_gp)
                    d_loss = d_fake.mean() - d_real.mean() + gp
                    if _finite(d_loss.detach()):
                        d_loss.backward()
                        if family in ("progan", "stylegan"):
                            torch.nn.utils.clip_grad_norm_(
                                dis.parameters(), 10.0)
                        opt_d.step()
                    else:
                        opt_d.zero_grad(set_to_none=True)
                        _warn_nan(task, f"{family} 判别器损失出现 NaN/Inf"
                                       f"（gp={float(gp.detach()):g}），已跳过该步")
                    gp_val = float(gp.detach())
                opt_g.zero_grad(set_to_none=True)
                z = torch.randn(bs, cfg["latent_dim"], device=device)
                g_loss = -d_fwd(g_fwd(z, labels, alpha, steps), labels,
                                alpha, steps).mean()
                if _finite(g_loss.detach()):
                    g_loss.backward()
                    if family in ("progan", "stylegan"):
                        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
                    opt_g.step()
                else:
                    opt_g.zero_grad(set_to_none=True)
                    _warn_nan(task, f"{family} 生成器损失出现 NaN/Inf，已跳过该步")
                run_gp += gp_val
            else:
                z = torch.randn(bs, cfg["latent_dim"], device=device)
                fake = g_fwd(z, labels, alpha, steps)
                opt_d.zero_grad(set_to_none=True)
                d_real = d_fwd(real_s, labels, alpha, steps)
                d_fake = d_fwd(fake.detach(), labels, alpha, steps)
                d_loss = crit.d_loss(d_real, d_fake)
                if _finite(d_loss.detach()):
                    d_loss.backward()
                    opt_d.step()
                else:
                    opt_d.zero_grad(set_to_none=True)
                    _warn_nan(task, f"{family} 判别器损失出现 NaN/Inf，已跳过该步")

                opt_g.zero_grad(set_to_none=True)
                z = torch.randn(bs, cfg["latent_dim"], device=device)
                gen_logits = d_fwd(g_fwd(z, labels, alpha, steps), labels,
                                   alpha, steps)
                g_loss = crit.g_loss(gen_logits)
                if _finite(g_loss.detach()):
                    g_loss.backward()
                    opt_g.step()
                else:
                    opt_g.zero_grad(set_to_none=True)
                    _warn_nan(task, f"{family} 生成器损失出现 NaN/Inf，已跳过该步")

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            with torch.no_grad():
                # LSGAN expects 1/0; use 0.5 threshold. Logits losses use 0.
                thr = 0.5 if crit.__class__.__name__ == "LSGANLoss" else 0.0
                real_ok += int((d_real > thr).sum())
                fake_ok += int((d_fake < thr).sum())
                seen += 2 * bs

            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1),
                     "gp": run_gp / (i + 1) if wgan else None},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        d_ep = run_d / max(1, nb)
        g_ep = run_g / max(1, nb)
        metrics = {
            "d_loss": round(d_ep, 5), "g_loss": round(g_ep, 5),
            "d_real": round(float(d_real.mean().detach()), 4),
            "d_fake": round(float(d_fake.mean().detach()), 4),
            "d_real_acc": round(real_ok / max(1, seen // 2), 4),
            "d_fake_acc": round(fake_ok / max(1, seen // 2), 4),
            "steps": steps, "alpha": round(alpha, 3)}
        if wgan:
            metrics["gp"] = round(run_gp / max(1, nb), 4)

        def sample_fn():
            # Use current stage/alpha so previews match the resolution being trained.
            return _sample_adv(model, family, cfg, n_show, device,
                               fixed_labels, alpha=alpha, steps=steps)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params)

    return sample_files


def _run_autoencoder(task, params, model, cfg, family, loader, info, save_dir,
                     samples_dir, opt_g, opt_d, sched_g, sched_d, crit,
                     epochs, start_epoch, best, modules, roles, device):
    gen, enc, dis = model["gen"], model["enc"], model["dis"]
    variant = (model["spec"] or {}).get("variant", "")
    noise_std = float(params.get("noise_std") or 0.3)
    kl_w = float(params.get("kl_weight") or 1.0)
    n_show = int(params.get("num_samples") or 16)
    fixed = _fixed_batch(loader, n_show)
    fixed_x = fixed[0].to(device) if fixed else None
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        enc.train()
        if dis is not None:
            dis.train()
        run_rec = run_adv = run_d = 0.0
        nb = len(loader)
        for i, batch in enumerate(loader):
            _check_stop(task)
            x = batch[0].to(device)
            if family == "ae":
                x_in = x
                if variant == "dae":
                    x_in = torch.clamp(x + torch.randn_like(x) * noise_std,
                                       -1, 1)
                recon = gen(enc(x_in))
                rec_loss = F.mse_loss(recon, x)
                opt_g.zero_grad(set_to_none=True)
                rec_loss.backward()
                opt_g.step()
                adv_loss = torch.zeros((), device=device)
            elif family == "vae":
                mu, logvar = enc(x)
                z = _reparameterize(mu, logvar)
                recon = gen(z)
                rec = F.mse_loss(recon, x)
                kl = -0.5 * torch.mean(
                    1 + logvar - mu.pow(2) - logvar.exp())
                rec_loss = rec + kl_w * kl
                opt_g.zero_grad(set_to_none=True)
                rec_loss.backward()
                opt_g.step()
                adv_loss = kl.detach()
            else:  # aae
                z = enc(x)
                recon = gen(z)
                rec = F.mse_loss(recon, x)
                prior = torch.randn_like(z)
                opt_d.zero_grad(set_to_none=True)
                d_loss = crit.d_loss(dis(prior), dis(z.detach()))
                d_loss.backward()
                opt_d.step()
                opt_g.zero_grad(set_to_none=True)
                adv_loss = crit.g_loss(dis(z))
                g_loss = rec + adv_loss
                g_loss.backward()
                opt_g.step()
                rec_loss = rec
                run_d += float(d_loss.detach())
            run_rec += float(rec_loss.detach())
            run_adv += float(adv_loss.detach())
            _report(task, epoch, epochs, i, nb,
                    {"rec_loss": run_rec / (i + 1),
                     "g_loss": run_adv / (i + 1) if family == "aae" else None,
                     "d_loss": run_d / (i + 1) if family == "aae" else None},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None and dis is not None:
            sched_d.step()
        metrics = {"rec_loss": round(run_rec / max(1, nb), 5)}
        if family == "vae":
            metrics["kl_loss"] = round(run_adv / max(1, nb), 5)
        if family == "aae":
            metrics["g_loss"] = round(run_adv / max(1, nb), 5)
            metrics["d_loss"] = round(run_d / max(1, nb), 5)

        def sample_fn():
            z = torch.randn(n_show, cfg["latent_dim"], device=device)
            with torch.no_grad():
                gen_out = gen(z)
                if fixed_x is None:
                    return gen_out
                recon = gen(enc(fixed_x) if family != "vae"
                            else gen(_reparameterize(*enc(fixed_x))))
                return torch.cat([fixed_x[:n_show], recon[:n_show]], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params)

    return sample_files


def _run_pix2pix(task, params, model, cfg, family, loader, info, save_dir,
                 samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                 start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    l1_w = float(params.get("l1_weight") or 100.0)
    n_show = int(params.get("num_samples") or 16)
    fixed = _fixed_batch(loader, n_show)
    fixed_x = fixed[0].to(device) if fixed else None
    fixed_y = fixed[1].to(device) if fixed else None
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        run_d = run_g = run_adv = run_l1 = 0.0
        nb = len(loader)
        for i, (x, y) in enumerate(loader):
            _check_stop(task)
            x, y = x.to(device), y.to(device)
            fake = gen(x)
            opt_d.zero_grad(set_to_none=True)
            d_loss = crit.d_loss(dis(x, y), dis(x, fake.detach()))
            d_loss.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            adv = crit.g_loss(dis(x, fake))
            l1 = F.l1_loss(fake, y)
            g_loss = adv + l1_w * l1
            g_loss.backward()
            opt_g.step()

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            run_adv += float(adv.detach())
            run_l1 += float(l1.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1),
                     "l1": run_l1 / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "adv_loss": round(run_adv / max(1, nb), 5),
                   "l1_loss": round(run_l1 / max(1, nb), 5)}

        def sample_fn():
            with torch.no_grad():
                return torch.cat([fixed_x, fixed_y, gen(fixed_x)], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


def _run_srgan(task, params, model, cfg, family, loader, info, save_dir,
               samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
               start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    content_w = float(params.get("content_weight") or 1.0)
    adv_w = float(params.get("adv_weight") or 1e-3)
    percept_w = float(params.get("perceptual_weight") or 0.0)
    vgg = None
    if percept_w > 0:
        try:
            from torchvision.models import VGG19_Weights, vgg19
            vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:18]
            vgg = vgg.eval().to(device)
            for p in vgg.parameters():
                p.requires_grad = False
            task.log("SRGAN perceptual loss: VGG19 loaded")
        except Exception as e:
            task.log(f"[WARN] VGG19 perceptual loss unavailable "
                     f"({type(e).__name__}); fallback to pixel loss only")
            vgg = None
    n_show = int(params.get("num_samples") or 8)
    fixed = _fixed_batch(loader, n_show)
    fixed_lr = fixed[0].to(device) if fixed else None
    fixed_hr = fixed[1].to(device) if fixed else None
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        run_d = run_g = run_adv = run_content = 0.0
        nb = len(loader)
        for i, (lr_im, hr_im) in enumerate(loader):
            _check_stop(task)
            lr_im, hr_im = lr_im.to(device), hr_im.to(device)
            fake = gen(lr_im)
            opt_d.zero_grad(set_to_none=True)
            d_loss = crit.d_loss(dis(hr_im), dis(fake.detach()))
            d_loss.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            adv = crit.g_loss(dis(fake))
            content = F.mse_loss(fake, hr_im)
            g_loss = adv_w * adv + content_w * content
            if vgg is not None:
                g_loss = g_loss + percept_w * F.mse_loss(
                    vgg(fake), vgg(hr_im))
            g_loss.backward()
            opt_g.step()

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            run_adv += float(adv.detach())
            run_content += float(content.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1),
                     "content": run_content / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "adv_loss": round(run_adv / max(1, nb), 5),
                   "content_loss": round(run_content / max(1, nb), 5)}

        def sample_fn():
            with torch.no_grad():
                return torch.cat([fixed_lr, gen(fixed_lr), fixed_hr], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


def _run_cyclegan(task, params, model, cfg, family, loader, info, save_dir,
                  samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                  start_epoch, best, modules, roles, device):
    gen, gen_ba = model["gen"], model["modules"]["gen_ba"]
    dis_a, dis_b = model["modules"]["dis_a"], model["modules"]["dis_b"]
    lam_cyc = float(params.get("lambda_cycle") or 10.0)
    lam_id = float(params.get("lambda_identity") or 5.0)
    n_show = int(params.get("num_samples") or 4)
    fixed = _fixed_batch(loader, n_show)
    fixed_a = fixed[0].to(device) if fixed else None
    fixed_b = fixed[1].to(device) if fixed else None
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        for m in (gen, gen_ba, dis_a, dis_b):
            m.train()
        run_d = run_g = run_cyc = run_id = 0.0
        nb = len(loader)
        for i, (a, b) in enumerate(loader):
            _check_stop(task)
            a, b = a.to(device), b.to(device)
            fake_b, fake_a = gen(a), gen_ba(b)
            opt_d.zero_grad(set_to_none=True)
            d_loss = (crit.d_loss(dis_a(a), dis_a(fake_a.detach()))
                      + crit.d_loss(dis_b(b), dis_b(fake_b.detach())))
            d_loss.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            adv = crit.g_loss(dis_a(fake_a)) + crit.g_loss(dis_b(fake_b))
            cyc_a = F.l1_loss(gen_ba(fake_b), a)
            cyc_b = F.l1_loss(gen(fake_a), b)
            id_a = F.l1_loss(gen_ba(a), a)
            id_b = F.l1_loss(gen(b), b)
            g_loss = (adv + lam_cyc * (cyc_a + cyc_b)
                      + lam_id * (id_a + id_b))
            g_loss.backward()
            opt_g.step()

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            run_cyc += float((cyc_a + cyc_b).detach())
            run_id += float((id_a + id_b).detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1),
                     "cycle": run_cyc / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "cycle_loss": round(run_cyc / max(1, nb), 5),
                   "identity_loss": round(run_id / max(1, nb), 5)}

        def sample_fn():
            with torch.no_grad():
                return torch.cat([fixed_a, gen(fixed_a),
                                  fixed_b, gen_ba(fixed_b)], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


# ---------------------------------------------------------------------------
# WGAN-div
# ---------------------------------------------------------------------------
def _run_wgan_div(task, params, model, cfg, family, loader, info, save_dir,
                  samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                  start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    n_critic = max(1, int(params.get("n_critic") or 5))
    lam_gp = float(params.get("lambda_gp") or 10.0)
    k, p = 2.0, 6.0
    n_show = int(params.get("num_samples") or 16)
    sample_files = []

    def g_norm(out, x):
        grad = torch.autograd.grad(
            outputs=out.sum(), inputs=x, create_graph=True,
            retain_graph=True, only_inputs=True)[0]
        return grad.flatten(1).pow(2).sum(1).pow(p / 2.0)

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        run_d = run_g = run_gp = 0.0
        nb = len(loader)
        for i, batch in enumerate(loader):
            _check_stop(task)
            real = batch[0].to(device)
            bs = real.size(0)
            gp_val = 0.0
            for _ in range(n_critic):
                z = torch.randn(bs, cfg["latent_dim"], device=device)
                fake = gen(z).detach()
                real_req = real.detach().requires_grad_(True)
                fake_req = fake.detach().requires_grad_(True)
                d_real = dis(real_req)
                d_fake = dis(fake_req)
                div = 0.5 * k * (g_norm(d_real, real_req).mean() +
                                 g_norm(d_fake, fake_req).mean())
                d_loss = d_fake.mean() - d_real.mean() + lam_gp * div
                opt_d.zero_grad(set_to_none=True)
                if _finite(d_loss.detach()):
                    d_loss.backward()
                    opt_d.step()
                else:
                    _warn_nan(task, "WGAN-div 判别器损失出现 NaN/Inf，已跳过该步")
                gp_val = float(div.detach())
            opt_g.zero_grad(set_to_none=True)
            z = torch.randn(bs, cfg["latent_dim"], device=device)
            g_loss = -dis(gen(z)).mean()
            if _finite(g_loss.detach()):
                g_loss.backward()
                opt_g.step()
            else:
                opt_g.zero_grad(set_to_none=True)
                _warn_nan(task, "WGAN-div 生成器损失出现 NaN/Inf，已跳过该步")

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            run_gp += gp_val
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1),
                     "gp": run_gp / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "div_gp": round(run_gp / max(1, nb), 5)}

        def sample_fn():
            z = torch.randn(n_show, cfg["latent_dim"], device=device)
            with torch.no_grad():
                return gen(z)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params)

    return sample_files


# ---------------------------------------------------------------------------
# Softmax GAN
# ---------------------------------------------------------------------------
def _run_softmax_gan(task, params, model, cfg, family, loader, info, save_dir,
                     samples_dir, opt_g, opt_d, sched_g, sched_d, crit,
                     epochs, start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    n_show = int(params.get("num_samples") or 16)
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        run_d = run_g = 0.0
        nb = len(loader)
        for i, batch in enumerate(loader):
            _check_stop(task)
            real = batch[0].to(device)
            bs = real.size(0)
            z = torch.randn(bs, cfg["latent_dim"], device=device)
            fake = gen(z)
            d_real = dis(real)
            d_fake = dis(fake)
            log_z = torch.logsumexp(
                torch.cat([-d_real.flatten(), -d_fake.flatten()]), dim=0)
            d_loss = d_real.sum() / bs + log_z
            opt_d.zero_grad(set_to_none=True)
            if _finite(d_loss.detach()):
                d_loss.backward()
                opt_d.step()
            else:
                _warn_nan(task, "SoftmaxGAN 判别器损失出现 NaN/Inf，已跳过该步")

            fake_g = gen(z)
            d_real_g = dis(real)
            d_fake_g = dis(fake_g)
            log_z_g = torch.logsumexp(
                torch.cat([-d_real_g.flatten(), -d_fake_g.flatten()]), dim=0)
            g_loss = (d_real_g.sum() + d_fake_g.sum()) / (2.0 * bs) + log_z_g
            if _finite(g_loss.detach()):
                opt_g.zero_grad(set_to_none=True)
                g_loss.backward()
                opt_g.step()
            else:
                opt_g.zero_grad(set_to_none=True)
                _warn_nan(task, "SoftmaxGAN 生成器损失出现 NaN/Inf，已跳过该步")

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5)}

        def sample_fn():
            z = torch.randn(n_show, cfg["latent_dim"], device=device)
            with torch.no_grad():
                return gen(z)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params)

    return sample_files


# ---------------------------------------------------------------------------
# CoGAN (coupled generators / discriminators)
# ---------------------------------------------------------------------------
def _run_cogan(task, params, model, cfg, family, loader, info, save_dir,
               samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
               start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    n_show = int(params.get("num_samples") or 8)
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        run_d = run_g = 0.0
        nb = len(loader)
        for i, (a, b) in enumerate(loader):
            _check_stop(task)
            a, b = a.to(device), b.to(device)
            bs = a.size(0)
            one = torch.ones(bs, 1, device=device)
            zero = torch.zeros(bs, 1, device=device)

            opt_g.zero_grad(set_to_none=True)
            z = torch.randn(bs, cfg["latent_dim"], device=device)
            g1, g2 = gen(z)
            v1, v2 = dis(g1, g2)
            g_loss = 0.5 * (F.mse_loss(v1, one) + F.mse_loss(v2, one))
            if _finite(g_loss.detach()):
                g_loss.backward()
                opt_g.step()
            else:
                opt_g.zero_grad(set_to_none=True)
                _warn_nan(task, "CoGAN 生成器损失出现 NaN/Inf，已跳过该步")

            opt_d.zero_grad(set_to_none=True)
            r1, r2 = dis(a, b)
            f1, f2 = dis(g1.detach(), g2.detach())
            d_loss = 0.25 * (F.mse_loss(r1, one) + F.mse_loss(f1, zero) +
                             F.mse_loss(r2, one) + F.mse_loss(f2, zero))
            if _finite(d_loss.detach()):
                d_loss.backward()
                opt_d.step()
            else:
                opt_d.zero_grad(set_to_none=True)
                _warn_nan(task, "CoGAN 判别器损失出现 NaN/Inf，已跳过该步")

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5)}

        def sample_fn():
            z = torch.randn(n_show, cfg["latent_dim"], device=device)
            with torch.no_grad():
                g1, g2 = gen(z)
                return torch.cat([g1, g2], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


# ---------------------------------------------------------------------------
# DualGAN (WGAN-GP dual translation)
# ---------------------------------------------------------------------------
def _run_dualgan(task, params, model, cfg, family, loader, info, save_dir,
                 samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                 start_epoch, best, modules, roles, device):
    gen, gen_ba = model["gen"], model["modules"]["gen_ba"]
    dis_a, dis_b = model["modules"]["dis_a"], model["modules"]["dis_b"]
    lam_cyc = float(params.get("lambda_cycle") or 10.0)
    lam_gp = float(params.get("lambda_gp") or 10.0)
    n_critic = max(1, int(params.get("n_critic") or 5))
    n_show = int(params.get("num_samples") or 4)
    fixed = _fixed_batch(loader, n_show)
    fixed_a = fixed[0].to(device) if fixed else None
    fixed_b = fixed[1].to(device) if fixed else None
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        for m in (gen, gen_ba, dis_a, dis_b):
            m.train()
        run_d = run_g = run_adv = run_cyc = 0.0
        nb = len(loader)
        for i, (a, b) in enumerate(loader):
            _check_stop(task)
            a, b = a.to(device), b.to(device)
            fake_a = gen_ba(b).detach()
            fake_b = gen(a).detach()

            opt_d.zero_grad(set_to_none=True)
            gp_a = _gradient_penalty(dis_a, a, fake_a, lam_gp)
            gp_b = _gradient_penalty(dis_b, b, fake_b, lam_gp)
            d_loss = (-dis_a(a).mean() + dis_a(fake_a).mean() + gp_a +
                      -dis_b(b).mean() + dis_b(fake_b).mean() + gp_b)
            if _finite(d_loss.detach()):
                d_loss.backward()
                opt_d.step()
            else:
                opt_d.zero_grad(set_to_none=True)
                _warn_nan(task, "DualGAN 判别器损失出现 NaN/Inf，已跳过该步")

            if i % n_critic == 0:
                opt_g.zero_grad(set_to_none=True)
                fake_a = gen_ba(b)
                fake_b = gen(a)
                rec_a = gen_ba(fake_b)
                rec_b = gen(fake_a)
                adv = -dis_a(fake_a).mean() - dis_b(fake_b).mean()
                cyc = F.l1_loss(rec_a, a) + F.l1_loss(rec_b, b)
                g_loss = adv + lam_cyc * cyc
                if _finite(g_loss.detach()):
                    g_loss.backward()
                    opt_g.step()
                else:
                    opt_g.zero_grad(set_to_none=True)
                    _warn_nan(task, "DualGAN 生成器损失出现 NaN/Inf，已跳过该步")
                run_g += float(g_loss.detach())
                run_adv += float(adv.detach())
                run_cyc += float(cyc.detach())

            run_d += float(d_loss.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1),
                     "g_loss": run_g / max(1, i // n_critic + 1),
                     "cycle": run_cyc / max(1, i // n_critic + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "adv_loss": round(run_adv / max(1, nb), 5),
                   "cycle_loss": round(run_cyc / max(1, nb), 5)}

        def sample_fn():
            with torch.no_grad():
                return torch.cat([fixed_a, gen(fixed_a),
                                  fixed_b, gen_ba(fixed_b)], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


# ---------------------------------------------------------------------------
# DiscoGAN (cycle + pixel consistency translation)
# ---------------------------------------------------------------------------
def _run_discogan(task, params, model, cfg, family, loader, info, save_dir,
                  samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                  start_epoch, best, modules, roles, device):
    gen, gen_ba = model["gen"], model["modules"]["gen_ba"]
    dis_a, dis_b = model["modules"]["dis_a"], model["modules"]["dis_b"]
    lam_cyc = float(params.get("lambda_cycle") or 10.0)
    n_show = int(params.get("num_samples") or 4)
    fixed = _fixed_batch(loader, n_show)
    fixed_a = fixed[0].to(device) if fixed else None
    fixed_b = fixed[1].to(device) if fixed else None
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        for m in (gen, gen_ba, dis_a, dis_b):
            m.train()
        run_d = run_g = run_adv = run_pix = run_cyc = 0.0
        nb = len(loader)
        for i, (a, b) in enumerate(loader):
            _check_stop(task)
            a, b = a.to(device), b.to(device)
            opt_g.zero_grad(set_to_none=True)
            fake_b = gen(a)
            fake_a = gen_ba(b)
            adv = 0.5 * (crit.g_loss(dis_a(fake_a)) +
                         crit.g_loss(dis_b(fake_b)))
            pixel = 0.5 * (F.l1_loss(fake_a, a) + F.l1_loss(fake_b, b))
            cyc = 0.5 * (F.l1_loss(gen_ba(fake_b), a) +
                         F.l1_loss(gen(fake_a), b))
            g_loss = adv + lam_cyc * cyc + pixel
            if _finite(g_loss.detach()):
                g_loss.backward()
                opt_g.step()
            else:
                opt_g.zero_grad(set_to_none=True)
                _warn_nan(task, "DiscoGAN 生成器损失出现 NaN/Inf，已跳过该步")

            opt_d.zero_grad(set_to_none=True)
            d_loss = 0.5 * (
                crit.d_loss(dis_a(a), dis_a(fake_a.detach())) +
                crit.d_loss(dis_b(b), dis_b(fake_b.detach())))
            if _finite(d_loss.detach()):
                d_loss.backward()
                opt_d.step()
            else:
                opt_d.zero_grad(set_to_none=True)
                _warn_nan(task, "DiscoGAN 判别器损失出现 NaN/Inf，已跳过该步")

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            run_adv += float(adv.detach())
            run_pix += float(pixel.detach())
            run_cyc += float(cyc.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1),
                     "pixel": run_pix / (i + 1), "cycle": run_cyc / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "adv_loss": round(run_adv / max(1, nb), 5),
                   "pixel_loss": round(run_pix / max(1, nb), 5),
                   "cycle_loss": round(run_cyc / max(1, nb), 5)}

        def sample_fn():
            with torch.no_grad():
                return torch.cat([fixed_a, gen(fixed_a),
                                  fixed_b, gen_ba(fixed_b)], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


# ---------------------------------------------------------------------------
# StarGAN (multi-domain translation with WGAN-GP)
# ---------------------------------------------------------------------------
def _run_stargan(task, params, model, cfg, family, loader, info, save_dir,
                 samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                 start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    nc = int(cfg.get("num_classes") or 10)
    lam_cls = float(params.get("lambda_cls") or 1.0)
    lam_rec = float(params.get("lambda_rec") or 10.0)
    lam_gp = float(params.get("lambda_gp") or 10.0)
    n_critic = max(1, int(params.get("n_critic") or 5))
    n_show = int(params.get("num_samples") or 6)
    fixed = _fixed_batch(loader, n_show)
    fixed_x = fixed[0].to(device) if fixed else None
    fixed_y = fixed[1].long().to(device) if fixed else None
    sample_files = []

    def cls_loss(logits, target_onehot):
        return F.binary_cross_entropy_with_logits(
            logits, target_onehot.to(logits.device))

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        run_d = run_g = run_cls = run_rec = 0.0
        nb = len(loader)
        for i, batch in enumerate(loader):
            _check_stop(task)
            imgs, labels = batch[0].to(device), batch[1].long().to(device)
            bs = imgs.size(0)
            c_org = F.one_hot(labels, nc).float()
            c_trg = F.one_hot(torch.randint(0, nc, (bs,), device=device),
                              nc).float()
            fake = gen(imgs, c_trg)

            opt_d.zero_grad(set_to_none=True)
            real_adv, pred_cls = dis(imgs)
            fake_adv, _ = dis(fake.detach())
            gp = _gradient_penalty(
                lambda x: dis(x)[0], imgs, fake.detach(), lam_gp)
            d_cls = cls_loss(pred_cls, c_org)
            d_loss = -real_adv.mean() + fake_adv.mean() + gp + lam_cls * d_cls
            if _finite(d_loss.detach()):
                d_loss.backward()
                opt_d.step()
            else:
                opt_d.zero_grad(set_to_none=True)
                _warn_nan(task, "StarGAN 判别器损失出现 NaN/Inf，已跳过该步")

            if i % n_critic == 0:
                opt_g.zero_grad(set_to_none=True)
                fake = gen(imgs, c_trg)
                rec = gen(fake, c_org)
                fake_adv, pred_cls = dis(fake)
                g_cls = cls_loss(pred_cls, c_trg)
                g_rec = F.l1_loss(rec, imgs)
                g_loss = -fake_adv.mean() + lam_cls * g_cls + lam_rec * g_rec
                if _finite(g_loss.detach()):
                    g_loss.backward()
                    opt_g.step()
                else:
                    opt_g.zero_grad(set_to_none=True)
                    _warn_nan(task, "StarGAN 生成器损失出现 NaN/Inf，已跳过该步")
                run_g += float(g_loss.detach())
                run_cls += float(g_cls.detach())
                run_rec += float(g_rec.detach())

            run_d += float(d_loss.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1),
                     "g_loss": run_g / max(1, i // n_critic + 1),
                     "cls": run_cls / max(1, i // n_critic + 1),
                     "rec": run_rec / max(1, i // n_critic + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "cls_loss": round(run_cls / max(1, nb), 5),
                   "rec_loss": round(run_rec / max(1, nb), 5)}

        def sample_fn():
            with torch.no_grad():
                target = (fixed_y + 1) % nc
                c_trg = F.one_hot(target, nc).float()
                return torch.cat([fixed_x, gen(fixed_x, c_trg)], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


# ---------------------------------------------------------------------------
# StarGANv2 (style-based multi-domain translation)
# ---------------------------------------------------------------------------
def _run_starganv2(task, params, model, cfg, family, loader, info, save_dir,
                   samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                   start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    core, mapping = gen.core, gen.mapping
    style_enc = gen.style_encoder
    nc = int(cfg.get("num_classes") or 10)
    lam_sty = float(params.get("lambda_sty") or 1.0)
    lam_ds = float(params.get("lambda_ds") or 1.0)
    lam_cyc = float(params.get("lambda_cyc") or 1.0)
    lam_reg = float(params.get("lambda_reg") or 1.0)
    latent_dim = int(cfg.get("latent_dim") or 16)
    n_show = int(params.get("num_samples") or 6)
    fixed = _fixed_batch(loader, n_show)
    fixed_x = fixed[0].to(device) if fixed else None
    fixed_y = fixed[1].long().to(device) if fixed else None
    sample_files = []

    def adv_loss(logits, target):
        t = torch.full_like(logits, float(target))
        return F.binary_cross_entropy_with_logits(logits, t)

    def r1_reg(d_out, x_in):
        grad = torch.autograd.grad(
            outputs=d_out.sum(), inputs=x_in, create_graph=True,
            retain_graph=True, only_inputs=True)[0]
        return 0.5 * grad.flatten(1).pow(2).sum(1).mean()

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        run_d = run_g = run_adv = run_sty = run_cyc = 0.0
        nb = len(loader)
        for i, batch in enumerate(loader):
            _check_stop(task)
            x, y = batch[0].to(device), batch[1].long().to(device)
            bs = x.size(0)
            y_trg = torch.randint(0, nc, (bs,), device=device)
            z = torch.randn(bs, latent_dim, device=device)

            x_req = x.detach().requires_grad_(True)
            d_real = dis(x_req, y)
            reg = r1_reg(d_real, x_req)
            with torch.no_grad():
                s_trg = mapping(z, y_trg)
                fake = core(x, s_trg)
            d_fake = dis(fake, y_trg)
            d_loss = (adv_loss(d_real, 1) + adv_loss(d_fake, 0) +
                      lam_reg * reg)
            opt_d.zero_grad(set_to_none=True)
            if _finite(d_loss.detach()):
                d_loss.backward()
                opt_d.step()
            else:
                _warn_nan(task, "StarGANv2 判别器损失出现 NaN/Inf，已跳过该步")

            opt_g.zero_grad(set_to_none=True)
            z1 = torch.randn(bs, latent_dim, device=device)
            z2 = torch.randn(bs, latent_dim, device=device)
            s1 = mapping(z1, y_trg)
            fake1 = core(x, s1)
            adv = adv_loss(dis(fake1, y_trg), 1)
            s_pred = style_enc(fake1, y_trg)
            sty = F.l1_loss(s_pred, s1)
            s2 = mapping(z2, y_trg)
            fake2 = core(x, s2).detach()
            ds_loss = F.l1_loss(fake1, fake2)
            s_org = style_enc(x, y)
            rec = core(fake1, s_org)
            cyc = F.l1_loss(rec, x)
            g_loss = adv + lam_sty * sty - lam_ds * ds_loss + lam_cyc * cyc
            if _finite(g_loss.detach()):
                g_loss.backward()
                opt_g.step()
            else:
                opt_g.zero_grad(set_to_none=True)
                _warn_nan(task, "StarGANv2 生成器损失出现 NaN/Inf，已跳过该步")

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            run_adv += float(adv.detach())
            run_sty += float(sty.detach())
            run_cyc += float(cyc.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1),
                     "adv": run_adv / (i + 1), "sty": run_sty / (i + 1),
                     "cycle": run_cyc / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "adv_loss": round(run_adv / max(1, nb), 5),
                   "style_loss": round(run_sty / max(1, nb), 5),
                   "cycle_loss": round(run_cyc / max(1, nb), 5)}

        def sample_fn():
            with torch.no_grad():
                target = (fixed_y + 1) % nc
                z = torch.randn(fixed_x.size(0), latent_dim, device=device)
                s = mapping(z, target)
                return torch.cat([fixed_x, core(fixed_x, s)], dim=0)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


# ---------------------------------------------------------------------------
# Common epoch finalize: metrics / curves / samples / checkpoint
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Text-to-image (AttnGAN / MirrorGAN / DF-GAN / StackGAN / HDGAN / GALIP)
# ---------------------------------------------------------------------------
def _match_loss(img_emb, sent, temp=0.07):
    e = F.normalize(img_emb, dim=1)
    s = F.normalize(sent, dim=1)
    logits = e @ s.t() / max(1e-6, float(temp))
    labels = torch.arange(e.size(0), device=e.device)
    return 0.5 * (F.cross_entropy(logits, labels) +
                  F.cross_entropy(logits.t(), labels))


def _run_text2img(task, params, model, cfg, family, loader, info, save_dir,
                  samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                  start_epoch, best, modules, roles, device):
    gen, dis = model["gen"], model["dis"]
    text_net = modules.get("text") or model.get("text")
    if text_net is None:
        raise ValueError("文本生成图像模型缺少文本编码器")
    lam_match = float(params.get("lambda_match") or 1.0)
    mirror_w = float(params.get("lambda_mirror") or 1.0) \
        if str(cfg.get("name")) == "mirrorgan" else 0.0
    n_show = int(params.get("num_samples") or 8)
    fixed = _fixed_batch(loader, n_show)
    fixed_tokens = fixed[1].to(device) if fixed else None
    fixed_lens = fixed[2].to(device) if fixed else None
    sample_files = []

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        gen.train()
        dis.train()
        text_net.train()
        run_d = run_g = run_adv = run_match = 0.0
        nb = len(loader)
        for i, batch in enumerate(loader):
            _check_stop(task)
            imgs = batch[0].to(device)
            tokens = batch[1].to(device)
            lengths = batch[2].to(device)
            bs = imgs.size(0)
            sent, words, mask = text_net(tokens, lengths)
            z = torch.randn(bs, cfg["latent_dim"], device=device)

            # ---- discriminator ----
            real_adv, real_emb = dis(imgs, sent)
            with torch.no_grad():
                fake = gen(z, sent, words, mask)
            fake_adv, _ = dis(fake, sent)
            d_match = _match_loss(real_emb, sent)
            d_loss = crit.d_loss(real_adv, fake_adv) + lam_match * d_match
            opt_d.zero_grad(set_to_none=True)
            if _finite(d_loss.detach()):
                d_loss.backward()
                opt_d.step()
            else:
                _warn_nan(task, f"{cfg.get('name')} 判别器损失出现 NaN/Inf，"
                                f"已跳过该步")

            # ---- generator + text encoder ----
            # Re-encode to build a fresh graph (D step freed the shared one).
            sent, words, mask = text_net(tokens, lengths)
            opt_g.zero_grad(set_to_none=True)
            z = torch.randn(bs, cfg["latent_dim"], device=device)
            fake = gen(z, sent, words, mask)
            fake_adv, fake_emb = dis(fake, sent)
            adv = crit.g_loss(fake_adv)
            match = _match_loss(fake_emb, sent)
            g_loss = adv + lam_match * match
            if mirror_w > 0:
                cos = (F.normalize(fake_emb, dim=1) *
                       F.normalize(sent, dim=1)).sum(1).mean()
                g_loss = g_loss + mirror_w * (1.0 - cos)
            if _finite(g_loss.detach()):
                g_loss.backward()
                opt_g.step()
            else:
                opt_g.zero_grad(set_to_none=True)
                _warn_nan(task, f"{cfg.get('name')} 生成器损失出现 NaN/Inf，"
                                f"已跳过该步")

            run_d += float(d_loss.detach())
            run_g += float(g_loss.detach())
            run_adv += float(adv.detach())
            run_match += float(match.detach())
            _report(task, epoch, epochs, i, nb,
                    {"d_loss": run_d / (i + 1), "g_loss": run_g / (i + 1),
                     "match": run_match / (i + 1)},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"d_loss": round(run_d / max(1, nb), 5),
                   "g_loss": round(run_g / max(1, nb), 5),
                   "adv_loss": round(run_adv / max(1, nb), 5),
                   "match_loss": round(run_match / max(1, nb), 5)}

        def sample_fn():
            with torch.no_grad():
                sent, words, mask = text_net(fixed_tokens, fixed_lens)
                z = torch.randn(fixed_tokens.size(0), cfg["latent_dim"],
                                device=device)
                return gen(z, sent, words, mask)

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


def _run_diffusion(task, params, model, cfg, family, loader, info, save_dir,
                   samples_dir, opt_g, opt_d, sched_g, sched_d, crit, epochs,
                   start_epoch, best, modules, roles, device):
    gen = model["gen"]
    vae = modules.get("vae")
    text_net = modules.get("text")
    is_latent = family == "diffusion_latent" and vae is not None
    is_text = text_net is not None
    is_control = family == "diffusion_control"
    diff = DiffusionSchedule(int(cfg.get("T") or 1000),
                             cfg.get("schedule") or "linear", device)
    vae_w = float(params.get("vae_weight") or 1.0)
    kl_w = float(params.get("kl_weight") or 1e-3)
    n_show = int(params.get("num_samples") or 8)
    fixed = _fixed_batch(loader, n_show)
    fixed_tokens = fixed[1].to(device) if (is_text and fixed) else None
    fixed_lens = fixed[2].to(device) if (is_text and fixed) else None
    fixed_y = None
    if (not is_text) and fixed and len(fixed) > 1 and \
            torch.is_tensor(fixed[1]):
        fixed_y = fixed[1].long().to(device)
    fixed_control = (make_control(fixed[0].to(device))
                     if (is_control and fixed) else None)
    sample_files = []

    def eps_factory(y=None, sent=None, control=None):
        def eps_fn(x, t):
            return gen(x, t, y=y, text=sent, control=control)
        return eps_fn

    for epoch in range(start_epoch, epochs + 1):
        _check_stop(task)
        for net in (gen, vae, text_net):
            if net is not None:
                net.train()
        run_loss = run_diff = run_rec = 0.0
        nb = len(loader)
        for i, batch in enumerate(loader):
            _check_stop(task)
            imgs = batch[0].to(device)
            b = imgs.size(0)
            sent = None
            y = None
            if is_text:
                tokens = batch[1].to(device)
                lengths = batch[2].to(device)
                sent, words, mask = text_net(tokens, lengths)
            elif len(batch) > 1 and torch.is_tensor(batch[1]):
                y = batch[1].long().to(device)
            control = make_control(imgs) if is_control else None
            rec_loss = torch.zeros((), device=device)
            kl_loss = torch.zeros((), device=device)
            if is_latent:
                recon, mu, logvar, z = vae(imgs)
                x0 = z
                rec_loss = F.mse_loss(recon, imgs)
                kl_loss = -0.5 * torch.mean(
                    1 + logvar - mu.pow(2) - logvar.exp())
            else:
                x0 = imgs
            diff_loss, _ = diff.training_loss(
                gen, x0, y=y, text=sent, control=control)
            loss = diff_loss
            if is_latent:
                loss = loss + vae_w * (rec_loss + kl_w * kl_loss)
            opt_g.zero_grad(set_to_none=True)
            if _finite(loss.detach()):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in gen.parameters()], 5.0)
                opt_g.step()
            else:
                _warn_nan(task, f"{cfg.get('name')} 扩散损失出现 NaN/Inf，"
                                f"已跳过该步")
            run_loss += float(loss.detach())
            run_diff += float(diff_loss.detach())
            run_rec += float(rec_loss.detach())
            _report(task, epoch, epochs, i, nb,
                    {"g_loss": run_loss / (i + 1),
                     "diff_loss": run_diff / (i + 1),
                     "vae_rec": run_rec / (i + 1) if is_latent else None},
                    log_every=max(1, nb // 10))

        if sched_g is not None:
            sched_g.step()
        if sched_d is not None:
            sched_d.step()
        metrics = {"g_loss": round(run_loss / max(1, nb), 5),
                   "diff_loss": round(run_diff / max(1, nb), 5)}
        if is_latent:
            metrics["vae_rec"] = round(run_rec / max(1, nb), 5)

        def sample_fn():
            b = int(n_show)
            sent = None
            y = None
            control = None
            if is_text and fixed_tokens is not None:
                sent, _, _ = text_net(fixed_tokens[:b], fixed_lens[:b])
            elif cfg.get("num_classes", 0) > 0:
                y = (fixed_y[:b] if fixed_y is not None else
                     torch.randint(0, int(cfg["num_classes"]), (b,),
                                   device=device))
            if is_control:
                control = (fixed_control[:b] if fixed_control is not None
                           else torch.zeros(b, cfg["channels"],
                                            cfg["img_size"], cfg["img_size"],
                                            device=device))
            if is_latent:
                shape = (b, int(cfg["latent_ch"]),
                         max(4, cfg["img_size"] // 8),
                         max(4, cfg["img_size"] // 8))
            else:
                shape = (b, cfg["channels"], cfg["img_size"],
                         cfg["img_size"])
            steps = min(int(cfg.get("sample_steps") or 100), 50)
            with torch.no_grad():
                samples, frames = diff.sample(
                    eps_factory(y, sent, control), shape, steps=steps,
                    eta=float(cfg.get("eta") or 0.0), device=device)
                if is_latent:
                    samples = vae.decode(samples)
                    dec = [vae.decode(f) for f in frames]
                else:
                    dec = frames
                try:
                    sel = dec[::max(1, len(dec) // 8)][:8]
                    if sel:
                        strip = torch.cat([f[:1] for f in sel], 0)
                        _save_grid(strip,
                                   samples_dir / f"denoise_{epoch:04d}.png",
                                   nrow=len(sel))
                except Exception:
                    pass
            return samples

        sample_files = _epoch_finalize(
            task, save_dir, samples_dir, cfg, family, roles, modules,
            opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics, sample_fn,
            best, sample_files, params, nrow=n_show)

    return sample_files


def _write_metrics(path, epoch, metrics):
    path = Path(path)
    header = ["epoch"] + sorted(metrics.keys())
    new = not path.exists()
    row = [epoch]
    for k in sorted(metrics.keys()):
        v = metrics[k]
        row.append(v if _finite(v) and v is not None else "")
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def _update_eta(task, epoch, epochs, batch_idx, total_batches):
    """Estimate remaining seconds from the average batch time of this run."""
    try:
        started = getattr(task, "_training_started_ts", None)
        if started is None:
            return
        total = max(1, int(total_batches))
        epochs_i = max(1, int(epochs))
        epoch_i = max(1, int(epoch))
        start_epoch = int(getattr(task, "_training_start_epoch", 1) or 1)
        done = (epoch_i - start_epoch) * total + int(batch_idx) + 1
        left = ((epochs_i - epoch_i) * total
                + (total - (int(batch_idx) + 1)))
        elapsed = max(0.0, time.monotonic() - started)
        if done <= 0 or elapsed <= 0:
            task._eta_seconds = None
            return
        task._eta_seconds = (elapsed / done) * max(0, left)
        task._eta_updated_at = time.monotonic()
    except Exception:
        pass


def _report(task, epoch, epochs, i, total, values, log_every=0):
    try:
        total = max(1, int(total))
        progress = 2.0 + ((epoch - 1) + (i + 1) / total) / max(1, epochs) * 98.0
        metrics = dict(getattr(task, "metrics", None) or {})
        for k, v in values.items():
            if v is None:
                continue
            sv = _safe_value(v)
            if sv is None:
                continue
            metrics[k] = sv
        task.epoch = epoch
        task.progress = progress
        task.metrics = metrics
        _update_eta(task, epoch, epochs, i, total)
        lh = getattr(task, "live_history", None)
        if not isinstance(lh, list):
            lh = []
            task.live_history = lh
        lh.append({"step": (epoch - 1) * total + i + 1, "epoch": epoch,
                   **{k: metrics[k] for k in ("d_loss", "g_loss",
                                              "rec_loss") if k in metrics}})
        if len(lh) > 2000:
            del lh[:-1000]
        if log_every and (i + 1 >= total or (i + 1) % log_every == 0):
            task.log(f"Epoch {epoch}/{epochs} | batch {i + 1}/{total} | " +
                     " | ".join(f"{k} {v:.4f}" for k, v in
                                values.items() if v is not None))
    except Exception:
        pass


def _epoch_finalize(task, save_dir, samples_dir, cfg, family, roles, modules,
                    opt_g, opt_d, sched_g, sched_d, epoch, epochs, metrics,
                    sample_fn, best, sample_files, params, nrow=None):
    save_dir, samples_dir = Path(save_dir), Path(samples_dir)
    metrics = _safe_metrics(metrics)
    task.epoch = epoch
    task.progress = 2.0 + epoch / max(1, epochs) * 98.0
    task.metrics = metrics
    task.history.append({"epoch": epoch, **metrics})
    _write_metrics(save_dir / "metrics.csv", epoch, metrics)

    metric_key = "g_loss" if metrics.get("g_loss") is not None else "rec_loss"
    score = metrics.get(metric_key)
    if score is None or not _finite(score):
        score = float("inf")
    improved = score < best.get("score", float("inf"))
    if improved:
        best.update({"score": float(score), "epoch": epoch,
                     "metric": metric_key})
        task.best = {"epoch": epoch, metric_key: round(float(score), 6)}

    best_metric = {"epoch": epoch,
                   metric_key: (round(float(score), 6)
                                if math.isfinite(float(score)) else None)}
    last = _save_roles(save_dir, cfg, "last", roles, modules, opt_g, opt_d,
                       sched_g, sched_d, epoch, best_metric)
    best_paths = {}
    if improved:
        best_paths = _save_roles(save_dir, cfg, "best", roles, modules,
                                 opt_g, opt_d, sched_g, sched_d, epoch,
                                 best_metric)

    prev = dict(task.result or {})
    def pick(key):
        return best_paths.get(key) or last.get(key) or prev.get(key, "")
    samples_out = list(dict.fromkeys(
        list(prev.get("samples") or []) + [str(p) for p in sample_files]))
    public_cfg = {k: v for k, v in cfg.items() if k != "vocab"}
    result = {
        "config": public_cfg, "family": family, "epoch": epoch,
        "gen_last_weight": pick("gen"),
        "gen_best_weight": prev.get("gen_best_weight", "") or
        best_paths.get("gen", "") or last.get("gen", ""),
        "dis_last_weight": pick("dis"),
        "dis_best_weight": prev.get("dis_best_weight", "") or
        best_paths.get("dis", ""),
        "enc_last_weight": pick("enc"),
        "text_last_weight": pick("text"),
        "text_best_weight": prev.get("text_best_weight", "") or
        best_paths.get("text", ""),
        "vae_last_weight": pick("vae"),
        "vae_best_weight": prev.get("vae_best_weight", "") or
        best_paths.get("vae", ""),
        "control_last_weight": pick("control"),
        "gen_ba_last_weight": pick("gen_ba"),
        "dis_a_last_weight": pick("dis_a"),
        "dis_b_last_weight": pick("dis_b"),
        "save_dir": str(save_dir), "samples": samples_out,
        "best": dict(task.best)}
    task.result = result

    every = max(1, int(params.get("sample_every") or 1))
    if epoch % every == 0 or epoch == 1 or epoch == epochs:
        try:
            imgs = sample_fn()
            if imgs is not None:
                path = samples_dir / f"epoch_{epoch:04d}.png"
                _save_grid(imgs, path, nrow=nrow or _nrow(imgs.size(0)))
                _save_grid(imgs, samples_dir / "latest.png",
                           nrow=nrow or _nrow(imgs.size(0)))
                sample_files.append(path)
                task.log(f"Sample grid saved: samples/{path.name}")
        except Exception as e:
            task.log(f"[WARN] Failed to save sample grid: {e}")

    plot_loss_curves(task.history, save_dir / "loss_curves.png")
    present = " ".join(f"{k}={v}" for k, v in metrics.items()
                       if isinstance(v, (int, float)))
    task.log(f"Epoch {epoch}/{epochs} | {present}")
    return sample_files


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def run_gan_training(task, params):
    save_dir = Path(task.save_dir)
    samples_dir = save_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(params.get("seed") or 42))
    device = pick_device(params.get("device"))
    meta = get_algorithm_meta(params.get("model"))
    family = meta["family"]

    validate_dataset_for_kind(meta["kind"], family, params.get("dataset"))
    task.log("Preparing dataset (download/extract/index progress is logged live)...")

    def _data_progress(pct, msg):
        try:
            pct = float(pct)
            metrics = dict(getattr(task, "metrics", None) or {})
            if pct >= 0:
                metrics["data_progress"] = round(pct, 1)
                task.progress = min(2.0, max(0.0, pct / 100.0 * 2.0))
            else:
                metrics.pop("data_progress", None)
            task.metrics = metrics
            task.log(f"[data] {msg}")
        except Exception:
            pass

    loader, info = build_dataloader(params, progress=_data_progress)
    # Data loading progress is not part of per-epoch metrics/CSV
    task.metrics = {k: v for k, v in (getattr(task, "metrics", None) or {}).items()
                    if k != "data_progress"}
    task.progress = 2.0
    task.log(f"Dataset ready: {info['dataset']} ({info['num_images']} samples)")
    cfg = dict(params)
    cfg["model"] = params.get("model")
    cfg["name"] = params.get("model")
    cfg["family"] = family
    cfg["kind"] = meta["kind"]
    cfg["channels"] = int(info["channels"])
    cfg["latent_dim"] = int(params.get("latent_dim") or
                            meta.get("defaults", {}).get("latent_dim") or 100)
    if family in TEXT_FAMILIES:
        cfg["vocab"] = info.get("vocab") or {}
        cfg["vocab_size"] = max(2, len(cfg["vocab"]))
        cfg["max_words"] = int(info.get("max_words") or
                               params.get("max_words") or 32)
        cfg["sent_dim"] = int(params.get("sent_dim") or
                              meta.get("defaults", {}).get("sent_dim") or 256)
        cfg["style_dim"] = int(params.get("style_dim") or
                               meta.get("defaults", {}).get("style_dim") or 128)
    if family in DIFFUSION_FAMILIES:
        d = meta.get("defaults", {})
        cfg["T"] = int(params.get("T") or d.get("T") or 1000)
        cfg["schedule"] = str(params.get("schedule") or
                              d.get("schedule") or "linear")
        cfg["sample_steps"] = int(params.get("sample_steps") or
                                  d.get("sample_steps") or 100)
        cfg["eta"] = float(params.get("eta") if params.get("eta")
                           is not None else d.get("eta", 0.0))
        cfg["latent_ch"] = int(params.get("latent_ch") or
                               d.get("latent_ch") or 4)
        cfg["num_classes"] = int(info.get("num_classes") or 0)
        if meta.get("requires_text"):
            cfg["vocab"] = info.get("vocab") or {}
            cfg["vocab_size"] = max(2, len(cfg["vocab"]))
            cfg["max_words"] = int(info.get("max_words") or 32)
            cfg["sent_dim"] = int(params.get("sent_dim") or
                                  d.get("sent_dim") or 256)
    if family == "srgan":
        # SR dataset aligns HR to a multiple of scale; use the aligned value.
        cfg["img_size"] = int(info["img_size"])
        cfg["scale"] = int(info.get("scale") or params.get("scale") or 4)
    else:
        cfg["img_size"] = int(params.get("img_size") or info["img_size"])
    if family in CGAN_FAMILIES or family in MULTIDOMAIN_FAMILIES:
        # 自定义文件夹的类别数以实际 labels/class 子目录为准
        cfg["num_classes"] = int(info.get("num_classes") or
                                 params.get("num_classes") or 10)
    validate_model_config(cfg["name"], cfg["img_size"],
                          cfg.get("scale", 4), family)
    # Persist resolved config for params.json / resume / frontend.
    params["channels"] = cfg["channels"]
    params["img_size"] = cfg["img_size"]
    params["latent_dim"] = cfg["latent_dim"]
    if family in TEXT_FAMILIES:
        params["vocab"] = cfg["vocab"]
        params["vocab_size"] = cfg["vocab_size"]
        params["max_words"] = cfg["max_words"]
        params["sent_dim"] = cfg["sent_dim"]
    if family in DIFFUSION_FAMILIES:
        for key in ("T", "schedule", "sample_steps", "eta", "latent_ch"):
            params[key] = cfg[key]
        if meta.get("requires_text"):
            params["vocab"] = cfg["vocab"]
            params["vocab_size"] = cfg["vocab_size"]
            params["max_words"] = cfg["max_words"]
            params["sent_dim"] = cfg["sent_dim"]
    if family == "srgan":
        params["scale"] = cfg["scale"]
    task.log(f"Algorithm {meta['label']} ({family}) | dataset {info['dataset']} | "
             f"samples {info['num_images']} | {cfg['channels']}x"
             f"{cfg['img_size']}x{cfg['img_size']}")
    if family in CGAN_FAMILIES and int(info.get("num_classes") or 1) <= 1:
        task.log("[WARN] Conditional GAN needs class labels: use MNIST/CIFAR-10 "
                 "or a folder with class subdirs / labels.csv")
    if family in MULTIDOMAIN_FAMILIES and int(info.get("num_classes") or 1) <= 1:
        task.log(f"[WARN] {family} needs class labels: use MNIST/CIFAR or a "
                 f"folder with class subdirs / labels.csv; otherwise it "
                 f"degenerates to a single domain")

    model = build_model(cfg["name"], cfg)
    modules = {}
    for role, net in model["modules"].items():
        if net is not None:
            net.to(device)
            modules[role] = net
    gen = model["gen"]

    base_lr = float(params.get("lr") or 2e-4)
    g_lr = float(params.get("g_lr") or 0.0) or base_lr
    d_lr = float(params.get("d_lr") or 0.0) or base_lr
    wd = float(params.get("weight_decay") or 0.0)
    opt_cfg = dict(params)

    if family in AE_FAMILIES:
        opt_g = build_torch_optimizer(
            opt_cfg, list(model["enc"].parameters()) +
            list(gen.parameters()), g_lr, weight_decay=wd)
        opt_d = (build_torch_optimizer(opt_cfg, model["dis"].parameters(),
                                      d_lr, weight_decay=wd)
                 if model["dis"] is not None else None)
    elif family in TWO_DOMAIN_FAMILIES:
        opt_g = build_torch_optimizer(
            opt_cfg, list(gen.parameters()) +
            list(model["modules"]["gen_ba"].parameters()), g_lr,
            weight_decay=wd)
        opt_d = build_torch_optimizer(
            opt_cfg, list(model["modules"]["dis_a"].parameters()) +
            list(model["modules"]["dis_b"].parameters()), d_lr,
            weight_decay=wd)
    elif family in TEXT_FAMILIES:
        opt_g = build_torch_optimizer(
            opt_cfg, list(gen.parameters()) +
            list(model["modules"]["text"].parameters()), g_lr,
            weight_decay=wd)
        opt_d = build_torch_optimizer(opt_cfg, model["dis"].parameters(),
                                      d_lr, weight_decay=wd)
    elif family in DIFFUSION_FAMILIES:
        params_g = []
        for net in model["modules"].values():
            if net is not None:
                params_g += list(net.parameters())
        opt_g = build_torch_optimizer(opt_cfg, params_g, g_lr,
                                      weight_decay=wd)
        opt_d = None
    else:
        opt_g = build_torch_optimizer(opt_cfg, gen.parameters(), g_lr,
                                      weight_decay=wd)
        opt_d = build_torch_optimizer(opt_cfg, model["dis"].parameters(),
                                      d_lr, weight_decay=wd)

    sched_g = build_scheduler(params, opt_g, params.get("epochs", 1))
    sched_d = build_scheduler(params, opt_d, params.get("epochs", 1)) \
        if opt_d is not None else None
    loss_name = params.get("loss") or "bce"
    if family in ("cyclegan", "discogan") and loss_name in ("bce", ""):
        loss_name = "lsgan"  # CycleGAN / DiscoGAN reference uses least-squares
    crit = build_gan_loss(loss_name)

    epochs = int(params.get("epochs") or 20)
    start_epoch = 1
    best = {}
    roles = _roles_for(family)
    roles = [r for r in roles if modules.get(r) is not None]

    # ---- initial weights / resume ----
    resume_dir = None
    if params.get("resume_weight"):
        rw = Path(params["resume_weight"])
        if not rw.name.endswith("_last.pth"):
            raise ValueError(
                f"Resume weights must be *_last.pth (got {rw.name}, which is "
                f"best/other); use the Init Weight option for fine-tuning")
        resume_dir = rw.parent
    elif params.get("resume"):
        resume_dir = save_dir
    explicit_resume = bool(params.get("resume_weight"))
    if resume_dir is not None:
        found_roles = set()
        resume_best_metric = {}
        start_epoch = 1
        for role in roles:
            f = Path(resume_dir) / f"{cfg['name']}_{role}_last.pth"
            if not f.is_file():
                continue
            net = modules.get(role)
            if net is None:
                continue
            state, ckpt = load_state_dict_file(f)
            net.load_state_dict(state, strict=True)
            opt = _opt_for(role, opt_g, opt_d)
            if opt is not None and isinstance(ckpt, dict) and \
                    ckpt.get("optimizer_state_dict"):
                try:
                    opt.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception:
                    pass
            if isinstance(ckpt, dict):
                start_epoch = max(start_epoch, int(ckpt.get("epoch") or 0) + 1)
                bm = ckpt.get("best_metric") or {}
                if bm.get("g_loss") is not None or bm.get("rec_loss") is not None:
                    best = {"score": float(bm.get("g_loss",
                                                  bm.get("rec_loss"))),
                            "epoch": bm.get("epoch", 0)}
                    resume_best_metric = bm
            found_roles.add(role)
        if found_roles:
            missing = [r for r in roles if r not in found_roles]
            if missing:
                raise ValueError(
                    f"Resume weights incomplete: missing roles {missing}; "
                    f"select the *_last.pth set or start from scratch")
            reload_task_history(task, save_dir / "metrics.csv", start_epoch,
                                ["epoch"])
            task.log(f"Resuming from epoch {start_epoch}")
        elif explicit_resume:
            raise ValueError(
                "Selected weight is not a resumable *_gen_last.pth "
                "(no complete *_last.pth set in that directory); use Init "
                "Weight or pick the correct last checkpoint")
        else:
            task.log("[WARN] No resumable *_last.pth set found; starting from scratch")
            start_epoch = 1
    elif params.get("weight_path"):
        state, _ = load_state_dict_file(params["weight_path"],
                                        map_location="cpu")
        gen.load_state_dict(state, strict=True)
        task.log(f"Loaded generator initial weight: {Path(params['weight_path']).name}")

    # 续训时恢复已有 best/last 产物索引与最优指标，避免“未提升”时前端丢失权重链接
    if start_epoch > 1:
        if resume_best_metric:
            task.best = dict(resume_best_metric)
        restored = {"config": {k: v for k, v in cfg.items() if k != "vocab"},
                    "save_dir": str(save_dir)}
        for role in roles:
            for tag in ("best", "last"):
                p = save_dir / f"{cfg['name']}_{role}_{tag}.pth"
                if p.is_file():
                    restored[f"{role}_{tag}_weight"] = str(p)
        old_samples = sorted(samples_dir.glob("epoch_*.png"))
        if old_samples:
            restored["samples"] = [str(p) for p in old_samples]
        if resume_best_metric:
            restored["best"] = dict(resume_best_metric)
        task.result = restored

    if start_epoch > epochs:
        task.log(f"Resume start {start_epoch} exceeds total epochs {epochs}; nothing to train")
        task.result = {"config": {k: v for k, v in cfg.items()
                                  if k != "vocab"},
                       "save_dir": str(save_dir)}
        return

    # 首次训练先落一份 epoch 0 checkpoint：即使第一个 epoch 被暂停/OOM，
    # 任务历史也能出现「继续训练」（之后每个 epoch 结束会覆盖为最新状态）。
    if not any(save_dir.glob("*_last.pth")):
        try:
            _save_roles(save_dir, cfg, "last", roles, modules, opt_g, opt_d,
                        sched_g, sched_d, 0, {"epoch": 0})
            task.log("Saved initial checkpoint (epoch 0) for stop/resume")
        except Exception as e:
            task.log(f"[WARN] Failed to save initial checkpoint: {e}")

    (save_dir / "params.json").write_text(
        json.dumps({**params, **cfg}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    task.total_epochs = epochs
    task.log(f"Starting training: {meta['label']} | {epochs} epochs | batch "
             f"{params.get('batch_size')} | G_lr {g_lr:g} | D_lr {d_lr:g}")
    task.training_started_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S")
    task._training_started_ts = time.monotonic()
    task._training_start_epoch = int(start_epoch)
    task._eta_seconds = None

    common = dict(task=task, params=params, model=model, cfg=cfg,
                  family=family, loader=loader, info=info, save_dir=save_dir,
                  samples_dir=samples_dir, opt_g=opt_g, opt_d=opt_d,
                  sched_g=sched_g, sched_d=sched_d, crit=crit, epochs=epochs,
                  start_epoch=start_epoch, best=best, modules=modules,
                  roles=roles, device=device)
    if family in ADV_FAMILIES | CGAN_FAMILIES | WGAN_FAMILIES:
        sample_files = _run_adversarial(**common)
    elif family == "wgan_div":
        sample_files = _run_wgan_div(**common)
    elif family == "softmax_gan":
        sample_files = _run_softmax_gan(**common)
    elif family == "cogan":
        sample_files = _run_cogan(**common)
    elif family == "dualgan":
        sample_files = _run_dualgan(**common)
    elif family == "discogan":
        sample_files = _run_discogan(**common)
    elif family == "stargan":
        sample_files = _run_stargan(**common)
    elif family == "starganv2":
        sample_files = _run_starganv2(**common)
    elif family in TEXT_FAMILIES:
        sample_files = _run_text2img(**common)
    elif family in DIFFUSION_FAMILIES:
        sample_files = _run_diffusion(**common)
    elif family in AE_FAMILIES:
        sample_files = _run_autoencoder(**common)
    elif family == "pix2pix":
        sample_files = _run_pix2pix(**common)
    elif family == "srgan":
        sample_files = _run_srgan(**common)
    elif family == "cyclegan":
        sample_files = _run_cyclegan(**common)
    else:
        raise ValueError(f"Unknown training family: {family}")

    task.result["samples"] = [str(p) for p in sample_files]
    task.result["best"] = dict(task.best)
    task.log(f"Training finished | best: {task.best}")
