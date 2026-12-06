# -*- coding: utf-8 -*-
"""评价指标：PSNR / SSIM / MSE / FID / Inception Score

PSNR、SSIM、MSE 使用纯 PyTorch 实现；FID / IS 需要 torchvision Inception-V3
预训练权重（首次会联网下载），不可用时返回 None 并在报告中说明。
"""
import math

import torch
import torch.nn.functional as F


def to01(x):
    x = x.float().cpu()
    if x.min() < -0.05:
        x = (x + 1.0) / 2.0
    return x.clamp(0, 1)


def mse(a, b):
    return float(F.mse_loss(to01(a), to01(b)))


def psnr(a, b, data_range=1.0):
    a, b = to01(a), to01(b)
    m = F.mse_loss(a, b)
    if m <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((data_range ** 2) / float(m)))


def _gaussian_window(size=11, sigma=1.5, channels=1, device="cpu"):
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    win = g[:, None] * g[None, :]
    return win.expand(channels, 1, size, size).contiguous()


def ssim(a, b, data_range=1.0, size=11, sigma=1.5):
    a, b = to01(a), to01(b)
    if a.shape != b.shape:
        raise ValueError("SSIM 需要相同尺寸的图像")
    ch = a.size(1)
    win = _gaussian_window(size, sigma, ch, a.device)
    pad = size // 2
    mu_a = F.conv2d(a, win, padding=pad, groups=ch)
    mu_b = F.conv2d(b, win, padding=pad, groups=ch)
    mu_a2, mu_b2, mu_ab = mu_a ** 2, mu_b ** 2, mu_a * mu_b
    sig_a = F.conv2d(a * a, win, padding=pad, groups=ch) - mu_a2
    sig_b = F.conv2d(b * b, win, padding=pad, groups=ch) - mu_b2
    sig_ab = F.conv2d(a * b, win, padding=pad, groups=ch) - mu_ab
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    smap = ((2 * mu_ab + c1) * (2 * sig_ab + c2)) / (
        (mu_a2 + mu_b2 + c1) * (sig_a + sig_b + c2))
    return float(smap.mean())


def _inception(device, features=True):
    """features=True 返回 2048 维池化特征（FID）；False 返回 1000 类 logits（IS）"""
    from torchvision.models import Inception_V3_Weights, inception_v3
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    if features:
        model.fc = torch.nn.Identity()
    return model.eval().to(device)


def _inception_input(imgs, size=299):
    x = to01(imgs)
    if x.size(1) == 1:
        x = x.repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(size, size), mode="bilinear",
                      align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def inception_score(imgs, device="cpu", splits=10):
    try:
        model = _inception(device, features=False)
        x = _inception_input(imgs).to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        n = probs.size(0)
        scores = []
        for chunk in torch.chunk(probs, max(1, min(splits, n))):
            p = chunk.mean(dim=0, keepdim=True)
            kl = chunk * (torch.log(chunk + 1e-10) -
                          torch.log(p + 1e-10))
            scores.append(torch.exp(kl.sum(dim=1).mean()))
        return float(torch.stack(scores).mean())
    except Exception:
        return None


@torch.no_grad()
def frechet_distance(real, fake, device="cpu"):
    try:
        model = _inception(device)
        fr = model(_inception_input(real).to(device)).cpu().double()
        ff = model(_inception_input(fake).to(device)).cpu().double()
        mu1, mu2 = fr.mean(0), ff.mean(0)
        s1 = torch.cov(fr.T) if fr.size(0) > 1 else torch.eye(fr.size(1))
        s2 = torch.cov(ff.T) if ff.size(0) > 1 else torch.eye(ff.size(1))
        diff = mu1 - mu2

        def sqrtm(mat):
            vals, vecs = torch.linalg.eigh(mat)
            vals = torch.clamp(vals, min=0)
            return vecs @ torch.diag(vals.sqrt()) @ vecs.T

        covmean = sqrtm(s1 @ s2)
        if torch.is_complex(covmean):
            covmean = covmean.real
        fid = (diff @ diff + torch.trace(s1) + torch.trace(s2)
               - 2 * torch.trace(covmean))
        return float(torch.clamp(fid, min=0))
    except Exception:
        return None


def summarize(real, fake, metrics=None):
    metrics = metrics or ["psnr", "ssim"]
    out = {}
    if "mse" in metrics:
        out["mse"] = round(mse(real, fake), 6)
    if "psnr" in metrics:
        out["psnr"] = round(psnr(real, fake), 4)
    if "ssim" in metrics:
        out["ssim"] = round(ssim(real, fake), 4)
    return {k: (v if isinstance(v, (int, float)) and math.isfinite(v)
                else None) for k, v in out.items()}
