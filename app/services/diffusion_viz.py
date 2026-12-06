# -*- coding: utf-8 -*-
"""Diffusion forward-noising and reverse-denoising visualization."""
import torch

from app.services.diffusion import DiffusionSchedule
from app.services.gan_generate import (decode_image_b64, generate_images,
                                       _b64, _to01)
from app.services.train_common import pick_device


def forward_process(image_b64, steps=8, T=1000, schedule="linear",
                    channels=3, img_size=64, seed=None):
    """Return the progressive noising frames of an input image."""
    if not image_b64:
        raise ValueError("加噪过程可视化需要输入图片")
    device = pick_device("cpu")
    x0 = decode_image_b64(image_b64, int(channels), int(img_size)).to(device)
    diff = DiffusionSchedule(int(T), schedule, device)
    frames = diff.forward_frames(x0, steps=steps, seed=seed)
    return {
        "ok": True, "steps": len(frames),
        "frames": [_b64(_to01(f)[0]) for f in frames],
        "input_b64": _b64(_to01(x0)[0]),
    }


def denoise_process(weight_path, steps=12, T=0, sample_steps=0, seed=None,
                    device="cpu", model=None, text=None, image_b64=None,
                    n=1):
    """Return the reverse (denoising) frames of a diffusion checkpoint."""
    result = generate_images(
        weight_path, n=max(1, int(n)), seed=seed, device=device,
        mode="sample", model=model, text=text, image_b64=image_b64)
    frames = (result.get("extra") or {}).get("diffusion_frames") or []
    return {
        "ok": True,
        "steps": (result.get("extra") or {}).get("denoise_steps", len(frames)),
        "frames": frames,
        "final_b64": result.get("grid_b64", ""),
        "config": result.get("config"),
    }
