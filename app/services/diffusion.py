# -*- coding: utf-8 -*-
"""Gaussian diffusion schedules, forward/reverse sampling and visualization."""
import math

import torch
import torch.nn.functional as F


def make_betas(T=1000, schedule="linear", beta_start=1e-4, beta_end=0.02,
               device="cpu"):
    T = max(1, int(T))
    if str(schedule).lower() in ("cosine", "cos"):
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64, device=device)
        ac = torch.cos(((steps / T + s) / (1 + s)) * math.pi * 0.5) ** 2
        ac = ac / ac[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(1e-8, 0.999).float()
    else:
        betas = torch.linspace(float(beta_start), float(beta_end), T,
                               dtype=torch.float32, device=device)
    return betas


def make_control(x):
    """Derive a simple edge/grayscale control map from an image tensor."""
    gray = x.mean(dim=1, keepdim=True)
    blur = F.avg_pool2d(gray, 3, 1, 1)
    edge = (gray - blur).abs() * 4.0
    control = torch.cat([gray, edge], dim=1)
    while control.size(1) < x.size(1):
        control = torch.cat([control, edge], dim=1)
    return control[:, :x.size(1)].clamp(-1, 1)


class DiffusionSchedule:
    def __init__(self, T=1000, schedule="linear", device="cpu",
                 beta_start=1e-4, beta_end=0.02):
        self.T = max(1, int(T))
        self.device = device
        self.betas = make_betas(self.T, schedule, beta_start, beta_end,
                                device)
        self.alphas = 1.0 - self.betas
        self.ac = torch.cumprod(self.alphas, dim=0)

    def _gather(self, arr, t, shape):
        v = arr[t.long()]
        return v.view(*shape)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        ac = self._gather(self.ac, t, (x0.size(0), 1, 1, 1))
        return ac.sqrt() * x0 + (1 - ac).sqrt() * noise, noise

    def predict_x0(self, xt, t, eps):
        ac = self._gather(self.ac, t, (xt.size(0), 1, 1, 1))
        return (xt - (1 - ac).sqrt() * eps) / ac.sqrt().clamp(min=1e-5)

    def training_loss(self, model, x0, y=None, text=None, control=None,
                      t=None):
        b = x0.size(0)
        if t is None:
            t = torch.randint(0, self.T, (b,), device=x0.device)
        xt, noise = self.q_sample(x0, t)
        pred = model(xt, t, y=y, text=text, control=control)
        return F.mse_loss(pred, noise), t

    @torch.no_grad()
    def sample(self, eps_fn, shape, steps=50, eta=0.0, device="cpu",
               capture=True, eta_scale=1.0):
        steps = max(1, int(steps))
        times = torch.linspace(self.T - 1, 0, steps,
                               device=device).round().long()
        times = torch.unique_consecutive(times)
        x = torch.randn(*shape, device=device)
        frames = []
        for idx, t_scalar in enumerate(times):
            t = torch.full((shape[0],), int(t_scalar), dtype=torch.long,
                           device=device)
            eps = eps_fn(x, t)
            x0 = self.predict_x0(x, t, eps).clamp(-1, 1)
            if idx + 1 < len(times):
                t_prev = int(times[idx + 1])
                ac_t = float(self.ac[int(t_scalar)])
                ac_prev = float(self.ac[t_prev])
                sigma = 0.0
                if eta > 0 and ac_t < 1.0:
                    sigma = eta * math.sqrt(
                        max(0.0, (1 - ac_prev) / (1 - ac_t)) *
                        (1 - ac_t / max(ac_prev, 1e-8)))
                dir_xt = eps * math.sqrt(max(0.0, 1 - ac_prev - sigma ** 2))
                x = math.sqrt(ac_prev) * x0 + dir_xt
                if sigma > 0:
                    x = x + sigma * torch.randn_like(x)
            else:
                x = x0
            if capture:
                frames.append(x0)
        if not frames:
            frames = [x]
        return x, frames

    @torch.no_grad()
    def forward_frames(self, x0, steps=8, seed=None):
        steps = max(2, int(steps))
        if seed is not None:
            torch.manual_seed(int(seed))
        ts = torch.linspace(0, self.T - 1, steps, device=x0.device).round()
        ts = torch.unique_consecutive(ts.long())
        noise = torch.randn_like(x0)
        frames = []
        for t in ts:
            tt = torch.full((x0.size(0),), int(t), dtype=torch.long,
                            device=x0.device)
            xt, _ = self.q_sample(x0, tt, noise)
            frames.append(xt)
        return frames
