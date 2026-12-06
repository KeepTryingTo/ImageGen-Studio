# -*- coding: utf-8 -*-
"""Diffusion networks: DDPM / DDIM / ADM / FastDPM / LDM / Stable / ControlNet.

All models predict the added noise eps. Latent variants pair the UNet with a
lightweight VAE; text variants reuse a Bi-GRU text encoder.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) *
                          torch.arange(half, device=t.device) / max(1, half))
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class TimeMLP(nn.Module):
    def __init__(self, time_dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * mult), nn.ReLU(True),
            nn.Linear(time_dim * mult, time_dim))

    def forward(self, t):
        return self.net(t)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.temb = nn.Linear(time_dim, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.short = (nn.Conv2d(cin, cout, 1) if cin != cout
                      else nn.Identity())

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.short(x)


class AttentionBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q = q.flatten(2).transpose(1, 2)
        k = k.flatten(2)
        v = v.flatten(2).transpose(1, 2)
        attn = F.softmax(q @ k / math.sqrt(max(1, c)), dim=-1)
        out = (attn @ v).transpose(1, 2).view(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, 1, 1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class DiffusionUNet(nn.Module):
    """Small time-conditioned UNet with optional class/text/control inputs."""

    def __init__(self, channels=3, img_size=64, base=64, time_dim=128,
                 num_classes=0, text_dim=0, use_attention=False,
                 control=False):
        super().__init__()
        self.channels = int(channels)
        self.num_classes = int(num_classes)
        self.time_dim = int(time_dim)
        b = int(base)
        self.time_mlp = TimeMLP(self.time_dim)
        self.in_conv = nn.Conv2d(int(channels), b, 3, 1, 1)
        self.use_attention = bool(use_attention)
        self.down1 = ResBlock(b, b, self.time_dim)
        self.down2 = ResBlock(b, b * 2, self.time_dim)
        self.ds1 = Downsample(b * 2)
        self.down3 = ResBlock(b * 2, b * 4, self.time_dim)
        self.ds2 = Downsample(b * 4)
        self.mid1 = ResBlock(b * 4, b * 4, self.time_dim)
        self.mid_attn = AttentionBlock(b * 4) if use_attention else None
        self.mid2 = ResBlock(b * 4, b * 4, self.time_dim)
        self.up1 = ResBlock(b * 8, b * 2, self.time_dim)
        self.up2 = ResBlock(b * 4, b, self.time_dim)
        self.up3 = ResBlock(b * 2, b, self.time_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, b), nn.SiLU(),
                                 nn.Conv2d(b, int(channels), 3, 1, 1))
        self.class_emb = nn.Embedding(self.num_classes + 1,
                                      self.time_dim) \
            if self.num_classes > 0 else None
        self.text_proj = nn.Linear(int(text_dim), self.time_dim) \
            if int(text_dim) > 0 else None
        self.control = None
        self.zero_conv = None
        if control:
            self.control = nn.Sequential(
                nn.Conv2d(int(channels), b, 3, 1, 1), nn.SiLU(),
                nn.Conv2d(b, b, 3, 1, 1), nn.SiLU(),
                nn.Conv2d(b, b, 3, 1, 1))
            self.zero_conv = nn.Conv2d(b, b, 1)
            nn.init.zeros_(self.zero_conv.weight)
            nn.init.zeros_(self.zero_conv.bias)

    def forward(self, x, t, y=None, text=None, control=None,
                return_features=False):
        temb = self.time_mlp(t)
        if self.class_emb is not None:
            if y is None:
                y = torch.full((x.size(0),), self.num_classes,
                               dtype=torch.long, device=x.device)
            temb = temb + self.class_emb(y.long())
        if self.text_proj is not None and text is not None:
            temb = temb + self.text_proj(text)
        h = self.in_conv(x)
        if self.control is not None and control is not None:
            h = h + self.zero_conv(self.control(control))
        d1 = self.down1(h, temb)
        d2 = self.down2(d1, temb)
        h = self.ds1(d2)
        d3 = self.down3(h, temb)
        h = self.ds2(d3)
        h = self.mid1(h, temb)
        if self.mid_attn is not None:
            h = self.mid_attn(h)
        h = self.mid2(h, temb)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.up1(torch.cat([h, d3], 1), temb)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.up2(torch.cat([h, d2], 1), temb)
        h = self.up3(torch.cat([h, d1], 1), temb)
        out = self.out(h)
        return out


class SmallVAE(nn.Module):
    """Lightweight convolutional autoencoder for latent diffusion."""

    def __init__(self, channels=3, latent_ch=4, base=32):
        super().__init__()
        b = int(base)
        self.enc = nn.Sequential(
            nn.Conv2d(int(channels), b, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(b, b * 2, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(b * 2, b * 4, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(b * 4, b * 4, 4, 2, 1), nn.SiLU())
        self.to_mu = nn.Conv2d(b * 4, int(latent_ch), 1)
        self.to_logvar = nn.Conv2d(b * 4, int(latent_ch), 1)
        self.from_latent = nn.Conv2d(int(latent_ch), b * 4, 1)
        self.dec = nn.Sequential(
            nn.Conv2d(b * 4, b * 4, 3, 1, 1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(b * 4, b * 2, 3, 1, 1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(b * 2, b, 3, 1, 1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(b, int(channels), 3, 1, 1), nn.Tanh())

    def encode(self, x):
        h = self.enc(x)
        return self.to_mu(h), self.to_logvar(h).clamp(-8, 8)

    def decode(self, z):
        return self.dec(self.from_latent(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        return self.decode(z), mu, logvar, z
