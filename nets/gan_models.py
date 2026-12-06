# -*- coding: utf-8 -*-
"""内置 GAN 模型：全连接 GAN（入门）与 DCGAN（卷积）

统一输出约定：
- 生成器 Generator(z[N, latent_dim]) -> 图像 [N, channels, img_size, img_size]，
  激活为 Tanh，像素范围 [-1, 1]；
- 判别器 Discriminator(img) -> 单值 logits [N, 1]，**不含 Sigmoid**
  （配合 BCEWithLogitsLoss 数值更稳定；如需概率在外层 sigmoid）。
"""
import torch.nn as nn


# ---------------------------------------------------------------------------
# 全连接 GAN：最易理解的入门实现（对应参考代码 GANCode）
# ---------------------------------------------------------------------------
class FCGenerator(nn.Module):
    """全连接生成器：噪声 → 隐藏层 → 展平像素 → 图像"""

    def __init__(self, latent_dim=100, img_size=28, channels=1,
                 hidden=(256, 512)):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.img_size = int(img_size)
        self.channels = int(channels)
        out_dim = self.channels * self.img_size * self.img_size
        h1, h2 = hidden
        self.fc = nn.Sequential(
            nn.Linear(self.latent_dim, h1), nn.ReLU(inplace=True),
            nn.Linear(h1, h2), nn.ReLU(inplace=True),
            nn.Linear(h2, out_dim), nn.Tanh())

    def forward(self, z):
        x = self.fc(z)
        return x.view(-1, self.channels, self.img_size, self.img_size)


class FCDiscriminator(nn.Module):
    """全连接判别器：图像展平 → 隐藏层 → 真假 logits"""

    def __init__(self, img_size=28, channels=1, hidden=(512, 256)):
        super().__init__()
        self.img_size = int(img_size)
        self.channels = int(channels)
        in_dim = self.channels * self.img_size * self.img_size
        h1, h2 = hidden
        self.fc = nn.Sequential(
            nn.Linear(in_dim, h1), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(h1, h2), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(h2, 1))

    def forward(self, img):
        x = img.view(img.size(0), -1)
        return self.fc(x)


# ---------------------------------------------------------------------------
# DCGAN：卷积生成 / 判别（PyTorch 官方 DCGAN 结构简化版）
# ---------------------------------------------------------------------------
def _downsample_blocks(img_size, base=4):
    """img_size = 4 * 2^n 需要 n 次上/下采样；返回 n（不合法返回 -1）"""
    size = int(img_size)
    if size < 8 or size % 4 != 0:
        return -1
    ratio = size // base
    if ratio & (ratio - 1):
        return -1
    return ratio.bit_length() - 1


class DCGenerator(nn.Module):
    def __init__(self, latent_dim=100, img_size=64, channels=3, ngf=64):
        super().__init__()
        n = _downsample_blocks(img_size)
        if n < 0:
            raise ValueError(
                f"DCGAN 的 img_size 必须是 4×2^n（如 32/64/128），收到 {img_size}")
        self.latent_dim = int(latent_dim)
        self.img_size = int(img_size)
        self.channels = int(channels)
        self.ngf = int(ngf)
        layers = [nn.ConvTranspose2d(latent_dim, ngf * 8, 4, 1, 0,
                                     bias=False),
                  nn.BatchNorm2d(ngf * 8), nn.ReLU(True)]
        mult = 8
        for _ in range(n - 1):
            next_mult = max(1, mult // 2)
            layers += [nn.ConvTranspose2d(ngf * mult, ngf * next_mult, 4,
                                          2, 1, bias=False),
                       nn.BatchNorm2d(ngf * next_mult), nn.ReLU(True)]
            mult = next_mult
        layers += [nn.ConvTranspose2d(ngf * mult, channels, 4, 2, 1,
                                      bias=False),
                   nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        x = z.view(z.size(0), self.latent_dim, 1, 1)
        return self.net(x)


class DCDiscriminator(nn.Module):
    def __init__(self, img_size=64, channels=3, ndf=64):
        super().__init__()
        n = _downsample_blocks(img_size)
        if n < 0:
            raise ValueError(
                f"DCGAN 的 img_size 必须是 4×2^n（如 32/64/128），收到 {img_size}")
        self.img_size = int(img_size)
        self.channels = int(channels)
        layers = [nn.Conv2d(channels, ndf, 4, 2, 1, bias=False),
                  nn.LeakyReLU(0.2, True)]
        mult = 1
        for _ in range(n - 1):
            layers += [nn.Conv2d(ndf * mult, ndf * (mult * 2), 4, 2, 1,
                                 bias=False),
                       nn.BatchNorm2d(ndf * (mult * 2)),
                       nn.LeakyReLU(0.2, True)]
            mult *= 2
        layers += [nn.Conv2d(ndf * mult, 1, 4, 1, 0, bias=False)]
        self.net = nn.Sequential(*layers)

    def forward(self, img):
        return self.net(img).view(img.size(0), 1)


# ---------------------------------------------------------------------------
# 内置模型工厂表
# ---------------------------------------------------------------------------
BUILTIN_GANS = {
    "fcgan": {
        "label": "FC-GAN（全连接，入门推荐）",
        "desc": "噪声 → 全连接 → 28×28 手写数字；结构最简单，适合先理解 GAN 训练流程",
        "factory": lambda latent_dim=100, img_size=28, channels=1, **kw: {
            "generator": FCGenerator(latent_dim, img_size, channels),
            "discriminator": FCDiscriminator(img_size, channels)},
    },
    "dcgan": {
        "label": "DCGAN（卷积，生成彩色图像）",
        "desc": "转置卷积生成器 + 卷积判别器，支持 32/64/128 分辨率彩色图像",
        "factory": lambda latent_dim=100, img_size=64, channels=3, ngf=64,
        ndf=64, **kw: {
            "generator": DCGenerator(latent_dim, img_size, channels, ngf),
            "discriminator": DCDiscriminator(img_size, channels, ndf)},
    },
}


def build_builtin(name, **kwargs):
    """构建内置模型；name 不在内置表返回 None"""
    meta = BUILTIN_GANS.get(str(name or "").lower())
    if not meta:
        return None
    return meta["factory"](**kwargs)
