# -*- coding: utf-8 -*-
"""Extra GAN families integrated from PyTorch-GAN implementations.

Families: WGAN-div / SoftmaxGAN reuse the FC models; DualGAN / DiscoGAN /
CoGAN / StarGAN / StarGANv2 add dedicated networks below.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _log2_size(img_size):
    size = int(img_size)
    if size < 4 or size % 4:
        raise ValueError(f"图像尺寸必须为 4×2^n（如 32/64/128），收到 {size}")
    ratio = size // 4
    if ratio & (ratio - 1):
        raise ValueError(f"图像尺寸必须为 4×2^n（如 32/64/128），收到 {size}")
    return ratio.bit_length() - 1


# ---------------------------------------------------------------------------
# DualGAN / DiscoGAN: U-Net generator + PatchGAN discriminator
# ---------------------------------------------------------------------------
class _UNetDown(nn.Module):
    def __init__(self, cin, cout, normalize=True, dropout=0.0):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not normalize)]
        if normalize:
            layers.append(nn.InstanceNorm2d(cout, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _UNetUp(nn.Module):
    def __init__(self, cin, cout, dropout=0.0):
        super().__init__()
        layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False),
                  nn.InstanceNorm2d(cout, affine=True),
                  nn.ReLU(inplace=True)]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x, skip):
        return torch.cat((self.net(x), skip), 1)


class TranslationUNetGenerator(nn.Module):
    """Flexible U-Net used by DualGAN / DiscoGAN (works for 4×2^n sizes)."""

    def __init__(self, channels=3, img_size=128, base=64, max_ch=512,
                 dropout=0.5):
        super().__init__()
        n = max(3, int(round(math.log2(int(img_size)))))
        self.downs = nn.ModuleList()
        chs, cin, cout = [], int(channels), int(base)
        for i in range(n):
            self.downs.append(_UNetDown(
                cin, cout, normalize=(0 < i < n - 1),
                dropout=dropout if cout >= 256 else 0.0))
            chs.append(cout)
            cin, cout = cout, min(int(max_ch), cout * 2)
        self.ups = nn.ModuleList()
        up_in = chs[-1]
        for skip_ch in reversed(chs[:-1]):
            self.ups.append(_UNetUp(
                up_in, skip_ch, dropout=dropout if skip_ch >= 256 else 0.0))
            up_in = skip_ch * 2
        self.final = nn.Sequential(
            nn.ConvTranspose2d(up_in, int(channels), 4, 2, 1), nn.Tanh())

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
        x = skips[-1]
        for up, skip in zip(self.ups, reversed(skips[:-1])):
            x = up(x, skip)
        return self.final(x)


class PatchDiscriminator(nn.Module):
    """3-block PatchGAN discriminator (returns logits map)."""

    def __init__(self, channels=3, base=64, norm="instance"):
        super().__init__()

        def block(cin, cout, normalize=True):
            layers = [nn.Conv2d(cin, cout, 4, 2, 1)]
            if normalize:
                if norm == "batch":
                    layers.append(nn.BatchNorm2d(cout, 0.8))
                else:
                    layers.append(nn.InstanceNorm2d(cout, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        b = int(base)
        self.net = nn.Sequential(
            *block(channels, b, False),
            *block(b, b * 2),
            *block(b * 2, b * 4),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(b * 4, 1, 4))

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# CoGAN: coupled generators / coupled discriminators
# ---------------------------------------------------------------------------
class CoupledGenerators(nn.Module):
    def __init__(self, latent_dim=100, img_size=32, channels=3, base=128):
        super().__init__()
        self.img_size = int(img_size)
        self.channels = int(channels)
        self.init_size = max(1, int(img_size) // 4)
        self.base = int(base)
        self.fc = nn.Sequential(nn.Linear(
            int(latent_dim), self.base * self.init_size ** 2))
        self.shared = nn.Sequential(
            nn.BatchNorm2d(self.base),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(self.base, self.base, 3, 1, 1),
            nn.BatchNorm2d(self.base, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2))

        def head():
            return nn.Sequential(
                nn.Conv2d(self.base, max(1, self.base // 2), 3, 1, 1),
                nn.BatchNorm2d(max(1, self.base // 2), 0.8),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(max(1, self.base // 2), self.channels, 3, 1, 1),
                nn.Tanh())

        self.g1 = head()
        self.g2 = head()

    def forward(self, z):
        out = self.fc(z)
        out = out.view(out.size(0), self.base, self.init_size,
                       self.init_size)
        emb = self.shared(out)
        return self.g1(emb), self.g2(emb)


class CoupledDiscriminators(nn.Module):
    def __init__(self, channels=3, img_size=32, base=16):
        super().__init__()
        b = int(base)

        def block(cin, cout, bn=True):
            layers = [nn.Conv2d(cin, cout, 3, 2, 1)]
            if bn:
                layers.append(nn.BatchNorm2d(cout, 0.8))
            layers += [nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.25)]
            return layers

        self.shared = nn.Sequential(
            *block(channels, b, False),
            *block(b, b * 2),
            *block(b * 2, b * 4),
            *block(b * 4, b * 8))
        ds = max(1, int(img_size) // 16)
        feat = b * 8 * ds * ds
        self.d1 = nn.Linear(feat, 1)
        self.d2 = nn.Linear(feat, 1)

    def forward(self, img1, img2):
        f1 = self.shared(img1).view(img1.size(0), -1)
        f2 = self.shared(img2).view(img2.size(0), -1)
        return self.d1(f1), self.d2(f2)


# ---------------------------------------------------------------------------
# StarGAN: multi-domain image translation
# ---------------------------------------------------------------------------
class _ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(ch, affine=True))

    def forward(self, x):
        return x + self.block(x)


class StarGANGenerator(nn.Module):
    def __init__(self, channels=3, img_size=128, num_classes=5, n_res=6):
        super().__init__()
        self.num_classes = int(num_classes)
        ch = int(channels)
        c = int(num_classes)
        layers = [
            nn.Conv2d(ch + c, 64, 7, 1, 3, bias=False),
            nn.InstanceNorm2d(64, affine=True), nn.ReLU(inplace=True)]
        cur = 64
        for _ in range(2):
            layers += [nn.Conv2d(cur, cur * 2, 4, 2, 1, bias=False),
                       nn.InstanceNorm2d(cur * 2, affine=True),
                       nn.ReLU(inplace=True)]
            cur *= 2
        for _ in range(max(1, int(n_res))):
            layers.append(_ResidualBlock(cur))
        for _ in range(2):
            layers += [nn.ConvTranspose2d(cur, cur // 2, 4, 2, 1, bias=False),
                       nn.InstanceNorm2d(cur // 2, affine=True),
                       nn.ReLU(inplace=True)]
            cur //= 2
        layers += [nn.Conv2d(cur, ch, 7, 1, 3), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x, label):
        if label.dim() == 1:
            label = F.one_hot(label.long(), self.num_classes).float()
        else:
            label = label.float()
        c = label.view(label.size(0), label.size(1), 1, 1)
        c = c.repeat(1, 1, x.size(2), x.size(3))
        return self.net(torch.cat([x, c], dim=1))


class MultiDomainDiscriminator(nn.Module):
    """PatchGAN adversarial head + multi-domain classification head."""

    def __init__(self, channels=3, num_classes=10, base=64, blocks=4):
        super().__init__()
        b = int(base)
        layers, cin = [], int(channels)
        for i in range(max(1, int(blocks))):
            cout = min(b * (2 ** i), b * 8)
            layers += [nn.Conv2d(cin, cout, 4, 2, 1),
                       nn.LeakyReLU(0.2, inplace=True)]
            cin = cout
        self.net = nn.Sequential(*layers)
        self.out_adv = nn.Conv2d(cin, 1, 3, 1, 1)
        self.out_cls = nn.Conv2d(cin, int(num_classes), 3, 1, 1)

    def forward(self, x):
        feat = self.net(x)
        adv = self.out_adv(feat)
        cls = F.adaptive_avg_pool2d(self.out_cls(feat), 1).flatten(1)
        return adv, cls


# ---------------------------------------------------------------------------
# StarGANv2: style-based multi-domain translation
# ---------------------------------------------------------------------------
class _ResBlk(nn.Module):
    def __init__(self, dim_in, dim_out, downsample=False):
        super().__init__()
        self.downsample = downsample
        self.learned_sc = dim_in != dim_out
        self.conv1 = nn.Conv2d(dim_in, dim_in, 3, 1, 1)
        self.norm1 = nn.InstanceNorm2d(dim_in, affine=True)
        self.conv2 = nn.Conv2d(dim_in, dim_out, 3, 1, 1)
        self.norm2 = nn.InstanceNorm2d(dim_in, affine=True)
        if self.learned_sc:
            self.conv1x1 = nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=False)

    def _shortcut(self, x):
        if self.learned_sc:
            x = self.conv1x1(x)
        if self.downsample:
            x = F.avg_pool2d(x, 2)
        return x

    def _residual(self, x):
        x = F.leaky_relu(self.norm1(x), 0.2)
        x = self.conv1(x)
        if self.downsample:
            x = F.avg_pool2d(x, 2)
        x = F.leaky_relu(self.norm2(x), 0.2)
        return self.conv2(x)

    def forward(self, x):
        return (self._shortcut(x) + self._residual(x)) / math.sqrt(2)


class _StyleAdaIN(nn.Module):
    def __init__(self, style_dim, channels):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.fc = nn.Linear(style_dim, channels * 2)

    def forward(self, x, s):
        h = self.fc(s).view(s.size(0), -1, 1, 1)
        gamma, beta = h.chunk(2, dim=1)
        return (1 + gamma) * self.norm(x) + beta


class _AdainResBlk(nn.Module):
    def __init__(self, dim_in, dim_out, style_dim=64, upsample=False):
        super().__init__()
        self.upsample = upsample
        self.learned_sc = dim_in != dim_out
        self.conv1 = nn.Conv2d(dim_in, dim_out, 3, 1, 1)
        self.conv2 = nn.Conv2d(dim_out, dim_out, 3, 1, 1)
        self.norm1 = _StyleAdaIN(style_dim, dim_in)
        self.norm2 = _StyleAdaIN(style_dim, dim_out)
        if self.learned_sc:
            self.conv1x1 = nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=False)

    def forward(self, x, s):
        out = F.leaky_relu(self.norm1(x, s), 0.2)
        if self.upsample:
            out = F.interpolate(out, scale_factor=2, mode="nearest")
        out = self.conv1(out)
        out = F.leaky_relu(self.norm2(out, s), 0.2)
        out = self.conv2(out)
        if self.upsample:
            shortcut = F.interpolate(x, scale_factor=2, mode="nearest")
        else:
            shortcut = x
        if self.learned_sc:
            shortcut = self.conv1x1(shortcut)
        return (out + shortcut) / math.sqrt(2)


class _StyleCore(nn.Module):
    def __init__(self, channels=3, img_size=128, style_dim=64,
                 base=64, max_conv_dim=512):
        super().__init__()
        dim_in = int(base)
        self.from_rgb = nn.Conv2d(int(channels), dim_in, 3, 1, 1)
        self.encode = nn.ModuleList()
        self.decode = nn.ModuleList()
        repeat_num = max(0, int(round(math.log2(int(img_size)))) - 4)
        for _ in range(repeat_num):
            dim_out = min(dim_in * 2, int(max_conv_dim))
            self.encode.append(_ResBlk(dim_in, dim_out, downsample=True))
            self.decode.insert(
                0, _AdainResBlk(dim_out, dim_in, style_dim, upsample=True))
            dim_in = dim_out
        for _ in range(2):
            self.encode.append(_ResBlk(dim_in, dim_in))
            self.decode.insert(0, _AdainResBlk(dim_in, dim_in, style_dim))
        self.to_rgb = nn.Sequential(
            nn.InstanceNorm2d(int(base), affine=True),
            nn.LeakyReLU(0.2), nn.Conv2d(int(base), int(channels), 1, 1, 0))

    def forward(self, x, s):
        x = self.from_rgb(x)
        for block in self.encode:
            x = block(x)
        for block in self.decode:
            x = block(x, s)
        return self.to_rgb(x)


class StarGANv2Mapping(nn.Module):
    def __init__(self, latent_dim=16, style_dim=64, num_domains=2):
        super().__init__()
        layers = [nn.Linear(int(latent_dim), 512), nn.ReLU()]
        for _ in range(3):
            layers += [nn.Linear(512, 512), nn.ReLU()]
        self.shared = nn.Sequential(*layers)
        self.unshared = nn.ModuleList()
        for _ in range(int(num_domains)):
            self.unshared.append(nn.Sequential(
                nn.Linear(512, 512), nn.ReLU(),
                nn.Linear(512, 512), nn.ReLU(),
                nn.Linear(512, 512), nn.ReLU(),
                nn.Linear(512, int(style_dim))))

    def forward(self, z, y):
        h = self.shared(z)
        out = torch.stack([layer(h) for layer in self.unshared], dim=1)
        idx = torch.arange(y.size(0), device=y.device)
        return out[idx, y.long()]


class StarGANv2StyleEncoder(nn.Module):
    def __init__(self, channels=3, img_size=64, style_dim=64,
                 num_domains=2, base=64, max_conv_dim=512):
        super().__init__()
        dim_in = int(base)
        blocks = [nn.Conv2d(int(channels), dim_in, 3, 1, 1)]
        repeat_num = max(1, int(round(math.log2(int(img_size)))) - 2)
        for _ in range(repeat_num):
            dim_out = min(dim_in * 2, int(max_conv_dim))
            blocks.append(_ResBlk(dim_in, dim_out, downsample=True))
            dim_in = dim_out
        blocks += [nn.LeakyReLU(0.2), nn.Conv2d(dim_in, dim_in, 4, 1, 0),
                   nn.LeakyReLU(0.2)]
        self.shared = nn.Sequential(*blocks)
        self.unshared = nn.ModuleList([
            nn.Linear(dim_in, int(style_dim))
            for _ in range(int(num_domains))])

    def forward(self, x, y):
        h = self.shared(x).flatten(1)
        out = torch.stack([layer(h) for layer in self.unshared], dim=1)
        idx = torch.arange(y.size(0), device=y.device)
        return out[idx, y.long()]


class StarGANv2Generator(nn.Module):
    """Container: image+style generator with mapping/style encoder."""

    def __init__(self, channels=3, img_size=64, latent_dim=16,
                 style_dim=64, num_domains=10, ngf=64):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.style_dim = int(style_dim)
        self.core = _StyleCore(channels, img_size, style_dim,
                               base=ngf)
        self.mapping = StarGANv2Mapping(latent_dim, style_dim, num_domains)
        self.style_encoder = StarGANv2StyleEncoder(
            channels, img_size, style_dim, num_domains, base=ngf)

    def forward(self, x, y, z=None):
        z = torch.randn(x.size(0), self.latent_dim, device=x.device) \
            if z is None else z
        s = self.mapping(z, y)
        return self.core(x, s)


class DomainDiscriminator(nn.Module):
    """Domain-conditional discriminator; returns one logit per sample."""

    def __init__(self, channels=3, num_domains=10, base=64, blocks=4):
        super().__init__()
        b = int(base)
        layers, cin = [], int(channels)
        for i in range(max(1, int(blocks))):
            cout = min(b * (2 ** i), b * 8)
            layers += [nn.Conv2d(cin, cout, 4, 2, 1),
                       nn.LeakyReLU(0.2, inplace=True)]
            cin = cout
        layers += [nn.Conv2d(cin, int(num_domains), 1, 1, 0)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, y):
        logits = self.net(x).mean(dim=(2, 3))
        return logits.gather(1, y.long().view(-1, 1)).squeeze(1)
