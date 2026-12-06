# -*- coding: utf-8 -*-
"""GAN 算法库：Pytorch-GAN 目录下全部算法的统一实现与注册

覆盖算法（family）：
    gan / dcgan / wgangp         无条件对抗生成
    cgan_fc / cgan_cnn           条件对抗生成
    aae / vae / ae / dae / dropout_ae   自编码器族
    pix2pix / srgan / cyclegan   图像翻译族
    progan / stylegan            渐进式 / 风格式生成

统一构建接口：
    build_algorithm(name, cfg) -> {
        "name", "family", "kind", "gen", "dis", "enc",
        "modules": {role: nn.Module}, "progressive": bool,
        "config": {...}, "spec": {...}
    }
约定：生成器输出 [-1,1] 图像；判别器输出 logits（无 Sigmoid）。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.gan_models import (DCDiscriminator, DCGenerator, FCDiscriminator,
                             FCGenerator)
from nets.extra_models import (CoupledDiscriminators, CoupledGenerators,
                               DomainDiscriminator, MultiDomainDiscriminator,
                               TranslationUNetGenerator, StarGANGenerator,
                               StarGANv2Generator)
from nets.extra_models import PatchDiscriminator as ExtraPatchDiscriminator
from nets.text2image_models import (TextAttentionGenerator, TextDFGenerator,
                                    TextDiscriminator, TextEncoder,
                                    TextStyleGenerator)
from nets.diffusion_models import DiffusionUNet, SmallVAE


# ---------------------------------------------------------------------------
# 公共工具
# ---------------------------------------------------------------------------
def downsample_steps(img_size):
    """img_size = 4 * 2^n → n（不合法抛错）"""
    size = int(img_size)
    if size < 4 or size % 4:
        raise ValueError(f"图像尺寸必须为 4×2^n（如 32/64/128），收到 {size}")
    ratio = size // 4
    if ratio & (ratio - 1):
        raise ValueError(f"图像尺寸必须为 4×2^n（如 32/64/128），收到 {size}")
    return ratio.bit_length() - 1


def _activation():
    return nn.LeakyReLU(0.2, inplace=True)


class INorm2d(nn.Module):
    """手写 InstanceNorm：ONNX 导出兼容（避免 instance_norm 动态通道限制）"""

    def __init__(self, ch, affine=True, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(ch))
            self.bias = nn.Parameter(torch.zeros(ch))

    def forward(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        y = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            y = y * self.weight.view(1, -1, 1, 1) + \
                self.bias.view(1, -1, 1, 1)
        return y


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, down=True, norm=True, act=True, dropout=0.0):
        super().__init__()
        if down:
            conv = nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)
        else:
            conv = nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=not norm)
        layers = [conv]
        if norm:
            layers.append(nn.BatchNorm2d(cout))
        if act:
            layers.append(nn.LeakyReLU(0.2, True) if down
                          else nn.ReLU(True))
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# 条件 GAN：全连接（fc-CGANCode）
# ---------------------------------------------------------------------------
class ConditionalFCGenerator(nn.Module):
    def __init__(self, latent_dim=100, num_classes=10, img_size=28,
                 channels=1, hidden=512):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.channels = channels
        self.label = nn.Embedding(num_classes, latent_dim)
        out_dim = channels * img_size * img_size
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(True),
            nn.Linear(hidden, out_dim), nn.Tanh())

    def forward(self, z, label):
        if label.dim() > 1:
            label = label.argmax(dim=1)
        x = torch.cat([z, self.label(label.long())], dim=1)
        return self.net(x).view(-1, self.channels, self.img_size,
                                self.img_size)


class ConditionalFCDiscriminator(nn.Module):
    def __init__(self, num_classes=10, img_size=28, channels=1, hidden=512):
        super().__init__()
        in_dim = channels * img_size * img_size
        self.img_size = img_size
        self.channels = channels
        self.label = nn.Embedding(num_classes, 128)
        self.net = nn.Sequential(
            nn.Linear(in_dim + 128, hidden), nn.LeakyReLU(0.2, True),
            nn.Linear(hidden, hidden // 2), nn.LeakyReLU(0.2, True),
            nn.Linear(hidden // 2, 1))

    def forward(self, img, label):
        if label.dim() > 1:
            label = label.argmax(dim=1)
        x = img.reshape(img.size(0), -1)
        x = torch.cat([x, self.label(label.long())], dim=1)
        return self.net(x)


# ---------------------------------------------------------------------------
# 条件 GAN：卷积（cnn-CGANCode）
# ---------------------------------------------------------------------------
class ConditionalCNNGenerator(nn.Module):
    def __init__(self, latent_dim=100, num_classes=10, img_size=32,
                 channels=1, ngf=64):
        super().__init__()
        n = downsample_steps(img_size)
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.channels = channels
        self.num_classes = num_classes
        start = ngf * 8
        self.z_fc = nn.Linear(latent_dim, start * 4 * 4)
        self.l_fc = nn.Linear(num_classes, start * 4 * 4)
        self.head = nn.Sequential(
            nn.Conv2d(start * 2, start, 3, 1, 1),
            nn.BatchNorm2d(start), nn.ReLU(True))
        blocks = []
        ch = start
        for _ in range(n):
            out_ch = max(ngf, ch // 2)
            blocks.append(ConvBlock(ch, out_ch, down=False))
            ch = out_ch
        self.blocks = nn.Sequential(*blocks)
        self.tail = nn.Sequential(nn.Conv2d(ch, channels, 3, 1, 1),
                                  nn.Tanh())

    def forward(self, z, label):
        label = F.one_hot(label.long(), num_classes=self.num_classes).float()
        zm = self.z_fc(z).view(-1, self.z_fc.out_features // 16, 4, 4)
        lm = self.l_fc(label).view(zm.size(0), -1, 4, 4)
        x = self.head(torch.cat([zm, lm], dim=1))
        return self.tail(self.blocks(x))


class ConditionalCNNDiscriminator(nn.Module):
    def __init__(self, num_classes=10, img_size=32, channels=1, ndf=64):
        super().__init__()
        n = downsample_steps(img_size)
        self.num_classes = num_classes
        ch = ndf
        layers = [nn.Conv2d(channels, ch, 4, 2, 1), _activation()]
        for _ in range(n - 1):
            nxt = min(ch * 2, ndf * 8)
            layers += [nn.Conv2d(ch, nxt, 4, 2, 1),
                       nn.BatchNorm2d(nxt), _activation()]
            ch = nxt
        self.encoder = nn.Sequential(*layers)
        self.l_fc = nn.Linear(num_classes, ch * 4 * 4)
        self.head = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 3, 1, 1),
            nn.BatchNorm2d(ch), _activation(),
            nn.Conv2d(ch, 1, 4, 1, 0))

    def forward(self, img, label):
        x = self.encoder(img)
        lab = F.one_hot(label.long(), num_classes=self.num_classes).float()
        lmap = self.l_fc(lab).view(x.size(0), -1, 4, 4)
        return self.head(torch.cat([x, lmap], dim=1)).view(img.size(0), 1)


# ---------------------------------------------------------------------------
# 自编码器族：AE / DAE / Dropout-AE / VAE / AAE
# ---------------------------------------------------------------------------
class MLPEncoder(nn.Module):
    def __init__(self, in_dim, latent_dim=64, hidden=512, dropout=0.0):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.ReLU(True),
                  nn.Linear(hidden, hidden // 2), nn.ReLU(True)]
        if dropout:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden // 2, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim=64, out_dim=784, hidden=512,
                 img_size=28, channels=1):
        super().__init__()
        self.img_size = img_size
        self.channels = channels
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden // 2), nn.ReLU(True),
            nn.Linear(hidden // 2, hidden), nn.ReLU(True),
            nn.Linear(hidden, out_dim), nn.Tanh())

    def forward(self, z):
        return self.net(z).view(-1, self.channels, self.img_size,
                                self.img_size)


class AEModel(nn.Module):
    def __init__(self, latent_dim=64, img_size=28, channels=1, dropout=0.0):
        super().__init__()
        out_dim = channels * img_size * img_size
        self.encoder = MLPEncoder(out_dim, latent_dim, dropout=dropout)
        self.decoder = MLPDecoder(latent_dim, out_dim, img_size=img_size,
                                  channels=channels)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class LatentDiscriminator(nn.Module):
    def __init__(self, latent_dim=64, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(True),
            nn.Linear(hidden, hidden), nn.ReLU(True),
            nn.Linear(hidden, 1))

    def forward(self, z):
        return self.net(z)


class VAEEncoder(nn.Module):
    def __init__(self, in_dim, latent_dim=32, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(True),
            nn.Linear(hidden, hidden // 2), nn.ReLU(True))
        self.mu = nn.Linear(hidden // 2, latent_dim)
        self.logvar = nn.Linear(hidden // 2, latent_dim)

    def forward(self, x):
        h = self.net(x.flatten(1))
        return self.mu(h), self.logvar(h)


# ---------------------------------------------------------------------------
# pix2pix：U-Net 生成器 + PatchGAN 判别器（尺寸自适应）
# ---------------------------------------------------------------------------
class UNetDown(nn.Module):
    def __init__(self, cin, cout, norm=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm,
                            padding_mode="reflect")]
        if norm:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.LeakyReLU(0.2, True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UNetUp(nn.Module):
    def __init__(self, cin, cout, dropout=0.0):
        super().__init__()
        layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False),
                  nn.BatchNorm2d(cout), nn.ReLU(True)]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x, skip):
        return self.net(torch.cat([x, skip], dim=1))


class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, features=64,
                 img_size=256):
        super().__init__()
        n = max(1, downsample_steps(img_size))
        self.n = n
        self.initial = UNetDown(in_channels, features, norm=False)
        enc_chs = [features]
        for i in range(n - 1):
            enc_chs.append(min(features * 2 ** (i + 1), features * 8))
        self.downs = nn.ModuleList()
        for i in range(n - 1):
            self.downs.append(UNetDown(enc_chs[i], enc_chs[i + 1]))
        ch = enc_chs[-1]
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, padding_mode="reflect"),
            nn.BatchNorm2d(ch), nn.ReLU(True))
        self.ups = nn.ModuleList()
        prev = ch
        for j in range(n - 1, -1, -1):
            out_ch = enc_chs[j]
            self.ups.append(UNetUp(prev + enc_chs[j], out_ch,
                                   dropout=0.5 if j >= n - 3 else 0.0))
            prev = out_ch
        self.final = nn.Sequential(
            nn.Conv2d(prev, out_channels, 3, 1, 1,
                      padding_mode="reflect"), nn.Tanh())

    def forward(self, x):
        skips = [self.initial(x)]
        h = skips[-1]
        for down in self.downs:
            h = down(h)
            skips.append(h)
        h = self.bottleneck(h)
        for idx, up in enumerate(self.ups):
            h = up(h, skips[self.n - 1 - idx])
        return self.final(h)


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels=3, features=64, img_size=256,
                 n_layers=0):
        super().__init__()
        n = n_layers or max(1, downsample_steps(img_size))
        layers = [nn.Conv2d(in_channels, features, 4, 2, 1,
                            padding_mode="reflect"), _activation()]
        ch = features
        for _ in range(n - 1):
            nxt = min(ch * 2, features * 8)
            layers += [nn.Conv2d(ch, nxt, 4, 2, 1, bias=False,
                                 padding_mode="reflect"),
                       nn.BatchNorm2d(nxt), _activation()]
            ch = nxt
        layers.append(nn.Conv2d(ch, 1, 4, 1, 0))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Pix2PixDiscriminator(nn.Module):
    def __init__(self, in_channels=3, features=64, img_size=256):
        super().__init__()
        self.patch = PatchDiscriminator(in_channels * 2, features, img_size)

    def forward(self, x, y):
        return self.patch(torch.cat([x, y], dim=1))


# ---------------------------------------------------------------------------
# SRGAN：SRResNet + 判别器
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1), nn.BatchNorm2d(ch), nn.PReLU(ch),
            nn.Conv2d(ch, ch, 3, 1, 1), nn.BatchNorm2d(ch))

    def forward(self, x):
        return x + self.block(x)


class SRResNet(nn.Module):
    def __init__(self, in_channels=3, nf=64, n_blocks=8, scale=4):
        super().__init__()
        self.scale = scale
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, nf, 9, 1, 4), nn.PReLU(nf))
        self.body = nn.Sequential(*[ResidualBlock(nf)
                                    for _ in range(n_blocks)])
        self.body_conv = nn.Sequential(
            nn.Conv2d(nf, nf, 3, 1, 1), nn.BatchNorm2d(nf))
        ups = []
        n_up = int(round(math.log2(scale)))
        for _ in range(n_up):
            ups.append(nn.Conv2d(nf, nf * 4, 3, 1, 1))
            ups.append(nn.PixelShuffle(2))
            ups.append(nn.PReLU(nf))
        self.upsample = nn.Sequential(*ups)
        self.tail = nn.Conv2d(nf, in_channels, 9, 1, 4)

    def forward(self, x):
        h = self.head(x)
        h = h + self.body_conv(self.body(h))
        return torch.tanh(self.tail(self.upsample(h)))


class SRDiscriminator(nn.Module):
    def __init__(self, in_channels=3, features=(64, 64, 128, 128, 256, 256,
                                                512, 512)):
        super().__init__()
        blocks = []
        cin = in_channels
        for i, f in enumerate(features):
            stride = 1 if i % 2 == 1 else 2
            blocks.append(nn.Conv2d(cin, f, 3, stride, 1, bias=i != 0))
            if i != 0:
                blocks.append(nn.BatchNorm2d(f))
            blocks.append(nn.LeakyReLU(0.2, True))
            cin = f
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(cin * 16, 1024),
            nn.LeakyReLU(0.2, True), nn.Linear(1024, 1))

    def forward(self, x):
        return self.fc(self.pool(self.blocks(x)))


# ---------------------------------------------------------------------------
# CycleGAN：ResNet 生成器 + PatchGAN 判别器
# ---------------------------------------------------------------------------
class CycleResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, padding_mode="reflect"),
            INorm2d(ch, affine=True), nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, 1, 1, padding_mode="reflect"),
            INorm2d(ch, affine=True))

    def forward(self, x):
        return x + self.block(x)


class CycleGenerator(nn.Module):
    def __init__(self, in_channels=3, nf=64, n_res=6):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, nf, 7, 1, 3, padding_mode="reflect"),
            INorm2d(nf, affine=True), nn.ReLU(True),
            nn.Conv2d(nf, nf * 2, 3, 2, 1),
            INorm2d(nf * 2, affine=True), nn.ReLU(True),
            nn.Conv2d(nf * 2, nf * 4, 3, 2, 1),
            INorm2d(nf * 4, affine=True), nn.ReLU(True))
        self.res = nn.Sequential(*[CycleResBlock(nf * 4)
                                   for _ in range(n_res)])
        self.tail = nn.Sequential(
            nn.ConvTranspose2d(nf * 4, nf * 2, 3, 2, 1, output_padding=1),
            INorm2d(nf * 2, affine=True), nn.ReLU(True),
            nn.ConvTranspose2d(nf * 2, nf, 3, 2, 1, output_padding=1),
            INorm2d(nf, affine=True), nn.ReLU(True),
            nn.Conv2d(nf, in_channels, 7, 1, 3, padding_mode="reflect"),
            nn.Tanh())

    def forward(self, x):
        return self.tail(self.res(self.head(x)))


class CycleDiscriminator(nn.Module):
    def __init__(self, in_channels=3, nf=64, n_layers=3, img_size=128):
        super().__init__()
        if int(img_size) < 8:
            raise ValueError(f"CycleGAN 图像尺寸至少为 8，当前 {img_size}")
        max_layers = max(0, downsample_steps(img_size) - 1)
        n_layers = max(0, min(int(n_layers), max_layers))
        layers = [nn.Conv2d(in_channels, nf, 4, 2, 1), _activation()]
        ch = nf
        for i in range(n_layers):
            nxt = min(ch * 2, nf * 8)
            layers += [nn.Conv2d(ch, nxt, 4, 2 if i < n_layers - 1 else 1,
                                 1, bias=False),
                       INorm2d(nxt, affine=True), _activation()]
            ch = nxt
        layers.append(nn.Conv2d(ch, 1, 4, 1, 0))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# ProGAN / StyleGAN：渐进式与风格式生成
# ---------------------------------------------------------------------------
PROG_FACTORS = [1, 1, 1, 1, 1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 32]


class WSConv2d(nn.Module):
    def __init__(self, cin, cout, k=3, s=1, p=1, gain=2):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, p)
        self.scale = (gain / (cin * k * k)) ** 0.5
        self.bias = self.conv.bias
        self.conv.bias = None
        nn.init.normal_(self.conv.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return self.conv(x * self.scale) + self.bias.view(1, -1, 1, 1)


class WSLinear(nn.Module):
    def __init__(self, cin, cout, gain=2):
        super().__init__()
        self.linear = nn.Linear(cin, cout)
        self.scale = (gain / cin) ** 0.5
        self.bias = self.linear.bias
        self.linear.bias = None
        nn.init.normal_(self.linear.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return self.linear(x * self.scale) + self.bias


class PixelNorm(nn.Module):
    def forward(self, x):
        return x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-8)


class ProgConvBlock(nn.Module):
    def __init__(self, cin, cout, use_pn=True):
        super().__init__()
        self.use_pn = use_pn
        self.conv1 = WSConv2d(cin, cout)
        self.conv2 = WSConv2d(cout, cout)
        self.pn = PixelNorm()

    def forward(self, x):
        x = F.leaky_relu(self.conv1(x), 0.2)
        if self.use_pn:
            x = self.pn(x)
        x = F.leaky_relu(self.conv2(x), 0.2)
        return self.pn(x) if self.use_pn else x


class ProGANGenerator(nn.Module):
    def __init__(self, z_dim=100, in_channels=64, img_channels=3):
        super().__init__()
        self.initial = nn.Sequential(
            PixelNorm(),
            nn.ConvTranspose2d(z_dim, in_channels, 4, 1, 0),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, 3, 1, 1),
            nn.LeakyReLU(0.2), PixelNorm())
        self.initial_rgb = WSConv2d(in_channels, img_channels, 1, 1, 0)
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList([self.initial_rgb])
        for i in range(len(PROG_FACTORS) - 1):
            cin = max(1, int(in_channels * PROG_FACTORS[i]))
            cout = max(1, int(in_channels * PROG_FACTORS[i + 1]))
            self.prog_blocks.append(ProgConvBlock(cin, cout))
            self.rgb_layers.append(WSConv2d(cout, img_channels, 1, 1, 0))

    def forward(self, z, alpha, steps):
        out = self.initial(z.view(z.size(0), -1, 1, 1))
        if steps == 0:
            return self.initial_rgb(out)
        upscaled = out
        for step in range(steps):
            upscaled = F.interpolate(out, scale_factor=2, mode="nearest")
            out = self.prog_blocks[step](upscaled)
        final_up = self.rgb_layers[steps - 1](upscaled)
        final_out = self.rgb_layers[steps](out)
        return torch.tanh(alpha * final_out + (1 - alpha) * final_up)


class ProGANDiscriminator(nn.Module):
    def __init__(self, in_channels=64, img_channels=3):
        super().__init__()
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList()
        for i in range(len(PROG_FACTORS) - 1, 0, -1):
            cin = max(1, int(in_channels * PROG_FACTORS[i]))
            cout = max(1, int(in_channels * PROG_FACTORS[i - 1]))
            self.prog_blocks.append(ProgConvBlock(cin, cout,
                                                  use_pn=False))
            self.rgb_layers.append(WSConv2d(img_channels, cin, 1, 1, 0))
        self.initial_rgb = WSConv2d(img_channels, in_channels, 1, 1, 0)
        self.rgb_layers.append(self.initial_rgb)
        self.avg_pool = nn.AvgPool2d(2, 2)
        self.final_block = nn.Sequential(
            WSConv2d(in_channels + 1, in_channels, 3, 1, 1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, 4, 1, 0),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, 1, 1, 1, 0))

    def minibatch_std(self, x):
        stat = torch.std(x, dim=0).mean().repeat(x.size(0), 1, x.size(2),
                                                 x.size(3))
        return torch.cat([x, stat], dim=1)

    def forward(self, x, alpha, steps):
        cur = len(self.prog_blocks) - steps
        out = F.leaky_relu(self.rgb_layers[cur](x), 0.2)
        if steps == 0:
            out = self.minibatch_std(out)
            return self.final_block(out).view(out.size(0), -1)
        downscaled = F.leaky_relu(
            self.rgb_layers[cur + 1](self.avg_pool(x)), 0.2)
        out = self.avg_pool(self.prog_blocks[cur](out))
        out = alpha * out + (1 - alpha) * downscaled
        for step in range(cur + 1, len(self.prog_blocks)):
            out = self.avg_pool(self.prog_blocks[step](out))
        out = self.minibatch_std(out)
        return self.final_block(out).view(out.size(0), -1)


class InjectNoise(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x):
        noise = torch.randn(x.size(0), 1, x.size(2), x.size(3),
                            device=x.device)
        return x + self.weight * noise


class AdaIN(nn.Module):
    def __init__(self, ch, w_dim):
        super().__init__()
        self.norm = INorm2d(ch, affine=False)
        self.scale = WSLinear(w_dim, ch)
        self.bias = WSLinear(w_dim, ch)

    def forward(self, x, w):
        x = self.norm(x)
        return self.scale(w).unsqueeze(2).unsqueeze(3) * x + \
            self.bias(w).unsqueeze(2).unsqueeze(3)


class StyleGenBlock(nn.Module):
    def __init__(self, cin, cout, w_dim):
        super().__init__()
        self.conv1 = WSConv2d(cin, cout)
        self.conv2 = WSConv2d(cout, cout)
        self.n1 = InjectNoise(cout)
        self.n2 = InjectNoise(cout)
        self.a1 = AdaIN(cout, w_dim)
        self.a2 = AdaIN(cout, w_dim)

    def forward(self, x, w):
        x = self.a1(F.leaky_relu(self.n1(self.conv1(x)), 0.2), w)
        x = self.a2(F.leaky_relu(self.n2(self.conv2(x)), 0.2), w)
        return x


class StyleGANGenerator(nn.Module):
    def __init__(self, z_dim=100, w_dim=128, in_channels=64,
                 img_channels=3):
        super().__init__()
        self.mapping = nn.Sequential(
            PixelNorm(), WSLinear(z_dim, w_dim), nn.ReLU(),
            WSLinear(w_dim, w_dim), nn.ReLU(),
            WSLinear(w_dim, w_dim), nn.ReLU(),
            WSLinear(w_dim, w_dim))
        self.constant = nn.Parameter(torch.ones(1, in_channels, 4, 4))
        self.a1 = AdaIN(in_channels, w_dim)
        self.a2 = AdaIN(in_channels, w_dim)
        self.n1 = InjectNoise(in_channels)
        self.n2 = InjectNoise(in_channels)
        self.conv = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
        self.initial_rgb = WSConv2d(in_channels, img_channels, 1, 1, 0)
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList([self.initial_rgb])
        for i in range(len(PROG_FACTORS) - 1):
            cin = max(1, int(in_channels * PROG_FACTORS[i]))
            cout = max(1, int(in_channels * PROG_FACTORS[i + 1]))
            self.prog_blocks.append(StyleGenBlock(cin, cout, w_dim))
            self.rgb_layers.append(WSConv2d(cout, img_channels, 1, 1, 0))

    def forward(self, z, alpha, steps):
        w = self.mapping(z.view(z.size(0), -1))
        x = self.a1(self.n1(self.constant.expand(z.size(0), -1, -1, -1)), w)
        x = self.a2(F.leaky_relu(self.n2(self.conv(x)), 0.2), w)
        if steps == 0:
            return self.initial_rgb(x)
        upscaled = x
        out = x
        for step in range(steps):
            upscaled = F.interpolate(out, scale_factor=2, mode="bilinear",
                                     align_corners=False)
            out = self.prog_blocks[step](upscaled, w)
        final_up = self.rgb_layers[steps - 1](upscaled)
        final_out = self.rgb_layers[steps](out)
        return torch.tanh(alpha * final_out + (1 - alpha) * final_up)


# ---------------------------------------------------------------------------
# 算法元数据
# ---------------------------------------------------------------------------
ALGORITHMS = {
    "gan": {
        "label": "FC-GAN（入门）", "family": "adv_fc",
        "kind": "unconditional",
        "desc": "全连接生成器/判别器，MNIST 入门首选",
        "defaults": {"latent_dim": 100, "img_size": 28, "channels": 1,
                     "lr": 2e-4, "batch_size": 64}},
    "dcgan": {
        "label": "DCGAN", "family": "adv_conv", "kind": "unconditional",
        "desc": "转置卷积生成 + 卷积判别，适配 32/64/128 彩色图像",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "lr": 2e-4, "batch_size": 64}},
    "wgangp": {
        "label": "WGAN-GP", "family": "wgangp", "kind": "unconditional",
        "desc": "Wasserstein GAN + 梯度惩罚，训练更稳定",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "lr": 1e-4, "batch_size": 64, "n_critic": 5,
                     "lambda_gp": 10.0}},
    "cgan_fc": {
        "label": "CGAN-FC（条件·全连接）", "family": "cgan_fc",
        "kind": "conditional",
        "desc": "噪声 + 类别标签 → 指定类别图像（MNIST/CIFAR）",
        "defaults": {"latent_dim": 100, "img_size": 28, "channels": 1,
                     "num_classes": 10, "lr": 2e-4, "batch_size": 64}},
    "cgan_cnn": {
        "label": "CGAN-CNN（条件·卷积）", "family": "cgan_cnn",
        "kind": "conditional",
        "desc": "卷积条件 GAN，支持 32/64 分辨率",
        "defaults": {"latent_dim": 100, "img_size": 32, "channels": 1,
                     "num_classes": 10, "lr": 2e-4, "batch_size": 64,
                     "ngf": 64}},
    "aae": {
        "label": "AAE（对抗自编码器）", "family": "aae",
        "kind": "autoencoder",
        "desc": "编码器/解码器 + 潜在空间判别器，先重构再对抗",
        "defaults": {"latent_dim": 32, "img_size": 28, "channels": 1,
                     "lr": 2e-4, "batch_size": 128}},
    "vae": {
        "label": "VAE（变分自编码器）", "family": "vae",
        "kind": "autoencoder",
        "desc": "重参数化潜在变量，重构损失 + KL 散度",
        "defaults": {"latent_dim": 32, "img_size": 28, "channels": 1,
                     "lr": 1e-3, "batch_size": 128, "kl_weight": 1.0}},
    "ae": {
        "label": "AutoEncoder", "family": "ae", "kind": "autoencoder",
        "desc": "最基础的自编码重构基线",
        "defaults": {"latent_dim": 64, "img_size": 28, "channels": 1,
                     "lr": 1e-3, "batch_size": 128}},
    "dae": {
        "label": "Denoising AE", "family": "ae", "kind": "autoencoder",
        "variant": "dae",
        "desc": "输入加噪、目标干净图像，学习去噪重构",
        "defaults": {"latent_dim": 64, "img_size": 28, "channels": 1,
                     "lr": 1e-3, "batch_size": 128, "noise_std": 0.3}},
    "dropout_ae": {
        "label": "Dropout AE", "family": "ae", "kind": "autoencoder",
        "variant": "dropout",
        "desc": "编码器加入 Dropout，提升特征鲁棒性",
        "defaults": {"latent_dim": 64, "img_size": 28, "channels": 1,
                     "lr": 1e-3, "batch_size": 128, "dropout": 0.2}},
    "pix2pix": {
        "label": "Pix2Pix（成对图像翻译）", "family": "pix2pix",
        "kind": "img2img",
        "desc": "U-Net + PatchGAN，输入/目标成对（左右拼接或 A/B 目录）",
        "defaults": {"img_size": 128, "channels": 3, "lr": 2e-4,
                     "batch_size": 16, "ngf": 64, "l1_weight": 100.0}},
    "srgan": {
        "label": "SRGAN（超分辨率）", "family": "srgan",
        "kind": "superres",
        "desc": "SRResNet 生成器 + 对抗/内容损失，2x/4x 超分",
        "defaults": {"img_size": 96, "channels": 3, "lr": 1e-4,
                     "batch_size": 16, "ngf": 64, "n_blocks": 8,
                     "scale": 4, "content_weight": 1.0,
                     "adv_weight": 1e-3, "perceptual_weight": 0.006}},
    "cyclegan": {
        "label": "CycleGAN（无配对翻译）", "family": "cyclegan",
        "kind": "img2img",
        "desc": "双生成器 + 双判别器，A/B 无配对域转换",
        "defaults": {"img_size": 128, "channels": 3, "lr": 2e-4,
                     "batch_size": 1, "ngf": 64, "n_res": 6,
                     "lambda_cycle": 10.0, "lambda_identity": 5.0}},
    "progan": {
        "label": "ProGAN（渐进式增长）", "family": "progan",
        "kind": "unconditional",
        "desc": "从 4×4 逐层增长到目标分辨率，WGAN-GP 训练",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "lr": 1e-3, "batch_size": 32, "n_critic": 1,
                     "lambda_gp": 10.0, "prog_channels": 64,
                     "progressive": True}},
    "stylegan": {
        "label": "StyleGAN（风格式生成）", "family": "stylegan",
        "kind": "unconditional",
        "desc": "映射网络 + AdaIN 风格注入 + 渐进式合成",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "lr": 1e-3, "batch_size": 32, "n_critic": 1,
                     "lambda_gp": 10.0, "prog_channels": 64,
                     "w_dim": 128, "progressive": True}},
    "wgan_div": {
        "label": "WGAN-div（梯度散度约束）", "family": "wgan_div",
        "kind": "unconditional",
        "desc": "Wasserstein GAN + W-div 梯度惩罚，全连接生成器，训练稳定",
        "defaults": {"latent_dim": 100, "img_size": 28, "channels": 1,
                     "lr": 2e-4, "batch_size": 64, "n_critic": 5,
                     "lambda_gp": 10.0}},
    "softmax_gan": {
        "label": "Softmax GAN（softmax 判别）", "family": "softmax_gan",
        "kind": "unconditional",
        "desc": "用 softmax 配分函数替代对抗损失的 GAN，全连接结构",
        "defaults": {"latent_dim": 100, "img_size": 28, "channels": 1,
                     "lr": 2e-4, "batch_size": 64}},
    "cogan": {
        "label": "CoGAN（双域耦合生成）", "family": "cogan", "kind": "cogan",
        "desc": "共享噪声生成两个域的耦合图像，两侧判别器协同训练",
        "defaults": {"latent_dim": 100, "img_size": 32, "channels": 3,
                     "lr": 2e-4, "batch_size": 32}},
    "dualgan": {
        "label": "DualGAN（双生成器无配对翻译）", "family": "dualgan",
        "kind": "img2img",
        "desc": "双 U-Net 生成器 + WGAN-GP + 循环一致性，支持成对/双域数据",
        "defaults": {"latent_dim": 100, "img_size": 128, "channels": 3,
                     "lr": 2e-4, "batch_size": 8, "n_critic": 5,
                     "lambda_gp": 10.0, "lambda_cycle": 10.0}},
    "discogan": {
        "label": "DiscoGAN（双向发现式翻译）", "family": "discogan",
        "kind": "img2img",
        "desc": "双生成器/双判别器 + 循环与像素一致性，支持成对或双域数据",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "lr": 2e-4, "batch_size": 8, "lambda_cycle": 10.0}},
    "stargan": {
        "label": "StarGAN（多域属性迁移）", "family": "stargan",
        "kind": "multidomain",
        "desc": "单生成器多域属性迁移，支持类别标签数据集（MNIST/CIFAR/文件夹）",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "num_classes": 10, "n_res": 6, "lr": 1e-4,
                     "batch_size": 8, "n_critic": 5, "lambda_gp": 10.0}},
    "starganv2": {
        "label": "StarGANv2（风格多样多域迁移）", "family": "starganv2",
        "kind": "multidomain",
        "desc": "映射网络 + AdaIN 风格注入，多域图像翻译并支持风格多样性",
        "defaults": {"latent_dim": 16, "img_size": 64, "channels": 3,
                     "num_classes": 10, "style_dim": 64, "lr": 1e-4,
                     "batch_size": 8}},
    "attngan": {
        "label": "AttnGAN（词注意力文生图）", "family": "text_attn",
        "kind": "text2img", "variant": "attn",
        "desc": "Bi-GRU 文本编码 + 词级注意力多阶段生成器，文本→图像",
        "defaults": {"latent_dim": 100, "img_size": 128, "channels": 3,
                     "sent_dim": 256, "ngf": 64, "lr": 2e-4,
                     "batch_size": 8, "lambda_match": 1.0}},
    "mirrorgan": {
        "label": "MirrorGAN（文本镜像重建）", "family": "text_attn",
        "kind": "text2img", "variant": "mirror",
        "desc": "AttnGAN 生成 + 文本-图像语义重建约束",
        "defaults": {"latent_dim": 100, "img_size": 128, "channels": 3,
                     "sent_dim": 256, "ngf": 64, "lr": 2e-4,
                     "batch_size": 8, "lambda_match": 1.0}},
    "hdgan": {
        "label": "HDGAN（高分辨率文生图）", "family": "text_attn",
        "kind": "text2img", "variant": "hd",
        "desc": "多阶段高分辨率文本条件生成（64→128→256）",
        "defaults": {"latent_dim": 100, "img_size": 128, "channels": 3,
                     "sent_dim": 256, "ngf": 64, "lr": 1e-4,
                     "batch_size": 8, "lambda_match": 1.0}},
    "stackgan": {
        "label": "StackGAN（两阶段堆叠生成）", "family": "text_stack",
        "kind": "text2img", "variant": "stack",
        "desc": "句子级条件两阶段堆叠生成器，文本→图像",
        "defaults": {"latent_dim": 100, "img_size": 128, "channels": 3,
                     "sent_dim": 256, "ngf": 64, "lr": 2e-4,
                     "batch_size": 8, "lambda_match": 1.0}},
    "stackgan_v2": {
        "label": "StackGAN-v2（多阶段堆叠）", "family": "text_stack",
        "kind": "text2img", "variant": "stack_v2",
        "desc": "多阶段堆叠生成（64→128→256），句子条件",
        "defaults": {"latent_dim": 100, "img_size": 128, "channels": 3,
                     "sent_dim": 256, "ngf": 64, "lr": 1e-4,
                     "batch_size": 8, "lambda_match": 1.0}},
    "dfgan": {
        "label": "DF-GAN（仿射调制文生图）", "family": "text_df",
        "kind": "text2img",
        "desc": "文本仿射调制的 DF-Block 生成器 + 文本投影判别器",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "sent_dim": 256, "ngf": 64, "lr": 2e-4,
                     "batch_size": 8, "lambda_match": 1.0}},
    "galip": {
        "label": "GALIP（文本→风格映射）", "family": "text_style",
        "kind": "text2img", "flavor": "galip",
        "desc": "文本映射为风格向量 + AdaIN 解码生成图像",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "sent_dim": 256, "style_dim": 128, "ngf": 64,
                     "lr": 2e-4, "batch_size": 8, "lambda_match": 1.0}},
    "ratlip": {
        "label": "RATLIP（风格注意力文生图）", "family": "text_style",
        "kind": "text2img", "flavor": "ratlip",
        "desc": "文本风格映射 + 通道注意力 AdaIN 生成器",
        "defaults": {"latent_dim": 100, "img_size": 64, "channels": 3,
                     "sent_dim": 256, "style_dim": 128, "ngf": 64,
                     "lr": 2e-4, "batch_size": 8, "lambda_match": 1.0}},
    "ddpm": {
        "label": "DDPM（去噪扩散概率模型）", "family": "diffusion",
        "kind": "diffusion", "variant": "ddpm",
        "desc": "线性噪声调度 + 时间条件 UNet + DDPM/DDIM 采样",
        "defaults": {"img_size": 64, "channels": 3, "ngf": 64,
                     "time_dim": 128, "T": 1000, "schedule": "linear",
                     "sample_steps": 200, "eta": 1.0, "lr": 2e-4,
                     "batch_size": 16}},
    "ddim": {
        "label": "DDIM（确定性快速采样）", "family": "diffusion",
        "kind": "diffusion", "variant": "ddim",
        "desc": "DDPM 训练 + DDIM 非马尔可夫确定性采样",
        "defaults": {"img_size": 64, "channels": 3, "ngf": 64,
                     "time_dim": 128, "T": 1000, "schedule": "linear",
                     "sample_steps": 50, "eta": 0.0, "lr": 2e-4,
                     "batch_size": 16}},
    "adm": {
        "label": "Improved Diffusion（ADM）", "family": "diffusion",
        "kind": "diffusion", "variant": "adm",
        "desc": "余弦调度 + 注意力 UNet（improved-diffusion 结构）",
        "defaults": {"img_size": 64, "channels": 3, "ngf": 64,
                     "time_dim": 128, "T": 1000, "schedule": "cosine",
                     "sample_steps": 100, "eta": 0.0, "lr": 1e-4,
                     "batch_size": 16}},
    "fastdpm": {
        "label": "FastDPM（少步采样）", "family": "diffusion",
        "kind": "diffusion", "variant": "fastdpm",
        "desc": "少步 DDIM/加速采样，快速生成与过程可视化",
        "defaults": {"img_size": 64, "channels": 3, "ngf": 64,
                     "time_dim": 128, "T": 1000, "schedule": "linear",
                     "sample_steps": 20, "eta": 0.0, "lr": 2e-4,
                     "batch_size": 16}},
    "ldm": {
        "label": "Latent Diffusion（潜空间扩散）", "family": "diffusion_latent",
        "kind": "diffusion", "variant": "ldm",
        "desc": "轻量 VAE 潜空间 + UNet 扩散，降低高分辨率训练成本",
        "defaults": {"img_size": 64, "channels": 3, "ngf": 64,
                     "time_dim": 128, "latent_ch": 4, "vae_base": 32,
                     "T": 1000, "schedule": "linear", "sample_steps": 100,
                     "eta": 0.0, "lr": 2e-4, "batch_size": 16,
                     "vae_weight": 1.0}},
    "stable_diffusion": {
        "label": "Stable Diffusion（文本条件 LDM）", "family": "diffusion_latent",
        "kind": "diffusion", "variant": "sd", "requires_text": True,
        "desc": "文本编码 + 潜空间扩散（Stable Diffusion 思路）",
        "defaults": {"img_size": 64, "channels": 3, "ngf": 64,
                     "time_dim": 128, "latent_ch": 4, "vae_base": 32,
                     "sent_dim": 256, "T": 1000, "schedule": "linear",
                     "sample_steps": 100, "eta": 0.0, "lr": 2e-4,
                     "batch_size": 8, "vae_weight": 1.0}},
    "sdxl": {
        "label": "SDXL（大容量文本条件 LDM）", "family": "diffusion_latent",
        "kind": "diffusion", "variant": "sdxl", "requires_text": True,
        "desc": "更大 UNet/文本条件潜空间扩散（SDXL 思路）",
        "defaults": {"img_size": 64, "channels": 3, "ngf": 96,
                     "time_dim": 192, "latent_ch": 4, "vae_base": 32,
                     "sent_dim": 256, "T": 1000, "schedule": "cosine",
                     "sample_steps": 100, "eta": 0.0, "lr": 1e-4,
                     "batch_size": 8, "vae_weight": 1.0}},
    "controlnet": {
        "label": "ControlNet（条件控制扩散）", "family": "diffusion_control",
        "kind": "diffusion", "variant": "controlnet",
        "desc": "边缘/线稿控制分支 + 零卷积注入 UNet",
        "defaults": {"img_size": 64, "channels": 3, "ngf": 64,
                     "time_dim": 128, "T": 1000, "schedule": "linear",
                     "sample_steps": 100, "eta": 0.0, "lr": 2e-4,
                     "batch_size": 16}},
}


def list_algorithms():
    return [{"name": k, **v} for k, v in ALGORITHMS.items()]


def algorithm_meta(name):
    return ALGORITHMS.get(str(name or "").lower())


def build_algorithm(name, cfg):
    """构建算法全部网络模块。cfg 可含 latent_dim/img_size/channels/..."""
    key = str(name or "").lower()
    meta = ALGORITHMS.get(key)
    if meta is None:
        raise KeyError(f"未知算法: {name}，可用: {list(ALGORITHMS)}")
    cfg = dict(cfg)
    dtype = lambda k, d: cfg.get(k, d)  # noqa: E731
    latent = int(dtype("latent_dim", 100))
    img = int(dtype("img_size", 28))
    ch = int(dtype("channels", 1))
    family = meta["family"]
    modules = {}
    extra = {}

    if family == "adv_fc":
        gen = FCGenerator(latent, img, ch)
        dis = FCDiscriminator(img, ch)
    elif family in ("adv_conv", "wgangp"):
        gen = DCGenerator(latent, img, ch, int(dtype("ngf", 64)))
        dis = DCDiscriminator(img, ch, int(dtype("ndf", 64)))
    elif family == "cgan_fc":
        nc = int(dtype("num_classes", 10))
        gen = ConditionalFCGenerator(latent, nc, img, ch)
        dis = ConditionalFCDiscriminator(nc, img, ch)
    elif family == "cgan_cnn":
        nc = int(dtype("num_classes", 10))
        gen = ConditionalCNNGenerator(latent, nc, img, ch,
                                      int(dtype("ngf", 64)))
        dis = ConditionalCNNDiscriminator(nc, img, ch,
                                          int(dtype("ndf", 64)))
    elif family in ("ae", "aae", "vae"):
        out_dim = ch * img * img
        dropout = float(dtype("dropout", 0.0)) if \
            meta.get("variant") == "dropout" else 0.0
        if family == "vae":
            enc = VAEEncoder(out_dim, latent)
            dec = MLPDecoder(latent, out_dim, img_size=img, channels=ch)
        else:
            enc = MLPEncoder(out_dim, latent, dropout=dropout)
            dec = MLPDecoder(latent, out_dim, img_size=img, channels=ch)
        gen = dec
        modules["enc"] = enc
        modules["dec"] = dec
        dis = LatentDiscriminator(latent) if family == "aae" else None
    elif family == "pix2pix":
        gen = UNetGenerator(ch, ch, int(dtype("ngf", 64)), img)
        dis = Pix2PixDiscriminator(ch, int(dtype("ndf", 64)), img)
    elif family == "srgan":
        gen = SRResNet(ch, int(dtype("ngf", 64)), int(dtype("n_blocks", 8)),
                       int(dtype("scale", 4)))
        dis = SRDiscriminator(ch)
    elif family == "cyclegan":
        nf = int(dtype("ngf", 64))
        n_res = int(dtype("n_res", 6))
        ndf = int(dtype("ndf", 64))
        gen = CycleGenerator(ch, nf, n_res)
        dis = CycleDiscriminator(ch, ndf, img_size=img)
        extra = {"gen_ba": CycleGenerator(ch, nf, n_res),
                 "dis_a": CycleDiscriminator(ch, ndf, img_size=img),
                 "dis_b": CycleDiscriminator(ch, ndf, img_size=img)}
    elif family in ("wgan_div", "softmax_gan"):
        gen = FCGenerator(latent, img, ch)
        dis = FCDiscriminator(img, ch)
    elif family in ("dualgan", "discogan"):
        nf = int(dtype("ngf", 64))
        ndf = int(dtype("ndf", 64))
        norm = "batch" if family == "discogan" else "instance"
        gen = TranslationUNetGenerator(ch, img, nf)
        dis = ExtraPatchDiscriminator(ch, ndf, norm=norm)
        extra = {"gen_ba": TranslationUNetGenerator(ch, img, nf),
                 "dis_a": ExtraPatchDiscriminator(ch, ndf, norm=norm),
                 "dis_b": ExtraPatchDiscriminator(ch, ndf, norm=norm)}
    elif family == "cogan":
        gen = CoupledGenerators(latent, img, ch)
        dis = CoupledDiscriminators(ch, img)
    elif family == "stargan":
        nc = int(dtype("num_classes", 10))
        gen = StarGANGenerator(ch, img, nc, int(dtype("n_res", 6)))
        dis = MultiDomainDiscriminator(ch, nc, int(dtype("ndf", 64)))
    elif family == "starganv2":
        nc = int(dtype("num_classes", 10))
        gen = StarGANv2Generator(ch, img, latent,
                                 int(dtype("style_dim", 64)), nc,
                                 int(dtype("ngf", 64)))
        dis = DomainDiscriminator(ch, nc, int(dtype("ndf", 64)))
    elif family in ("text_attn", "text_stack", "text_df", "text_style"):
        vocab = int(dtype("vocab_size", 5000))
        sent_dim = int(dtype("sent_dim", 256))
        ngf = int(dtype("ngf", 64))
        text = TextEncoder(vocab, int(dtype("text_emb_dim", 128)), sent_dim)
        if family == "text_attn":
            gen = TextAttentionGenerator(
                latent, sent_dim, ch, img, ngf, use_word_attention=True)
        elif family == "text_stack":
            gen = TextAttentionGenerator(
                latent, sent_dim, ch, img, ngf, use_word_attention=False)
        elif family == "text_df":
            gen = TextDFGenerator(latent, sent_dim, ch, img, ngf)
        else:
            gen = TextStyleGenerator(
                latent, sent_dim, ch, img, ngf,
                int(dtype("style_dim", 128)),
                shuffle_attn=meta.get("flavor") == "ratlip")
        dis = TextDiscriminator(ch, sent_dim, img, int(dtype("ndf", 64)))
        extra = {"text": text}
    elif family in ("diffusion", "diffusion_latent", "diffusion_control"):
        nc = int(dtype("num_classes", 0))
        ngf = int(dtype("ngf", 64))
        time_dim = int(dtype("time_dim", 128))
        variant = meta.get("variant", "ddpm")
        if family == "diffusion_latent":
            latent_ch = int(dtype("latent_ch", 4))
            lat = max(4, img // 8)
            vae = SmallVAE(ch, latent_ch, int(dtype("vae_base", 32)))
            text_dim = 0
            text = None
            if meta.get("requires_text"):
                text_dim = int(dtype("sent_dim", 256))
                text = TextEncoder(int(dtype("vocab_size", 5000)),
                                   int(dtype("text_emb_dim", 128)),
                                   text_dim)
            gen = DiffusionUNet(latent_ch, lat, base=ngf,
                                time_dim=time_dim, num_classes=nc,
                                text_dim=text_dim,
                                use_attention=variant in ("ldm", "sd", "sdxl"))
            extra = {"vae": vae}
            if text is not None:
                extra["text"] = text
        elif family == "diffusion_control":
            gen = DiffusionUNet(ch, img, base=ngf, time_dim=time_dim,
                                num_classes=nc, use_attention=True,
                                control=True)
        else:
            gen = DiffusionUNet(ch, img, base=ngf, time_dim=time_dim,
                                num_classes=nc,
                                use_attention=variant in ("adm", "fastdpm"))
        dis = None
    elif family == "progan":
        gen = ProGANGenerator(int(dtype("latent_dim", 100)),
                              int(dtype("prog_channels", 64)), ch)
        dis = ProGANDiscriminator(int(dtype("prog_channels", 64)), ch)
    elif family == "stylegan":
        gen = StyleGANGenerator(int(dtype("latent_dim", 100)),
                                int(dtype("w_dim", 128)),
                                int(dtype("prog_channels", 64)), ch)
        dis = ProGANDiscriminator(int(dtype("prog_channels", 64)), ch)
    else:
        raise KeyError(f"未实现的算法族: {family}")

    modules.update({"gen": gen, "dis": dis, **extra})
    config = {
        "name": key, "family": family, "kind": meta["kind"],
        "latent_dim": latent, "img_size": img, "channels": ch,
        "num_classes": int(dtype("num_classes", 10)),
        "ngf": int(dtype("ngf", 64)), "ndf": int(dtype("ndf", 64)),
        "n_blocks": int(dtype("n_blocks", 8)),
        "n_res": int(dtype("n_res", 6)),
        "scale": int(dtype("scale", 4)),
        "prog_channels": int(dtype("prog_channels", 64)),
        "w_dim": int(dtype("w_dim", 128)),
        "style_dim": int(dtype("style_dim", 64)),
        "sent_dim": int(dtype("sent_dim", 256)),
        "vocab_size": int(dtype("vocab_size", 5000)),
        "max_words": int(dtype("max_words", 32)),
        "time_dim": int(dtype("time_dim", 128)),
        "latent_ch": int(dtype("latent_ch", 4)),
        "T": int(dtype("T", 1000)),
        "schedule": str(dtype("schedule", "linear")),
        "sample_steps": int(dtype("sample_steps", 100)),
        "eta": float(dtype("eta", 0.0)),
    }
    return {"name": key, "family": family, "kind": meta["kind"],
            "gen": gen, "dis": dis, "enc": modules.get("enc"),
            "text": modules.get("text"),
            "modules": modules, "config": config, "spec": meta,
            "progressive": family in ("progan", "stylegan")}


def progressive_steps(img_size):
    return downsample_steps(img_size)
