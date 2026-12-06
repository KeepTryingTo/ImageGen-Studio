# -*- coding: utf-8 -*-
"""Text-to-image GAN families adapted from PyTorch-DeepLearning-Visual-LLM/Text2Image.

Implementations are self-contained and train the text encoder from scratch:
  attngan / mirrorgan / hdgan   attention + multi-stage generator
  stackgan / stackgan_v2        stacked generator (sentence conditioning)
  dfgan                         affine DF-block generator
  galip / ratlip                text-to-style AdaIN generator
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextEncoder(nn.Module):
    """Bi-GRU word encoder + masked sentence embedding."""

    def __init__(self, vocab_size=5000, emb_dim=128, sent_dim=256,
                 dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(int(vocab_size), int(emb_dim),
                                  padding_idx=0)
        self.rnn = nn.GRU(int(emb_dim), int(sent_dim) // 2,
                          batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.word_proj = nn.Linear(int(sent_dim), int(sent_dim))
        self.sent_proj = nn.Sequential(
            nn.Linear(int(sent_dim), int(sent_dim)), nn.Tanh())

    def forward(self, tokens, lengths):
        tokens = tokens.long()
        lengths = lengths.long().clamp(min=1, max=tokens.size(1))
        emb = self.dropout(self.embed(tokens))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=tokens.size(1))
        words = self.word_proj(out)
        mask = (tokens > 0).float()
        sent = (words * mask.unsqueeze(-1)).sum(1)
        sent = sent / mask.sum(1, keepdim=True).clamp(min=1.0)
        return self.sent_proj(sent), words, mask


class _CaNet(nn.Module):
    def __init__(self, sent_dim, cond_dim):
        super().__init__()
        self.fc = nn.Linear(int(sent_dim), int(cond_dim) * 2)
        self.cond_dim = int(cond_dim)

    def forward(self, sent):
        mu, logvar = self.fc(sent).chunk(2, dim=1)
        std = torch.exp(0.5 * logvar.clamp(-10, 10))
        return mu + torch.randn_like(std) * std


class _ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, 1, 1), nn.BatchNorm2d(cout),
            nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, 1, 1), nn.BatchNorm2d(cout),
            nn.ReLU(True))
        self.short = (nn.Identity() if cin == cout else
                      nn.Conv2d(cin, cout, 1, 1, 0))

    def forward(self, x):
        return self.block(x) + self.short(x)


class _UpBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(cin, cout, 3, 1, 1), nn.BatchNorm2d(cout),
            nn.ReLU(True))

    def forward(self, x):
        return self.net(x)


class WordAttention(nn.Module):
    def __init__(self, channels, word_dim):
        super().__init__()
        self.query = nn.Conv2d(channels, int(word_dim), 1)
        self.out = nn.Conv2d(int(word_dim), channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, feat, words, mask):
        q = self.query(feat).flatten(2).transpose(1, 2)
        scores = torch.bmm(q, words.transpose(1, 2))
        scores = scores / math.sqrt(max(1, q.size(-1)))
        if mask is not None:
            scores = scores.masked_fill(mask[:, None, :] <= 0, -1e4)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.bmm(attn, words).transpose(1, 2)
        ctx = self.out(ctx.view(ctx.size(0), ctx.size(1), feat.size(2),
                                feat.size(3)))
        return feat + self.gamma * ctx


class TextAttentionGenerator(nn.Module):
    """AttnGAN / StackGAN / HDGAN / MirrorGAN generator (64→128→256)."""

    def __init__(self, latent_dim=100, sent_dim=256, channels=3,
                 img_size=128, base=64, use_word_attention=True):
        super().__init__()
        sizes = [64]
        if int(img_size) >= 128:
            sizes.append(128)
        if int(img_size) >= 256:
            sizes.append(256)
        self.sizes = sizes
        self.use_word_attention = bool(use_word_attention)
        ch = int(base) * 8
        self.ca = _CaNet(sent_dim, latent_dim)
        self.fc = nn.Linear(int(latent_dim) * 2, ch * 4 * 4)
        self.stage0 = nn.Sequential(*[_UpBlock(ch, ch) for _ in range(4)])
        self.to_rgb = nn.ModuleList([nn.Conv2d(ch, int(channels), 3, 1, 1)])
        self.stages = nn.ModuleList()
        self.attn = nn.ModuleList()
        for _ in sizes[1:]:
            self.stages.append(nn.Sequential(_UpBlock(ch, ch),
                                             _ResBlock(ch, ch)))
            self.attn.append(WordAttention(ch, sent_dim)
                             if use_word_attention else None)
            self.to_rgb.append(nn.Conv2d(ch, int(channels), 3, 1, 1))

    def forward(self, z, sent, words=None, mask=None, return_all=False):
        c = self.ca(sent)
        h = self.fc(torch.cat([z, c], dim=1)).view(-1, self.fc.out_features //
                                                   (4 * 4), 4, 4)
        h = self.stage0(h)
        imgs = [torch.tanh(self.to_rgb[0](h))]
        for stage, attn, rgb in zip(self.stages, self.attn, self.to_rgb[1:]):
            h = stage(h)
            if attn is not None and words is not None:
                h = attn(h, words, mask)
            imgs.append(torch.tanh(rgb(h)))
        return imgs if return_all else imgs[-1]


class _DFBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(cin, cout, 3, 1, 1)
        self.norm = nn.BatchNorm2d(cout)
        self.affine = nn.Linear(int(cond_dim), cout * 2)
        self.act = nn.ReLU(True)

    def forward(self, x, cond):
        x = self.norm(self.conv(self.up(x)))
        gamma, beta = self.affine(cond).chunk(2, dim=1)
        x = x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return self.act(x)


class TextDFGenerator(nn.Module):
    """DF-GAN style generator with text affine modulation."""

    def __init__(self, latent_dim=100, sent_dim=256, channels=3,
                 img_size=64, base=64):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(int(sent_dim), int(sent_dim)),
                                  nn.ReLU(True))
        ch = int(base) * 8
        self.fc = nn.Linear(int(latent_dim) + int(sent_dim), ch * 4 * 4)
        n = max(0, int(round(math.log2(int(img_size) / 4))))
        self.blocks = nn.ModuleList()
        self.to_rgb = nn.ModuleList()
        cur = ch
        for _ in range(n):
            out = max(int(base), cur // 2)
            self.blocks.append(_DFBlock(cur, out, sent_dim))
            self.to_rgb.append(nn.Conv2d(out, int(channels), 3, 1, 1))
            cur = out

    def forward(self, z, sent, words=None, mask=None, return_all=False):
        cond = self.cond(sent)
        h = self.fc(torch.cat([z, cond], dim=1)).view(
            -1, self.fc.out_features // 16, 4, 4)
        imgs = []
        for block, rgb in zip(self.blocks, self.to_rgb):
            h = block(h, cond)
            imgs.append(torch.tanh(rgb(h)))
        if not imgs:
            img = torch.tanh(nn.functional.interpolate(
                h, size=(self.fc.out_features and 4, 4)))
            return img
        return imgs if return_all else imgs[-1]


class _StyleBlock(nn.Module):
    def __init__(self, cin, cout, style_dim):
        super().__init__()
        self.norm1 = nn.InstanceNorm2d(cin, affine=False)
        self.norm2 = nn.InstanceNorm2d(cout, affine=False)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.fc1 = nn.Linear(style_dim, cin * 2)
        self.fc2 = nn.Linear(style_dim, cout * 2)
        self.short = (nn.Conv2d(cin, cout, 1, 1, 0) if cin != cout
                      else nn.Identity())

    def _adain(self, x, fc, s):
        g, b = fc(s).chunk(2, dim=1)
        return x * (1 + g[:, :, None, None]) + b[:, :, None, None]

    def forward(self, x, s):
        h = F.interpolate(x, scale_factor=2, mode="nearest")
        h = F.leaky_relu(self._adain(self.norm1(h), self.fc1, s), 0.2)
        h = self.conv1(h)
        h = F.leaky_relu(self._adain(self.norm2(h), self.fc2, s), 0.2)
        h = self.conv2(h)
        short = F.interpolate(self.short(x), scale_factor=2, mode="nearest")
        return (h + short) / math.sqrt(2)


class _ShuffleAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(ch, ch // 4), nn.ReLU(True),
                                nn.Linear(ch // 4, ch), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean((2, 3)))[:, :, None, None]


class TextStyleGenerator(nn.Module):
    """GALIP / RATLIP style: text -> style vector + AdaIN decoder."""

    def __init__(self, latent_dim=100, sent_dim=256, channels=3,
                 img_size=128, base=64, style_dim=128, shuffle_attn=False):
        super().__init__()
        self.fc = nn.Linear(int(latent_dim), int(base) * 4 * 4)
        self.style = nn.Sequential(
            nn.Linear(int(sent_dim), int(style_dim)), nn.ReLU(True),
            nn.Linear(int(style_dim), int(style_dim)))
        n = max(1, int(round(math.log2(int(img_size) / 4))))
        self.blocks = nn.ModuleList()
        self.attn = nn.ModuleList()
        cur = int(base)
        for _ in range(n):
            self.blocks.append(_StyleBlock(cur, cur, int(style_dim)))
            self.attn.append(_ShuffleAttention(cur) if shuffle_attn else None)
        self.to_rgb = nn.Sequential(
            nn.InstanceNorm2d(cur, affine=True), nn.ReLU(True),
            nn.Conv2d(cur, int(channels), 3, 1, 1))

    def forward(self, z, sent, words=None, mask=None, return_all=False):
        s = self.style(sent)
        h = self.fc(z).view(-1, self.fc.out_features // 16, 4, 4)
        for block, attn in zip(self.blocks, self.attn):
            h = block(h, s)
            if attn is not None:
                h = attn(h)
        return torch.tanh(self.to_rgb(h))


class TextDiscriminator(nn.Module):
    """PatchGAN discriminator with text projection + image embedding."""

    def __init__(self, channels=3, sent_dim=256, img_size=128, base=64,
                 blocks=4):
        super().__init__()
        b = int(base)
        layers, cin = [], int(channels)
        for i in range(max(1, int(blocks))):
            cout = min(b * (2 ** i), b * 8)
            layers += [nn.Conv2d(cin, cout, 4, 2, 1),
                       nn.LeakyReLU(0.2, inplace=True)]
            if i > 0:
                layers.insert(len(layers) - 1, nn.BatchNorm2d(cout))
            cin = cout
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(int(sent_dim), cin)
        self.adv = nn.Conv2d(cin, 1, 3, 1, 1)
        self.img_proj = nn.Linear(cin, int(sent_dim))

    def forward(self, x, sent):
        feat = self.net(x)
        h = feat.mean(dim=(2, 3))
        cond = self.proj(sent).view(-1, self.proj.out_features, 1, 1)
        adv = self.adv(feat + cond)
        emb = F.normalize(self.img_proj(h), dim=1)
        return adv, emb
