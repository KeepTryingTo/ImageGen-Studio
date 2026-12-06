# -*- coding: utf-8 -*-
"""自定义 GAN 示例（复制并去掉 example_ 前缀后才会被扫描注册）。

    example_mlp_gan.py  →  my_gan.py  →  前端模型下拉出现「my_gan」
"""
from app.core.registry import register_custom_gan


@register_custom_gan("my_gan", desc="示例：三层全连接 GAN")
def build_my_gan(latent_dim=100, img_size=28, channels=1, **kwargs):
    import torch.nn as nn

    class G(nn.Module):
        def __init__(self):
            super().__init__()
            out = channels * img_size * img_size
            self.net = nn.Sequential(
                nn.Linear(latent_dim, 256), nn.ReLU(True),
                nn.Linear(256, 512), nn.ReLU(True),
                nn.Linear(512, out), nn.Tanh())

        def forward(self, z):
            return self.net(z).view(-1, channels, img_size, img_size)

    class D(nn.Module):
        def __init__(self):
            super().__init__()
            inp = channels * img_size * img_size
            self.net = nn.Sequential(
                nn.Linear(inp, 512), nn.LeakyReLU(0.2, True),
                nn.Linear(512, 256), nn.LeakyReLU(0.2, True),
                nn.Linear(256, 1))

        def forward(self, x):
            return self.net(x.view(x.size(0), -1))

    return {"generator": G(), "discriminator": D()}
