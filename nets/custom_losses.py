# -*- coding: utf-8 -*-
"""自定义对抗损失示例：前端损失下拉中 custom: 开头的即来自此处。

契约：factory(**kwargs) -> 对象，提供
    d_loss(real_logits, fake_logits) -> 标量
    g_loss(fake_logits) -> 标量
判别器输出 logits（无 Sigmoid）。
"""
from app.core.registry import register_custom_loss


@register_custom_loss("smooth_bce",
                      desc="带标签平滑的 BCE（真实标签 0.9，缓解判别器过强）")
def smooth_bce_factory(real_label=0.9, **kw):
    import torch
    import torch.nn as nn

    class SmoothBCE:
        def __init__(self):
            self.fn = nn.BCEWithLogitsLoss()
            self.real_label = float(real_label)

        def d_loss(self, real_logits, fake_logits):
            return (self.fn(real_logits,
                            torch.full_like(real_logits, self.real_label))
                    + self.fn(fake_logits, torch.zeros_like(fake_logits)))

        def g_loss(self, fake_logits):
            return self.fn(fake_logits, torch.ones_like(fake_logits))

    return SmoothBCE()


@register_custom_loss("wgan",
                      desc="Wasserstein 对抗损失（配合 weight clipping 简化实现）")
def wgan_factory(**kw):
    class WGAN:
        def d_loss(self, real_logits, fake_logits):
            return fake_logits.mean() - real_logits.mean()

        def g_loss(self, fake_logits):
            return -fake_logits.mean()

    return WGAN()
