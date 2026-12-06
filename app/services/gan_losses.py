# -*- coding: utf-8 -*-
"""内置对抗损失（判别器 / 生成器损失成对提供）

约定：判别器输出 logits（无 Sigmoid）。
- bce      : 二元交叉熵（BCEWithLogitsLoss，最常用）
- lsgan    : 最小二乘 GAN（MSE，训练更平滑）
- hinge    : 合页损失（SVM 风格，边界更稳）
自定义损失见 nets/custom_losses.py（@register_custom_loss）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss:
    label = "BCE（二元交叉熵）"

    def __init__(self, **kwargs):
        self.fn = nn.BCEWithLogitsLoss()

    def d_loss(self, real_logits, fake_logits):
        real_t = torch.ones_like(real_logits)
        fake_t = torch.zeros_like(fake_logits)
        return self.fn(real_logits, real_t) + self.fn(fake_logits, fake_t)

    def g_loss(self, fake_logits):
        return self.fn(fake_logits, torch.ones_like(fake_logits))


class LSGANLoss:
    label = "LSGAN（最小二乘）"

    def __init__(self, **kwargs):
        self.fn = nn.MSELoss()

    def d_loss(self, real_logits, fake_logits):
        return (self.fn(real_logits, torch.ones_like(real_logits))
                + self.fn(fake_logits, torch.zeros_like(fake_logits))) * 0.5

    def g_loss(self, fake_logits):
        return 0.5 * self.fn(fake_logits, torch.ones_like(fake_logits))


class HingeLoss:
    label = "Hinge（合页对抗损失）"

    def __init__(self, **kwargs):
        pass

    def d_loss(self, real_logits, fake_logits):
        return (F.relu(1.0 - real_logits).mean()
                + F.relu(1.0 + fake_logits).mean())

    def g_loss(self, fake_logits):
        return -fake_logits.mean()


class WGANLoss:
    label = "WGAN / WGAN-GP（训练器内计算梯度惩罚）"

    def __init__(self, **kwargs):
        pass

    def d_loss(self, real_logits, fake_logits):
        return fake_logits.mean() - real_logits.mean()

    def g_loss(self, fake_logits):
        return -fake_logits.mean()


BUILTIN_LOSSES = {
    "bce": {"label": BCELoss.label, "factory": lambda **kw: BCELoss(**kw)},
    "lsgan": {"label": LSGANLoss.label,
              "factory": lambda **kw: LSGANLoss(**kw)},
    "hinge": {"label": HingeLoss.label,
              "factory": lambda **kw: HingeLoss(**kw)},
    "wgan_gp": {"label": WGANLoss.label,
                "factory": lambda **kw: WGANLoss(**kw)},
}


def list_losses():
    """内置 + 自定义损失清单（前端下拉）"""
    from app.core.registry import LOSS_REGISTRY
    out = [{"name": k, "label": v["label"], "custom": False}
           for k, v in BUILTIN_LOSSES.items()]
    out += [{"name": f"custom:{k}", "label": f"{k}（自定义）", "custom": True}
            for k in LOSS_REGISTRY]
    return out


def build_gan_loss(name, **kwargs):
    """构建对抗损失对象（需实现 d_loss / g_loss）"""
    key = str(name or "bce")
    if key.startswith("custom:"):
        from app.core.registry import get_custom_loss
        loss = get_custom_loss(key, **kwargs)
    else:
        meta = BUILTIN_LOSSES.get(key)
        if meta is None:
            raise KeyError(f"未知损失: {key}，可用: {list(BUILTIN_LOSSES)}")
        loss = meta["factory"](**kwargs)
    if not hasattr(loss, "d_loss") or not hasattr(loss, "g_loss"):
        raise TypeError(
            f"损失 {key} 必须提供 d_loss(real_logits, fake_logits) "
            f"与 g_loss(fake_logits) 方法")
    return loss
