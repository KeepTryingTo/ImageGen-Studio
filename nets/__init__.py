# -*- coding: utf-8 -*-
"""nets 包：GAN 生成器 / 判别器模型定义与自定义组件

- gan_models.py       内置 FC-GAN（全连接，MNIST 入门）与 DCGAN（卷积）
- custom_models/      自定义 GAN（服务启动时自动扫描注册）
- custom_losses.py    自定义对抗损失（@register_custom_loss）
- custom_optimizers.py 自定义优化器（@register_custom_optimizer）
"""
