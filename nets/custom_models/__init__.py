# -*- coding: utf-8 -*-
"""自定义 GAN 模型目录：服务启动时自动扫描并注册。

新建 .py 文件，使用 @register_custom_gan 注册工厂函数：

    from app.core.registry import register_custom_gan

    @register_custom_gan("my_gan", desc="我的 GAN")
    def build_my_gan(latent_dim=100, img_size=64, channels=3, **kwargs):
        return {"generator": ..., "discriminator": ...}

工厂函数返回 dict（generator / discriminator 两个 nn.Module），
生成器输出 [-1,1] 图像，判别器输出 [N,1] logits。
"""
