# -*- coding: utf-8 -*-
"""训练 / 测试配置校验：数据集与算法类型匹配、卷积尺寸、SR 倍率等"""
import math
from pathlib import Path

CONV_SIZES = {"adv_conv", "wgangp", "cgan_cnn", "pix2pix",
              "cyclegan", "progan", "stylegan", "dualgan", "discogan",
              "cogan", "starganv2"}
TEXT_FAMILIES = {"text_attn", "text_stack", "text_df", "text_style"}


def _power_of_two_size(img_size):
    size = int(img_size)
    if size < 8 or size % 4:
        return False
    ratio = size // 4
    return (ratio & (ratio - 1)) == 0


def validate_dataset_for_kind(kind, family, dataset):
    """数据集类型必须与算法族匹配，避免训练到一半才 shape mismatch"""
    dataset = str(dataset or "")
    if family == "cogan":
        if dataset not in ("paired", "cycle"):
            raise ValueError(
                f"CoGAN 需要 paired 或 cycle 数据（A/B 双域目录，或左右拼接成对图像），"
                f"当前 {dataset}")
        return
    if kind == "text2img":
        if dataset != "text2img":
            raise ValueError(
                f"文本生成图像需要 dataset=text2img（captions.csv + 图片），"
                f"当前 {dataset}")
        return
    if kind == "diffusion":
        if dataset in ("paired", "cycle", "sr"):
            raise ValueError(
                f"Diffusion 训练不支持 {dataset}；请使用内置数据、folder 或 "
                f"text2img 数据集")
        return
    if kind == "superres":
        if dataset != "sr":
            raise ValueError(
                f"超分辨率算法需要 dataset=sr（HR 或 HR/LR 目录），当前 {dataset}")
        return
    if kind == "img2img":
        if family == "pix2pix" and dataset != "paired":
            raise ValueError(
                f"Pix2Pix 需要 dataset=paired（左右拼接或 A/B 目录），当前 {dataset}")
        if family == "cyclegan" and dataset != "cycle":
            raise ValueError(
                f"CycleGAN 需要 dataset=cycle（A/B 双域目录），当前 {dataset}")
        if family in ("dualgan", "discogan") and dataset not in ("paired",
                                                                 "cycle"):
            raise ValueError(
                f"{family} 支持 paired / cycle（A/B 双域目录，或左右拼接成对图像），"
                f"当前 {dataset}")
        if family not in ("pix2pix", "cyclegan", "dualgan", "discogan"):
            raise ValueError("图像翻译算法只支持 paired/cycle 数据集")
        return
    if kind == "multidomain":
        if dataset in ("paired", "cycle", "sr"):
            raise ValueError(
                "多域迁移需要带类别标签的数据集（MNIST/CIFAR 等内置集，"
                "或含类别子目录 / labels.csv 的文件夹）")
        return
    if kind in ("autoencoder", "conditional", "unconditional") and \
            dataset in ("paired", "cycle", "sr"):
        raise ValueError(
            f"{kind} 算法不支持 dataset={dataset}（该数据为图像翻译/超分专用）")


def validate_dataset_for_model(model, dataset):
    from app.core.registry import get_algorithm_meta
    meta = get_algorithm_meta(model)
    validate_dataset_for_kind(meta["kind"], meta["family"], dataset)
    if meta.get("requires_text") and str(dataset) != "text2img":
        raise ValueError(
            f"{meta['label']} 需要文本-图像对数据集 text2img（captions.csv）")


def validate_model_config(model, img_size, scale=4, family=None):
    """分辨率 / SR 倍率等静态约束（img_size<=0 表示按数据集默认，跳过）"""
    from app.core.registry import get_algorithm_meta
    if not family:
        family = get_algorithm_meta(model)["family"]
    img_size = int(img_size or 0)
    if img_size <= 0:
        return
    if family in TEXT_FAMILIES:
        if img_size not in (64, 128, 256):
            raise ValueError(
                f"文本生成图像模型仅支持 64/128/256 分辨率，当前 {img_size}")
        return
    if family in ("diffusion", "diffusion_latent", "diffusion_control"):
        if img_size not in (32, 64, 128, 256):
            raise ValueError(
                f"Diffusion 模型仅支持 32/64/128/256 分辨率，当前 {img_size}")
        return
    if family in CONV_SIZES and not _power_of_two_size(img_size):
        raise ValueError(
            f"{family} 的图像尺寸必须为 4×2^n（如 32/64/128），当前 {img_size}")
    if family == "cyclegan" and img_size < 8:
        raise ValueError(f"CycleGAN 图像尺寸至少为 8，当前 {img_size}")
    if family in ("dualgan", "discogan") and img_size < 32:
        raise ValueError(
            f"{family} 的图像尺寸至少为 32（建议 64/128），当前 {img_size}")
    if family in ("cogan", "starganv2") and img_size < 16:
        raise ValueError(
            f"{family} 的图像尺寸至少为 16，当前 {img_size}")
    if family == "stargan" and img_size < 16:
        raise ValueError(f"StarGAN 的图像尺寸至少为 16，当前 {img_size}")
    if family in ("progan", "stylegan"):
        steps = int(round(math.log2(img_size / 4)))
        if steps > 8:
            raise ValueError(
                f"{family} 最大支持 1024×1024（当前 {img_size}）")
    if family == "srgan":
        scale = int(scale or 4)
        if scale not in (1, 2, 4, 8):
            raise ValueError(f"SRGAN 放大倍数只支持 1/2/4/8，当前 {scale}")
        if img_size % scale:
            raise ValueError(
                f"SRGAN 的 HR 尺寸需能被放大倍数 {scale} 整除，当前 {img_size}")
        if img_size < scale * 4:
            raise ValueError(
                f"SRGAN 的 HR 尺寸至少为 4×scale（当前 {img_size} < "
                f"{scale * 4}）")


def ensure_dataset_dir(path, required=True):
    """自定义数据集路径存在性检查"""
    if not path:
        if required:
            raise ValueError("该数据集类型需要提供目录")
        return
    if not Path(path).is_dir():
        raise ValueError(f"数据集目录不存在: {path}")
