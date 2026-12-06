# -*- coding: utf-8 -*-
"""API 请求 / 响应模型"""
from typing import List, Optional

from pydantic import BaseModel, Field


class GanTrainParams(BaseModel):
    """训练请求参数（38 种算法共用，按算法族取用对应字段）"""
    task: str = Field("gan_image")
    model: str = Field("gan", description="算法名（见 /api/gan/options）")
    dataset: str = Field("mnist",
                         description="mnist / cifar10 / folder / paired / "
                                     "cycle / sr")
    dataset_path: Optional[str] = Field(None, description="数据集目录/上传名")
    dataset_path_b: Optional[str] = Field(None, description="CycleGAN B 域目录")
    run_name: Optional[str] = None
    device: str = "cpu"
    epochs: int = Field(20, ge=1, le=5000)
    batch_size: int = Field(64, ge=1)
    lr: float = Field(2e-4, gt=0)
    g_lr: float = Field(0.0, ge=0, description="生成器学习率；0=跟随 lr")
    d_lr: float = Field(0.0, ge=0, description="判别器学习率；0=跟随 lr")
    latent_dim: int = Field(100, ge=2, le=4096)
    img_size: int = Field(0, ge=0)
    channels: int = Field(0, ge=0, le=4)
    num_classes: int = Field(10, ge=2, le=1000)
    optimizer: str = "adam"
    momentum: float = Field(0.9, ge=0, le=1)
    weight_decay: float = Field(0.0, ge=0)
    scheduler: str = ""
    poly_power: float = Field(0.9, gt=0, le=2)
    loss: str = Field("bce", description="bce/lsgan/hinge/wgan_gp/custom:*")
    sample_every: int = Field(1, ge=1)
    num_samples: int = Field(16, ge=1, le=256)
    num_workers: int = Field(0, ge=0, le=16)
    seed: int = 42
    augment: bool = True
    # 网络容量
    ngf: int = Field(64, ge=4, le=512)
    ndf: int = Field(64, ge=4, le=512)
    n_blocks: int = Field(8, ge=1, le=32)
    n_res: int = Field(6, ge=1, le=16)
    prog_channels: int = Field(64, ge=4, le=512)
    w_dim: int = Field(128, ge=8, le=512)
    # 损失权重 / 算法专用
    n_critic: int = Field(5, ge=1, le=20)
    lambda_gp: float = Field(10.0, ge=0)
    l1_weight: float = Field(100.0, ge=0)
    lambda_cycle: float = Field(10.0, ge=0)
    lambda_identity: float = Field(5.0, ge=0)
    content_weight: float = Field(1.0, ge=0)
    adv_weight: float = Field(1e-3, ge=0)
    perceptual_weight: float = Field(0.006, ge=0)
    kl_weight: float = Field(1.0, ge=0)
    noise_std: float = Field(0.3, ge=0, le=2)
    dropout: float = Field(0.2, ge=0, le=0.9)
    scale: int = Field(4, ge=1, le=8, description="SRGAN 放大倍数")
    progressive: bool = Field(True, description="ProGAN/StyleGAN 渐进式训练")
    # 权重
    weight_path: Optional[str] = None
    resume_weight: Optional[str] = None
    resume: bool = False


class GenerateParams(BaseModel):
    """推理请求参数"""
    weight_path: str
    weight_path_b: Optional[str] = None
    mode: str = Field("auto",
                      description="auto/sample/reconstruct/translate/superres")
    n: int = Field(16, ge=1, le=256)
    seed: Optional[int] = None
    device: str = "cpu"
    grid_cols: int = Field(4, ge=1, le=32)
    truncation: float = Field(1.0, gt=0, le=3)
    labels: Optional[str] = Field(None, description="条件生成类别，如 0,1,2")
    text: Optional[str] = Field(None, description="文本生成图像的描述文本")
    which: str = Field("G_AB", description="CycleGAN 方向：G_AB / G_BA")
    image_b64: Optional[str] = Field(None, description="输入图片 base64")
    folder_path: Optional[str] = Field(None, description="服务器图片文件夹")
    max_files: int = Field(5, ge=1, le=5, description="文件夹最多处理前 5 张")
    save: bool = Field(False, description="是否保存可视化结果")
    output_dir: Optional[str] = Field(None, description="保存目录")
    model: Optional[str] = None
    latent_dim: int = Field(0, ge=0, le=4096)
    img_size: int = Field(0, ge=0)
    channels: int = Field(0, ge=0, le=4)


class TestParams(BaseModel):
    """测试模式参数"""
    weight_path: str
    weight_path_b: Optional[str] = None
    model: Optional[str] = None
    dataset: str = "mnist"
    dataset_path: Optional[str] = None
    dataset_path_b: Optional[str] = None
    n: int = Field(64, ge=1, le=1000)
    batch_size: int = Field(16, ge=1)
    device: str = "cpu"
    seed: int = 42
    metrics: List[str] = Field(default_factory=lambda: ["psnr", "ssim"])
    compute_fid: bool = False
    save: bool = Field(False, description="是否保存可视化结果")
    output_dir: Optional[str] = Field(None, description="保存目录")
    img_size: int = 0
    channels: int = 0
    scale: int = Field(4, ge=1, le=8)


class OnnxExportParams(BaseModel):
    weight_path: str
    weight_path_b: Optional[str] = None
    model: Optional[str] = None
    run_name: Optional[str] = None
    opset: int = Field(13, ge=9, le=19)
    dynamic_batch: bool = True
    imgsz: int = 0
    steps: int = Field(0, ge=0, le=9,
                       description="ProGAN/StyleGAN 导出的增长步数；0=按分辨率")
    which: str = Field("G_AB", description="CycleGAN 导出方向")
    verify: bool = True


class OnnxInferParams(BaseModel):
    onnx_path: str
    n: int = Field(4, ge=1, le=64)
    seed: Optional[int] = None
    image_b64: Optional[str] = None
    text: Optional[str] = None
    device: str = "cpu"


class PreprocessParams(BaseModel):
    source: str = Field(..., description="源数据集目录 / 上传数据集名")
    name: str = Field("preprocessed", description="输出数据集名称")
    resize: int = Field(0, ge=0, le=4096)
    grayscale: bool = False
    format: str = Field("", description="png/jpg；空=保持原格式")
    split_paired: bool = False
    make_sr: bool = False
    sr_scale: int = Field(4, ge=2, le=8)
    split_val: float = Field(0.0, ge=0, le=0.9)
    copy_mode: bool = False


class StopResponse(BaseModel):
    ok: bool
    message: str
