# -*- coding: utf-8 -*-
"""全局配置：路径、常量、默认训练参数"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# 数据 / 产物目录
DATA_DIR = BASE_DIR / "data"                          # torchvision 内置数据集缓存
WEIGHTS_DIR = BASE_DIR / "weights"                    # 内置/下载权重
UPLOAD_MODEL_DIR = BASE_DIR / "uploads" / "models"    # 用户上传的权重
UPLOAD_DATASET_DIR = BASE_DIR / "uploads" / "datasets"  # 用户上传的图片数据集
RUNS_DIR = BASE_DIR / "runs"                          # 训练产物（权重/日志/曲线/采样图）
LOGS_DIR = BASE_DIR / "logs"                          # 运行日志
RESULTS_DIR = BASE_DIR / "results"                    # 生成结果
STATIC_DIR = BASE_DIR / "static"                      # 前端静态文件
CUSTOM_MODELS_DIR = BASE_DIR / "nets" / "custom_models"  # 自定义 GAN 模型

for _d in (DATA_DIR, WEIGHTS_DIR, UPLOAD_MODEL_DIR, UPLOAD_DATASET_DIR,
           RUNS_DIR, LOGS_DIR, RESULTS_DIR, CUSTOM_MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# 允许上传的权重后缀
WEIGHT_EXTS = {".pth", ".pt", ".pth.tar", ".ckpt"}

# 允许的图片后缀
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 内置数据集预设（dataset 字段取值）
DATASET_PRESETS = {
    "mnist": {"label": "MNIST（手写数字，1×28×28）", "channels": 1,
              "img_size": 28, "builtin": True,
              "note": "无条件生成 / 条件 GAN / AE 族"},
    "cifar10": {"label": "CIFAR-10（彩色物体，3×32×32）", "channels": 3,
                "img_size": 32, "builtin": True,
                "note": "彩色生成 / 条件 GAN"},
    "fashionmnist": {"label": "Fashion-MNIST（服饰，1×28×28）", "channels": 1,
                     "img_size": 28, "builtin": True,
                     "note": "灰度服饰，比 MNIST 更接近真实图像"},
    "kmnist": {"label": "KMNIST（日文假名，1×28×28）", "channels": 1,
               "img_size": 28, "builtin": True,
               "note": "灰度手写字符"},
    "qmnist": {"label": "QMNIST（MNIST 扩展，1×28×28）", "channels": 1,
               "img_size": 28, "builtin": True,
               "note": "灰度数字，与 MNIST 对齐"},
    "emnist": {"label": "EMNIST（字符，balanced，1×28×28）", "channels": 1,
               "img_size": 28, "builtin": True,
               "note": "47 类字母/数字字符"},
    "cifar100": {"label": "CIFAR-100（彩色物体，3×32×32，100 类）",
                 "channels": 3, "img_size": 32, "builtin": True,
                 "note": "100 类彩色小图，适合条件生成"},
    "svhn": {"label": "SVHN（街景门牌号，3×32×32）", "channels": 3,
             "img_size": 32, "builtin": True,
             "note": "10 类彩色数字"},
    "stl10": {"label": "STL-10（彩色物体，默认 64×64）", "channels": 3,
              "img_size": 64, "builtin": True,
              "note": "原生 96×96，默认缩放到 64×64"},
    "usps": {"label": "USPS（手写数字，1×16×16）", "channels": 1,
             "img_size": 16, "builtin": True,
             "note": "小分辨率灰度数字"},
    "flowers102": {"label": "Oxford Flowers-102（花卉，默认 64×64）",
                   "channels": 3, "img_size": 64, "builtin": True,
                   "note": "102 类彩色花卉"},
    "oxfordiiitpet": {"label": "Oxford-IIIT Pet（猫狗，默认 64×64）",
                      "channels": 3, "img_size": 64, "builtin": True,
                      "note": "37 类彩色宠物"},
    "caltech101": {"label": "Caltech-101（物体，默认 64×64）", "channels": 3,
                   "img_size": 64, "builtin": True,
                   "note": "101 类彩色物体"},
    "dtd": {"label": "DTD（纹理，默认 64×64）", "channels": 3,
            "img_size": 64, "builtin": True,
            "note": "47 类彩色纹理"},
    "folder": {"label": "自定义图片文件夹（上传 zip / 服务器路径）",
               "channels": 0, "img_size": 64, "builtin": False,
               "note": "递归读取所有图片"},
    "paired": {"label": "成对图像（左右拼接或 A/B 目录）", "channels": 3,
               "img_size": 128, "builtin": False,
               "note": "Pix2Pix：单图左右拼接，或 root/A、root/B"},
    "cycle": {"label": "无配对双域（A/B 目录）", "channels": 3,
              "img_size": 128, "builtin": False,
              "note": "CycleGAN：root/A 与 root/B（或 trainA/trainB）"},
    "sr": {"label": "超分辨率（HR 目录 / HR+LR 目录）", "channels": 3,
           "img_size": 96, "builtin": False,
           "note": "SRGAN：仅 HR 时在线下采样；也支持 root/HR、root/LR"},
    "text2img": {"label": "文本-图像对（captions.csv）", "channels": 3,
                 "img_size": 128, "builtin": False,
                 "note": "文生图：root/captions.csv(filename,text) + 图片；"
                         "或 captions.txt(filename<TAB>text)"},
}

# 默认训练超参（前端表单/后端兜底共用）
DEFAULT_TRAIN = {
    "model": "gan",
    "dataset": "mnist",
    "epochs": 20,
    "batch_size": 64,
    "lr": 2e-4,
    "g_lr": 0.0,            # 0 = 跟随 lr
    "d_lr": 0.0,            # 0 = 跟随 lr
    "latent_dim": 100,
    "img_size": 0,          # 0 = 按数据集/模型默认
    "channels": 0,          # 0 = 按数据集自动识别
    "optimizer": "adam",
    "momentum": 0.9,
    "weight_decay": 0.0,
    "scheduler": "",
    "loss": "bce",
    "sample_every": 1,
    "num_samples": 16,
    "num_workers": 0,
    "seed": 42,
}
