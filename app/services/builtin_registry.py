# -*- coding: utf-8 -*-
"""torchvision 内置图像数据集中可用于图像生成的常用集合

统一封装 train split / 特殊参数（SVHN、STL10、EMNIST、Flowers102...），
供训练、内置数据集浏览、格式检测共用。
"""
from torchvision import datasets

from config import DATA_DIR


def _mnist(root, transform, download):
    return datasets.MNIST(root=str(root), train=True, transform=transform,
                          download=download)


def _fashion(root, transform, download):
    return datasets.FashionMNIST(root=str(root), train=True,
                                 transform=transform, download=download)


def _kmnist(root, transform, download):
    return datasets.KMNIST(root=str(root), train=True, transform=transform,
                           download=download)


def _qmnist(root, transform, download):
    return datasets.QMNIST(root=str(root), what="train", compat=True,
                           transform=transform, download=download)


def _emnist(root, transform, download):
    return datasets.EMNIST(root=str(root), split="balanced", train=True,
                           transform=transform, download=download)


def _cifar10(root, transform, download):
    return datasets.CIFAR10(root=str(root), train=True, transform=transform,
                            download=download)


def _cifar100(root, transform, download):
    return datasets.CIFAR100(root=str(root), train=True, transform=transform,
                             download=download)


def _svhn(root, transform, download):
    return datasets.SVHN(root=str(root), split="train", transform=transform,
                         download=download)


def _stl10(root, transform, download):
    return datasets.STL10(root=str(root), split="train", transform=transform,
                          download=download)


def _usps(root, transform, download):
    return datasets.USPS(root=str(root), train=True, transform=transform,
                         download=download)


def _flowers(root, transform, download):
    return datasets.Flowers102(root=str(root), split="train",
                               transform=transform, download=download)


def _pets(root, transform, download):
    return datasets.OxfordIIITPet(root=str(root), split="trainval",
                                  transform=transform, download=download)


def _caltech(root, transform, download):
    return datasets.Caltech101(root=str(root), target_type="category",
                               transform=transform, download=download)


def _dtd(root, transform, download):
    return datasets.DTD(root=str(root), split="train", transform=transform,
                        download=download)


SPECS = {
    "mnist": {
        "label": "MNIST（手写数字）", "channels": 1, "img_size": 28, "native_size": 28,
        "num_classes": 10, "num_images": 60000, "folder": "MNIST",
        "loader": _mnist, "note": "灰度 28×28，GAN 入门经典"},
    "fashionmnist": {
        "label": "Fashion-MNIST（服饰）", "channels": 1, "img_size": 28, "native_size": 28,
        "num_classes": 10, "num_images": 60000, "folder": "FashionMNIST",
        "loader": _fashion, "note": "灰度 28×28，比 MNIST 更接近真实图像"},
    "kmnist": {
        "label": "KMNIST（日文假名）", "channels": 1, "img_size": 28, "native_size": 28,
        "num_classes": 10, "num_images": 60000, "folder": "KMNIST",
        "loader": _kmnist, "note": "灰度 28×28，Kuzushiji 手写字符"},
    "qmnist": {
        "label": "QMNIST（MNIST 扩展）", "channels": 1, "img_size": 28, "native_size": 28,
        "num_classes": 10, "num_images": 60000, "folder": "QMNIST",
        "loader": _qmnist, "note": "灰度 28×28，与 MNIST 对齐的扩展标注"},
    "emnist": {
        "label": "EMNIST（字母/数字，balanced）", "channels": 1, "native_size": 28,
        "img_size": 28, "num_classes": 47, "num_images": 112800,
        "folder": "EMNIST", "loader": _emnist,
        "note": "灰度 28×28，47 类字符"},
    "cifar10": {
        "label": "CIFAR-10（彩色物体）", "channels": 3, "img_size": 32, "native_size": 32,
        "num_classes": 10, "num_images": 50000,
        "folder": "cifar-10-batches-py", "loader": _cifar10,
        "note": "彩色 32×32，10 类"},
    "cifar100": {
        "label": "CIFAR-100（彩色物体，100 类）", "channels": 3, "native_size": 32,
        "img_size": 32, "num_classes": 100, "num_images": 50000,
        "folder": "cifar-100-python", "loader": _cifar100,
        "note": "彩色 32×32，100 类，适合条件生成"},
    "svhn": {
        "label": "SVHN（街景门牌号）", "channels": 3, "img_size": 32, "native_size": 32,
        "num_classes": 10, "num_images": 73257, "folder": "svhn",
        "loader": _svhn, "note": "彩色 32×32，10 类数字"},
    "stl10": {
        "label": "STL-10（彩色物体）", "channels": 3, "img_size": 64, "native_size": 96,
        "num_classes": 10, "num_images": 5000, "folder": "stl10_binary",
        "loader": _stl10, "note": "原生 96×96，默认缩放到 64×64"},
    "usps": {
        "label": "USPS（手写数字）", "channels": 1, "img_size": 16, "native_size": 16,
        "num_classes": 10, "num_images": 7291, "folder": "USPS",
        "loader": _usps, "note": "灰度 16×16，小分辨率入门"},
    "flowers102": {
        "label": "Oxford Flowers-102（花卉）", "channels": 3, "native_size": 0,
        "img_size": 64, "num_classes": 102, "num_images": 1020,
        "folder": "flowers-102", "loader": _flowers,
        "note": "彩色花卉，102 类；默认缩放到 64×64"},
    "oxfordiiitpet": {
        "label": "Oxford-IIIT Pet（猫狗宠物）", "channels": 3, "native_size": 0,
        "img_size": 64, "num_classes": 37, "num_images": 3680,
        "folder": "oxford-iiit-pet", "loader": _pets,
        "note": "彩色猫狗，37 类；默认缩放到 64×64"},
    "caltech101": {
        "label": "Caltech-101（物体）", "channels": 3, "img_size": 64, "native_size": 0,
        "num_classes": 101, "num_images": 8677, "folder": "caltech101",
        "loader": _caltech,
        "note": "彩色物体，101 类；默认缩放到 64×64"},
    "dtd": {
        "label": "DTD（纹理）", "channels": 3, "img_size": 64, "native_size": 0,
        "num_classes": 47, "num_images": 3760, "folder": "dtd",
        "loader": _dtd,
        "note": "彩色纹理，47 类；默认缩放到 64×64"},
}


def builtin_names():
    return list(SPECS)


def get_spec(name):
    return SPECS.get(str(name).lower())


def load_dataset(name, transform, download=True, root=DATA_DIR):
    spec = get_spec(name)
    if spec is None:
        raise KeyError(f"未知内置数据集: {name}")
    return spec["loader"](root, transform, download)
