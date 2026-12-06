# -*- coding: utf-8 -*-
"""模型 / 损失 / 优化器注册表

内置 GAN 见 nets/gan_models.py；自定义组件目录（启动/请求时增量扫描）：

    nets/custom_models/     @register_custom_gan   自定义 GAN 模型
    nets/custom_losses.py / nets/custom_losses/     @register_custom_loss
    nets/custom_optimizers.py / nets/custom_optimizers/  @register_custom_optimizer

自定义模型契约：
    factory(latent_dim=..., img_size=..., channels=..., **kwargs)
    -> {"generator": nn.Module, "discriminator": nn.Module}
    生成器输出 [-1,1] 图像，判别器输出 [N,1] logits。

自定义对抗损失契约：
    factory(**kwargs) -> 对象，提供 d_loss(real_logits, fake_logits) 与
    g_loss(fake_logits) 两个方法，均返回标量张量。
"""
import importlib
import inspect
import sys
from pathlib import Path

from nets.gan_models import BUILTIN_GANS

GAN_REGISTRY = {}        # name -> {"factory", "desc"}
LOSS_REGISTRY = {}       # name -> {"factory", "desc"}
OPTIMIZER_REGISTRY = {}  # name -> {"factory", "desc"}

_NETS_DIR = Path(__file__).resolve().parents[2] / "nets"


def register_custom_gan(name, desc=""):
    """自定义 GAN 模型注册装饰器（factory 返回 generator/discriminator）"""
    def decorator(func):
        if not callable(func):
            raise TypeError("注册对象必须是可调用的工厂函数")
        GAN_REGISTRY[name] = {"factory": func, "desc": desc}
        return func
    return decorator


def register_custom_loss(name, desc=""):
    """自定义对抗损失注册装饰器（需提供 d_loss / g_loss）"""
    def decorator(func):
        if not callable(func):
            raise TypeError("注册对象必须是可调用的工厂函数")
        LOSS_REGISTRY[name] = {"factory": func, "desc": desc}
        return func
    return decorator


def register_custom_optimizer(name, desc=""):
    """自定义优化器注册装饰器

    factory(parameters, lr, momentum=..., weight_decay=..., **kwargs)
    -> torch.optim.Optimizer
    """
    def decorator(func):
        if not callable(func):
            raise TypeError("注册对象必须是可调用的工厂函数")
        OPTIMIZER_REGISTRY[name] = {"factory": func, "desc": desc}
        return func
    return decorator


_SCAN_MT = {}


def _scan_file(py: Path, module_name: str):
    """导入/重载自定义模块；文件没改动则跳过，失败打日志返回 None"""
    key = str(py)
    try:
        mt = py.stat().st_mtime
    except OSError:
        return None
    if _SCAN_MT.get(key) == mt and module_name in sys.modules:
        return sys.modules[module_name]
    _SCAN_MT[key] = mt
    try:
        if module_name in sys.modules:
            mod = importlib.reload(sys.modules[module_name])
        else:
            mod = importlib.import_module(module_name)
        return mod
    except ModuleNotFoundError:
        parent = str(Path(py).parents[1])
        if parent not in sys.path:
            sys.path.insert(0, parent)
        try:
            return importlib.import_module(module_name)
        except Exception as e:
            print(f"[registry] 自定义模块导入失败 {py.name}: "
                  f"{type(e).__name__}: {e}")
            _SCAN_MT.pop(key, None)
            return None
    except Exception as e:
        print(f"[registry] 自定义模块导入失败 {py.name}: "
              f"{type(e).__name__}: {e}")
        _SCAN_MT.pop(key, None)
        return None


def scan_custom_models(custom_dir=None):
    """扫描自定义模型 / 损失 / 优化器（增量，没改动的文件跳过）"""
    custom_dir = Path(custom_dir or (Path(__file__).resolve().parents[2] /
                                     "nets" / "custom_models"))
    if str(_NETS_DIR) not in sys.path:
        sys.path.insert(0, str(_NETS_DIR))
    if custom_dir.exists():
        for py in custom_dir.glob("*.py"):
            if py.name.startswith("_") or py.name.startswith("example_"):
                continue
            mod = _scan_file(py, f"custom_models.{py.stem}")
            if mod is None:
                continue
            fn = getattr(mod, "build_gan", None) or \
                getattr(mod, "build_model", None)
            if callable(fn) and py.stem not in GAN_REGISTRY:
                GAN_REGISTRY[py.stem] = {
                    "factory": fn, "desc": "build_gan / build_model 固定入口"}
    nets_dir = custom_dir.parent
    loss_file = nets_dir / "custom_losses.py"
    if loss_file.is_file():
        _scan_file(loss_file, "custom_losses")
    loss_dir = nets_dir / "custom_losses"
    if loss_dir.is_dir():
        for py in loss_dir.glob("*.py"):
            if not py.name.startswith("_"):
                _scan_file(py, f"custom_losses.{py.stem}")
    opt_file = nets_dir / "custom_optimizers.py"
    if opt_file.is_file():
        _scan_file(opt_file, "custom_optimizers")
    opt_dir = nets_dir / "custom_optimizers"
    if opt_dir.is_dir():
        for py in opt_dir.glob("*.py"):
            if not py.name.startswith("_"):
                _scan_file(py, f"custom_optimizers.{py.stem}")
    return list(GAN_REGISTRY.keys())


def ensure_scanned():
    """确保自定义组件已扫描（幂等；每次 /options 调用）"""
    return scan_custom_models()


# 任务大类：前端按此分组，每个大类下再选择 训练/推理/部署/测试
CATEGORY_MAP = {
    "unconditional": "unconditional",
    "conditional": "conditional",
    "autoencoder": "reconstruction",
    "img2img": "translation",
    "superres": "superres",
    "cogan": "coupled",
    "multidomain": "multidomain",
    "text2img": "text2img",
    "diffusion": "diffusion",
}

# 旧版/参考工程算法名兼容
MODEL_ALIASES = {"fcgan": "gan"}


def canonical_model_name(name):
    key = str(name or "")
    return MODEL_ALIASES.get(key.lower(), key)


def list_models():
    """全部可用算法（Pytorch-GAN 全家桶 + 自定义），供前端下拉"""
    from nets.zoo import list_algorithms
    out = []
    for algo in list_algorithms():
        out.append({"name": algo["name"], "label": algo["label"],
                    "desc": algo["desc"], "family": algo["family"],
                    "kind": algo["kind"],
                    "category": CATEGORY_MAP.get(algo["kind"],
                                                 "unconditional"),
                    "requires_text": bool(algo.get("requires_text")),
                    "variant": algo.get("variant", ""),
                    "defaults": algo.get("defaults", {}), "custom": False})
    for name, meta in GAN_REGISTRY.items():
        out.append({"name": name, "label": f"{name}（自定义）",
                    "desc": meta.get("desc", ""),
                    "family": "adv_custom", "kind": "unconditional",
                    "category": "unconditional",
                    "defaults": {}, "custom": True})
    return out


def get_algorithm_meta(name):
    """算法元数据（内置 38 种 + 自定义；兼容旧名 fcgan→gan）"""
    from nets.zoo import algorithm_meta
    key = canonical_model_name(name)
    meta = algorithm_meta(key)
    if meta is not None:
        return {**meta, "name": str(key).lower(), "custom": False}
    custom = GAN_REGISTRY.get(name)
    if custom is not None:
        return {"name": name, "label": f"{name}（自定义）",
                "family": "adv_custom", "kind": "unconditional",
                "desc": custom.get("desc", ""), "defaults": {},
                "custom": True}
    raise KeyError(f"未知算法: {name}")


def build_model(name, cfg):
    """统一构建算法模型（zoo 内置算法 / 自定义 GAN 工厂）"""
    name = canonical_model_name(name)
    meta = get_algorithm_meta(name)
    if not meta.get("custom"):
        from nets.zoo import build_algorithm
        return build_algorithm(name, cfg)
    gan = get_gan_model(name, latent_dim=int(cfg.get("latent_dim", 100)),
                        img_size=int(cfg.get("img_size", 28)),
                        channels=int(cfg.get("channels", 1)))
    gen, dis = gan["generator"], gan["discriminator"]
    config = {**cfg, "name": name, "family": "adv_custom",
              "kind": "unconditional"}
    return {"name": name, "family": "adv_custom",
            "kind": "unconditional", "gen": gen, "dis": dis, "enc": None,
            "modules": {"gen": gen, "dis": dis}, "config": config,
            "spec": meta, "progressive": False}


def _normalize_gan(result, name):
    """统一模型工厂输出：dict 或 (generator, discriminator) 二元组"""
    if isinstance(result, (tuple, list)) and len(result) == 2:
        result = {"generator": result[0], "discriminator": result[1]}
    if not isinstance(result, dict) or "generator" not in result or \
            "discriminator" not in result:
        raise TypeError(
            f"模型 {name} 的工厂函数必须返回 "
            f"{{'generator': ..., 'discriminator': ...}} 或二元组")
    return result


def get_gan_model(name, latent_dim=100, img_size=28, channels=1, **kwargs):
    """构建 GAN：内置优先，其次自定义注册表。返回 dict(generator/discriminator)"""
    key = str(name or "").lower()
    meta = BUILTIN_GANS.get(key)
    if meta:
        return _normalize_gan(
            meta["factory"](latent_dim=latent_dim, img_size=img_size,
                            channels=channels, **kwargs), name)
    custom = GAN_REGISTRY.get(name)
    if custom is None:
        raise KeyError(
            f"未注册的模型: {name}，可用: {list(BUILTIN_GANS) + list(GAN_REGISTRY)}")
    factory = custom["factory"]
    sig = inspect.signature(factory)
    accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD
                     for p in sig.parameters.values())
    params = {}
    candidates = {"latent_dim": latent_dim, "img_size": img_size,
                  "channels": channels, **kwargs}
    for k, v in candidates.items():
        if accepts_kw or k in sig.parameters:
            params[k] = v
    return _normalize_gan(factory(**params), name)


def get_custom_loss(name, **kwargs):
    """构建自定义对抗损失（支持 custom: 前缀）"""
    key = name.split(":", 1)[-1]
    meta = LOSS_REGISTRY.get(key)
    if not meta:
        raise KeyError(f"未注册的自定义损失: {key}，可用: {list(LOSS_REGISTRY)}")
    return meta["factory"](**kwargs)


def get_custom_optimizer(name, parameters, lr, **kwargs):
    key = name.split(":", 1)[-1]
    if key not in OPTIMIZER_REGISTRY:
        raise KeyError(f"未注册的自定义优化器: {key}，可用: {list(OPTIMIZER_REGISTRY)}")
    return OPTIMIZER_REGISTRY[key]["factory"](parameters, lr, **kwargs)
