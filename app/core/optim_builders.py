# -*- coding: utf-8 -*-
"""torch 优化器统一构建（内置 + custom:* 自定义优化器）

params 认键：optimizer / momentum / weight_decay。
"""
_BUILTIN_OPTIMIZERS = ["adam", "sgd", "adamw", "rmsprop", "adagrad",
                       "adadelta", "adamax", "asgd"]

OPTIMIZER_DEFAULTS = {
    "adam": {"momentum": 0.9, "weight_decay": 0.0},
    "sgd": {"momentum": 0.9, "weight_decay": 5e-4},
    "adamw": {"momentum": 0.9, "weight_decay": 1e-2},
    "rmsprop": {"momentum": 0.9, "weight_decay": 0.0},
    "adagrad": {"momentum": 0.0, "weight_decay": 0.0},
    "adadelta": {"momentum": 0.0, "weight_decay": 0.0},
    "adamax": {"momentum": 0.9, "weight_decay": 0.0},
    "asgd": {"momentum": 0.0, "weight_decay": 1e-4},
}


def _pick(params, key, default):
    if not isinstance(params, dict):
        return default
    v = params.get(key, default)
    return default if v is None or v == "" else v


def _pick_opt_default(params, name, key, call_default):
    if isinstance(params, dict):
        v = params.get(key)
        if v is not None and v != "":
            return v
    return OPTIMIZER_DEFAULTS.get(name, {}).get(key, call_default)


def torch_optimizers():
    """可选优化器（含自定义注册的）"""
    from app.core.registry import OPTIMIZER_REGISTRY
    return _BUILTIN_OPTIMIZERS + [f"custom:{k}" for k in OPTIMIZER_REGISTRY]


def build_torch_optimizer(params, parameters, lr, weight_decay=0.0,
                          momentum=0.9):
    import torch
    name = str(_pick(params, "optimizer", "adam")).lower()

    if name.startswith("custom:") or (
            name not in _BUILTIN_OPTIMIZERS and name != "adamw"):
        from app.core.registry import OPTIMIZER_REGISTRY
        key = name.split(":", 1)[-1]
        if key in OPTIMIZER_REGISTRY:
            return OPTIMIZER_REGISTRY[key]["factory"](
                parameters, lr,
                momentum=float(_pick_opt_default(params, key, "momentum",
                                                 momentum)),
                weight_decay=float(_pick_opt_default(
                    params, key, "weight_decay", weight_decay)))
        name = "adam"

    mom = float(_pick_opt_default(params, name, "momentum", momentum))
    wd = float(_pick_opt_default(params, name, "weight_decay", weight_decay))

    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=mom,
                               weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=wd,
                                 betas=(mom, 0.999))
    if name == "rmsprop":
        return torch.optim.RMSprop(parameters, lr=lr, momentum=mom,
                                   weight_decay=wd)
    if name == "adagrad":
        return torch.optim.Adagrad(parameters, lr=lr, weight_decay=wd)
    if name == "adadelta":
        return torch.optim.Adadelta(parameters, lr=lr, weight_decay=wd)
    if name == "adamax":
        return torch.optim.Adamax(parameters, lr=lr, weight_decay=wd)
    if name == "asgd":
        return torch.optim.ASGD(parameters, lr=lr, weight_decay=wd)
    return torch.optim.Adam(parameters, lr=lr, weight_decay=wd,
                            betas=(mom, 0.999))


def build_scheduler(params, optimizer, epochs):
    """学习率调度器：空=不启用；支持 cosine/step/multistep/poly/exponential"""
    import torch
    name = str(params.get("scheduler") or "").lower()
    if not name:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(epochs)))
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10,
                                               gamma=0.5)
    if name == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                    milestones=[50, 80],
                                                    gamma=0.1)
    if name == "poly":
        power = float(params.get("poly_power") or 0.9)
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda e: max(0.0, 1.0 - e / max(1, int(epochs))) ** power)
    if name == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    return None
