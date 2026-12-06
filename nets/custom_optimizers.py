# -*- coding: utf-8 -*-
"""自定义优化器示例：前端优化器下拉中 custom: 开头的即来自此处。

注册约定：factory(parameters, lr, momentum=0.9, weight_decay=0.0, **kw)
          -> torch.optim.Optimizer
"""
from app.core.registry import register_custom_optimizer


@register_custom_optimizer("sgd_nesterov",
                           desc="SGD + Nesterov 动量")
def sgd_nesterov_factory(parameters, lr, momentum=0.9, weight_decay=0.0, **kw):
    import torch
    return torch.optim.SGD(parameters, lr=lr, momentum=momentum,
                           weight_decay=weight_decay, nesterov=True)


@register_custom_optimizer("radam",
                           desc="RAdam（方差校正 Adam，训练初期更稳）")
def radam_factory(parameters, lr, momentum=0.9, weight_decay=0.0, **kw):
    import torch
    if hasattr(torch.optim, "RAdam"):
        return torch.optim.RAdam(parameters, lr=lr,
                                 weight_decay=weight_decay)
    return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
