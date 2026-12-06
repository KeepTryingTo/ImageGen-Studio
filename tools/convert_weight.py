# -*- coding: utf-8 -*-
"""把「完整模型对象 / 纯 state_dict」权重转换为本框架可移植 checkpoint。

用法：
    python tools/convert_weight.py <input.pth> [-o output.pth]

参考工程 GANCode/models/gen.pth 是 torch.save(model) 保存的完整对象，反序列化
依赖其源码模块（gModel.py）。本脚本会把权重所在目录加入 sys.path 后再加载，
推断模型结构、验证可加载，并保存为 {"state_dict", "config"} 格式。
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from app.services.gan_generate import _infer_from_state
from app.services.train_common import torch_load_compat
from app.core.registry import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="输入权重（.pth/.pt）")
    ap.add_argument("-o", "--output", default="", help="输出路径（默认 *_portable.pth）")
    args = ap.parse_args()

    src = Path(args.input).resolve()
    if not src.is_file():
        print(f"文件不存在: {src}")
        return 1
    ckpt = torch_load_compat(src, map_location="cpu")
    if isinstance(ckpt, torch.nn.Module):
        state = {k[7:] if k.startswith("module.") else k: v
                 for k, v in ckpt.state_dict().items()}
        print(f"检测到完整模型对象: {type(ckpt).__name__}")
    elif isinstance(ckpt, dict):
        state = ckpt.get("state_dict") or ckpt.get("model_state_dict")
        if state is None:
            state = {k: v for k, v in ckpt.items() if torch.is_tensor(v)}
        state = {k[7:] if k.startswith("module.") else k: v
                 for k, v in state.items()}
        print("检测到 state_dict 权重")
    else:
        print("无法识别的权重格式")
        return 1

    try:
        model, latent, img_size, channels, ngf = _infer_from_state(state)
    except Exception as e:
        print(f"结构推断失败: {e}")
        return 1
    ndf = ngf
    cfg = {"name": model, "model": model, "latent_dim": latent,
           "img_size": img_size, "channels": channels,
           "ngf": ngf, "ndf": ndf}
    print(f"推断结构: {cfg}")

    gan = build_model(model, {**cfg, "latent_dim": latent,
                              "img_size": img_size, "channels": channels,
                              "ngf": ngf, "ndf": ndf})
    try:
        gan["gen"].load_state_dict(state, strict=True)
    except Exception as e:
        print(f"生成器结构校验失败（可能不是生成器权重）: {e}")
        return 1

    out = Path(args.output) if args.output else \
        src.with_name(src.stem + "_portable.pth")
    torch.save({"state_dict": state, "config": cfg, "epoch": 0,
                "best_metric": {}, "role": "gen"}, str(out))
    print(f"已保存: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
