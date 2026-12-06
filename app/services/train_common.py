# -*- coding: utf-8 -*-
"""训练通用工具：随机种子、checkpoint、采样网格、损失曲线、实时进度、续训"""
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    """全局随机种子（python / numpy / torch）"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(name):
    """解析设备名；CUDA 不可用时回退 CPU"""
    name = str(name or "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        return torch.device(name)
    except Exception:
        return torch.device("cpu")


def unwrap(model):
    """解包 DataParallel / DDP"""
    raw = model.module if isinstance(model, torch.nn.DataParallel) else model
    if type(raw).__name__ == "DistributedDataParallel":
        raw = raw.module
    return raw


def save_checkpoint(path, *, net, optimizer=None, scheduler=None,
                    epoch=0, best_metric=None, config=None, **extra):
    """原子保存 checkpoint（先写 .tmp 再 os.replace）"""
    ckpt = {"state_dict": unwrap(net).state_dict(),
            "epoch": int(epoch), "best_metric": best_metric or {},
            "config": config or {}}
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    ckpt.update(extra)
    tmp = str(path) + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, str(path))


def torch_load_compat(path, map_location="cpu", allow_unsafe=True):
    """兼容新旧 PyTorch 的 torch.load（优先安全模式，完整模块再回退）

    - 本框架 checkpoint 都是 state_dict + 基本类型配置，weights_only=True 可加载；
    - 参考代码 torch.save(model) 的完整模型需要模块反序列化，回退到
      weights_only=False，并打印安全警告（请只加载可信来源的权重）。
    - 参考模型会引用其定义模块（如 gModel），加载前把权重目录及父目录加入
      sys.path。
    """
    import sys
    p = Path(path).resolve()
    for d in (p.parent, p.parent.parent):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))

    def _safe_load():
        try:
            return torch.load(path, map_location=map_location,
                              weights_only=True)
        except TypeError:      # torch < 1.13 没有 weights_only
            return torch.load(path, map_location=map_location)

    try:
        return _safe_load()
    except Exception as e:
        if not allow_unsafe:
            raise
        print(f"[WARN] 权重需要完整模型反序列化（{type(e).__name__}），"
              f"请确保来源可信: {p}")
        try:
            return torch.load(path, map_location=map_location,
                              weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)


def load_state_dict_file(path, map_location="cpu"):
    """读取权重文件 → (state_dict, ckpt_meta)"""
    ckpt = torch_load_compat(path, map_location=map_location)
    if isinstance(ckpt, torch.nn.Module):
        return ckpt.state_dict(), {"config": {}, "module_object": True}
    if not isinstance(ckpt, dict):
        raise ValueError(f"无法识别的权重格式: {path}")
    state = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    if state is None:
        state = ckpt
    state = {k[7:] if k.startswith("module.") else k: v
             for k, v in state.items()}
    return state, ckpt


def save_samples_grid(generator, z, path, nrow=4):
    """保存生成图片网格（PNG），返回路径（[-1,1] → [0,1]，兼容旧 torchvision）"""
    from torchvision.utils import save_image
    generator.eval()
    with torch.no_grad():
        imgs = generator(z).detach().cpu()
    if imgs.dim() == 3:
        imgs = imgs.unsqueeze(1)
    imgs = ((imgs.clamp(-1, 1) + 1.0) / 2.0)
    save_image(imgs, str(path), nrow=nrow, padding=2)
    generator.train()
    return str(path)


def plot_loss_curves(history, path):
    """训练曲线 PNG（d_loss / g_loss）"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=110)
    for key, label in (("d_loss", "D loss"), ("g_loss", "G loss"),
                       ("rec_loss", "Recon loss"),
                       ("content_loss", "Content loss"),
                       ("cycle_loss", "Cycle loss")):
        ys = [h.get(key) for h in history]
        if any(y is not None for y in ys):
            ax.plot(epochs, ys, label=label, linewidth=1.6)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("GAN training loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(path))
    plt.close(fig)


def append_metrics_csv(csv_path, header, row):
    """追加一行指标；文件不存在时先写表头"""
    import csv
    csv_path = Path(csv_path)
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        w.writerow(row)


def report_batch_progress(task, *, epoch, epochs, batch_idx, total_batches,
                          running_d, running_g, n_batches, live_metrics=None,
                          log_every=0):
    """训练循环内逐 batch 刷新进度与实时损失（前端轮询实时曲线）"""
    try:
        epochs_i = max(1, int(epochs))
        epoch_i = int(epoch)
        total_b = max(1, int(total_batches))
        batch_i = int(batch_idx)
        progress = ((epoch_i - 1) + (batch_i + 1) / total_b) / epochs_i * 100.0
        d_avg = float(running_d) / max(1, int(n_batches))
        g_avg = float(running_g) / max(1, int(n_batches))
        metrics = dict(getattr(task, "metrics", None) or {})
        metrics["train_d_loss"] = (round(d_avg, 5)
                                   if math.isfinite(d_avg) else None)
        metrics["train_g_loss"] = (round(g_avg, 5)
                                   if math.isfinite(g_avg) else None)
        if live_metrics:
            for k, v in live_metrics.items():
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    metrics[k] = v
                else:
                    metrics[k] = round(fv, 5) if math.isfinite(fv) else None
        task.epoch = epoch_i
        task.progress = progress
        task.metrics = metrics
        step = (epoch_i - 1) * total_b + (batch_i + 1)
        lh = getattr(task, "live_history", None)
        if not isinstance(lh, list):
            lh = []
            task.live_history = lh
        lh.append({"step": step, "epoch": epoch_i,
                   "d_loss": metrics["train_d_loss"],
                   "g_loss": metrics["train_g_loss"]})
        if len(lh) > 2000:
            del lh[:-1000]
        write_every = max(1, total_b // 20)
        if batch_i + 1 >= total_b or (batch_i + 1) % write_every == 0:
            _write_live_progress(task, epoch_i, progress, metrics)
        if int(log_every or 0) > 0 and (
                batch_i + 1 >= total_b or
                (batch_i + 1) % int(log_every) == 0):
            task.log(f"Epoch {epoch_i}/{epochs_i} | "
                     f"batch {batch_i + 1}/{total_b} | "
                     f"D {d_avg:.4f} | G {g_avg:.4f}")
    except Exception:
        pass


def _write_live_progress(task, epoch, progress, metrics):
    try:
        p = Path(task.save_dir) / "live_progress.json"
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(
            {"epoch": epoch, "progress": round(progress, 2),
             "metrics": metrics,
             "live_history": getattr(task, "live_history", [])[-400:]},
            ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(str(tmp), str(p))
    except (OSError, ValueError):
        pass


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def read_live_progress(save_dir):
    try:
        p = Path(save_dir) / "live_progress.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        return _json_safe(data) if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def load_resume_state(path, model, optimizer=None, scheduler=None):
    """断点续训：恢复模型 / 优化器 / 调度器 / epoch / 最优指标

    返回 (start_epoch, best_metric, config)
    """
    state, ckpt = load_state_dict_file(path)
    if not isinstance(ckpt, dict):
        raise ValueError(f"无效的续训权重: {path}")
    if not ckpt.get("epoch") and not ckpt.get("optimizer_state_dict"):
        raise ValueError(
            f"所选权重不是断点续训检查点（缺少 epoch / optimizer 信息）: {path}。"
            f"如需以其为初始权重微调，请改用「初始权重」")
    unwrap(model).load_state_dict(state, strict=True)
    if optimizer is not None and ckpt.get("optimizer_state_dict"):
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except Exception:
            pass
    if scheduler is not None and ckpt.get("scheduler_state_dict"):
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except Exception:
            pass
    start_epoch = int(ckpt.get("epoch") or 0) + 1
    best_metric = ckpt.get("best_metric") or {}
    return start_epoch, best_metric, ckpt.get("config") or {}


def reload_task_history(task, csv_path, start_epoch, header):
    """续训恢复历史：保留 epoch < start_epoch 的行并重写 csv"""
    import csv as _csv
    import io as _io
    csv_path = Path(csv_path)
    rows = []
    if csv_path.exists():
        try:
            raw = csv_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            raw = ""
        nul = raw.find("\x00")
        if nul != -1:
            raw = raw[:nul]
        if raw and not raw.endswith(("\n", "\r")):
            raw = raw[:raw.rfind("\n") + 1]
        try:
            rows = [r for r in _csv.reader(_io.StringIO(raw, newline="")) if r]
        except _csv.Error:
            rows = []
    hdr = rows[0] if rows else header
    kept_raw, history = [], []
    for r in rows[1:]:
        try:
            ep = int(float(r[0]))
        except (ValueError, IndexError):
            continue
        if ep >= start_epoch:
            continue
        kept_raw.append(r)
        item = {"epoch": ep}
        for k, v in zip(hdr[1:], r[1:]):
            try:
                item[k] = float(v)
            except (TypeError, ValueError):
                item[k] = v
        history.append(item)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(hdr)
        for r in kept_raw:
            w.writerow(r)
    task.history = history
    task.epoch = start_epoch - 1
    if history:
        task.metrics = {k: v for k, v in history[-1].items() if k != "epoch"}
    return history
