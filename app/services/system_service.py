# -*- coding: utf-8 -*-
"""系统状态：CPU / 内存 / 磁盘 / GPU / 版本信息（psutil 缺失时降级）"""
import os
import platform
import shutil
import sys
import time
from datetime import datetime

from config import BASE_DIR

_START = time.time()


def _psutil():
    try:
        import psutil
        return psutil
    except Exception:
        return None


def status():
    ps = _psutil()
    out = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "uptime_sec": round(time.time() - _START, 1),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pid": os.getpid(),
        "project_dir": str(BASE_DIR),
    }
    if ps:
        vm = ps.virtual_memory()
        out.update({
            "cpu_percent": ps.cpu_percent(interval=None),
            "cpu_count": ps.cpu_count(logical=True),
            "cpu_physical": ps.cpu_count(logical=False),
            "memory_total_gb": round(vm.total / 1024 ** 3, 2),
            "memory_used_gb": round(vm.used / 1024 ** 3, 2),
            "memory_percent": vm.percent,
            "process_rss_mb": round(
                ps.Process(os.getpid()).memory_info().rss / 1048576, 1),
        })
    else:
        out.update({"cpu_percent": None,
                    "cpu_count": os.cpu_count(),
                    "memory_total_gb": None,
                    "memory_used_gb": None,
                    "memory_percent": None})
    try:
        usage = shutil.disk_usage(str(BASE_DIR))
        out.update({
            "disk_total_gb": round(usage.total / 1024 ** 3, 2),
            "disk_used_gb": round(usage.used / 1024 ** 3, 2),
            "disk_percent": round(usage.used / usage.total * 100, 1)})
    except OSError:
        pass
    try:
        import torch
        out["torch_version"] = torch.__version__
        out["cuda_available"] = torch.cuda.is_available()
        out["cuda_version"] = getattr(torch.version, "cuda", None)
        gpus = []
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                item = {"index": i, "name": props.name,
                        "total_gb": round(props.total_memory / 1024 ** 3, 2)}
                try:
                    free, total = torch.cuda.mem_get_info(i)
                    item["used_gb"] = round((total - free) / 1024 ** 3, 2)
                except Exception:
                    pass
                gpus.append(item)
        out["gpus"] = gpus
    except Exception:
        out.update({"torch_version": "not installed",
                    "cuda_available": False, "gpus": []})
    return out


def gpu_clear():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "message": "CUDA 不可用"}
