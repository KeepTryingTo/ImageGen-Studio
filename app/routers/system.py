# -*- coding: utf-8 -*-
"""系统模块：运行状态、后台日志、代理设置、指标说明"""
from fastapi import APIRouter

from app.core.backend_log import clear_logs, get_logs
from app.services import proxy_service
from app.services.system_service import gpu_clear, status

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/status")
def system_status():
    return status()


@router.get("/logs")
def system_logs(tail: int = 300, cursor: int = 0):
    return {"logs": get_logs(tail=tail, cursor=cursor)}


@router.post("/logs/clear")
def system_logs_clear():
    clear_logs()
    return {"ok": True}


@router.post("/gpu/clear")
def system_gpu_clear():
    return gpu_clear()


@router.get("/proxy")
def get_proxy():
    return {"ok": True, "config": proxy_service.load()}


@router.post("/proxy")
def set_proxy(body: dict):
    cfg = proxy_service.save(body or {})
    return {"ok": True, "config": cfg,
            "message": "已保存并应用到后端网络请求"}


@router.post("/proxy/test")
def test_proxy(body: dict = None):
    body = body or {}
    cfg = body.get("config") or proxy_service.load()
    return proxy_service.test(cfg, url=body.get("url") or
                              "https://www.baidu.com",
                              timeout=int(body.get("timeout") or 8))


@router.get("/metrics/info")
def metrics_info():
    return {"metrics": [
        {"key": "psnr", "label": "PSNR",
         "desc": "峰值信噪比，越高越好；适用于重构/翻译/超分（单位 dB）"},
        {"key": "ssim", "label": "SSIM",
         "desc": "结构相似度 [0,1]，越接近 1 越好；衡量结构保持能力"},
        {"key": "mse", "label": "MSE",
         "desc": "均方误差，越低越好；对像素级偏差敏感"},
        {"key": "fid", "label": "FID",
         "desc": "Frechet Inception Distance，越低越好；衡量生成分布与真实"
                 "分布的差异，需要 Inception-V3 权重"},
        {"key": "is", "label": "Inception Score",
         "desc": "生成图像的类别可辨识度与多样性，越高越好；需要 Inception-V3"},
        {"key": "d_loss/g_loss", "label": "对抗损失",
         "desc": "训练过程监控：理想状态 D/G 损失围绕平衡点波动"},
        {"key": "rec_loss", "label": "重构损失",
         "desc": "AE/VAE/AAE 的输入-重建误差"},
    ]}
