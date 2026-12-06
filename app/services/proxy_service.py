# -*- coding: utf-8 -*-
"""代理设置：proxy.json 持久化 + 环境变量应用 + 连通性测试

浏览器/前端不经过代理；代理用于 torchvision 数据集下载、pip 等后端网络请求。
"""
import json
import os
import time
import urllib.request

from config import BASE_DIR

PROXY_FILE = BASE_DIR / "proxy.json"
_DEFAULT = {"enabled": False, "http": "", "https": "", "no_proxy":
            "127.0.0.1,localhost"}


def load():
    if not PROXY_FILE.is_file():
        return dict(_DEFAULT)
    try:
        data = json.loads(PROXY_FILE.read_text(encoding="utf-8"))
        cfg = dict(_DEFAULT)
        cfg.update({k: data.get(k, cfg[k]) for k in cfg})
        return cfg
    except Exception:
        return dict(_DEFAULT)


def save(cfg):
    data = dict(_DEFAULT)
    data.update({
        "enabled": bool(cfg.get("enabled")),
        "http": str(cfg.get("http") or "").strip(),
        "https": str(cfg.get("https") or "").strip(),
        "no_proxy": str(cfg.get("no_proxy") or _DEFAULT["no_proxy"]).strip(),
    })
    PROXY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    apply(data)
    return data


def apply(cfg=None):
    """把代理写入环境变量（HTTP(S)_PROXY 大小写都设置）"""
    cfg = cfg or load()
    keys = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
    if cfg.get("enabled") and (cfg.get("http") or cfg.get("https")):
        http = cfg.get("http") or cfg.get("https")
        https = cfg.get("https") or cfg.get("http")
        for k in ("HTTP_PROXY", "http_proxy"):
            os.environ[k] = http
        for k in ("HTTPS_PROXY", "https_proxy"):
            os.environ[k] = https
        os.environ["NO_PROXY"] = cfg.get("no_proxy") or "127.0.0.1,localhost"
        os.environ["no_proxy"] = os.environ["NO_PROXY"]
    else:
        for k in keys:
            os.environ.pop(k, None)
    return cfg


def test(cfg=None, url="https://www.baidu.com", timeout=8):
    cfg = cfg or load()
    proxy = None
    if cfg.get("enabled") and (cfg.get("http") or cfg.get("https")):
        proxy = cfg.get("https") or cfg.get("http")
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler(
            {"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
        return {"ok": True, "status": status, "url": url,
                "latency_ms": round((time.time() - t0) * 1000),
                "proxy": proxy or "direct"}
    except Exception as e:
        return {"ok": False, "url": url, "proxy": proxy or "direct",
                "latency_ms": round((time.time() - t0) * 1000),
                "error": f"{type(e).__name__}: {e}"}
