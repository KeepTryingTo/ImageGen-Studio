# -*- coding: utf-8 -*-
"""图像生成（GAN）自动训练和推理框架 — FastAPI 入口

启动: python main.py  →  http://127.0.0.1:8070
"""
import shutil
import sys
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List

import uvicorn
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from config import (IMAGE_EXTS, RESULTS_DIR, RUNS_DIR, STATIC_DIR,
                    UPLOAD_DATASET_DIR, UPLOAD_MODEL_DIR, WEIGHT_EXTS)
from app.core.backend_log import install as install_backend_log

# 后台日志分流须在 uvicorn 日志配置前安装
install_backend_log()

# 代理设置须在 torch/torchvision 首次网络请求前应用
from app.services.proxy_service import apply as _apply_proxy
_apply_proxy()

_available_routers = []
for _name in ("gan", "data", "system"):
    try:
        _mod = __import__(f"app.routers.{_name}", fromlist=[_name])
        _available_routers.append(_mod)
    except ImportError as e:
        print(f"[WARN] {_name} router unavailable: {e}")

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(_app):
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from app.core.registry import ensure_scanned
    names = ensure_scanned()
    print(f"[startup] 自定义模型: {names or '无'}")
    yield
    from app.core.task_manager import task_manager
    task_manager.shutdown(timeout=10)


class SafeJSONResponse(JSONResponse):
    """JSON response that never fails on NaN/Inf (converted to null)."""

    def render(self, content):
        from app.core.task_manager import _json_safe
        return super().render(_json_safe(content))


app = FastAPI(
    title="图像生成自动训练和推理框架",
    description="GAN / 生成模型图像生成全流程平台：38 种算法、训练/推理/ONNX 部署/测试四模式，"
                "支持 Diffusion 训练、采样与加噪/去噪演变可视化",
    version="1.0.0",
    default_response_class=SafeJSONResponse,
    lifespan=lifespan)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"])


@app.middleware("http")
async def _static_no_cache(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


for _router_mod in _available_routers:
    app.include_router(_router_mod.router)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


# ------------------------- 上传 / 删除 -------------------------
_MAX_ZIP_UNCOMPRESSED = 20 * 1024 ** 3
_MAX_ZIP_ENTRIES = 200000
_MAX_MODEL_BYTES = 2 * 1024 ** 3

# 任务参数中可能出现文件/目录路径的键（删除资源前做占用检查）
_PATH_KEYS = ("dataset_path", "dataset_dir", "dataset_path_b", "source",
              "npy_dir", "mat_dir", "img_dir", "image_dir", "label_dir",
              "vis_dir", "weight_path", "resume_weight", "weight_path_b")


def _safe_name(name, allow_exts=None):
    safe = Path(str(name or "")).name
    if not safe:
        raise HTTPException(400, "文件名无效")
    if allow_exts is not None:
        low = safe.lower()
        # .pth.tar 这类复合后缀不能用 Path.suffix 判断
        if not any(low.endswith(str(ext).lower()) for ext in allow_exts):
            raise HTTPException(
                400, f"不支持的文件格式: {Path(safe).suffix}，"
                     f"支持: {sorted(allow_exts)}")
    return safe


def _save_upload(file: UploadFile, dest: Path):
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)


def _ensure_path_not_in_use(target):
    """资源被运行中/排队任务引用时拒绝删除（数据集目录或权重文件）"""
    from app.core.task_manager import task_manager
    import json
    target = Path(target).resolve()
    for t in task_manager.list():
        if t.get("status") not in ("running", "queued", "pending"):
            continue
        try:
            save_dir = Path(t["save_dir"]).resolve()
            if target == save_dir or save_dir in target.parents:
                raise HTTPException(
                    400, f"训练产物正在被运行中任务使用: {t['name']}，"
                         f"请先停止该任务")
        except OSError:
            pass
        try:
            params = json.loads(
                (Path(t["save_dir"]) / "params.json").read_text(
                    encoding="utf-8"))
        except Exception:
            continue
        for key in _PATH_KEYS:
            raw = params.get(key) or ""
            if not raw:
                continue
            try:
                p = Path(str(raw)).resolve()
            except (OSError, ValueError):
                continue
            if p == target or target in p.parents or p in target.parents:
                raise HTTPException(
                    400, f"资源正在被任务使用: {t['name']}（{key}={raw}），"
                         f"请先停止该任务")


def _extract_zip(tmp_zip, dest_dir):
    import stat as _stat
    dest_root = Path(dest_dir).resolve()
    with zipfile.ZipFile(tmp_zip) as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_ZIP_ENTRIES:
            raise ValueError(f"zip 条目数 {len(infos)} 超过上限，已拒绝")
        total = sum(i.file_size for i in infos)
        if total > _MAX_ZIP_UNCOMPRESSED:
            raise ValueError("解压后体积超过上限，已拒绝")
        for info in infos:
            mode = (info.external_attr >> 16) & 0xFFFF
            if mode and _stat.S_ISLNK(mode):
                raise ValueError(f"zip 包含符号链接，已拒绝: {info.filename}")
            target = (dest_root / info.filename).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"zip 条目路径越界，已拒绝: {info.filename}")
        for info in infos:
            zf.extract(info, dest_root)
    # 单一顶层目录 → 下探一层，便于数据集直接使用
    entries = [p for p in dest_dir.iterdir() if not p.name.startswith("__")]
    if len(entries) == 1 and entries[0].is_dir():
        inner = entries[0]
        for p in list(inner.iterdir()):
            dst = dest_dir / p.name
            if dst.exists():
                dst = dest_dir / f"{p.name}_{uuid.uuid4().hex[:4]}"
            shutil.move(str(p), str(dst))
        try:
            inner.rmdir()
        except OSError:
            pass


@app.post("/api/upload/model")
async def upload_model(file: UploadFile = File(...)):
    """上传生成器/判别器权重（.pth/.pt/.ckpt）"""
    safe = _safe_name(file.filename, WEIGHT_EXTS)
    dest = UPLOAD_MODEL_DIR / (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid.uuid4().hex[:4]}_{safe}")
    await run_in_threadpool(_save_upload, file, dest)
    if dest.stat().st_size > _MAX_MODEL_BYTES:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"权重文件超过上限 "
                                f"{_MAX_MODEL_BYTES // 1024 ** 3} GB")
    # torch.save(model) 保存的完整模块 → 转为可移植 state_dict checkpoint
    from app.services.gan_generate import normalize_weight_file
    converted = await run_in_threadpool(normalize_weight_file, dest)
    return {"ok": True, "name": dest.name, "path": str(dest),
            "size_mb": round(dest.stat().st_size / 1048576, 2),
            "converted": converted is not None,
            "config": converted or {}}


@app.post("/api/upload/dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """上传图片数据集 zip（任意层级，递归读取图片）"""
    if not str(file.filename or "").lower().endswith(".zip"):
        raise HTTPException(400, "请上传 zip 格式的数据集压缩包")
    import re as _re
    name = _re.sub(r"[^\w\-]+", "_", Path(file.filename).stem)[:80] or "dataset"
    tmp_zip = UPLOAD_DATASET_DIR / f"_tmp_{uuid.uuid4().hex[:8]}_{name}.zip"
    await run_in_threadpool(_save_upload, file, tmp_zip)
    if tmp_zip.stat().st_size > _MAX_ZIP_UNCOMPRESSED:
        tmp_zip.unlink(missing_ok=True)
        raise HTTPException(400, "压缩包体积超过上限，已拒绝")
    dest_dir = None
    try:
        i = 1
        while True:
            dest_dir = UPLOAD_DATASET_DIR / (name if i == 1
                                             else f"{name}_{i - 1}")
            try:
                dest_dir.mkdir(parents=True)
                break
            except FileExistsError:
                i += 1
        try:
            await run_in_threadpool(_extract_zip, tmp_zip, dest_dir)
        except ValueError as e:
            shutil.rmtree(dest_dir, ignore_errors=True)
            raise HTTPException(400, str(e))
        except zipfile.BadZipFile:
            shutil.rmtree(dest_dir, ignore_errors=True)
            raise HTTPException(400, "无效的 zip 文件")
        except Exception:
            shutil.rmtree(dest_dir, ignore_errors=True)
            raise
    finally:
        tmp_zip.unlink(missing_ok=True)

    imgs = [p for p in dest_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not imgs:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise HTTPException(400, "压缩包中没有图片文件")
    from app.services.datasets import preview_image_b64
    return {"ok": True, "name": dest_dir.name, "path": str(dest_dir),
            "num_images": len(imgs),
            "preview": await run_in_threadpool(preview_image_b64, dest_dir)}


def _delete_upload_dataset(name: str):
    if not name or "/" in name or "\\" in name or ".." in name or \
            name.startswith(("_tmp", "_dl", "_prep")):
        raise HTTPException(400, f"无效的数据集名称: {name}")
    target = (UPLOAD_DATASET_DIR / name).resolve()
    if target.parent != UPLOAD_DATASET_DIR.resolve() or not target.is_dir():
        raise HTTPException(404, f"数据集不存在: {name}")
    _ensure_path_not_in_use(target)
    try:
        shutil.rmtree(target)
    except OSError as e:
        raise HTTPException(500, f"删除失败: {e}")
    return name


def _delete_weight_file(path: str):
    if not path:
        raise HTTPException(400, "缺少权重路径")
    target = Path(path).resolve()
    allowed = (UPLOAD_MODEL_DIR.resolve(), RUNS_DIR.resolve())
    if not any(target == root or root in target.parents for root in allowed):
        raise HTTPException(400, f"权重路径不在允许目录内: {path}")
    if not any(target.name.lower().endswith(ext) for ext in WEIGHT_EXTS):
        raise HTTPException(400, f"不是可删除的权重文件: {target.name}")
    if not target.is_file():
        raise HTTPException(404, f"权重不存在: {path}")
    _ensure_path_not_in_use(target)
    try:
        target.unlink()
    except OSError as e:
        raise HTTPException(500, f"删除失败: {e}")
    return str(target)


def _batch_delete(items, delete_one, label):
    """逐个删除，单项失败不影响其余，返回成功/失败明细。"""
    if not items:
        raise HTTPException(400, f"未选择任何{label}")
    if len(items) > 1000:
        raise HTTPException(400, f"单次最多删除 1000 个{label}")
    deleted, failed, seen = [], [], set()
    for item in items:
        if not isinstance(item, str) or item in seen:
            continue
        seen.add(item)
        try:
            deleted.append(delete_one(item))
        except HTTPException as e:
            failed.append({"name": item, "error": e.detail})
    return {"ok": not failed, "deleted": deleted, "failed": failed}


@app.delete("/api/upload/dataset/{name}")
def delete_upload_dataset(name: str):
    return {"ok": True, "deleted": _delete_upload_dataset(name)}


@app.post("/api/upload/datasets/delete")
def delete_upload_datasets(names: List[str] = Body(..., embed=True)):
    """批量删除上传数据集"""
    return _batch_delete(names, _delete_upload_dataset, "数据集")


@app.delete("/api/upload/model/{name}")
def delete_upload_model(name: str):
    if not name or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, f"无效的权重名称: {name}")
    target = (UPLOAD_MODEL_DIR / name).resolve()
    if target.parent != UPLOAD_MODEL_DIR.resolve() or not target.is_file():
        raise HTTPException(404, f"权重不存在: {name}")
    _ensure_path_not_in_use(target)
    try:
        target.unlink()
    except OSError as e:
        raise HTTPException(500, f"删除失败: {e}")
    return {"ok": True, "deleted": name}


@app.post("/api/upload/models/delete")
def delete_upload_models(names: List[str] = Body(..., embed=True)):
    """批量删除上传权重（按文件名）"""
    def _one(name):
        return delete_upload_model(name)["deleted"]

    return _batch_delete(names, _one, "权重")


@app.get("/api/weights/download")
def download_weight(path: str):
    """下载上传权重或训练产物权重。"""
    if not path:
        raise HTTPException(400, "缺少权重路径")
    target = Path(path).resolve()
    allowed = (UPLOAD_MODEL_DIR.resolve(), RUNS_DIR.resolve())
    if not any(target == root or root in target.parents for root in allowed):
        raise HTTPException(400, f"权重路径不在允许目录内: {path}")
    if not any(target.name.lower().endswith(ext) for ext in WEIGHT_EXTS):
        raise HTTPException(400, f"不是可下载的权重文件: {target.name}")
    if not target.is_file():
        raise HTTPException(404, f"权重不存在: {path}")
    return FileResponse(str(target), filename=target.name,
                        media_type="application/octet-stream")


@app.delete("/api/weights")
def delete_weight(path: str):
    """删除上传权重或训练产物权重（仅限 uploads/models 与 runs/ 内 .pth 等）"""
    return {"ok": True, "deleted": _delete_weight_file(path)}


@app.post("/api/weights/delete")
def delete_weights(paths: List[str] = Body(..., embed=True)):
    """批量删除权重（支持上传权重与训练产物权重）"""
    return _batch_delete(paths, _delete_weight_file, "权重")


@app.get("/api/uploads")
def list_uploads():
    models = [{"name": p.name, "path": str(p),
               "size_mb": round(p.stat().st_size / 1048576, 2)}
              for p in sorted(UPLOAD_MODEL_DIR.iterdir())
              if p.is_file() and not p.name.startswith((".", "_"))]
    datasets = []
    for p in sorted(UPLOAD_DATASET_DIR.iterdir()):
        if p.is_dir() and not p.name.startswith("_"):
            n = sum(1 for x in p.rglob("*")
                    if x.is_file() and x.suffix.lower() in IMAGE_EXTS)
            datasets.append({"name": p.name, "path": str(p),
                             "num_images": n})
    trained = [p for p in RUNS_DIR.rglob("*.pth") if p.is_file()]
    trained.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    from app.core.task_manager import parse_weight_role
    from app.services.builtin_datasets import list_builtins
    trained_weights = [{
        "name": p.name, "path": str(p),
        "run": p.parent.name, "role": parse_weight_role(p),
        "size_mb": round(p.stat().st_size / 1048576, 2),
    } for p in trained[:300]]
    return {"models": models, "datasets": datasets,
            "builtins": list_builtins(),
            "trained_weights": trained_weights}


@app.get("/api/devices")
def devices():
    out = [{"id": "cpu", "label": "CPU"}]
    has_gpu = False
    try:
        import torch
        tv = torch.__version__
        has_gpu = torch.cuda.is_available()
        if has_gpu:
            out.append({"id": "cuda", "label": "GPU 0"})
            for i in range(1, torch.cuda.device_count()):
                out.append({"id": f"cuda:{i}", "label": f"GPU {i}"})
    except Exception:
        tv = "unknown"
    return {"devices": out, "torch_version": tv, "cuda_available": has_gpu}


@app.get("/api/frameworks")
def frameworks():
    try:
        import torch
        pt_ok, tv = True, torch.__version__
    except Exception:
        pt_ok, tv = False, "not installed"
    return {"current": "pytorch" if pt_ok else "none",
            "frameworks": [{"key": "pytorch", "label": "PyTorch",
                            "available": pt_ok, "version": tv,
                            "desc": "PyTorch 引擎（GAN / 生成模型图像生成）"}]}


@app.get("/api/domains")
def domains():
    return {"title": "图像生成自动训练和推理框架",
            "domains": [
                {"key": "gan_image", "label": "GAN 图像生成",
                 "available": True, "api": "/api/gan/train/tasks"},
                {"key": "diffusion", "label": "Diffusion 图像生成",
                 "available": True, "api": "/api/gan/diffusion/forward",
                 "desc": "DDPM / DDIM / ADM / FastDPM / LDM / Stable Diffusion / SDXL / ControlNet，支持加噪/去噪演变可视化"}]}


if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser(add_help=False)
    _parser.add_argument("--port", type=int, default=8070)
    _args, _ = _parser.parse_known_args()
    uvicorn.run("main:app", host="127.0.0.1", port=_args.port, reload=False)
