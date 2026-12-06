# -*- coding: utf-8 -*-
"""数据模块：目录浏览、预览、统计、预处理任务、数据集打包下载"""
import io
import shutil
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask

from app.core.task_manager import task_manager
from app.services.builtin_datasets import (builtin_info, builtin_preview,
                                           builtin_root, list_builtins)
from app.services.builtin_registry import get_spec
from app.services.image_visualize import visualize as visualize_images
from app.services.visual_io import zip_images
from app.services.datasets import (dataset_stats, preview_image_b64,
                                   resolve_dataset_path)
from app.services.preprocess_service import (dataset_tree, preview_gallery,
                                             run_preprocess)
from app.services.schemas import PreprocessParams
from config import UPLOAD_DATASET_DIR

router = APIRouter(prefix="/api/data", tags=["data"])

_PREPROCESS_KIND = "data_preprocess"


def _resolve(path_or_name):
    try:
        return resolve_dataset_path(path_or_name)
    except Exception as e:
        raise HTTPException(404, str(e))


def _builtin_name(path):
    raw = str(path or "")
    if raw.startswith("builtin:"):
        return raw.split(":", 1)[1]
    return None


@router.get("/builtins")
def builtins():
    """常用内置数据集（MNIST / CIFAR-10）状态与元信息"""
    return {"datasets": list_builtins()}


@router.get("/tree")
def tree(path: str = "", rel: str = ""):
    name = _builtin_name(path)
    if name:
        try:
            root = builtin_root(name)
            info = builtin_info(name)
        except Exception as e:
            raise HTTPException(404, str(e))
        try:
            return {"root": str(root), "name": info["label"],
                    "builtin": True, "info": info,
                    **dataset_tree(root, rel)}
        except Exception as e:
            raise HTTPException(400, str(e))
    root = _resolve(path)
    try:
        return {"root": str(root), "name": Path(root).name,
                **dataset_tree(root, rel)}
    except Exception as e:
        raise HTTPException(400, str(e))


@router.get("/preview")
def preview(path: str = "", n: int = 24):
    name = _builtin_name(path)
    if name:
        try:
            return {"root": str(builtin_root(name)),
                    "builtin": True, "info": builtin_info(name),
                    "images": builtin_preview(name, n)}
        except Exception as e:
            raise HTTPException(400, str(e))
    root = _resolve(path)
    return {"root": str(root), "images": preview_gallery(root, n)}


@router.post("/visualize")
def visualize(body: dict):
    try:
        return visualize_images(
            mode=(body or {}).get("mode", "folder"),
            path=(body or {}).get("path") or "",
            image_b64=(body or {}).get("image_b64"),
            n=int((body or {}).get("n") or 5),
            save=bool((body or {}).get("save")),
            output_dir=(body or {}).get("output_dir"))
    except Exception as e:
        raise HTTPException(400, str(e))


@router.post("/images/zip")
def images_zip(body: dict):
    try:
        data = zip_images((body or {}).get("images") or [])
    except Exception as e:
        raise HTTPException(400, str(e))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        io.BytesIO(data), media_type="application/zip",
        headers={"Content-Disposition":
                 f'attachment; filename="images_{stamp}.zip"'})


@router.get("/stats")
def stats(path: str = ""):
    name = _builtin_name(path)
    if name:
        try:
            info = builtin_info(name)
            images = builtin_preview(name, 1)
            return {**info, "preview": images[0]["b64"] if images else ""}
        except Exception as e:
            raise HTTPException(400, str(e))
    root = _resolve(path)
    return {"root": str(root), **dataset_stats(root),
            "preview": preview_image_b64(root)}


@router.get("/analyze")
def analyze(path: str = ""):
    """检测数据集结构（无条件 / 条件 / 翻译 / 超分）及是否符合统一格式"""
    name = _builtin_name(path)
    if name:
        try:
            info = builtin_info(name)
            return {
                **info,
                "task": "conditional",
                "layout": "torchvision（框架自动归一化）",
                "unified": True,
                "num_images": info.get("num_images"),
                "num_classes": info.get("num_classes", 0),
                "classes": info.get("classes", []),
                "notes": ["内置数据集由框架自动读取/归一化，无需手动转换结构。"],
                "expected": {
                    "required": ["torchvision 原生 idx / pickle 批次"],
                    "note": "训练时框架自动映射为图像张量与类别标签。",
                },
            }
        except Exception as e:
            raise HTTPException(400, str(e))
    from app.services.dataset_format import analyze_dataset
    root = _resolve(path)
    try:
        return analyze_dataset(root)
    except Exception as e:
        raise HTTPException(400, f"数据集结构检测失败: {e}")


@router.post("/preprocess")
def preprocess(params: PreprocessParams):
    body = params.model_dump() if hasattr(params, "model_dump") else params.dict()
    body["source"] = str(_resolve(body["source"]))
    saved = UPLOAD_DATASET_DIR / (
        f"_prep_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid.uuid4().hex[:4]}")
    saved.mkdir(parents=True, exist_ok=True)
    task = task_manager.create(saved.name, _PREPROCESS_KIND, saved)
    task_manager.submit(task, run_preprocess, body)
    return {"ok": True, "task_id": task.id, "name": saved.name}


@router.get("/preprocess/tasks")
def preprocess_tasks():
    tasks = [t for t in task_manager.list()
             if t.get("kind") == _PREPROCESS_KIND]
    return {"tasks": tasks}


@router.get("/download/{name}")
def download_dataset(name: str):
    if not name or "/" in name or "\\" in name or ".." in name or \
            name.startswith(("_tmp", "_dl", "_prep")):
        raise HTTPException(400, f"无效的数据集名称: {name}")
    target = (UPLOAD_DATASET_DIR / name).resolve()
    if target.parent != UPLOAD_DATASET_DIR.resolve() or not target.is_dir():
        raise HTTPException(404, f"数据集不存在: {name}")
    tmp_zip = UPLOAD_DATASET_DIR / f"_dl_{uuid.uuid4().hex[:8]}_{name}.zip"

    def _zip():
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(target.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(target.parent))

    try:
        _zip()
    except Exception as e:
        tmp_zip.unlink(missing_ok=True)
        raise HTTPException(500, f"打包失败: {e}")
    return FileResponse(str(tmp_zip), filename=f"{name}.zip",
                        media_type="application/zip",
                        background=BackgroundTask(
                            lambda: tmp_zip.unlink(missing_ok=True)))


def _delete_builtin_cache(name: str):
    key = str(name).lower()
    spec = get_spec(key)
    if not spec:
        raise HTTPException(404, f"未知内置数据集: {name}")
    root = builtin_root(key)
    if not root.exists():
        raise HTTPException(404, f"内置数据集缓存不存在: {name}")
    import json
    for t in task_manager.list():
        if t.get("status") not in ("running", "queued", "pending"):
            continue
        try:
            params = json.loads(
                (Path(t["save_dir"]) / "params.json").read_text(
                    encoding="utf-8"))
        except Exception:
            continue
        if str(params.get("dataset") or "") == key:
            raise HTTPException(
                400, f"数据集正在被任务使用: {t['name']}，请先停止该任务")
        dp = params.get("dataset_path")
        if dp:
            try:
                if Path(dp).resolve() == root.resolve():
                    raise HTTPException(
                        400, f"数据集正在被任务使用: {t['name']}，请先停止该任务")
            except OSError:
                pass
    try:
        shutil.rmtree(root)
    except OSError as e:
        raise HTTPException(500, f"删除缓存失败: {e}")
    return key


@router.delete("/builtin/{name}")
def delete_builtin(name: str):
    """删除内置数据集本地缓存（下次训练会重新下载）"""
    key = _delete_builtin_cache(name)
    return {"ok": True, "deleted": key, "path": str(builtin_root(key))}


@router.post("/builtins/delete")
def delete_builtins(keys: List[str] = Body(..., embed=True)):
    """批量删除内置数据集本地缓存"""
    if not keys:
        raise HTTPException(400, "未选择任何内置数据集")
    if len(keys) > 1000:
        raise HTTPException(400, "单次最多删除 1000 个内置数据集")
    deleted, failed, seen = [], [], set()
    for key in keys:
        if not isinstance(key, str) or key in seen:
            continue
        seen.add(key)
        try:
            deleted.append(_delete_builtin_cache(key))
        except HTTPException as e:
            failed.append({"name": key, "error": e.detail})
    return {"ok": not failed, "deleted": deleted, "failed": failed}


@router.delete("/preprocess/{task_id}")
def delete_preprocess(task_id: str, artifacts: bool = True):
    if not task_manager.delete(task_id, artifacts=artifacts):
        raise HTTPException(400, "任务不存在或仍在运行")
    return {"ok": True}
