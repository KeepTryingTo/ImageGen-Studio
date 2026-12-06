# -*- coding: utf-8 -*-
"""GAN 图像生成 API：训练 / 推理 / 部署 / 测试 / 画廊 / 任务管理"""
import json
import re
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from app.core.optim_builders import OPTIMIZER_DEFAULTS, torch_optimizers
from app.core.registry import (canonical_model_name, ensure_scanned,
                               list_models)
from app.core.task_manager import (find_last_weights, parse_weight_role,
                                   task_manager)
from app.services.gan_generate import (generate_images,
                                       generate_images_folder, latent_walk)
from app.services.gan_losses import list_losses
from app.services.onnx_service import export_onnx, list_onnx_models, onnx_infer
from app.services.schemas import (GenerateParams, GanTrainParams,
                                  OnnxExportParams, OnnxInferParams,
                                  TestParams)
from app.services.test_service import run_test
from app.services.validation import (ensure_dataset_dir,
                                     validate_dataset_for_model,
                                     validate_model_config)
from config import (DATASET_PRESETS, DEFAULT_TRAIN, IMAGE_EXTS, RUNS_DIR,
                    UPLOAD_DATASET_DIR, UPLOAD_MODEL_DIR)

router = APIRouter(prefix="/api/gan", tags=["gan"])

_TRAIN_KIND = "gan_train"
_TEST_KIND = "gan_test"
_SAFE_NAME = re.compile(r"[^\w\-]+", re.UNICODE)


def _resolve_dataset(path_or_name):
    raw = str(path_or_name or "").strip()
    if not raw:
        return ""
    p = Path(raw)
    if p.is_dir():
        return str(p)
    candidate = (UPLOAD_DATASET_DIR / raw).resolve()
    if candidate.parent == UPLOAD_DATASET_DIR.resolve() and candidate.is_dir():
        return str(candidate)
    return raw


def _resolve_weight(path_or_name):
    raw = str(path_or_name or "").strip()
    if not raw:
        raise HTTPException(400, "缺少权重路径")
    p = Path(raw)
    if p.is_file():
        return str(p)
    candidate = (UPLOAD_MODEL_DIR / raw).resolve()
    if candidate.parent == UPLOAD_MODEL_DIR.resolve() and candidate.is_file():
        return str(candidate)
    hits = [x for x in RUNS_DIR.rglob(Path(raw).name) if x.is_file()]
    if hits:
        return str(max(hits, key=lambda x: x.stat().st_mtime))
    raise HTTPException(404, f"权重不存在: {raw}")


def _unique_dir(kind, name):
    """同名运行目录已存在时追加时间后缀（同一秒内冲突再加 _1/_2）"""
    base = RUNS_DIR / kind
    base.mkdir(parents=True, exist_ok=True)
    safe = _SAFE_NAME.sub("_", str(name or "run")).strip("_") or "run"
    dest = base / safe
    try:
        dest.mkdir(parents=True)
        return dest
    except FileExistsError:
        pass
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    i = 1
    while True:
        dest = base / (f"{safe}_{stamp}" if i == 1
                       else f"{safe}_{stamp}_{i - 1}")
        try:
            dest.mkdir(parents=True)
            return dest
        except FileExistsError:
            i += 1


def _devices():
    out = [{"id": "cpu", "label": "CPU"}]
    cuda = False
    try:
        import torch
        cuda = torch.cuda.is_available()
        if cuda:
            for i in range(torch.cuda.device_count()):
                out.append({"id": f"cuda:{i}", "label": f"GPU {i}"})
        version = torch.__version__
    except Exception:
        version = "not installed"
    return out, cuda, version


_IMAGE_DATASETS = [k for k, v in DATASET_PRESETS.items()
                   if v.get("builtin")] + ["folder"]

CATEGORY_DEFS = [
    {"key": "unconditional", "label": "无条件生成", "kind": "unconditional",
     "desc": "随机噪声 → 图像：FC-GAN / DCGAN / WGAN-GP / ProGAN / StyleGAN",
     "datasets": _IMAGE_DATASETS,
     "order": ["gan", "dcgan", "wgangp", "progan", "stylegan"]},
    {"key": "conditional", "label": "有条件生成", "kind": "conditional",
     "desc": "噪声 + 类别标签 → 指定类别图像：CGAN-FC / CGAN-CNN",
     "datasets": _IMAGE_DATASETS,
     "order": ["cgan_fc", "cgan_cnn"]},
    {"key": "reconstruction", "label": "重构", "kind": "autoencoder",
     "desc": "图像 → 潜在编码 → 重建：AE / DAE / Dropout-AE / VAE / AAE",
     "datasets": _IMAGE_DATASETS,
     "order": ["ae", "dae", "dropout_ae", "vae", "aae"]},
    {"key": "translation", "label": "风格迁移 / 图像翻译",
     "kind": "img2img",
     "desc": "成对 / 无配对域转换：Pix2Pix / CycleGAN / DualGAN / DiscoGAN",
     "datasets": ["paired", "cycle"],
     "order": ["pix2pix", "cyclegan", "dualgan", "discogan"]},
    {"key": "coupled", "label": "双域耦合生成",
     "kind": "cogan",
     "desc": "随机噪声 → 两个域的耦合图像：CoGAN",
     "datasets": ["paired", "cycle"],
     "order": ["cogan"]},
    {"key": "multidomain", "label": "多域风格迁移",
     "kind": "multidomain",
     "desc": "图像 + 多域标签 → 指定域风格图像：StarGAN / StarGANv2",
     "datasets": _IMAGE_DATASETS,
     "order": ["stargan", "starganv2"]},
    {"key": "text2img", "label": "文本生成图像",
     "kind": "text2img",
     "desc": "文本描述 → 图像：AttnGAN / MirrorGAN / DF-GAN / StackGAN / HDGAN / GALIP / RATLIP",
     "datasets": ["text2img"],
     "order": ["attngan", "mirrorgan", "dfgan", "stackgan", "stackgan_v2",
               "hdgan", "galip", "ratlip"]},
    {"key": "diffusion", "label": "Diffusion 扩散生成",
     "kind": "diffusion",
     "desc": "加噪/去噪扩散：DDPM / DDIM / ADM / FastDPM / LDM / Stable Diffusion / SDXL / ControlNet",
     "datasets": _IMAGE_DATASETS + ["text2img"],
     "order": ["ddpm", "ddim", "adm", "fastdpm", "ldm",
               "stable_diffusion", "sdxl", "controlnet"]},
    {"key": "superres", "label": "超分辨率", "kind": "superres",
     "desc": "低分辨率 → 高分辨率：SRGAN（2× / 4×）",
     "datasets": ["sr"], "order": ["srgan"]},
]


def _categories(models):
    out = []
    for c in CATEGORY_DEFS:
        available = [m["name"] for m in models if m.get("category") == c["key"]]
        order = [n for n in c.get("order", []) if n in available]
        order += [n for n in available if n not in order]
        if not order:
            continue
        out.append({**c, "algorithms": order, "default_model": order[0],
                    "default_dataset": c["datasets"][0]})
    return out


@router.get("/options")
def options():
    ensure_scanned()
    devices, cuda, tv = _devices()
    datasets = []
    for k, v in DATASET_PRESETS.items():
        datasets.append({"key": k, **v})
    models = list_models()
    return {
        "task": {"key": "gan_image", "label": "GAN / 生成模型图像生成"},
        "algorithms": models,
        "categories": _categories(models),
        "models": models,
        "datasets": datasets,
        "optimizers": torch_optimizers(),
        "optimizer_defaults": OPTIMIZER_DEFAULTS,
        "losses": list_losses(),
        "schedulers": [
            {"key": "", "label": "不启用"},
            {"key": "cosine", "label": "Cosine 余弦退火"},
            {"key": "step", "label": "Step 阶梯"},
            {"key": "multistep", "label": "MultiStep 多阶梯"},
            {"key": "poly", "label": "Poly 多项式衰减"},
            {"key": "exponential", "label": "Exponential 指数衰减"},
        ],
        "devices": devices, "cuda_available": cuda, "torch_version": tv,
        "defaults": DEFAULT_TRAIN,
        "metrics": [
            {"key": "psnr", "label": "PSNR 峰值信噪比"},
            {"key": "ssim", "label": "SSIM 结构相似度"},
            {"key": "mse", "label": "MSE 均方误差"},
            {"key": "fid", "label": "FID（生成质量，需 Inception）"},
            {"key": "is", "label": "Inception Score（需 Inception）"},
        ],
        "uploads": {"datasets": _list_uploaded_datasets(),
                    "weights": _list_uploaded_weights()},
        "trained_weights": _list_trained_weights(limit=200),
        "onnx_models": list_onnx_models(),
        "learning_map": _learning_map(),
        "learning_resources": _learning_resources(),
    }


def _learning_map():
    """学习路径（前端学习版图页）"""
    return [
        {"stage": "入门", "algorithms": ["gan", "dcgan"],
         "desc": "先理解生成器/判别器对抗与卷积生成"},
        {"stage": "改进训练", "algorithms": ["wgangp", "wgan_div", "softmax_gan",
                                          "cgan_fc", "cgan_cnn"],
         "desc": "Wasserstein/散度稳定性与条件控制"},
        {"stage": "表示学习", "algorithms": ["ae", "dae", "dropout_ae", "vae", "aae"],
         "desc": "编码器-解码器、潜在空间与对抗正则"},
        {"stage": "图像翻译", "algorithms": ["pix2pix", "cyclegan", "dualgan",
                                          "discogan", "cogan", "srgan"],
         "desc": "成对/无配对翻译、双域耦合与超分辨率"},
        {"stage": "多域与风格", "algorithms": ["stargan", "starganv2", "progan",
                                          "stylegan"],
         "desc": "多域属性迁移、风格注入与渐进式可控生成"},
        {"stage": "文本生成图像", "algorithms": ["attngan", "mirrorgan", "dfgan",
                                           "stackgan", "stackgan_v2", "hdgan",
                                           "galip", "ratlip"],
         "desc": "文本编码、词注意力、仿射调制与风格映射文生图"},
        {"stage": "Diffusion 扩散", "algorithms": ["ddpm", "ddim", "adm",
                                            "fastdpm", "ldm",
                                            "stable_diffusion", "sdxl",
                                            "controlnet"],
         "desc": "加噪/去噪扩散、潜空间扩散、文本/控制条件与演变可视化"},
    ]


def _learning_resources():
    """作者 CSDN / 哔哩哔哩中与图像生成相关的学习资源"""
    csdn = "https://blog.csdn.net/Keep_Trying_Go/article/details/"
    bili = "https://www.bilibili.com/video/"
    return {
        "profiles": [
            {"platform": "csdn", "label": "CSDN 博客 · Keep_Trying_Go",
             "url": "https://blog.csdn.net/Keep_Trying_Go?type=blog"},
            {"platform": "bilibili", "label": "哔哩哔哩空间 · keep_trying_go",
             "url": "https://space.bilibili.com/625095571"},
        ],
        "items": [
            {"platform": "csdn", "group": "GAN 基础",
             "title": "GAN 原理及 PyTorch 框架实现",
             "url": csdn + "130362296",
             "desc": "生成器/判别器对抗、BCE 损失与训练流程，本框架 FC-GAN 的入门来源。",
             "tags": ["GAN", "PyTorch", "入门"]},
            {"platform": "csdn", "group": "GAN 基础",
             "title": "Pytorch 框架实现 DCGAN",
             "url": csdn + "130402245",
             "desc": "转置卷积生成器 + 卷积判别器，从 4×4 特征逐步生成彩色图像。",
             "tags": ["DCGAN", "卷积", "图像生成"]},
            {"platform": "csdn", "group": "GAN 进阶",
             "title": "WGAN 基本原理及 Pytorch 实现",
             "url": csdn + "130471766",
             "desc": "Wasserstein 距离、critic 与训练稳定性。",
             "tags": ["WGAN", "稳定性"]},
            {"platform": "csdn", "group": "GAN 进阶",
             "title": "Pytorch 框架实现 WGAN-GP",
             "url": csdn + "130483339",
             "desc": "梯度惩罚替代权重裁剪，本框架 wgangp 的参考实现。",
             "tags": ["WGAN-GP", "梯度惩罚"]},
            {"platform": "csdn", "group": "视觉生成",
             "title": "CycleGAN 的基本原理以及 Pytorch 实现",
             "url": csdn + "130447595",
             "desc": "无配对图像翻译、双生成器/双判别器与循环一致性。",
             "tags": ["CycleGAN", "图像翻译"]},
            {"platform": "csdn", "group": "视觉生成",
             "title": "Pytorch 框架实现 Pix2Pix（Image-to-Image）",
             "url": csdn + "130506045",
             "desc": "U-Net 生成器、PatchGAN 判别器与 L1 条件生成。",
             "tags": ["Pix2Pix", "条件生成"]},
            {"platform": "csdn", "group": "自编码器",
             "title": "自编码器原理及 Pytorch 实现（AutoEncoder）",
             "url": csdn + "130541755",
             "desc": "编码器-解码器重构与潜在表示，本框架 ae 的来源。",
             "tags": ["AE", "重构"]},
            {"platform": "csdn", "group": "自编码器",
             "title": "Pytorch 实现自编码器变种",
             "url": csdn + "130623570",
             "desc": "DAE / Dropout-AE 等重构变体与训练细节。",
             "tags": ["DAE", "自编码器"]},
            {"platform": "csdn", "group": "自编码器",
             "title": "Pytorch 框架实现 VAE（变分自编码器）",
             "url": csdn + "130654962",
             "desc": "重参数化、KL 散度与潜在空间采样。",
             "tags": ["VAE", "潜在空间"]},
            {"platform": "csdn", "group": "文生图 / 前沿",
             "title": "StyleGAN-T 文生图算法详解",
             "url": csdn + "155948705",
             "desc": "GAN 快速大规模文本生成图像：生成器/判别器改进与 FID/CLIP 评测。",
             "tags": ["StyleGAN-T", "文生图"]},
            {"platform": "csdn", "group": "文生图 / 前沿",
             "title": "基于监督对比学习的统一图像生成框架",
             "url": csdn + "155607786",
             "desc": "跨模态 + 内模态监督对比学习用于文本到图像生成。",
             "tags": ["文生图", "对比学习"]},
            {"platform": "csdn", "group": "扩散模型",
             "title": "基于扩散模型的人群计数方法（CrowdDiff）",
             "url": csdn + "157175412",
             "desc": "把密度图生成建模为去噪扩散过程，理解扩散模型的一个应用案例。",
             "tags": ["Diffusion", "应用"]},
            {"platform": "bilibili", "group": "文生图 / 评测",
             "title": "文生图 T2I-CompBench++",
             "url": bili + "BV1CUn86CEi4",
             "desc": "文本到图像生成基准与组合能力评测。",
             "tags": ["T2I", "Benchmark"]},
            {"platform": "bilibili", "group": "图像生成论文",
             "title": "Improving Image Generation with Better Captions 论文详解",
             "url": bili + "BV1crHX6rEUW",
             "desc": "通过更好的文本描述提升图像生成质量（论文精读）。",
             "tags": ["图像生成", "论文"]},
            {"platform": "bilibili", "group": "图像生成论文",
             "title": "Improving Image Generation with Better Captions（另一版本）",
             "url": bili + "BV1g8aa6REBr",
             "desc": "同一论文的另一版讲解，可对照观看。",
             "tags": ["图像生成", "论文"]},
        ],
    }


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
@router.post("/train")
def start_train(params: GanTrainParams):
    ensure_scanned()
    body = params.model_dump() if hasattr(params, "model_dump") else params.dict()
    names = {m["name"] for m in list_models()}
    raw_model = str(body["model"])
    low_model = raw_model.lower()
    body["model"] = canonical_model_name(
        low_model if low_model in names else raw_model)
    if body["model"] not in names:
        raise HTTPException(400, f"未知算法: {body['model']}")
    try:
        validate_dataset_for_model(body["model"], body["dataset"])
        preset = DATASET_PRESETS.get(body["dataset"], {})
        eff_img = int(body.get("img_size") or preset.get("img_size") or 0)
        if eff_img:
            validate_model_config(body["model"], eff_img,
                                  int(body.get("scale") or 4))
        for key in ("dataset_path", "dataset_path_b"):
            if body.get(key):
                body[key] = _resolve_dataset(body[key])
        if body["dataset"] in ("folder", "paired", "cycle", "sr", "text2img"):
            ensure_dataset_dir(body.get("dataset_path"), required=True)
        if body.get("dataset_path_b"):
            ensure_dataset_dir(body["dataset_path_b"], required=True)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if body.get("weight_path"):
        body["weight_path"] = _resolve_weight(body["weight_path"])
    if body.get("resume_weight"):
        body["resume_weight"] = _resolve_weight(body["resume_weight"])

    run_name = (body.get("run_name") or "").strip()
    if not run_name:
        ds_label = body["dataset"]
        if body.get("dataset_path") and ds_label in (
                "folder", "paired", "cycle", "sr"):
            ds_label = Path(body["dataset_path"]).name or ds_label
        run_name = f"{body['model']}_{ds_label}"
    save_dir = _unique_dir(_TRAIN_KIND, run_name)
    body["run_name"] = save_dir.name
    body["task"] = "gan_image"
    (save_dir / "params.json").write_text(
        json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")

    task = task_manager.create(save_dir.name, _TRAIN_KIND, save_dir)
    task.total_epochs = int(body["epochs"])
    from app.services.gan_train import run_gan_training
    task_manager.submit(task, run_gan_training, body)
    return {"ok": True, "task_id": task.id, "name": save_dir.name,
            "save_dir": str(save_dir), "status": task.status,
            "queue_position": task.queue_position}


@router.post("/train/resume")
def resume_train(body: dict):
    """从暂停/失败任务的 *_last.pth 继续训练（沿用原目录、原参数与历史曲线）"""
    task_id = str((body or {}).get("task_id") or "")
    t = task_manager.get(task_id)
    if t is None:
        raise HTTPException(404, "任务不存在")
    if t.status in ("pending", "queued", "running"):
        raise HTTPException(400, "任务仍在运行/排队中，无法续训")
    if t.status == "completed":
        raise HTTPException(400, "任务已完成；如需继续训练请新建任务并用产物初始化")
    if t.kind != _TRAIN_KIND:
        raise HTTPException(400, f"该任务类型不支持续训: {t.kind}")
    save_dir = Path(t.save_dir)
    # 同一目录已有运行中/排队任务时不允许重复续训
    for other in task_manager.list():
        if other.get("id") == t.id:
            continue
        if other.get("status") in ("running", "queued", "pending") and \
                Path(other.get("save_dir") or "") == save_dir:
            raise HTTPException(400, f"该训练目录已有进行中的任务: {other['name']}")
    params_f = save_dir / "params.json"
    if not params_f.is_file():
        raise HTTPException(400, f"任务目录缺少 params.json，无法续训: {save_dir}")
    try:
        params = json.loads(params_f.read_text(encoding="utf-8"))
    except Exception:
        raise HTTPException(400, "params.json 读取失败，无法续训")
    model = params.get("model")
    if not model:
        raise HTTPException(400, "params.json 缺少算法名，无法续训")
    try:
        from app.core.registry import get_algorithm_meta
        from app.services.gan_train import _roles_for
        from app.services.validation import (ensure_dataset_dir,
                                             validate_dataset_for_model)
        meta = get_algorithm_meta(model)
        validate_dataset_for_model(model, params.get("dataset"))
        if params.get("dataset") in ("folder", "paired", "cycle", "sr"):
            ensure_dataset_dir(params.get("dataset_path"), required=True)
    except Exception as e:
        raise HTTPException(400, f"续训参数校验失败: {e}")

    weights = find_last_weights(save_dir)
    roles = _roles_for(meta["family"])
    missing = [r for r in roles if r not in weights]
    if "gen" not in weights or missing:
        raise HTTPException(
            400, f"缺少可续训的 *_last.pth 组合（缺少角色: "
                 f"{missing or ['gen']}），请确认该任务已至少完成 1 个 epoch")
    if str(params.get("device", "cpu")).startswith("cuda"):
        try:
            import torch
            if not torch.cuda.is_available():
                params["device"] = "cpu"
        except Exception:
            params["device"] = "cpu"
    # 允许续训时覆盖 batch_size / device / num_workers（应对 OOM 等场景）
    for key in ("batch_size", "device", "num_workers"):
        if (body or {}).get(key) not in (None, ""):
            params[key] = body[key]
    params["resume_weight"] = str(weights["gen"])
    params["resume"] = False
    params["run_name"] = t.name
    (save_dir / ".deleted").unlink(missing_ok=True)
    task = task_manager.create(t.name, _TRAIN_KIND, save_dir)
    task.total_epochs = int(params.get("epochs") or 0)
    # 同一目录的旧暂停/失败记录合并成新续训任务，避免历史里出现同名重复项
    task_manager.delete(t.id, artifacts=False)
    from app.services.gan_train import run_gan_training
    task_manager.submit(task, run_gan_training, params)
    return {"ok": True, "task_id": task.id, "name": save_dir.name,
            "save_dir": str(save_dir), "model": model,
            "resume_from": str(weights["gen"]),
            "status": task.status, "queue_position": task.queue_position,
            "epochs": task.total_epochs}


@router.get("/train/tasks")
def list_train_tasks():
    tasks = task_manager.list()
    train = [t for t in tasks if t.get("kind") == _TRAIN_KIND]
    running = next((t for t in train if t.get("status") == "running"), None)
    queued = sorted(
        (t for t in train if t.get("status") in ("queued", "pending")),
        key=lambda t: int(t.get("queue_position") or 9999))
    return {"tasks": tasks,
            "queue": {"running": running, "queued": queued}}


@router.get("/train/tasks/{task_id}")
def get_train_task(task_id: str):
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(404, f"任务不存在: {task_id}")
    data = task.to_dict()
    from app.services.train_common import read_live_progress
    live = read_live_progress(task.save_dir)
    if live:
        if live.get("epoch"):
            data["epoch"] = live["epoch"]
        if live.get("progress") is not None and task.status == "running":
            data["progress"] = round(float(live["progress"]), 1)
        if live.get("metrics"):
            data["metrics"] = live["metrics"]
        if live.get("live_history"):
            data["live_history"] = live["live_history"]
    data["result"] = _with_urls(task, data.get("result") or {})
    from app.core.task_manager import _json_safe
    return _json_safe(data)


@router.post("/train/tasks/{task_id}/stop")
def stop_train_task(task_id: str):
    if not task_manager.stop(task_id):
        raise HTTPException(400, "任务不在运行/排队中")
    return {"ok": True, "message": "已发送暂停请求"}


@router.delete("/train/tasks/{task_id}")
def delete_train_task(task_id: str, artifacts: bool = False):
    if not task_manager.delete(task_id, artifacts=artifacts):
        raise HTTPException(400, "任务不存在或仍在运行")
    return {"ok": True}


@router.get("/train/tasks/{task_id}/log")
def get_train_log(task_id: str, tail: int = 200):
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(404, f"任务不存在: {task_id}")
    return {"log": task_manager.read_log(task_id, tail=tail)}


@router.get("/train/tasks/{task_id}/download")
def download_train_artifact(task_id: str, kind: str = "log"):
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(404, f"任务不存在: {task_id}")
    save_dir = Path(task.save_dir)
    if kind in ("log", "metrics", "params", "test_result"):
        suffix = {"log": "train_log.txt", "metrics": "metrics.csv",
                  "params": "params.json",
                  "test_result": "test_result.json"}[kind]
        target = save_dir / suffix
    else:
        hits = [p for p in save_dir.glob(f"*_{kind}.pth") if p.is_file()]
        target = max(hits, key=lambda p: p.stat().st_mtime) if hits else None
    if target is None or not Path(target).is_file():
        raise HTTPException(404, "产物不存在或尚未生成")
    return FileResponse(str(target), filename=Path(target).name)


@router.get("/gallery/{task_id}")
def gallery(task_id: str):
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(404, f"任务不存在: {task_id}")
    save_dir = Path(task.save_dir)
    kind = task.kind
    rel_base = f"/runs/{kind}/{save_dir.name}"
    samples = [{"name": p.stem, "url": f"{rel_base}/samples/{p.name}"}
               for p in sorted((save_dir / "samples").glob("epoch_*.png"))]
    latest = save_dir / "samples" / "latest.png"
    from app.core.task_manager import _json_safe
    return _json_safe({
        "task_id": task_id, "name": save_dir.name, "kind": kind,
        "samples": samples,
        "latest_url": f"{rel_base}/samples/latest.png" if latest.is_file() else "",
        "curves_url": (f"{rel_base}/loss_curves.png"
                       if (save_dir / "loss_curves.png").is_file() else ""),
        "history": task.history, "metrics": task.metrics,
        "config": _read_params(save_dir),
    })


# ---------------------------------------------------------------------------
# 推理 / 潜空间插值
# ---------------------------------------------------------------------------
@router.post("/generate")
async def generate(params: GenerateParams):
    weight = _resolve_weight(params.weight_path)
    body = params.model_dump() if hasattr(params, "model_dump") else params.dict()
    body["weight_path"] = weight
    if body.get("weight_path_b"):
        body["weight_path_b"] = _resolve_weight(body["weight_path_b"])
    try:
        if body.get("folder_path"):
            folder_keys = ("weight_path", "weight_path_b", "folder_path",
                           "max_files", "seed", "device", "truncation",
                           "model", "latent_dim", "img_size", "channels",
                           "mode", "which", "save", "output_dir")
            folder_body = {k: body.get(k) for k in folder_keys}
            return await run_in_threadpool(
                lambda: generate_images_folder(**folder_body))
        for key in ("folder_path", "max_files", "save", "output_dir"):
            body.pop(key, None)
        result = await run_in_threadpool(lambda: generate_images(**body))
        if params.save:
            from app.services.visual_io import save_images
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_dir, saved = save_images(
                [{"name": f"infer_{stamp}.png", "b64": result["grid_b64"]}],
                output_dir=params.output_dir, prefix="inference")
            result["saved_dir"] = saved_dir
            result["saved_files"] = saved
        return result
    except Exception as e:
        raise HTTPException(400, f"生成失败: {type(e).__name__}: {e}")


@router.post("/diffusion/forward")
async def diffusion_forward(body: dict):
    from app.services.diffusion_viz import forward_process
    try:
        return await run_in_threadpool(lambda: forward_process(
            body.get("image_b64"), steps=int(body.get("steps") or 8),
            T=int(body.get("T") or 1000),
            schedule=body.get("schedule") or "linear",
            channels=int(body.get("channels") or 3),
            img_size=int(body.get("img_size") or 64),
            seed=body.get("seed")))
    except Exception as e:
        raise HTTPException(400, f"加噪可视化失败: {type(e).__name__}: {e}")


@router.post("/diffusion/denoise")
async def diffusion_denoise(body: dict):
    from app.services.diffusion_viz import denoise_process
    weight = _resolve_weight(body.get("weight_path"))
    try:
        return await run_in_threadpool(lambda: denoise_process(
            weight, steps=int(body.get("steps") or 12),
            seed=body.get("seed"), device=body.get("device") or "cpu",
            model=body.get("model") or None, text=body.get("text") or None,
            image_b64=body.get("image_b64") or None,
            n=int(body.get("n") or 1)))
    except Exception as e:
        raise HTTPException(400, f"去噪可视化失败: {type(e).__name__}: {e}")


@router.post("/latent_walk")
async def latent_walk_api(body: dict):
    weight = _resolve_weight(body.get("weight_path"))
    try:
        return await run_in_threadpool(lambda: latent_walk(
            weight, steps=int(body.get("steps") or 8),
            seed=body.get("seed"), device=body.get("device") or "cpu",
            mode=body.get("mode") or "linear"))
    except Exception as e:
        raise HTTPException(400, f"插值失败: {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
@router.post("/test")
def start_test(params: TestParams):
    body = params.model_dump() if hasattr(params, "model_dump") else params.dict()
    body["weight_path"] = _resolve_weight(body["weight_path"])
    if body.get("weight_path_b"):
        body["weight_path_b"] = _resolve_weight(body["weight_path_b"])
    for key in ("dataset_path", "dataset_path_b"):
        if body.get(key):
            body[key] = _resolve_dataset(body[key])
    try:
        if body["dataset"] in ("folder", "paired", "cycle", "sr", "text2img"):
            ensure_dataset_dir(body.get("dataset_path"), required=True)
        if body.get("dataset_path_b"):
            ensure_dataset_dir(body["dataset_path_b"], required=True)
    except ValueError as e:
        raise HTTPException(400, str(e))
    name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_test"
    save_dir = _unique_dir(_TEST_KIND, name)
    (save_dir / "params.json").write_text(
        json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    task = task_manager.create(save_dir.name, _TEST_KIND, save_dir)
    task_manager.submit(task, run_test, body)
    return {"ok": True, "task_id": task.id, "name": save_dir.name}


# ---------------------------------------------------------------------------
# ONNX 部署
# ---------------------------------------------------------------------------
@router.post("/onnx/export")
async def onnx_export(params: OnnxExportParams):
    body = params.model_dump() if hasattr(params, "model_dump") else params.dict()
    body["weight_path"] = _resolve_weight(body["weight_path"])
    if body.get("weight_path_b"):
        body["weight_path_b"] = _resolve_weight(body["weight_path_b"])
    try:
        return await run_in_threadpool(lambda: export_onnx(body))
    except Exception as e:
        raise HTTPException(400, f"导出失败: {type(e).__name__}: {e}")


@router.post("/onnx/infer")
async def onnx_infer_api(params: OnnxInferParams):
    body = params.model_dump() if hasattr(params, "model_dump") else params.dict()
    body["onnx_path"] = _resolve_onnx(body["onnx_path"])
    try:
        return await run_in_threadpool(lambda: onnx_infer(body))
    except Exception as e:
        raise HTTPException(400, f"ONNX 推理失败: {type(e).__name__}: {e}")


@router.get("/onnx/models")
def onnx_models():
    return {"models": list_onnx_models()}


def _resolve_onnx(path_or_name):
    raw = str(path_or_name or "").strip()
    if not raw:
        raise HTTPException(400, "缺少 ONNX 路径")
    p = Path(raw)
    if p.is_file():
        return str(p)
    base = RUNS_DIR / "onnx"
    candidate = (base / raw / "model.onnx")
    if candidate.is_file():
        return str(candidate)
    hits = list(base.glob(f"*/{Path(raw).name}"))
    if hits:
        return str(max(hits, key=lambda p: p.stat().st_mtime))
    raise HTTPException(404, f"ONNX 模型不存在: {raw}")


# ---------------------------------------------------------------------------
# 清单
# ---------------------------------------------------------------------------
def _list_uploaded_datasets():
    out = []
    try:
        for p in sorted(UPLOAD_DATASET_DIR.iterdir()):
            if p.is_dir() and not p.name.startswith(("_", ".")):
                n = sum(1 for x in p.rglob("*")
                        if x.is_file() and x.suffix.lower() in IMAGE_EXTS)
                out.append({"name": p.name, "path": str(p),
                            "num_images": n})
    except OSError:
        pass
    return out


def _list_uploaded_weights():
    out = []
    try:
        for p in sorted(UPLOAD_MODEL_DIR.iterdir()):
            if p.is_file() and not p.name.startswith((".", "_")):
                out.append({"name": p.name, "path": str(p),
                            "size_mb": round(p.stat().st_size / 1048576, 2)})
    except OSError:
        pass
    return out


def _list_trained_weights(limit=200):
    out = []
    try:
        files = [p for p in RUNS_DIR.rglob("*.pth") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[:limit]:
            role = parse_weight_role(p)
            out.append({"name": p.name, "path": str(p), "run": p.parent.name,
                        "role": role,
                        "size_mb": round(p.stat().st_size / 1048576, 2),
                        "mtime": datetime.fromtimestamp(
                            p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")})
    except OSError:
        pass
    return out


def _read_params(save_dir):
    try:
        return json.loads((Path(save_dir) / "params.json").read_text(
            encoding="utf-8"))
    except Exception:
        return {}


def _with_urls(task, result):
    if not isinstance(result, dict):
        return result
    save_dir = Path(task.save_dir).resolve()
    rel_base = f"/runs/{task.kind}/{save_dir.name}"
    result = dict(result)
    urls = []
    for p in result.get("samples") or []:
        name = Path(p).name
        if name:
            urls.append(f"{rel_base}/samples/{name}")
    if urls:
        result["sample_urls"] = urls
        result["latest_url"] = f"{rel_base}/samples/latest.png"
        result["curves_url"] = f"{rel_base}/loss_curves.png"
    return result

