# -*- coding: utf-8 -*-
"""内置数据集下载（MNIST / CIFAR-10）与下载进度回调

torchvision 的 download=True 内部 tqdm 只写 stderr，训练任务日志看不到。
这里复用 torchvision 的 URL/MD5 元数据自行下载、校验、解压，并通过
progress(percent, message) 回调把进度写入任务日志 / 前端进度条。

percent = -1 表示总大小未知（仍会汇报已下载字节数）。
"""
import gzip
import hashlib
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from torchvision.datasets import CIFAR10, MNIST
from torchvision.datasets.utils import check_integrity


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _emit(progress, pct, msg):
    if progress is not None:
        try:
            progress(float(pct), msg)
        except Exception:
            pass


def _download(url, dest, label, progress, pct_base=0.0, pct_span=100.0,
              allow_resume=True):
    """下载单个文件（.part 临时文件 + 断点续传 + 原子重命名）

    网络中断时保留 .part，下次调用可用 HTTP Range 从断点继续；服务器不支持
    Range 时自动从 0 重下。失败只在必要时清理临时文件，避免反复下载大文件。
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    resume_from = tmp.stat().st_size if (allow_resume and tmp.is_file()) else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"
    req = urllib.request.Request(url, headers=headers)
    last_t = 0.0
    last_pct = -10.0
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            remaining = int(resp.headers.get("Content-Length") or 0)
            if resume_from and status == 206:
                total = resume_from + remaining
                done = resume_from
                mode = "ab"
                _emit(progress, pct_base,
                      f"{label} 从 {resume_from / 1048576:.1f} MB 断点续传")
            else:
                total = remaining
                done = 0
                resume_from = 0
                mode = "wb"
            with open(tmp, mode) as f:
                while True:
                    chunk = resp.read(128 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if total:
                        pct = done / total * 100.0
                        overall = pct_base + pct / 100.0 * pct_span
                        if pct >= last_pct + 2 or pct >= 99.5 or \
                                now - last_t >= 1.0:
                            _emit(progress, overall,
                                  f"{label} {pct:5.1f}% "
                                  f"({done / 1048576:.1f}/"
                                  f"{total / 1048576:.1f} MB)")
                            last_pct, last_t = pct, now
                    elif now - last_t >= 1.0:
                        _emit(progress, pct_base,
                              f"{label} 已下载 {done / 1048576:.1f} MB")
                        last_t = now
        os.replace(tmp, dest)
    except urllib.error.HTTPError as e:
        if e.code == 416 and allow_resume and tmp.is_file():
            # .part 已完整但服务器拒绝 Range，清掉后完整重下一次
            tmp.unlink(missing_ok=True)
            return _download(url, dest, label, progress, pct_base, pct_span,
                             allow_resume=False)
        raise
    return dest


def _safe_tar_extract(tar_path, dest):
    dest = Path(dest).resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            target = (dest / m.name).resolve()
            if target != dest and dest not in target.parents:
                raise ValueError(f"压缩包路径越界: {m.name}")
            if m.issym() or m.islnk():
                raise ValueError(f"压缩包包含链接，已拒绝: {m.name}")
        tf.extractall(dest)


def ensure_mnist(root, progress=None):
    """确保 MNIST raw 文件存在；返回是否由本函数完成下载/校验"""
    raw = Path(root) / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    resources = MNIST.resources
    mirrors = MNIST.mirrors
    total = len(resources)
    _emit(progress, 0, "检查 MNIST 数据集文件 ...")
    for i, (filename, md5) in enumerate(resources):
        target = raw / filename[:-3] if filename.endswith(".gz") else raw / filename
        base_pct = i / total * 100.0
        span = 100.0 / total
        if target.is_file():
            _emit(progress, base_pct + span,
                  f"MNIST {filename[:-3]} 已存在，跳过")
            continue
        gz = raw / filename
        errors = []
        ok = False
        for mirror in mirrors:
            url = mirror + filename
            try:
                _emit(progress, base_pct,
                      f"下载 MNIST {filename}（{mirror.split('/')[2]}）...")
                if not gz.is_file() or _md5(gz) != md5:
                    _download(url, gz, f"MNIST {filename}", progress,
                              base_pct, span)
                if _md5(gz) != md5:
                    raise ValueError("MD5 校验失败")
                _emit(progress, base_pct + span * 0.95,
                      f"解压 MNIST {filename} ...")
                with gzip.open(gz, "rb") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                gz.unlink(missing_ok=True)
                ok = True
                break
            except Exception as e:
                errors.append(f"{mirror}: {e}")
                gz.unlink(missing_ok=True)
        if not ok:
            raise RuntimeError("MNIST 下载失败:\n" + "\n".join(errors))
    _emit(progress, 100, "MNIST 数据集已就绪")
    return True


def ensure_cifar10(root, progress=None):
    """确保 CIFAR-10 已解压且文件完整性通过（失败时保留 .part 供续传）"""
    root = Path(root)
    base = root / "cifar-10-batches-py"
    expected = CIFAR10.train_list + CIFAR10.test_list
    _emit(progress, 0, "检查 CIFAR-10 数据集文件 ...")
    if all(check_integrity(base / name, md5) for name, md5 in expected):
        _emit(progress, 100, "CIFAR-10 数据集已就绪")
        return True

    tgz = root / CIFAR10.filename
    part = tgz.with_name(tgz.name + ".part")
    archive_ok = tgz.is_file() and _md5(tgz) == CIFAR10.tgz_md5
    if not archive_ok:
        urls = [CIFAR10.url, CIFAR10.url.replace("https://", "http://")]
        last = None
        ok = False
        for url in urls:
            for attempt in range(2):
                try:
                    _emit(progress, 0,
                          f"下载 CIFAR-10（约 170 MB，第 {attempt + 1}/2 次，"
                          f"{url.split('/')[2]}）...")
                    _download(url, tgz, "CIFAR-10", progress, 0, 90)
                    if _md5(tgz) != CIFAR10.tgz_md5:
                        tgz.unlink(missing_ok=True)
                        part.unlink(missing_ok=True)
                        raise RuntimeError("压缩包 MD5 校验失败")
                    ok = True
                    break
                except Exception as e:
                    last = e
                    _emit(progress, -1, f"CIFAR-10 下载失败: {e}")
            if ok:
                break
        if not ok:
            raise RuntimeError(
                f"CIFAR-10 下载失败: {last}。请检查网络或在「代理设置」配置代理；"
                f"也可手动下载 {CIFAR10.url} 放到 {root} 后重试")
    _emit(progress, 92, "解压 CIFAR-10 ...")
    _safe_tar_extract(tgz, root)
    tgz.unlink(missing_ok=True)
    if not all(check_integrity(base / name, md5) for name, md5 in expected):
        raise RuntimeError("CIFAR-10 解压后完整性校验失败")
    _emit(progress, 100, "CIFAR-10 数据集已就绪")
    return True


def ensure_builtin_dataset(name, root, progress=None):
    name = str(name).lower()
    if name == "mnist":
        return ensure_mnist(root, progress)
    if name == "cifar10":
        return ensure_cifar10(root, progress)
    return False
