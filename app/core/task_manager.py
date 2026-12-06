# -*- coding: utf-8 -*-
"""训练任务管理器：后台线程训练、状态跟踪、停止、断点续训

- 训练任务严格串行：同一时间只跑一个，其余按提交顺序 FIFO 排队；
- 辅助任务使用独立小并发槽（环境变量 GAN_MAX_CONCURRENT_AUX，默认 2）；
- 服务重启后从 runs/gan_train/*/params.json 重建历史任务。
"""
import json
import math
import os
import shutil
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path


def _parse_timestamp(value):
    if not value:
        return None
    try:
        return datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return None


def _duration_seconds(start, end):
    start_ts, end_ts = _parse_timestamp(start), _parse_timestamp(end)
    if start_ts is None or end_ts is None:
        return None
    return max(0.0, (end_ts - start_ts).total_seconds())


def _find_weight_file(save_dir, kind):
    """定位 best/last 权重：GAN 产物为 <model>_gen_{kind}.pth / <model>_dis_{kind}.pth"""
    save_dir = Path(save_dir)
    patterns = (f"*_gen_{kind}.pth", f"*_{kind}.pth", f"{kind}.pth")
    for pat in patterns:
        try:
            hits = [p for p in save_dir.glob(pat) if p.is_file()]
        except OSError:
            hits = []
        if hits:
            return max(hits, key=lambda p: p.stat().st_mtime)
    return None


def find_best_weight(save_dir):
    return _find_weight_file(save_dir, "best")


def find_last_weight(save_dir):
    return _find_weight_file(save_dir, "last")


WEIGHT_ROLES = {"gen", "dis", "enc", "gen_ba", "dis_a", "dis_b", "text"}


def parse_weight_role(filename):
    """从 <algo>_<role>_<tag>.pth 解析角色（算法名可能含下划线）"""
    parts = Path(filename).stem.split("_")
    if len(parts) < 3:
        return "other"
    if len(parts) >= 4 and "_".join(parts[-3:-1]) in WEIGHT_ROLES:
        return "_".join(parts[-3:-1])
    role = parts[-2]
    return role if role in WEIGHT_ROLES else "other"


def find_last_weights(save_dir):
    """全部 *_last.pth 权重 → {role: path}（生成器/判别器/编码器/双生成器）"""
    save_dir = Path(save_dir)
    out = {}
    try:
        files = [p for p in save_dir.glob("*_last.pth") if p.is_file()]
    except OSError:
        files = []
    for p in files:
        role = parse_weight_role(p)
        if role != "other":
            out[role] = p
    return out


def find_resume_weights(save_dir):
    """兼容接口：返回 (generator_last, discriminator_last) 或 None"""
    weights = find_last_weights(save_dir)
    gen = weights.get("gen")
    dis = weights.get("dis") or weights.get("dis_a")
    if gen is None:
        return None
    return (gen, dis) if dis else None


def _release_task_memory(task=None):
    """任务线程收尾：回收循环引用垃圾 + 归还 CUDA 缓存显存"""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            before = torch.cuda.memory_reserved()
            torch.cuda.empty_cache()
            freed = (before - torch.cuda.memory_reserved()) / 1048576
            if task is not None and freed >= 1.0:
                task.log(f"任务收尾：已归还 CUDA 缓存显存 {freed:.0f} MB")
    except Exception:
        pass


def _json_safe(value):
    """Make values JSON compliant: non-finite floats become None."""
    import math
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except Exception:
            return value
    return value


class Task:
    def __init__(self, task_id, name, kind, save_dir, disk=False):
        self.id = task_id
        self.name = name
        self.kind = kind
        self.status = "pending"      # pending/queued/running/completed/failed/stopped
        self.progress = 0.0
        self.epoch = 0
        self.total_epochs = 0
        self.queue_position = 0
        self.metrics = {}
        self.history = []
        self.live_history = []
        self.best = {}
        self.error = None
        self.stop_event = threading.Event()
        self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.started_at = None
        self.training_started_at = None
        self.finished_at = None
        self._training_started_ts = None
        self._training_start_epoch = 1
        self._eta_seconds = None
        self._eta_updated_at = None
        self.save_dir = str(save_dir)
        self.log_file = Path(save_dir) / "train_log.txt"
        self.result = {}
        self.disk = disk
        self._thread = None

    def log(self, msg):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def _resumable(self):
        if self.status in ("pending", "queued", "running", "completed"):
            return False
        return bool(find_last_weights(self.save_dir))

    def _elapsed_seconds(self):
        if self.status in ("pending", "queued"):
            return 0.0
        if not self.started_at:
            return None
        end = self.finished_at
        if not end and self.status == "running":
            end = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return _duration_seconds(self.started_at, end)

    def to_dict(self):
        elapsed = self._elapsed_seconds()
        if self.status == "running":
            eta = getattr(self, "_eta_seconds", None)
        elif self.status in ("completed", "failed", "stopped"):
            eta = 0.0
        else:
            eta = None
        data = {
            "id": self.id, "name": self.name, "kind": self.kind,
            "status": self.status, "progress": round(self.progress, 1),
            "epoch": self.epoch, "total_epochs": self.total_epochs,
            "queue_position": int(getattr(self, "queue_position", 0) or 0),
            "metrics": self.metrics, "history": self.history,
            "live_history": getattr(self, "live_history", [])[-600:],
            "best": self.best, "error": self.error,
            "created_at": self.created_at, "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_seconds": (round(elapsed, 1)
                                if elapsed is not None else None),
            "eta_seconds": (round(float(eta), 1) if eta is not None
                            else None),
            "save_dir": self.save_dir, "result": self.result,
            "historical": self.disk, "resumable": self._resumable(),
        }
        return _json_safe(data)


def _read_metrics_csv(csv_path):
    """读取 metrics.csv → (history, last_epoch, last_metrics)"""
    import csv as _csv
    import io as _io
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return [], 0, {}
    try:
        with open(csv_path, newline="", encoding="utf-8",
                  errors="ignore") as f:
            raw = f.read()
    except OSError:
        return [], 0, {}
    nul = raw.find("\x00")
    if nul != -1:
        raw = raw[:nul]
    if raw and not raw.endswith(("\n", "\r")):
        raw = raw[:raw.rfind("\n") + 1]
    try:
        rows = [r for r in _csv.reader(_io.StringIO(raw, newline="")) if r]
    except _csv.Error:
        return [], 0, {}
    if len(rows) < 2:
        return [], 0, {}
    hdr = rows[0]
    history, last_epoch, last_metrics = [], 0, {}
    for r in rows[1:]:
        try:
            ep = int(float(r[0]))
        except (ValueError, IndexError):
            continue
        item = {"epoch": ep}
        for k, v in zip(hdr[1:], r[1:]):
            try:
                fv = float(v)
            except (TypeError, ValueError):
                item[k] = v if v != "" else None
            else:
                item[k] = fv if math.isfinite(fv) else None
        history.append(item)
        last_epoch = max(last_epoch, ep)
        last_metrics = {k: v for k, v in item.items() if k != "epoch"}
    return history, last_epoch, last_metrics


def _best_from_history(history):
    """从历史指标推断最优（GAN 以生成器损失最小为最优代理）"""
    if not history:
        return {}
    for key, mode in (("g_loss", "min"), ("rec_loss", "min"),
                      ("d_loss", "min")):
        vals = [h for h in history if isinstance(h.get(key), (int, float))]
        if not vals:
            continue
        best = (max if mode == "max" else min)(vals, key=lambda h: h[key])
        return {"epoch": best["epoch"], key: best[key]}
    return {}


class TaskManager:
    """全局训练任务管理（单例）：内存任务 + 磁盘历史任务"""

    def __init__(self):
        self._tasks = {}
        self._disk_tasks = {}
        self._scanned = False
        self._lock = threading.Lock()
        self._disk_lock = threading.Lock()
        try:
            _max = max(1, int(os.environ.get("GAN_MAX_CONCURRENT_AUX", "2")))
        except (TypeError, ValueError):
            _max = 2
        self.max_concurrent = _max
        self._slots = threading.Semaphore(_max)
        self._training_queue = deque()
        self._queue_lock = threading.Lock()
        self._active_training = None
        self._shutting_down = False

    def create(self, name, kind, save_dir):
        task_id = uuid.uuid4().hex[:12]
        task = Task(task_id, name, kind, save_dir)
        with self._lock:
            self._tasks[task_id] = task
            for k in [k for k, t in self._disk_tasks.items()
                      if t.save_dir == str(save_dir)]:
                del self._disk_tasks[k]
        return task

    @staticmethod
    def _is_training_kind(kind):
        # 只有训练任务进入 FIFO；测试/预处理/导出等走辅助并发槽
        return str(kind or "") == "gan_train"

    def _finish_task(self, task, status):
        task.status = status
        task.finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        task.queue_position = 0
        self._write_task_state(task, status)

    def _refresh_queue_positions_locked(self):
        for i, (queued_task, _fn, _args) in enumerate(self._training_queue, 1):
            queued_task.queue_position = i

    def _pump_training_queue(self):
        with self._queue_lock:
            if self._shutting_down or self._active_training is not None:
                return
            while self._training_queue:
                entry = self._training_queue.popleft()
                task = entry[0]
                if task.stop_event.is_set():
                    task.log("排队期间收到停止请求，已取消")
                    self._finish_task(task, "stopped")
                    self._refresh_queue_positions_locked()
                    continue
                self._active_training = task
                task.queue_position = 0
                self._refresh_queue_positions_locked()
                t = threading.Thread(target=self._run_training, args=(entry,),
                                     daemon=True, name=f"train-{task.id}")
                task._thread = t
                t.start()
                return

    def _run_training(self, entry):
        task, target_fn, args = entry
        task.log("训练队列：轮到此任务，开始执行")
        try:
            if task.stop_event.is_set():
                self._finish_task(task, "stopped")
                return
            task.status = "running"
            if not task.started_at:
                task.started_at = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S")
            target_fn(task, *args)
            if task.stop_event.is_set():
                self._finish_task(task, "stopped")
            elif task.status == "running":
                task.progress = 100.0
                task.log("训练完成")
                self._finish_task(task, "completed")
        except StopIteration:
            task.log("训练已被用户暂停（可从断点继续训练）")
            self._finish_task(task, "stopped")
        except Exception as e:
            task.error = f"{type(e).__name__}: {e}"
            task.log(f"训练失败: {task.error}")
            task.log(traceback.format_exc())
            self._finish_task(task, "failed")
        finally:
            _release_task_memory(task)
            with self._queue_lock:
                if self._active_training is task:
                    self._active_training = None
                self._refresh_queue_positions_locked()
            self._pump_training_queue()

    def _submit_aux(self, task, target_fn, *args):
        def _finish(status):
            self._finish_task(task, status)

        def runner():
            while not self._slots.acquire(timeout=1.0):
                if task.stop_event.is_set():
                    task.log("排队期间收到停止请求，已取消")
                    _finish("stopped")
                    return
            try:
                if task.stop_event.is_set():
                    _finish("stopped")
                    return
                task.status = "running"
                if not task.started_at:
                    task.started_at = datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S")
                target_fn(task, *args)
                if task.status == "running":
                    task.progress = 100.0
                    task.log("任务完成")
                    _finish("completed")
            except StopIteration:
                task.log("任务已被用户暂停")
                _finish("stopped")
            except Exception as e:
                task.error = f"{type(e).__name__}: {e}"
                task.log(f"任务失败: {task.error}")
                task.log(traceback.format_exc())
                _finish("failed")
            finally:
                self._slots.release()
                _release_task_memory(task)

        t = threading.Thread(target=runner, daemon=True, name=f"task-{task.id}")
        task._thread = t
        t.start()

    def submit(self, task, target_fn, *args):
        task.status = "queued"
        if not self._is_training_kind(task.kind):
            self._submit_aux(task, target_fn, *args)
            return task.id
        with self._queue_lock:
            self._training_queue.append((task, target_fn, args))
            self._refresh_queue_positions_locked()
            position = task.queue_position
        task.log(f"已加入训练队列，当前排队第 {position} 位")
        self._pump_training_queue()
        return task.id

    @staticmethod
    def _write_task_state(task, status):
        try:
            Path(task.save_dir).mkdir(parents=True, exist_ok=True)
            (Path(task.save_dir) / "task_state.json").write_text(
                json.dumps({"status": status,
                            "started_at": task.started_at,
                            "finished_at": task.finished_at},
                           ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    # ------------------------- 磁盘历史任务 -------------------------

    def scan_disk_tasks(self, force=False):
        with self._disk_lock:
            if self._scanned and not force:
                return
        from config import RUNS_DIR
        disk = {}
        try:
            params_files = list(RUNS_DIR.glob("*/*/params.json"))
        except OSError:
            params_files = []
        with self._lock:
            mem_tasks = list(self._tasks.values())
        for params_f in params_files:
            run_dir = params_f.parent
            if (run_dir / ".deleted").exists():
                continue
            try:
                params = json.loads(params_f.read_text(encoding="utf-8"))
            except Exception:
                continue
            kind = run_dir.parent.name
            name = run_dir.name
            if any(t.save_dir == str(run_dir) for t in mem_tasks):
                continue
            task = Task(f"disk-{kind}-{name}", name, kind, run_dir, disk=True)
            history, last_epoch, last_metrics = _read_metrics_csv(
                run_dir / "metrics.csv")
            total = int(params.get("epochs", 0) or 0)
            task.total_epochs = total
            task.epoch = last_epoch
            task.progress = (last_epoch / total * 100.0 if total else 0.0)
            task.metrics = last_metrics
            task.history = history
            task.best = _best_from_history(history)
            state_f = run_dir / "task_state.json"
            if state_f.exists():
                try:
                    state = json.loads(state_f.read_text(encoding="utf-8"))
                except Exception:
                    state = {}
                task.status = state.get("status", "stopped")
                task.started_at = state.get("started_at") or None
                task.finished_at = state.get("finished_at") or None
                _lw = find_last_weight(run_dir)
                if _lw and not task.finished_at:
                    task.finished_at = datetime.fromtimestamp(
                        _lw.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            elif total and last_epoch >= total:
                task.status = "completed"
            elif find_last_weights(run_dir):
                task.status = "stopped"
            else:
                task.status = "failed"
            best_w = find_best_weight(run_dir)
            last_w = find_last_weight(run_dir)
            task.result = {
                "gen_best_weight": str(best_w) if best_w else "",
                "gen_last_weight": str(last_w) if last_w else "",
                "save_dir": str(run_dir)}
            if isinstance(params, dict) and params.get("model"):
                task.result["config"] = {**params,
                                         "name": params.get("model")}
            # 测试任务结果（服务重启后仍可查看指标与预览）
            test_result_f = run_dir / "test_result.json"
            if test_result_f.is_file():
                try:
                    test_result = json.loads(
                        test_result_f.read_text(encoding="utf-8"))
                    task.result.update(test_result)
                    task.metrics = test_result.get("metrics") or task.metrics
                except Exception:
                    pass
            try:
                task.created_at = datetime.fromtimestamp(
                    params_f.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            except OSError:
                pass
            disk[task.id] = task
        with self._disk_lock:
            self._disk_tasks = disk
            self._scanned = True

    def list(self):
        self.scan_disk_tasks()
        with self._lock:
            mem = list(self._tasks.values())
        mem_dirs = {t.save_dir for t in mem}
        with self._disk_lock:
            disk_all = list(self._disk_tasks.values())
        disk = [t for t in disk_all if t.save_dir not in mem_dirs]
        out = []
        for t in sorted(mem + disk, key=lambda x: x.created_at, reverse=True):
            d = t.to_dict()
            d["history"] = d["history"][-2:]
            d["live_history"] = []
            out.append(d)
        return out

    def shutdown(self, timeout=10):
        self._shutting_down = True
        with self._queue_lock:
            queued = [entry[0] for entry in self._training_queue]
            self._training_queue.clear()
            for t in queued:
                t.stop_event.set()
                t.log("服务关闭，排队任务已取消")
                self._finish_task(t, "stopped")
            self._refresh_queue_positions_locked()
        with self._lock:
            tasks = [t for t in self._tasks.values()
                     if t.status in ("running", "queued", "pending")]
        if not tasks:
            return
        print(f"[shutdown] 通知 {len(tasks)} 个运行中任务停止...")
        for t in tasks:
            t.stop_event.set()
        deadline = time.time() + max(1, timeout)
        for t in tasks:
            th = getattr(t, "_thread", None)
            if th is None or not th.is_alive():
                continue
            th.join(timeout=max(0.1, deadline - time.time()))
        print("[shutdown] 任务已停止（超时未结束的将被强制终止，checkpoint 为原子写入）")

    def get(self, task_id):
        with self._lock:
            t = self._tasks.get(task_id)
        if t is not None:
            return t
        self.scan_disk_tasks()
        with self._disk_lock:
            return self._disk_tasks.get(task_id)

    def stop(self, task_id):
        task = self.get(task_id)
        if task is None:
            return False
        if task.status not in ("running", "queued", "pending"):
            return False
        if task.status == "queued" and self._is_training_kind(task.kind):
            with self._queue_lock:
                for i, (queued_task, _fn, _args) in enumerate(
                        self._training_queue):
                    if queued_task is task:
                        del self._training_queue[i]
                        task.stop_event.set()
                        task.log("排队期间收到停止请求，已取消")
                        self._finish_task(task, "stopped")
                        self._refresh_queue_positions_locked()
                        return True
        task.stop_event.set()
        task.log("收到暂停请求...")
        return True

    def delete(self, task_id, artifacts=False):
        task = self.get(task_id)
        if task is None:
            return False
        if task.status in ("running", "queued", "pending"):
            return False
        save_dir = Path(task.save_dir)
        with self._lock:
            self._tasks.pop(task_id, None)
        with self._disk_lock:
            self._disk_tasks.pop(task_id, None)
        # 续训任务与原任务共用同一目录：删除旧记录时不能动共享日志/产物
        with self._lock:
            mem_others = [t for t in self._tasks.values()
                          if t is not task and Path(t.save_dir) == save_dir]
        with self._disk_lock:
            disk_others = [t for t in self._disk_tasks.values()
                           if t is not task and Path(t.save_dir) == save_dir]
        if mem_others or disk_others:
            return True
        try:
            if artifacts:
                shutil.rmtree(save_dir, ignore_errors=True)
            else:
                (save_dir / "train_log.txt").unlink(missing_ok=True)
                (save_dir / ".deleted").write_text("", encoding="utf-8")
        except OSError:
            pass
        return True

    def read_log(self, task_id, tail=200):
        task = self.get(task_id)
        if task is None or not task.log_file.exists():
            return ""
        lines = task.log_file.read_text(
            encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-tail:])


task_manager = TaskManager()
