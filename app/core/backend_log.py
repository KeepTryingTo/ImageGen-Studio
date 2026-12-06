# -*- coding: utf-8 -*-
"""后台日志：tee stdout/stderr 到进程内环形缓冲，供前端「系统状态」页查看"""
import sys
import threading
from collections import deque
from datetime import datetime

_MAX_LINES = 3000
_lock = threading.Lock()
_records = deque(maxlen=_MAX_LINES)
_next_id = 1


def _emit(stream_tag, line):
    global _next_id
    with _lock:
        _records.append({"id": _next_id,
                         "ts": datetime.now().strftime("%H:%M:%S"),
                         "stream": stream_tag, "text": line})
        _next_id += 1


class _TeeWriter:
    """分流写入器：原始终端 + 日志缓冲（行缓冲，含半行拼接）"""

    def __init__(self, original, tag):
        self._original = original
        self._tag = tag
        self._pending = ""

    def write(self, s):
        try:
            self._original.write(s)
        except Exception:
            pass
        if not s:
            return 0
        self._pending += s
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            _emit(self._tag, line)
        return len(s)

    def flush(self):
        try:
            self._original.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._original, name)


class _AccessLogFilter:
    """丢弃高频轮询请求的 uvicorn 访问日志"""

    PREFIXES = ("/api/system/", "/api/gan/train/tasks")

    def filter(self, record):
        try:
            args = record.args
            if args and len(args) >= 3:
                path = str(args[2])
                if path.startswith(self.PREFIXES):
                    return False
        except Exception:
            pass
        return True


def install():
    """安装 stdout / stderr 分流捕获（进程级幂等）"""
    if isinstance(sys.stdout, _TeeWriter):
        return
    sys.stdout = _TeeWriter(sys.stdout, "out")
    sys.stderr = _TeeWriter(sys.stderr, "err")
    try:
        import logging
        names = [""] + list(logging.Logger.manager.loggerDict)
        for n in names:
            lg = logging.getLogger(n)
            for h in lg.handlers:
                if isinstance(h, logging.StreamHandler):
                    if h.stream is sys.__stdout__:
                        h.stream = sys.stdout
                    elif h.stream is sys.__stderr__:
                        h.stream = sys.stderr
        logging.getLogger("uvicorn.access").addFilter(_AccessLogFilter())
    except Exception:
        pass


def get_logs(tail=200, cursor=0):
    with _lock:
        items = list(_records)
    if cursor > 0:
        items = [r for r in items if r["id"] > cursor]
    if len(items) > tail:
        items = items[-tail:]
    return items


def clear_logs():
    with _lock:
        _records.clear()
