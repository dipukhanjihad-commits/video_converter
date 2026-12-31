"""Logging: rotating file log + an in-memory ring buffer for the GUI log pane.

The GUI log pane used to be append-only and unbounded, had no timestamps, could
not be saved or filtered, and never showed ffmpeg's own output. This module fixes
that: records go to a rotating file (so a frozen exe with no console still has
diagnostics), and a thread-safe buffer feeds the UI with level + timestamp.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .paths import log_dir

LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s"
MAX_RING = 5000

_root_configured = False
_ring: deque = deque(maxlen=MAX_RING)
_ring_lock = threading.Lock()
_listeners: list = []
_listener_lock = threading.Lock()


def log_file_path() -> Path:
    return log_dir() / "video-compressor.log"


class RingBufferHandler(logging.Handler):
    """Keeps recent records for the GUI and forwards them to listeners."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:  # pragma: no cover - defensive
            msg = str(record.msg)
        item = (record.levelname, record.threadName, msg)
        with _ring_lock:
            _ring.append(item)
        with _listener_lock:
            listeners = list(_listeners)
        for cb in listeners:
            try:
                cb(record.levelname, msg)
            except Exception:  # pragma: no cover - a bad listener must not break logging
                pass


def add_listener(cb) -> None:
    with _listener_lock:
        if cb not in _listeners:
            _listeners.append(cb)


def remove_listener(cb) -> None:
    with _listener_lock:
        if cb in _listeners:
            _listeners.remove(cb)


def recent(level: str | None = None, limit: int = MAX_RING) -> list:
    with _ring_lock:
        items = list(_ring)
    if level:
        items = [i for i in items if _rank(i[0]) >= _rank(level)]
    return items[-limit:]


def clear() -> None:
    with _ring_lock:
        _ring.clear()


_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}


def _rank(name: str) -> int:
    return _LEVELS.get(name.upper(), 20)


def setup(level: str = "INFO", console: bool = True) -> logging.Logger:
    """Configure the root logger once per process."""
    global _root_configured
    logger = logging.getLogger()
    if _root_configured:
        logger.setLevel(_LEVELS.get(level.upper(), logging.INFO))
        return logger

    logger.setLevel(_LEVELS.get(level.upper(), logging.INFO))
    formatter = logging.Formatter(LOG_FORMAT)

    try:
        fh = RotatingFileHandler(
            log_file_path(), maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(formatter)
        fh.setLevel(logging.DEBUG)
        logger.addHandler(fh)
    except OSError:
        pass  # a missing log file must never stop the app

    ring = RingBufferHandler()
    ring.setFormatter(formatter)
    ring.setLevel(logging.DEBUG)
    logger.addHandler(ring)

    importing_console = console and not getattr(__import__("sys"), "frozen", False)
    if importing_console:
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        sh.setLevel(logging.INFO)
        logger.addHandler(sh)

    logging.getLogger("urllib3").setLevel(logging.WARNING)
    _root_configured = True
    return logger


def get_logger(name: str = "video_converter") -> logging.Logger:
    return logging.getLogger(name)


def set_level(level: str) -> None:
    logging.getLogger().setLevel(_LEVELS.get(level.upper(), logging.INFO))


def exception_to_text(exc: BaseException) -> str:
    import traceback

    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
