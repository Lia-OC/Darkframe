"""Local rotating file logging for Darkframe (100% offline).

Writes timestamped diagnostic logs to ``%LOCALAPPDATA%/Darkframe/darkframe.log``
(or ``~/.local/share/Darkframe/darkframe.log`` on POSIX) with automatic size
rotation so issues can be inspected via *Help -> View Diagnostic Log...*
without ever touching the network.
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import threading

_LOCK = threading.Lock()
_INITIALIZED = False
_LOG_NAME = "darkframe"
_MAX_BYTES = 2 * 1024 * 1024
_BACKUP_COUNT = 3


def log_file_path() -> Path:
    from .app_paths import app_data_root
    folder = Path(app_data_root())
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return folder / "darkframe.log"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the local rotating file logger once and return the root ``darkframe`` logger."""
    global _INITIALIZED
    logger = logging.getLogger(_LOG_NAME)
    with _LOCK:
        logger.setLevel(level)
        if not _INITIALIZED:
            try:
                path = log_file_path()
                handler = RotatingFileHandler(
                    str(path),
                    maxBytes=_MAX_BYTES,
                    backupCount=_BACKUP_COUNT,
                    encoding="utf-8",
                )
                handler.setLevel(level)
                handler.setFormatter(logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                ))
                logger.addHandler(handler)
            except OSError:
                # Never block app startup if log directory is read-only
                if not logger.handlers:
                    logger.addHandler(logging.NullHandler())
            logger.propagate = False
            _INITIALIZED = True
    return logger


def get_logger(name: str = _LOG_NAME) -> logging.Logger:
    if not _INITIALIZED:
        setup_logging()
    if name == _LOG_NAME or name.startswith(_LOG_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_LOG_NAME}.{name}")


def read_recent_log(max_chars: int = 80_000) -> str:
    """Return the tail of the current diagnostic log file (empty string if absent)."""
    path = log_file_path()
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(text) > max_chars:
        return "... (earlier log entries truncated) ...\n" + text[-max_chars:]
    return text


def clear_log() -> bool:
    """Truncate the active diagnostic log file safely."""
    path = log_file_path()
    logger = logging.getLogger(_LOG_NAME)
    with _LOCK:
        for h in logger.handlers:
            try:
                h.flush()
            except Exception:
                pass
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("")
            return True
        except OSError:
            return False
