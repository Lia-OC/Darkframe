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


def _ensure_file_handler(logger: logging.Logger, level: int | None = None) -> None:
    """(Re)bind the rotating file handler when the app-data location changes.

    Normally ``LOCALAPPDATA``/``XDG_DATA_HOME`` is stable, but tests, portable
    launches or environment changes can move the log directory.  The old
    handler used to keep pointing at the previous file while ``LogViewer``
    read the new one, silently hiding live log lines and sending writes to a
    stale/deleted directory (which also polluted the test suite).
    """
    global _INITIALIZED
    path = log_file_path()
    target = os.path.abspath(str(path))
    target_level = logging.INFO if level is None else level
    with _LOCK:
        if level is not None:
            logger.setLevel(level)
        current = None
        stale: list[logging.Handler] = []
        for h in list(logger.handlers):
            if isinstance(h, RotatingFileHandler):
                if os.path.abspath(getattr(h, "baseFilename", "")) == target:
                    current = h
                else:
                    stale.append(h)
        for h in stale:
            try:
                logger.removeHandler(h)
            except Exception:
                pass
            try:
                h.flush()
                h.close()
            except Exception:
                pass
        if current is None:
            # Drop an old NullHandler once a real path is writable.
            for h in list(logger.handlers):
                if isinstance(h, logging.NullHandler):
                    try:
                        logger.removeHandler(h)
                    except Exception:
                        pass
            try:
                handler = RotatingFileHandler(
                    str(path),
                    maxBytes=_MAX_BYTES,
                    backupCount=_BACKUP_COUNT,
                    encoding="utf-8",
                )
                handler.setLevel(level if level is not None else logging.INFO)
                handler.setFormatter(logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                ))
                logger.addHandler(handler)
            except OSError:
                # Never block app startup if log directory is read-only
                if not logger.handlers:
                    logger.addHandler(logging.NullHandler())
        elif level is not None:
            current.setLevel(level)
        logger.propagate = False
        _INITIALIZED = True


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the local rotating file logger and return the ``darkframe`` logger."""
    logger = logging.getLogger(_LOG_NAME)
    _ensure_file_handler(logger, level)
    return logger


def get_logger(name: str = _LOG_NAME) -> logging.Logger:
    logger = logging.getLogger(_LOG_NAME)
    if not _INITIALIZED:
        setup_logging()
    else:
        # Cheap rebind check so moved log directories never keep writing to a
        # stale handler (e.g. after tests isolate LOCALAPPDATA).
        _ensure_file_handler(logger)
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
