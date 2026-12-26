"""On-disk thumbnail cache with bounded LRU size management.

Thumbnails are stored as JPEG files named by a hash of (path, mtime, size) in
%LOCALAPPDATA%/Darkframe/ThumbCache.  Embedded RAW previews are used where
available (fast), otherwise the image is decoded at reduced resolution.

To prevent unbounded disk growth over months of browsing, writes periodically
enforce a configurable LRU byte budget (default 512 MB), evicting the oldest
accessed JPEG thumbnails down to 85% of the cap.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time

import numpy as np
from PIL import Image

from ..logging_setup import get_logger
from .rawio import RAW_EXTS, extract_embedded_thumb, load_embedded_preview

_LOG = get_logger("engine.thumbs")

DEFAULT_MAX_CACHE_BYTES = 512 * 1024 * 1024  # 512 MB
_PRUNE_INTERVAL_WRITES = 64
_TOUCH_INTERVAL_S = 3600.0

_LOCK = threading.Lock()
_MAX_CACHE_BYTES = DEFAULT_MAX_CACHE_BYTES
_WRITE_COUNT = 0


def set_max_cache_mb(mb: int) -> None:
    """Configure the maximum on-disk thumbnail cache size in megabytes."""
    global _MAX_CACHE_BYTES
    try:
        value = int(mb)
    except (TypeError, ValueError, OverflowError):
        value = DEFAULT_MAX_CACHE_BYTES // (1024 * 1024)
    with _LOCK:
        _MAX_CACHE_BYTES = max(16, min(16384, value)) * 1024 * 1024


def get_max_cache_mb() -> int:
    with _LOCK:
        return max(16, int(_MAX_CACHE_BYTES // (1024 * 1024)))


def cache_dir() -> str:
    from ..app_paths import app_data_root
    d = os.path.join(app_data_root(), "ThumbCache")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


def _safe_int(v, default: int = 0) -> int:
    if isinstance(v, bool):
        return default
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return default


def _key(path: str, mtime: float, size: int, max_side: int) -> str:
    try:
        mt = f"{float(mtime):.6f}"
    except (TypeError, ValueError, OverflowError):
        mt = "0.000000"
    sz = _safe_int(size, 0)
    ms = _safe_int(max_side, 320)
    h = hashlib.sha1(f"v2|{path}|{mt}|{sz}|{ms}".encode("utf-8", "replace")).hexdigest()
    return h


def cached_thumb_path(path: str, mtime: float, size: int, max_side: int) -> str:
    return os.path.join(cache_dir(), _key(path, mtime, size, max_side) + ".jpg")


def cache_size_bytes() -> int:
    """Return total byte size of all cached JPEG thumbnails on disk."""
    total = 0
    d = cache_dir()
    try:
        with os.scandir(d) as it:
            for entry in it:
                if entry.name.endswith(".jpg") and entry.is_file():
                    try:
                        total += entry.stat().st_size
                    except OSError:
                        pass
    except OSError:
        pass
    return total


def prune_cache(max_bytes: int | None = None) -> int:
    """Evict least-recently-used thumbnails when cache exceeds ``max_bytes``.

    Returns the number of files deleted.
    """
    if max_bytes is None:
        limit = _MAX_CACHE_BYTES
    else:
        limit = _safe_int(max_bytes, _MAX_CACHE_BYTES)
    if limit <= 0:
        return clear_cache()
    d = cache_dir()
    entries: list[tuple[float, int, str]] = []
    total = 0
    try:
        with os.scandir(d) as it:
            for entry in it:
                if not entry.name.endswith(".jpg") or not entry.is_file():
                    continue
                try:
                    st = entry.stat()
                    entries.append((st.st_mtime, st.st_size, entry.path))
                    total += st.st_size
                except OSError:
                    continue
    except OSError:
        return 0
    if total <= limit:
        return 0
    target = int(limit * 0.85)
    entries.sort(key=lambda x: x[0])  # oldest mtime first
    removed = 0
    for _mt, sz, fp in entries:
        if total <= target:
            break
        try:
            os.remove(fp)
            total -= sz
            removed += 1
        except OSError:
            pass
    return removed


def get_thumbnail(path: str, mtime: float, size: int, max_side: int = 320) -> np.ndarray | None:
    """Return a contiguous RGB uint8 thumbnail, using/generating the disk cache."""
    global _WRITE_COUNT
    cache = cached_thumb_path(path, mtime, size, max_side)
    if os.path.exists(cache):
        try:
            with Image.open(cache) as im:
                arr = np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
            try:
                now = time.time()
                if now - os.path.getmtime(cache) > _TOUCH_INTERVAL_S:
                    os.utime(cache, (now, now))
            except OSError as exc:
                _LOG.debug("Could not touch thumbnail mtime %s: %s", cache, exc)
            return arr
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Cached thumbnail decode failed (%s), regenerating: %s", cache, exc)
    thumb = extract_embedded_thumb(path, max_side=max_side)
    if thumb is None and os.path.splitext(path)[1].lower() in RAW_EXTS:
        # HE/HE*/TicoRAW and other RAWs that LibRaw cannot thumbnail directly:
        # reuse the same HE-aware embedded preview path as the viewer.
        try:
            prev = load_embedded_preview(path, max_side=max_side)
            if prev is not None:
                thumb = np.clip(prev.rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Fallback embedded preview thumbnail failed for %s: %s", path, exc)
    if thumb is None:
        return None
    thumb = np.ascontiguousarray(thumb[..., :3] if thumb.ndim == 3 else np.repeat(thumb[..., None], 3, axis=2),
                                 dtype=np.uint8)
    tmp = f"{cache}.{os.getpid()}.{threading.get_ident()}.tmp"
    wrote = False
    try:
        Image.fromarray(thumb, "RGB").save(tmp, "JPEG", quality=88)
        os.replace(tmp, cache)
        wrote = True
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("Thumbnail cache write failed for %s: %s", cache, exc)
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError as exc2:
            _LOG.debug("Temp thumbnail cleanup failed for %s: %s", tmp, exc2)
    if wrote:
        should_prune = False
        with _LOCK:
            _WRITE_COUNT += 1
            if _WRITE_COUNT >= _PRUNE_INTERVAL_WRITES:
                _WRITE_COUNT = 0
                should_prune = True
        if should_prune:
            try:
                prune_cache()
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("Thumbnail cache prune failed: %s", exc)
    return thumb


def clear_cache() -> int:
    n = 0
    d = cache_dir()
    for f in os.listdir(d):
        if f.endswith(".jpg"):
            try:
                os.remove(os.path.join(d, f)); n += 1
            except OSError:
                pass
    return n
