"""Background preview service: decode + develop off the UI thread.

Supports stage-checkpoint caching (`pipeline.StageCache`) for responsive live
editing, flip/geometry-aligned Before/After rendering, and on-demand 1:1
native full-resolution preview development when zoomed to >= 100%.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..logging_setup import get_logger
from ..model import adjustments as A
from . import pipeline
from .rawio import ImageData, LoadError, RAW_EXTS, load_embedded_preview, load_image

_LOG = get_logger("engine.service")

#: Keep one 24 MP full-resolution decoded frame + its QImage (~580 MB) in the
#: preview cache only when the machine has comfortable commit headroom.
_FULLRES_CACHE_MIN_COMMIT = 2_200_000_000


def can_retain_fullres(avail_commit_bytes: int | None = None) -> bool:
    """Whether caching a decoded full-resolution frame is safe on this machine."""
    if avail_commit_bytes is None:
        try:
            avail_commit_bytes, _total = pipeline._memory_status()
        except Exception:
            avail_commit_bytes = None
    if avail_commit_bytes is None:
        return True
    return int(avail_commit_bytes) >= _FULLRES_CACHE_MIN_COMMIT


class PreviewService(QObject):
    """Single-worker pipeline: the latest request wins, older ones are dropped."""

    developed = Signal(str, int, object, object, object)  # path, gen, rgb, before_rgb, meta
    failed = Signal(str, int, str)

    def __init__(self, max_side: int = 1600, parent=None):
        super().__init__(parent)
        self.max_side = int(max_side)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview")
        self._lock = threading.RLock()
        self._gen = 0
        self._cache_epoch = 0
        self._cache: OrderedDict[tuple[str, int | None], ImageData] = OrderedDict()
        self._before_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._dust_cache: OrderedDict[tuple[str, int | None], np.ndarray] = OrderedDict()
        self._stage_cache = pipeline.StageCache()

    def request(self, path: str, adj: dict | None, want_before: bool = False,
                full_res: bool = False) -> int:
        with self._lock:
            self._gen += 1
            gen = self._gen
            epoch = self._cache_epoch
            eff_max_side = None if full_res else self.max_side
        self._pool.submit(
            self._work,
            gen,
            epoch,
            eff_max_side,
            path,
            copy.deepcopy(adj) if adj is not None else None,
            want_before,
        )
        return gen

    def current_generation(self) -> int:
        with self._lock:
            return self._gen

    def invalidate(self, path: str | None = None):
        with self._lock:
            self._gen += 1
            self._stage_cache.clear()
            if path is None:
                self._cache_epoch += 1
                self._cache.clear()
                self._before_cache.clear()
                self._dust_cache.clear()
            else:
                for k in [k for k in self._cache if k[0] == path]:
                    self._cache.pop(k, None)
                for k in [k for k in self._before_cache if isinstance(k, tuple) and k and k[0] == path]:
                    self._before_cache.pop(k, None)
                for k in [k for k in self._dust_cache if k[0] == path]:
                    self._dust_cache.pop(k, None)

    def set_max_side(self, max_side: int):
        with self._lock:
            self.max_side = int(max_side)
            self._gen += 1
            self._cache_epoch += 1
            self._cache.clear()
            self._before_cache.clear()
            self._dust_cache.clear()
            self._stage_cache.clear()

    def evict_full_res(self):
        """Drop any cached full-resolution 1:1 frames to reclaim memory immediately."""
        with self._lock:
            for k in [k for k in self._cache if k[1] is None]:
                self._cache.pop(k, None)
            for k in [k for k in self._before_cache if isinstance(k, tuple) and len(k) >= 2 and k[1] is None]:
                self._before_cache.pop(k, None)
            for k in [k for k in self._dust_cache if k[1] is None]:
                self._dust_cache.pop(k, None)
            self._stage_cache.clear()

    def clear_render_cache(self):
        """Drop cached render state (e.g. after switching engine backend).

        Replaces the stage/before caches with fresh objects and bumps the epoch
        and generation: an in-flight worker that captured the old objects may
        keep running for a moment, but its checkpoints land in the discarded
        cache and its result is no longer current.  Leaving the same StageCache
        in place let a superseded GPU/CPU job repopulate it after the clear.
        """
        with self._lock:
            self._gen += 1
            self._cache_epoch += 1
            self._stage_cache = pipeline.StageCache()
            self._before_cache = OrderedDict()
            self._dust_cache.clear()

    def cancel(self):
        with self._lock:
            self._gen += 1

    def shutdown(self, wait: bool = False):
        self.cancel()
        with self._lock:
            self._cache.clear()
            self._before_cache.clear()
            self._dust_cache.clear()
            self._stage_cache.clear()
        self._pool.shutdown(wait=wait, cancel_futures=True)

    # -- worker thread ---------------------------------------------------
    def _get_image(self, path: str, epoch: int, max_side: int | None) -> ImageData:
        key = (path, max_side)
        with self._lock:
            if epoch == self._cache_epoch and key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        img = load_image(path, max_side=max_side)
        retain = max_side is not None or can_retain_fullres()
        with self._lock:
            if epoch == self._cache_epoch and retain:
                self._cache[key] = img
                self._cache.move_to_end(key)
                # Keep at most 1 full-res frame and up to 3 total decoded frames
                if max_side is None:
                    full_keys = [k for k in self._cache if k[1] is None]
                    while len(full_keys) > 1:
                        old_k = full_keys.pop(0)
                        self._cache.pop(old_k, None)
                while len(self._cache) > 3:
                    self._cache.popitem(last=False)
        return img

    def _get_dust_ref(self, ref_path: str, shape, epoch: int, max_side: int | None):
        key = (ref_path, max_side)
        with self._lock:
            ref = self._dust_cache.get(key) if epoch == self._cache_epoch else None
            if ref is not None:
                self._dust_cache.move_to_end(key)
        if ref is None:
            try:
                rimg = load_image(ref_path, max_side=max_side)
                ref = pipeline.develop(rimg, None)
                retain = max_side is not None or can_retain_fullres()
                with self._lock:
                    if epoch == self._cache_epoch and retain:
                        self._dust_cache[key] = ref
                        self._dust_cache.move_to_end(key)
                        while len(self._dust_cache) > 2:
                            self._dust_cache.popitem(last=False)
            except Exception as _dust_exc:  # noqa: BLE001
                _LOG.debug("Dust reference unavailable (%s); continuing without dust removal", _dust_exc)
                ref = None
        if ref is not None and ref.shape[:2] != tuple(shape[:2]):
            import cv2
            ref = cv2.resize(ref, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        return ref

    @staticmethod
    def _before_geom_key(path: str, max_side: int | None, adj: dict | None) -> tuple[tuple, dict | None]:
        if not isinstance(adj, dict):
            return (path, max_side), None
        geom = adj.get("geometry")
        if not isinstance(geom, dict):
            geom = {}
        enabled = adj.get("enabled")
        en_geom = bool(enabled.get("geometry", True)) if isinstance(enabled, dict) else True

        def num(raw, default: float) -> float:
            try:
                out = float(raw)
            except (TypeError, ValueError, OverflowError):
                return default
            return out if math.isfinite(out) else default

        rotation = int(num(geom.get("rotation", 0), 0.0))
        flip_h = bool(geom.get("flip_h", False))
        flip_v = bool(geom.get("flip_v", False))
        straighten = num(geom.get("straighten", 0.0), 0.0)
        persp_h = num(geom.get("perspective_h", 0.0), 0.0)
        persp_v = num(geom.get("perspective_v", 0.0), 0.0)
        crop_raw = geom.get("crop")
        crop_tuple: tuple | None = None
        if isinstance(crop_raw, (list, tuple)) and len(crop_raw) == 4:
            try:
                vals = tuple(round(float(c), 4) for c in crop_raw)
                if all(math.isfinite(v) for v in vals):
                    crop_tuple = vals
            except (TypeError, ValueError, OverflowError):
                crop_tuple = None
        if en_geom and (
            rotation % 360 != 0
            or flip_h
            or flip_v
            or crop_tuple
            or abs(straighten) > 1e-4
            or abs(persp_h) > 1e-4
            or abs(persp_v) > 1e-4
        ):
            key = (
                path,
                max_side,
                rotation % 360,
                flip_h,
                flip_v,
                crop_tuple,
                round(straighten, 2),
                round(persp_h, 2),
                round(persp_v, 2),
                bool(geom.get("include_no_data", False)),
            )
            return key, {"geometry": copy.deepcopy(geom)}
        return (path, max_side), None

    def _work(self, gen: int, epoch: int, max_side: int | None, path: str, adj: dict | None, want_before: bool):
        if gen != self.current_generation():
            return
        with self._lock:
            stage_cache = self._stage_cache
            before_cache = self._before_cache
        # Default viewing: when no adjustments are active, show the file's own
        # embedded preview (camera JPEG for RAW) instead of decoding the RAW or
        # running the develop pipeline.  Try this *before* `_get_image` so default
        # previews are fast and still work when RAW post-processing fails.
        try:
            ext = os.path.splitext(path)[1].lower()
            if ext in RAW_EXTS and (adj is None or A.is_default(adj)):
                t_orig = time.time()
                orig = load_embedded_preview(path, max_side)
                if orig is not None:
                    if gen != self.current_generation():
                        return
                    full_w, full_h = (orig.full_size or (0, 0))
                    src_w, src_h = (orig.source_size or (0, 0))
                    tol_w = max(2, int(round(full_w * 0.02))) if full_w else 0
                    tol_h = max(2, int(round(full_h * 0.02))) if full_h else 0
                    preview_is_small = bool(full_w and full_h and
                                            (src_w < full_w - tol_w or src_h < full_h - tol_h))
                    # A materially smaller embedded JPEG cannot serve as true 1:1;
                    # fall through to the RAW develop path for full-res requests.
                    if not (max_side is None and preview_is_small):
                        out_orig = orig.rgb
                        meta = dict(orig.meta or {})
                        meta["source_size"] = orig.source_size
                        meta["full_size"] = orig.full_size
                        is_full_res = bool((not orig.scaled) and not preview_is_small)
                        meta["is_full_res"] = is_full_res
                        meta["is_scaled_preview"] = not is_full_res
                        meta["develop_ms"] = int((time.time() - t_orig) * 1000)
                        meta["backend"] = "CPU"
                        meta["original_preview"] = True
                        before_orig = out_orig if want_before else None
                        try:
                            self.developed.emit(path, gen, out_orig, before_orig, meta)
                        except RuntimeError:
                            pass
                        return
        except Exception as e:  # noqa: BLE001
            # Any embedded-preview issue simply falls back to the RAW develop path.
            _LOG.debug("Original preview unavailable for %s: %s", path, e)
        if gen != self.current_generation():
            return
        try:
            img = self._get_image(path, epoch, max_side)
        except Exception as e:  # noqa: BLE001
            _LOG.warning("Preview load failed for %s: %s", path, e)
            if gen == self.current_generation():
                try:
                    self.failed.emit(path, gen, str(e))
                except RuntimeError:
                    pass
            return
        if gen != self.current_generation():
            return
        try:
            dust = None
            if adj:
                dn = (adj.get("retouch") or {}).get("dust_off") or {}
                if dn.get("ref"):
                    dust = self._get_dust_ref(dn["ref"], img.rgb.shape, epoch, max_side)
            t0 = time.time()
            info: dict = {}
            out = pipeline.develop(img, adj, dust_ref=dust, stage_cache=stage_cache, info=info)
            if gen != self.current_generation():
                return
            with self._lock:
                geom_key, before_adj = self._before_geom_key(path, max_side, adj)
                before = before_cache.get(geom_key) if epoch == self._cache_epoch else None
                if before is not None:
                    before_cache.move_to_end(geom_key)
            if want_before and before is None:
                # With no geometry change, keep the "before" frame consistent with
                # the default original preview instead of switching to a different
                # camera-look develop rendering mid-edit.
                if before_adj is None and os.path.splitext(path)[1].lower() in RAW_EXTS:
                    try:
                        _orig = load_embedded_preview(path, max_side)
                        if _orig is not None:
                            before = _orig.rgb
                            if before.shape[:2] != out.shape[:2]:
                                import cv2
                                before = cv2.resize(before, (out.shape[1], out.shape[0]),
                                                    interpolation=cv2.INTER_AREA)
                    except Exception:
                        before = None
                if before is None:
                    before = pipeline.develop(img, before_adj)
                with self._lock:
                    if epoch == self._cache_epoch and (max_side is not None or can_retain_fullres()):
                        before_cache[geom_key] = before
                        before_cache.move_to_end(geom_key)
                        # Cap full-res (max_side=None) before frames to at most 1 to bound peak RAM
                        if max_side is None:
                            full_bkeys = [
                                k for k in before_cache
                                if isinstance(k, tuple) and len(k) >= 2 and k[1] is None
                            ]
                            while len(full_bkeys) > 1:
                                before_cache.pop(full_bkeys.pop(0), None)
                        while len(before_cache) > 4:
                            before_cache.popitem(last=False)
            if gen != self.current_generation():
                return
            meta = dict(img.meta)
            meta["source_size"] = img.source_size
            meta["full_size"] = img.full_size
            meta["is_scaled_preview"] = img.scaled
            meta["is_full_res"] = (not img.scaled)
            meta["develop_ms"] = int((time.time() - t0) * 1000)
            meta["backend"] = info.get("backend", "CPU")
            if meta["backend"] == "GPU":
                if info.get("gpu_device"):
                    meta["gpu_device"] = info["gpu_device"]
                if info.get("gpu_backend"):
                    meta["gpu_backend"] = info["gpu_backend"]
            if info.get("elapsed_ms") is not None:
                meta["engine_ms"] = int(info["elapsed_ms"])
            try:
                self.developed.emit(path, gen, out, before, meta)
            except RuntimeError:
                pass
        except Exception as e:  # noqa: BLE001
            _LOG.exception("Preview develop failed for %s", path)
            if gen == self.current_generation():
                try:
                    self.failed.emit(path, gen, str(e))
                except RuntimeError:
                    pass
