"""The develop pipeline: turns decoded linear image data plus an adjustment
tree into a display-referred sRGB image.

Stage order (documented in docs/ARCHITECTURE.md):

  1. White balance (linear)          7. Light & Color palette
  2. Exposure compensation (linear)   8. Color Booster
  3. Linear -> sRGB display encoding  9. Lens corrections
  4. Active D-Lighting               10. Geometry (rotate/straighten/perspective/crop)
  5. Picture Control                 11. Retouch (dust, spots, control points, red-eye)
  6. Levels & Curves, LCH            12. Portrait (skin softening, impression balance)
                                     13. Noise reduction, Sharpness, Moiré

Optional `StageCache` checkpoints intermediate buffers after Stage 5 and
Stage 10 so editing downstream sliders (Curves, LCH, Light & Color, Retouch
Brush, Control Points, NR, Sharpness) skips recomputing expensive upstream
stages with bit-for-bit identical output.
"""
from __future__ import annotations

import ctypes
import itertools
import json
import math
import threading
import time

import numpy as np

from ..logging_setup import get_logger
from ..model import adjustments as A
from . import ops
from .rawio import ImageData, linear_to_srgb_extended

_LOG = get_logger("engine.pipeline")
_IMG_UID = itertools.count(1)


def _memory_status() -> tuple[int | None, int | None]:
    """Return (available_commit_bytes, total_physical_bytes) on Windows, else (None, None)."""
    try:
        class _MEMSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        m = _MEMSTATUSEX()
        m.dwLength = ctypes.sizeof(_MEMSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return int(m.ullAvailPageFile), int(m.ullTotalPhys)
    except Exception:
        pass
    return None, None


def _auto_max_pixels() -> int:
    """Pick a stage-cache frame-size cap from installed RAM (26 MP if >= 12 GB, else 4.5 MP)."""
    _avail, total = _memory_status()
    if total is not None and total >= 12 * 1024 ** 3:
        return 26_000_000
    return 4_500_000


class StageCache:
    """Thread-safe 2-checkpoint intermediate buffer cache for interactive editing.

    Checkpoints after Stage 5 and Stage 10 let downstream slider edits skip
    recomputing upstream stages bit-for-bit.  Cached buffers are stored by
    reference and marked read-only (no defensive copies on put/get: a 24 MP
    RGB float32 frame is 290 MB, so copying on every hit would add both latency
    and memory traffic).  Frames larger than ``max_pixels`` are not cached; for
    large frames the cache also refuses to store when the OS reports low
    available commit charge, so 1:1 editing can never push the process into an
    out-of-memory failure.
    """

    def __init__(self, max_pixels: int | None = None):
        self._lock = threading.Lock()
        self._max_pixels = int(_auto_max_pixels() if max_pixels is None else max_pixels)
        self._s5_key: str | None = None
        self._s5_disp: np.ndarray | None = None
        self._s5_headroom: np.ndarray | None = None
        self._s10_key: str | None = None
        self._s10_disp: np.ndarray | None = None
        self._backend_tag: str | None = None
        self.hits_s5: int = 0
        self.hits_s10: int = 0
        self.misses: int = 0

    def clear(self) -> None:
        with self._lock:
            self._s5_key = None
            self._s5_disp = None
            self._s5_headroom = None
            self._s10_key = None
            self._s10_disp = None

    def bind_backend(self, tag: str) -> None:
        """Discard checkpoints when the rendering backend changes (GPU<->CPU)."""
        with self._lock:
            if self._backend_tag is not None and self._backend_tag != tag:
                self._s5_key = None
                self._s5_disp = None
                self._s5_headroom = None
                self._s10_key = None
                self._s10_disp = None
            self._backend_tag = tag

    def get_s5(self, key: str) -> tuple[np.ndarray, np.ndarray | None] | None:
        with self._lock:
            if self._s5_key == key and self._s5_disp is not None:
                self.hits_s5 += 1
                return self._s5_disp, self._s5_headroom
            return None

    def _can_store(self, disp: np.ndarray) -> bool:
        n = disp.shape[0] * disp.shape[1]
        if n > self._max_pixels:
            return False
        if n > 4_500_000:
            avail, _total = _memory_status()
            # ~28 bytes/px for both checkpoints + headroom; keep >= 0.9 GB commit free.
            if avail is not None and avail < 900 * 1024 * 1024 + n * 20:
                return False
        return True

    @staticmethod
    def _freeze(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is not None:
            try:
                arr.setflags(write=False)
            except ValueError:
                pass
        return arr

    def put_s5(self, key: str, disp: np.ndarray, headroom: np.ndarray | None) -> None:
        if not self._can_store(disp):
            return
        hr_store = None
        if headroom is not None and float(headroom.max()) > 1e-5:
            hr_store = self._freeze(headroom)
        with self._lock:
            self._s5_key = key
            self._s5_disp = self._freeze(disp)
            self._s5_headroom = hr_store

    def get_s10(self, key: str) -> np.ndarray | None:
        with self._lock:
            if self._s10_key == key and self._s10_disp is not None:
                self.hits_s10 += 1
                return self._s10_disp
            return None

    def put_s10(self, key: str, disp: np.ndarray) -> None:
        if not self._can_store(disp):
            return
        with self._lock:
            self._s10_key = key
            self._s10_disp = self._freeze(disp)

    def record_miss(self) -> None:
        with self._lock:
            self.misses += 1


def _json_sig(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _stage_keys(image: ImageData, adj: dict, dust_ref: np.ndarray | None) -> tuple[str, str]:
    en = adj.get("enabled", {})
    on = lambda k: bool(en.get(k, True))
    strip_ui = A._strip_ui_keys
    uid = getattr(image, "cache_uid", 0)
    if not uid:
        uid = next(_IMG_UID)
        try:
            image.cache_uid = uid
        except Exception:
            pass
    img_sig = (uid, image.rgb.shape, bool(getattr(image, "is_raw", False)))
    wb = adj["white_balance"]
    wb_geom = (on("geometry"), strip_ui(adj["geometry"])) if (on("white_balance") and wb.get("mode") == "gray_point") else None
    s5_payload = {
        "img": img_sig,
        "en": [on("white_balance"), on("exposure"), on("active_dlighting"), on("picture_control")],
        "wb": strip_ui(wb) if on("white_balance") else None,
        "wb_geom": wb_geom,
        "exp": strip_ui(adj["exposure"]) if on("exposure") else None,
        "adl": adj.get("active_dlighting", "off") if on("active_dlighting") else None,
        "pc": strip_ui(adj["picture_control"]) if on("picture_control") else None,
    }
    s5_key = _json_sig(s5_payload)
    s10_payload = {
        "s5": s5_key,
        "en": [
            on("levels_curves"), on("lch"), on("light_color"), on("color_booster"),
            on("lens"), on("retouch"), on("geometry"),
        ],
        "lc_curve": strip_ui(adj["levels_curves"]) if on("levels_curves") else None,
        "lch": strip_ui(adj["lch"]) if on("lch") else None,
        "lc": strip_ui(adj["light_color"]) if on("light_color") else None,
        "cb": strip_ui(adj["color_booster"]) if on("color_booster") else None,
        "lens": strip_ui(adj["lens"]) if on("lens") else None,
        "dust": (adj["retouch"].get("dust_off"), id(dust_ref)) if on("retouch") else None,
        "geom": strip_ui(adj["geometry"]) if on("geometry") else None,
    }
    s10_key = _json_sig(s10_payload)
    return s5_key, s10_key


def _ctx(img: np.ndarray, image_data: ImageData | None, dust_ref=None) -> dict:
    h, w = img.shape[:2]
    meta = getattr(image_data, "meta", None) or {}
    return {
        "is_raw": bool(getattr(image_data, "is_raw", False)),
        "radius_scale": max(1.0, max(h, w) / 2000.0),
        "width": w, "height": h,
        "dust_ref": dust_ref,
        "lens": meta.get("lens", ""),
        "focal_mm": meta.get("focal_mm"),
        "lens_min_fl": meta.get("lens_min_fl"),
        "lens_max_fl": meta.get("lens_max_fl"),
        "aperture": meta.get("aperture"),
        "pc_camera": meta.get("pc_camera", ""),
    }


def _inv_geometry_point(gx: float, gy: float, geom: dict,
                        img_w: int | None = None, img_h: int | None = None) -> tuple[float, float]:
    """Map a normalised (x, y) clicked on the post-geometry preview back to pre-geometry sensor space."""
    import cv2
    x, y = float(gx), float(gy)
    crop = geom.get("crop")
    if crop and len(crop) == 4:
        cx, cy, cw, ch = [float(v) for v in crop]
        x = cx + x * cw
        y = cy + y * ch
    rot = int(geom.get("rotation", 0)) % 360
    angle = max(-180.0, min(180.0, ops._safe_float(geom.get("straighten", 0.0), 0.0)))
    ph = max(-100.0, min(100.0, ops._safe_float(geom.get("perspective_h", 0.0), 0.0)))
    pv = max(-100.0, min(100.0, ops._safe_float(geom.get("perspective_v", 0.0), 0.0)))
    if img_w and img_h and (abs(angle) > 1e-4 or abs(ph) > 1e-4 or abs(pv) > 1e-4):
        w = int(img_h) if rot in (90, 270) else int(img_w)
        h = int(img_w) if rot in (90, 270) else int(img_h)
        cx, cy = w / 2.0, h / 2.0
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        if abs(angle) > 1e-4:
            rad = math.radians(angle)
            c, s = math.cos(rad), math.sin(rad)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float32)
            T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float32)
            M = T2 @ R @ T1
            src = ((M[:2, :2] @ src.T).T + M[:2, 2]).astype(np.float32)
        if abs(pv) > 1e-4:
            dv = (pv / 100.0) * w * 0.22
            src[0, 0] += dv; src[1, 0] -= dv; src[3, 0] -= dv; src[2, 0] += dv
        if abs(ph) > 1e-4:
            dh = (ph / 100.0) * h * 0.22
            src[0, 1] += dh; src[3, 1] -= dh; src[1, 1] -= dh; src[2, 1] += dh
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        if not bool(geom.get("include_no_data", False)):
            scale = ops._largest_inscribed_scale(H, float(w), float(h))
            if scale < 0.9999:
                inv_s = 1.0 / max(scale, 0.1)
                S = np.array([[inv_s, 0.0, cx * (1.0 - inv_s)],
                              [0.0, inv_s, cy * (1.0 - inv_s)],
                              [0.0, 0.0, 1.0]], dtype=np.float64)
                H = S @ H
        try:
            Hinv = np.linalg.inv(H.astype(np.float64))
            pt = np.array([[[x * w, y * h]]], dtype=np.float64)
            ox, oy = cv2.perspectiveTransform(pt, Hinv).reshape(2)
            x, y = float(ox) / max(1.0, float(w)), float(oy) / max(1.0, float(h))
        except Exception:
            pass
    # Undo flips (applied after rotation in forward apply_geometry)
    if geom.get("flip_v"):
        y = 1.0 - y
    if geom.get("flip_h"):
        x = 1.0 - x
    # Forward rotation: 90 CW maps (x, y) -> (1-y, x), so inverse maps (x', y') -> (y', 1-x')
    if rot == 90:
        x, y = y, 1.0 - x
    elif rot == 180:
        x, y = 1.0 - x, 1.0 - y
    elif rot == 270:
        x, y = 1.0 - y, x
    return float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0))


def _gpu_decide(image: ImageData) -> bool:
    """Return True when the frame should take the optional CUDA path."""
    try:
        from . import gpu
        h, w = image.rgb.shape[:2]
        return gpu.should_use(int(h) * int(w))
    except Exception:
        return False


_GPU_LOCK = threading.RLock()


def develop(image: ImageData, adj: dict | None, dust_ref: np.ndarray | None = None,
            stage_cache: StageCache | None = None, info: dict | None = None) -> np.ndarray:
    """Develop `image` with `adj`; returns float32 sRGB display RGB in [0,1].

    Uses the optional CuPy/CUDA path when available and large enough to benefit,
    transparently falling back to the CPU pipeline on any GPU error.  When
    ``info`` is provided it receives ``backend`` = "GPU" or "CPU", plus cache
    and timing details.
    """
    adj = A.normalize(adj)
    if info is not None:
        info.setdefault("backend", "CPU")
    gpu_requested = _gpu_decide(image)
    if gpu_requested:
        try:
            from . import gpu
            from .gpu_pipeline import develop_gpu
            # Serialize GPU renders: CuPy uses one default stream and a 24 MP
            # frame can reserve several GB, so concurrent exports/previews would
            # otherwise race for VRAM and trigger fallback storms.
            with _GPU_LOCK:
                t0 = time.perf_counter()
                out = develop_gpu(image, adj, dust_ref=dust_ref, stage_cache=stage_cache, info=info)
                if info is not None:
                    info["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
                # Pool trimming and failure counters touch process-global GPU state;
                # keep them under the same lock as the render that owns the pool.
                gpu.note_success()
                gpu.trim_pool()
                return out
        except Exception as exc:
            _LOG.warning("GPU develop failed (%s); re-rendering on CPU", exc)
            if info is not None:
                info["backend"] = "CPU"
                info["gpu_error"] = f"{type(exc).__name__}: {exc}"
            try:
                from . import gpu
                with _GPU_LOCK:
                    gpu.note_failure()
                    if stage_cache is not None:
                        # Never mix GPU-written checkpoints into a CPU fallback:
                        # the output must be a deterministic pure-CPU render.
                        stage_cache.clear()
                    gpu.free_pool()
            except Exception:
                pass
    cpu_t0 = time.perf_counter()
    if stage_cache is not None:
        stage_cache.bind_backend("CPU")
    ctx = _ctx(image.rgb, image, dust_ref)
    en = adj.get("enabled", {})
    on = lambda k: bool(en.get(k, True))

    s5_key = s10_key = None
    disp: np.ndarray | None = None
    headroom: np.ndarray | None = None

    if stage_cache is not None:
        s5_key, s10_key = _stage_keys(image, adj, dust_ref)
        cached_s10 = stage_cache.get_s10(s10_key)
        if cached_s10 is not None:
            disp = cached_s10

    if disp is None:
        cached_s5 = stage_cache.get_s5(s5_key) if (stage_cache is not None and s5_key is not None) else None
        if cached_s5 is not None:
            disp, headroom = cached_s5
        else:
            if stage_cache is not None:
                stage_cache.record_miss()
            rgb = image.rgb
            # 1-2. linear-light operations
            wb = adj["white_balance"]
            base_temp = _base_temp(image)
            mode = wb.get("mode", "camera")
            sample = None
            wb_eval = wb
            if on("white_balance") and mode == "gray_point" and wb.get("gray_point") is not None:
                # Sample directly in linear light so linear multipliers neutralise the point accurately
                sample = np.clip(rgb, 0.0, 4.0)
                if sample.shape[0] > 400:
                    step = sample.shape[0] // 400
                    sample = sample[::step, ::step]
                if on("geometry"):
                    gp = wb["gray_point"]
                    ix, iy = _inv_geometry_point(gp[0], gp[1], adj["geometry"],
                                                 img_w=rgb.shape[1], img_h=rgb.shape[0])
                    wb_eval = {**wb, "gray_point": [ix, iy]}
            if on("white_balance"):
                rgb = ops.apply_white_balance(rgb, wb_eval, base_temp, sample_rgb=sample)
            if on("exposure"):
                rgb = ops.apply_exposure(rgb, float(adj["exposure"].get("ev", 0.0)))

            # 3. display encoding (+ camera-look tone curve for RAW files, keeping highlight headroom)
            disp = linear_to_srgb_extended(rgb)
            headroom = None
            if getattr(image, "is_raw", False):
                disp, headroom = ops.camera_look_tone(disp, return_headroom=True)
            elif disp.size and float(disp.max()) > 1.0 + 1e-5:
                headroom = np.maximum(disp - np.float32(1.0), np.float32(0.0))

            # 4. Active D-Lighting
            if on("active_dlighting"):
                disp = ops.apply_adl(disp, adj.get("active_dlighting", "off"))

            # 5. Picture Control
            if on("picture_control"):
                pc_adj = adj["picture_control"]
                pc_in = disp
                if headroom is not None and float(pc_adj.get("highlight", 0.0)) < -1e-4:
                    # negative PC Highlights reclaims RAW headroom: hand it the
                    # pre-shoulder extended image (only allocated when used)
                    pc_in = disp + headroom
                disp = ops.apply_picture_control(pc_in, pc_adj, ctx)
            else:
                disp = np.clip(disp, 0.0, 1.0)

            if stage_cache is not None and s5_key is not None:
                stage_cache.put_s5(s5_key, disp, headroom)

        # 6. Levels & Curves and LCH
        if on("levels_curves"):
            disp = ops.apply_levels_curves(disp, adj["levels_curves"])
        if on("lch"):
            disp = ops.apply_lch(disp, adj["lch"])

        # 7. Light & Color palette (carry unclipped highlight headroom if Highlight Protection is used)
        lc_hl_recover = on("light_color") and float(adj["light_color"].get("highlight", 0.0)) > 1e-4
        pc_hl_recover = on("picture_control") and float(adj["picture_control"].get("highlight", 0.0)) < -1e-4
        if on("light_color"):
            if lc_hl_recover and not pc_hl_recover and headroom is not None and float(headroom.max()) > 1e-5:
                # gate tuned to the camera-look shoulder: pre-shoulder white (>=1.0)
                # lands around 0.93-0.99 in shouldered display space
                sat_gate = ops.smoothstep(0.85, 0.95, disp)
                disp = disp + headroom * sat_gate
            disp = ops.apply_light_color(disp, adj["light_color"])

        # 8. Color Booster
        if on("color_booster"):
            disp = ops.apply_color_booster(disp, adj["color_booster"])

        # 9. Sensor Dust Off runs in sensor space BEFORE any geometric lens
        # remap (distortion/fisheye/lateral CA) and before crop/rotate.
        if on("retouch"):
            rt = adj["retouch"]
            disp = ops.apply_dust_off(disp, rt.get("dust_off"), {**ctx, "dust_ref": dust_ref})

        # 9b. Lens corrections (distortion / CA / vignette / PF / diffraction)
        if on("lens"):
            disp = ops.apply_lens_corrections(disp, adj["lens"], ctx)

        # 10. Geometry
        if on("geometry"):
            disp = ops.apply_geometry(disp, adj["geometry"], ctx)

        if stage_cache is not None and s10_key is not None:
            stage_cache.put_s10(s10_key, disp)

    # 11. Retouch (post-geometry user-placed spots/strokes & color control points)
    if on("retouch"):
        rt = adj["retouch"]
        disp = ops.apply_spots(disp, rt.get("spots") or [])
        disp = ops.apply_control_points(disp, rt.get("control_points") or [])

    # 12. Portrait (red-eye removal, skin softening, portrait impression balance)
    if on("portrait"):
        port = adj["portrait"]
        red = port.get("red_eye") or {}
        if red.get("auto") or red.get("regions"):
            disp = ops.apply_red_eye(disp, red)
        disp = ops.apply_skin_softening(disp, port.get("skin_softening", "off"), ctx)
        disp = ops.apply_portrait_balance(disp, port.get("balance") or {})

    # 13. Detail: noise reduction, moiré, sharpening
    if on("noise_reduction"):
        disp = ops.apply_noise_reduction(disp, adj["noise_reduction"], ctx)
    if on("sharpness"):
        disp = ops.apply_sharpness(disp, adj["sharpness"], ctx)

    if info is not None and "elapsed_ms" not in info:
        info["elapsed_ms"] = int((time.perf_counter() - cpu_t0) * 1000)
    return np.ascontiguousarray(np.clip(disp, 0.0, 1.0), dtype=np.float32)


def _base_temp(image: ImageData) -> float:
    """Colour temperature at which the decoded image is already balanced."""
    base = getattr(image, "_base_temp", None)
    if base is not None:
        return float(base)
    base = ops.camera_base_temp(image)
    try:
        image._base_temp = base
    except Exception:
        pass
    return base


def develop_to_u8(image: ImageData, adj: dict | None, dust_ref=None) -> np.ndarray:
    """Convenience: develop and quantise to uint8 RGB."""
    out = develop(image, adj, dust_ref=dust_ref)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def histogram(rgb: np.ndarray, mode: str = "rgb") -> dict:
    """Histogram of a display-referred float image.

    Returns {"r": [...], "g": [...], "b": [...], "luma": [...]} with 256 bins
    normalised to 0..1.
    """
    x = np.asarray(rgb, dtype=np.float32)
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    step = max(1, x.shape[0] // 600)
    x = x[::step, ::step]
    lum = np.clip(ops.luma(x), 0.0, 1.0)
    out = {}
    for i, ch in enumerate("rgb"):
        h = np.bincount((x[..., i].ravel() * 255.0).astype(np.int32), minlength=256)[:256].astype(np.float32)
        out[ch] = h
    hl = np.bincount((lum.ravel() * 255.0).astype(np.int32), minlength=256)[:256].astype(np.float32)
    out["luma"] = hl
    mx = max(float(out["r"].max()), float(out["g"].max()), float(out["b"].max()), float(hl.max()), 1.0)
    for k in out:
        out[k] = out[k] / mx
    return out


def clipped_stats(rgb: np.ndarray) -> tuple[float, float]:
    """Fraction of highlight-clipped (any channel >= .995) and shadow-clipped pixels."""
    arr = np.nan_to_num(np.asarray(rgb, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    step = max(1, arr.shape[0] // 500)
    x = arr[::step, ::step]
    hi = float((x.max(axis=2) >= 0.995).mean())
    lo = float((x.max(axis=2) <= 0.004).mean())
    return hi, lo


def output_size(adj: dict, full_w: int, full_h: int) -> tuple[int, int]:
    """Output pixel size after geometry (rotation + crop), matching actual crop rounding."""
    norm = A.normalize(adj)
    if not bool(norm.get("enabled", {}).get("geometry", True)):
        return int(full_w), int(full_h)
    g = norm["geometry"]
    rot = int(g.get("rotation", 0)) % 360
    w, h = (int(full_h), int(full_w)) if rot in (90, 270) else (int(full_w), int(full_h))
    x0, y0, cw, ch = ops._crop_after_rotation(g, w, h)
    return max(1, int(cw)), max(1, int(ch))
