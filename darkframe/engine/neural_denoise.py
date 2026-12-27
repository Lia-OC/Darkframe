"""Offline neural denoise models for Auto-Edit (NAFNet width-32 / NIND UNet).

The models are small static-shape ONNX graphs bundled under
``darkframe/assets/models`` (or optionally supplied in
``%LOCALAPPDATA%/Darkframe/models`` or ``DARKFRAME_AI_MODELS_DIR``).  They run
entirely locally through ONNX Runtime (DirectML/CUDA/CPU) when available, with
an OpenCV DNN CPU fallback.  Nothing in this module accesses a network.

Both models expect display-referred sRGB float32 RGB in [0, 1], a static
768x768 tile, mirror-padded edges (64 px overlap, 640 px core step).  Outputs
are blended with the original image; Auto-Edit uses a 50 % blend by default.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

import numpy as np

_LOG = logging.getLogger(__name__)

MODEL_NAFNET = "nafnet"
MODEL_NIND = "nind"

MODELS: dict[str, dict] = {
    MODEL_NAFNET: {
        "name": "NAFNet width-32",
        "short": "NAFNet",
        "ui_label": "NAFNet width-32 (MIT)",
        "credit": "NAFNet width-32 — Megvii Research (MIT License; weights derived from darktable-ai)",
        "file": "nafnet_sidd_width32.onnx",
        "tile": 768,
        "overlap": 64,
        "license": "MIT",
    },
    MODEL_NIND: {
        "name": "NIND UNet",
        "short": "NIND",
        "ui_label": "NIND UNet (GPL-3.0)",
        "credit": "NIND UNet — Benoit Brummer / UCLouvain (GPL-3.0; NIND dataset)",
        "file": "nind_unet.onnx",
        "tile": 768,
        "overlap": 64,
        "license": "GPL-3.0",
    },
}

MODEL_CHOICES: list[tuple[str, str]] = [
    (MODEL_NAFNET, str(MODELS[MODEL_NAFNET]["ui_label"])),
    (MODEL_NIND, str(MODELS[MODEL_NIND]["ui_label"])),
]

_LOCK = threading.RLock()
_INFER_LOCK = threading.RLock()
_BACKENDS: dict[tuple[str, str], object] = {}
_RUNTIME: tuple[str, tuple[str, ...]] | None = None
_RUNTIME_CHECKED = False


def valid_model_id(value) -> str:
    """Return a known model id or ``""`` for empty/invalid input."""
    s = str(value or "").strip().lower()
    return s if s in MODELS else ""


def model_name(model_id: str) -> str:
    return str(MODELS.get(valid_model_id(model_id), {}).get("name", "AI Denoise"))


def model_credit(model_id: str) -> str:
    return str(MODELS.get(valid_model_id(model_id), {}).get("credit", ""))


def _truthy_env(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in ("1", "true", "yes", "on")


def _models_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("DARKFRAME_AI_MODELS_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass) / "darkframe" / "assets" / "models")
    dirs.append(Path(__file__).resolve().parent.parent / "assets" / "models")
    try:
        from ..app_paths import app_data_root
        dirs.append(Path(app_data_root()) / "models")
    except Exception:  # pragma: no cover - path helper must never break inference
        pass
    seen: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.append(d)
    return seen


def model_path(model_id: str) -> Path | None:
    """Locate the ONNX file for a known model id (None when missing)."""
    rid = valid_model_id(model_id)
    if not rid:
        return None
    info = MODELS[rid]
    for directory in _models_dirs():
        p = directory / str(info["file"])
        try:
            if p.is_file() and p.stat().st_size > 1024:
                return p
        except OSError:
            continue
    return None


def runtime_info() -> tuple[str, tuple[str, ...]] | None:
    """Return ``(kind, providers)`` for the available local inference runtime.

    kind is ``"onnxruntime"`` or ``"opencv"``.  Cached for the session.
    """
    global _RUNTIME, _RUNTIME_CHECKED
    if _RUNTIME_CHECKED:
        return _RUNTIME
    with _LOCK:
        if _RUNTIME_CHECKED:
            return _RUNTIME
        _RUNTIME_CHECKED = True
        if _truthy_env("DARKFRAME_AI_DISABLE"):
            _RUNTIME = None
            return None
        try:
            import onnxruntime as ort  # local import keeps startup fast
            provs = tuple(str(p) for p in ort.get_available_providers())
            _RUNTIME = ("onnxruntime", provs)
            return _RUNTIME
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("ONNX Runtime unavailable: %s", exc)
        try:
            import cv2  # existing dependency: CPU-only ONNX fallback
            _ = cv2.dnn
            _RUNTIME = ("opencv", ("CPUExecutionProvider",))
            return _RUNTIME
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("OpenCV DNN fallback unavailable: %s", exc)
        _RUNTIME = None
        return None


def reset_runtime_cache() -> None:
    """Clear cached runtime/backend state (tests / runtime diagnostics)."""
    global _RUNTIME, _RUNTIME_CHECKED
    with _LOCK:
        _RUNTIME = None
        _RUNTIME_CHECKED = False
        _BACKENDS.clear()


def is_available(model_id: str) -> bool:
    """True when the model file and a local inference runtime are present."""
    if not valid_model_id(model_id):
        return False
    if model_path(model_id) is None:
        return False
    return runtime_info() is not None


def available_models() -> list[str]:
    return [mid for mid, _label in MODEL_CHOICES if is_available(mid)]


def _choose_providers(available: tuple[str, ...]) -> list[str]:
    prefer = str(os.environ.get("DARKFRAME_AI_PROVIDER", "")).strip().lower()
    avail = set(available)
    if prefer in ("cpu", "opencv"):
        order = ["CPUExecutionProvider"]
    elif prefer in ("dml", "directml"):
        order = ["DmlExecutionProvider", "CPUExecutionProvider"]
    elif prefer == "cuda":
        order = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        # DirectML first: it is the Windows package we ship and works on any
        # DX12 GPU (NVIDIA/AMD/Intel).  CUDA is used when an ORT-GPU build is
        # installed instead; CPU is always the final fallback.
        order = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    chosen = [p for p in order if p in avail]
    if "CPUExecutionProvider" in avail and "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")
    return chosen or ["CPUExecutionProvider"]


class _OrtBackend:
    def __init__(self, path: Path, model_id: str):
        import onnxruntime as ort
        providers = _choose_providers(tuple(str(p) for p in ort.get_available_providers()))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        try:
            self.session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        except Exception:
            # A partly installed GPU provider can fail at session creation;
            # retry CPU-only so Auto-Edit still works.
            if providers != ["CPUExecutionProvider"]:
                self.session = ort.InferenceSession(
                    str(path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
            else:
                raise
        self.input_name = str(self.session.get_inputs()[0].name)
        self.providers = tuple(str(p) for p in self.session.get_providers())
        self.provider = self.providers[0] if self.providers else "Unknown"
        _LOG.info("Neural denoise %s loaded (%s %s)", model_id, self.provider,
                  getattr(ort, "__version__", ""))

    def run(self, tile_nchw: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(tile_nchw, dtype=np.float32)})
        return np.asarray(out[0], dtype=np.float32)


class _CvBackend:
    def __init__(self, path: Path, model_id: str):
        import cv2
        self._cv2 = cv2
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.provider = "OpenCV DNN (CPU)"
        self.providers = ("CPUExecutionProvider",)
        _LOG.info("Neural denoise %s loaded (%s)", model_id, self.provider)

    def run(self, tile_nchw: np.ndarray) -> np.ndarray:
        self.net.setInput(np.ascontiguousarray(tile_nchw, dtype=np.float32))
        return np.asarray(self.net.forward(), dtype=np.float32)


def _get_backend(model_id: str):
    rid = valid_model_id(model_id)
    if not rid:
        return None
    path = model_path(rid)
    if path is None:
        _LOG.warning("Neural denoise model %s not found", rid)
        return None
    rt = runtime_info()
    if rt is None:
        return None
    kind, provs = rt
    prefer = str(os.environ.get("DARKFRAME_AI_PROVIDER", "")).strip().lower()
    key = (rid, f"{kind}:{path}:{prefer}:{','.join(provs)}")
    with _LOCK:
        backend = _BACKENDS.get(key)
        if backend is not None:
            return backend
        # Keep the cache small (NAFNet + NIND + their CPU fallbacks).
        if len(_BACKENDS) >= 4:
            _BACKENDS.clear()
        try:
            if kind == "onnxruntime":
                backend = _OrtBackend(path, rid)
            else:
                backend = _CvBackend(path, rid)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("Neural denoise %s failed to initialise: %s", rid, exc)
            return None
        _BACKENDS[key] = backend
        return backend


def _reflect_indices(n: int, before: int, after: int) -> np.ndarray:
    n = int(n)
    total = int(before) + n + int(after)
    if n <= 1:
        return np.zeros(total, dtype=np.intp)
    idx = np.arange(-int(before), n + int(after), dtype=np.int64)
    period = 2 * (n - 1)
    m = np.abs(idx) % period
    m = np.where(m >= n, period - m, m)
    return m.astype(np.intp)


def reflect_pad_hwc(arr: np.ndarray, top: int, bottom: int, left: int, right: int) -> np.ndarray:
    """Mirror-pad an HWC array for any pad width (even wider than the image)."""
    out = arr
    if top or bottom:
        out = np.take(out, _reflect_indices(out.shape[0], top, bottom), axis=0)
    if left or right:
        out = np.take(out, _reflect_indices(out.shape[1], left, right), axis=1)
    return np.ascontiguousarray(out)


def tile_origins(length: int, tile: int, overlap: int) -> list[int]:
    """Core tile origins along one axis (matches the darktable tiling recipe)."""
    length = int(length)
    tile = int(tile)
    overlap = int(overlap)
    step = tile - 2 * overlap
    if step <= 0 or tile <= 0:
        raise ValueError("tile must be larger than twice the overlap")
    if length <= tile:
        return [0]
    return list(range(0, length, step))


def _run_tiled(backend, img: np.ndarray, tile: int, overlap: int) -> np.ndarray:
    """Run a static-tile RGB model over an HWC float32 image with seamless blending."""
    h, w = int(img.shape[0]), int(img.shape[1])
    tile = int(tile)
    overlap = int(overlap)
    step = tile - 2 * overlap
    if step <= 0:
        raise ValueError("tile must be larger than twice the overlap")
    if h <= tile and w <= tile:
        padded = reflect_pad_hwc(img, 0, tile - h, 0, tile - w)
        out = backend.run(padded.transpose(2, 0, 1)[None].astype(np.float32, copy=False))
        out = np.asarray(out, dtype=np.float32)
        if out.ndim != 4 or out.shape[0] != 1 or out.shape[1] != 3:
            raise ValueError(f"unexpected model output shape {out.shape}")
        return np.ascontiguousarray(out[0, :, :h, :w].transpose(1, 2, 0))

    ys = tile_origins(h, tile, overlap)
    xs = tile_origins(w, tile, overlap)
    pad_after_y = max(overlap, (len(ys) - 1) * step + tile - h - overlap)
    pad_after_x = max(overlap, (len(xs) - 1) * step + tile - w - overlap)
    padded = reflect_pad_hwc(img, overlap, pad_after_y, overlap, pad_after_x)
    out_nchw = np.empty((3, h, w), dtype=np.float32)
    for cy in ys:
        ch = min(step, h - cy)
        for cx in xs:
            cw = min(step, w - cx)
            tile_in = padded[cy:cy + tile, cx:cx + tile].transpose(2, 0, 1)[None]
            out = np.asarray(backend.run(tile_in), dtype=np.float32)
            if out.ndim != 4 or out.shape[0] != 1 or out.shape[1] != 3:
                raise ValueError(f"unexpected model output shape {out.shape}")
            out_nchw[:, cy:cy + ch, cx:cx + cw] = out[0, :, overlap:overlap + ch, overlap:overlap + cw]
    return np.ascontiguousarray(out_nchw.transpose(1, 2, 0))


def denoise_rgb(img: np.ndarray, model_id: str, blend: float = 0.5, *, backend=None) -> np.ndarray | None:
    """Return blended denoised RGB float32 [0,1], or None if unavailable/failed.

    ``backend`` is injectable for tests; production callers omit it.
    """
    rid = valid_model_id(model_id)
    if not rid:
        return None
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return None
    src = np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)
    try:
        b = float(blend)
    except (TypeError, ValueError):
        b = 0.5
    if not np.isfinite(b):
        b = 0.5
    b = max(0.0, min(1.0, b))
    if b <= 1e-6:
        return src.copy()
    try:
        if backend is None:
            backend = _get_backend(rid)
        if backend is None:
            return None
        info = MODELS[rid]
        with _INFER_LOCK:
            neural = _run_tiled(backend, src, int(info["tile"]), int(info["overlap"]))
        neural = np.clip(neural, 0.0, 1.0).astype(np.float32, copy=False)
        if neural.shape != src.shape:
            return None
        if b >= 1.0 - 1e-6:
            return np.ascontiguousarray(neural, dtype=np.float32)
        out = src * np.float32(1.0 - b) + neural * np.float32(b)
        return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
    except Exception as exc:  # noqa: BLE001 - caller falls back to classical NR
        _LOG.warning("Neural denoise %s failed: %s", rid, exc)
        return None
