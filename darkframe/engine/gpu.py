"""Optional GPU acceleration for the Darkframe develop engine.

Two interchangeable engines are supported, both optional and lazily imported:

* **CuPy / CUDA** (NVIDIA): the original NVRTC raw-kernel backend in
  :mod:`gpu_ops`.  Preferred on NVIDIA machines because it has the lowest
  launch overhead and the most mature kernel coverage.
* **PyTorch** (any vendor PyTorch supports): NVIDIA CUDA, AMD ROCm/HIP on
  Linux, Intel XPU (``torch.xpu``), DirectML for AMD/Intel on Windows via
  ``torch-directml``, and Apple MPS.  The same stage formulas run through
  :mod:`torch_compat` with float32 tensor math and CPU fallback for stages
  whose kernels are NVIDIA-specific.

The application stays fully functional without either runtime.  GPU support is
detected lazily at first use and can be disabled with ``DARKFRAME_GPU=0`` (the GUI
also persists a preference that sets this at startup).  ``DARKFRAME_GPU_BACKEND``
can force ``cupy`` or ``torch``; ``DARKFRAME_TORCH_DEVICE`` can force a specific
PyTorch device (``xpu``, ``cuda``, ``mps``, ``dml``, or ``cpu`` for developer
parity tests).  All functions here are local-only; no network access.

On Windows/WDDM a large GPU allocation reserves system commit charge.  Any GPU
failure (including out-of-memory) is reported as a normal Python exception;
:func:`pipeline.develop` catches it and transparently re-renders on the CPU
path so a render can never fail because of GPU pressure.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

from ..logging_setup import get_logger

_LOG = get_logger("engine.gpu")


@dataclass
class GpuStatus:
    available: bool
    enabled: bool
    device: str
    free_bytes: int
    total_bytes: int
    reason: str
    backend: str = ""

    def label(self) -> str:
        if self.available and self.enabled:
            return f"GPU: {self.device}"
        if not self.enabled:
            return "GPU: disabled"
        return f"GPU: CPU fallback ({self.reason})" if self.reason else "GPU: CPU fallback"


_LOCK = threading.RLock()
_PROBED = False
_AVAILABLE = False
_ERROR = ""
_CP = None
_TORCH = None
_TORCH_DEVICE = None
_ENGINE = "cpu"          # "cupy" | "torch" | "cpu"
_BACKEND_LABEL = ""
_DEVICE = ""
_TOTAL = 0
_USER_ENABLED = True
_MIN_PIXELS = 150_000
_PROBE_KERNEL_ERROR = ""
_FAIL_STREAK = 0
_COOLDOWN_UNTIL = 0.0
_COOLDOWN_S = 30.0


def _env_enabled() -> bool:
    v = os.environ.get("DARKFRAME_GPU", "").strip().lower()
    if v in ("0", "off", "false", "no", "cpu", "disable", "disabled"):
        return False
    return True


def _forced_backend() -> str:
    v = os.environ.get("DARKFRAME_GPU_BACKEND", "").strip().lower()
    return v if v in ("cupy", "torch") else ""


def set_enabled(flag: bool) -> None:
    """Enable/disable GPU use for this process (persisted by the UI)."""
    global _USER_ENABLED
    with _LOCK:
        _USER_ENABLED = bool(flag)


def is_enabled() -> bool:
    return _USER_ENABLED and _env_enabled()


# ---------------------------------------------------------------------------
# PyTorch device helpers (CUDA / ROCm / XPU / DirectML / MPS)
# ---------------------------------------------------------------------------
def _dml_module():
    try:
        import torch_directml  # type: ignore
        if bool(torch_directml.is_available()):
            return torch_directml
    except Exception:
        pass
    return None


def _torch_pick_device(torch):
    """Return (device, display_name, backend_label); device is None on failure."""
    forced = os.environ.get("DARKFRAME_TORCH_DEVICE", "").strip().lower()
    try:
        if forced == "cpu":
            return torch.device("cpu"), "CPU (PyTorch dev/test backend)", "PyTorch CPU (dev/test)"
        if forced in ("dml", "directml"):
            dml = _dml_module()
            if dml is None:
                return None, "", "DirectML requested but torch-directml is not available"
            name = "DirectML GPU"
            try:
                name = str(dml.device_name(0)) or name
            except Exception:
                pass
            return dml.device(), f"{name} (DirectML)", "PyTorch DirectML"
        if forced == "xpu":
            if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
                return None, "", "XPU requested but torch.xpu has no Intel GPU"
            dev = torch.device("xpu:0")
            try:
                name = str(torch.xpu.get_device_name(0))
            except Exception:
                name = "Intel XPU"
            return dev, f"{name} (XPU)", "PyTorch XPU"
        if forced == "cuda":
            if not torch.cuda.is_available():
                return None, "", "CUDA requested but torch.cuda is not available"
            dev = torch.device("cuda:0")
            name = torch.cuda.get_device_name(0)
            is_hip = bool(getattr(getattr(torch, "version", None), "hip", None))
            return dev, f"{name} ({'ROCm/HIP' if is_hip else 'CUDA'})", (
                "PyTorch ROCm (HIP)" if is_hip else "PyTorch CUDA")
        if forced == "mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                return None, "", "MPS requested but Apple MPS is not available"
            return torch.device("mps"), "Apple GPU (MPS)", "PyTorch MPS"

        # Auto-detection order: CUDA/ROCm, Intel XPU, DirectML (AMD/Intel
        # Windows fallback), Apple MPS.  Prefer native vendor runtimes over the
        # generic DirectML bridge when both are installed.
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            name = torch.cuda.get_device_name(0)
            is_hip = bool(getattr(getattr(torch, "version", None), "hip", None))
            return dev, f"{name} ({'ROCm/HIP' if is_hip else 'CUDA'})", (
                "PyTorch ROCm (HIP)" if is_hip else "PyTorch CUDA")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            dev = torch.device("xpu:0")
            try:
                name = str(torch.xpu.get_device_name(0))
            except Exception:
                name = "Intel XPU"
            return dev, f"{name} (XPU)", "PyTorch XPU"
        dml = _dml_module()
        if dml is not None:
            name = "DirectML GPU"
            try:
                name = str(dml.device_name(0)) or name
            except Exception:
                pass
            return dml.device(), f"{name} (DirectML)", "PyTorch DirectML"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps"), "Apple GPU (MPS)", "PyTorch MPS"
    except Exception as exc:  # pragma: no cover - driver-specific
        return None, "", f"PyTorch device probe failed ({type(exc).__name__}: {exc})"
    return None, "", "no PyTorch GPU device found (CUDA/ROCm/XPU/DirectML/MPS unavailable)"


def _torch_mem_info(torch, device, label: str = "") -> tuple[int, int]:
    """Best-effort (free, total) bytes for the active PyTorch device."""
    if torch is None or device is None:
        return 0, 0
    try:
        typ = str(getattr(device, "type", device))
        if typ == "cuda":
            free_b, total_b = torch.cuda.mem_get_info(device)
            return int(free_b), int(total_b)
        if typ == "xpu":
            if hasattr(torch.xpu, "mem_get_info"):
                try:
                    free_b, total_b = torch.xpu.mem_get_info(device)
                    return int(free_b), int(total_b)
                except Exception:
                    pass
            try:
                props = torch.xpu.get_device_properties(device)
                total_b = int(getattr(props, "total_memory", 0) or 0)
                # No free-memory query on older XPU runtimes; assume 90 % usable.
                return int(total_b * 0.90) if total_b else 0, total_b
            except Exception:
                return 0, 0
        if typ == "mps":
            try:
                total_b = int(torch.mps.recommended_max_memory())
                alloc = int(torch.mps.current_allocated_memory())
                return max(0, total_b - alloc), total_b
            except Exception:
                return 0, 0
    except Exception:
        pass
    return 0, 0


def _torch_unknown_mem_device(device) -> bool:
    """DirectML/private-use devices expose no free-VRAM query in PyTorch."""
    return str(getattr(device, "type", "")) in ("privateuseone", "privateuse1")


def _unknown_mem_pixel_limit() -> int:
    """Conservative frame-size ceiling when a backend exposes no memory info."""
    try:
        return max(1, int(os.environ.get("DARKFRAME_GPU_UNKNOWN_MEM_MAX_PIXELS", 12_000_000)))
    except ValueError:
        return 12_000_000


def _torch_empty_cache() -> None:
    torch = _TORCH
    dev = _TORCH_DEVICE
    if torch is None:
        return
    try:
        typ = str(getattr(dev, "type", ""))
        if typ == "cuda":
            torch.cuda.empty_cache()
        elif typ == "xpu" and hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()
        elif typ == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    except Exception:
        pass


def _probe_torch(cupy_reason: str) -> bool:
    """Try the PyTorch backend after CuPy/CUDA was unavailable."""
    global _AVAILABLE, _ERROR, _TORCH, _TORCH_DEVICE, _ENGINE, _BACKEND_LABEL
    global _DEVICE, _TOTAL, _PROBE_KERNEL_ERROR
    try:
        import torch  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on install
        if cupy_reason:
            _ERROR = f"{cupy_reason}; PyTorch not installed"
        else:
            _ERROR = f"PyTorch not installed ({type(exc).__name__})"
        return False
    dev, name, label = _torch_pick_device(torch)
    if dev is None:
        _ERROR = label or "no PyTorch GPU device found"
        if cupy_reason:
            _ERROR = f"{cupy_reason}; {_ERROR}"
        return False
    from . import torch_compat
    torch_compat.set_device(dev)
    # Verify real compute + host synchronization, then smoke-test the tensor
    # ops torch_compat actually needs (conv2d/pad-blur, interpolate, indexing,
    # remainder/cumsum/rot90/where/clamp).  Partial-coverage backends such as
    # DirectML used to pass the old elementwise probe and only fail mid-render.
    try:
        x = torch.ones((16,), dtype=torch.float32, device=dev)
        y = x * 2.0 + 1.0
        s = float(y.sum().cpu())
        if s != 48.0:
            raise RuntimeError(f"unexpected probe result {s}")
        xf = torch.arange(16, dtype=torch.float32, device=dev).reshape(1, 1, 4, 4)
        wk = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=dev)
        conv = torch.nn.functional.conv2d(xf, wk, padding=1)
        interp = torch.nn.functional.interpolate(xf, size=(2, 2), mode="bilinear",
                                                 align_corners=False)
        idx = torch.tensor([0, 1], dtype=torch.long, device=dev)
        picked = torch.arange(4, dtype=torch.float32, device=dev).index_select(0, idx)
        mix = torch.remainder(picked, 2.0) + torch.cumsum(picked, dim=0)
        turn = torch.rot90(xf, 1, dims=(2, 3))
        cond = torch.where(picked > 1.0, picked, torch.clamp(picked, 0.0, 1.0))
        total = float((conv.sum() + interp.sum() + mix.sum()
                       + turn.sum() + cond.sum()).cpu())
        if not (total == total and abs(total) != float("inf")):
            raise RuntimeError(f"non-finite probe result {total}")
        del x, y, xf, wk, conv, interp, picked, mix, turn, cond
    except Exception as exc:
        _PROBE_KERNEL_ERROR = f"{type(exc).__name__}: {exc}"
        _ERROR = f"{label} compute test failed"
        return False
    free_b, total_b = _torch_mem_info(torch, dev, label)
    if total_b > 0 and free_b < 220 * 1024 * 1024 and str(dev.type) != "cpu":
        _ERROR = "insufficient free GPU memory"
        _LOG.info("GPU probe: %s has only %d MB free — CPU fallback", name, int(free_b) // (1024 * 1024))
        return False
    _TORCH = torch
    _TORCH_DEVICE = dev
    _ENGINE = "torch"
    _BACKEND_LABEL = label
    _DEVICE = name
    _TOTAL = int(total_b)
    _AVAILABLE = True
    _ERROR = ""
    if total_b:
        _LOG.info("GPU probe: %s ready — %s (%d/%d MB free)", label, name,
                  int(free_b) // (1024 * 1024), int(total_b) // (1024 * 1024))
    else:
        _LOG.info("GPU probe: %s ready — %s", label, name)
    return True


def _probe() -> None:
    global _PROBED, _AVAILABLE, _ERROR, _CP, _DEVICE, _TOTAL, _PROBE_KERNEL_ERROR
    global _ENGINE, _BACKEND_LABEL
    with _LOCK:
        if _PROBED:
            return
        if not _env_enabled():
            _ERROR = "disabled by DARKFRAME_GPU"
            return
        _PROBED = True
        forced = _forced_backend()
        cupy_reason = ""
        if forced != "torch":
            try:
                import cupy as cp  # type: ignore
            except Exception as exc:  # pragma: no cover - depends on install
                cupy_reason = f"CuPy not installed ({type(exc).__name__})"
                if forced == "cupy":
                    # Explicit CuPy request must not silently fall through to a
                    # different backend; report the missing CuPy runtime instead.
                    _ERROR = cupy_reason
                    _LOG.warning("GPU probe failed (%s); using CPU engine", _ERROR)
                    return
                _LOG.info("GPU probe: CuPy unavailable (%s) — trying PyTorch", cupy_reason)
            else:
                try:
                    count = int(cp.cuda.runtime.getDeviceCount())
                    if count <= 0:
                        cupy_reason = "no CUDA device"
                    else:
                        cp.cuda.Device(0).use()
                        props = cp.cuda.runtime.getDeviceProperties(0)
                        raw_name = props.get("name", b"CUDA GPU")
                        _DEVICE = raw_name.decode("utf-8", "replace") if isinstance(raw_name, (bytes, bytearray)) else str(raw_name)
                        free_b, total_b = cp.cuda.Device(0).mem_info
                        _TOTAL = int(total_b)
                        # Verify NVRTC can actually compile/run a kernel (driver+NVRTC present).
                        try:
                            a = cp.arange(16, dtype=cp.float32)
                            _ = float(((a + cp.float32(1.0)) * cp.float32(2.0)).sum())
                            del a
                        except Exception as exc:
                            _PROBE_KERNEL_ERROR = f"{type(exc).__name__}: {exc}"
                            cupy_reason = "CUDA kernel runtime unavailable"
                        if not cupy_reason and int(free_b) < 220 * 1024 * 1024:
                            cupy_reason = "insufficient free GPU memory"
                            _LOG.info("GPU probe: %s has only %d MB free — CPU fallback", _DEVICE, int(free_b) // (1024 * 1024))
                        if not cupy_reason:
                            _AVAILABLE = True
                            _CP = cp
                            _ENGINE = "cupy"
                            _BACKEND_LABEL = "CuPy CUDA"
                            _ERROR = ""
                            _LOG.info("GPU probe: CUDA ready — %s (%d/%d MB free)",
                                      _DEVICE, int(free_b) // (1024 * 1024), int(total_b) // (1024 * 1024))
                            return
                except Exception as exc:  # pragma: no cover - driver-specific
                    cupy_reason = f"{type(exc).__name__}: {exc}"
                if forced == "cupy":
                    _ERROR = cupy_reason
                    _LOG.warning("GPU probe failed (%s); using CPU engine", _ERROR)
                    return
        # Try PyTorch (AMD ROCm, Intel XPU, DirectML, MPS, or CUDA when CuPy missing).
        if _probe_torch(cupy_reason):
            return
        if not _ERROR:
            _ERROR = cupy_reason or "no GPU backend available"
        _LOG.warning("GPU probe: no usable GPU (%s) — using CPU engine", _ERROR)


def _reset_probe_for_tests() -> None:
    """Clear cached probe state (used by backend parity tests / backend switches)."""
    global _PROBED, _AVAILABLE, _ERROR, _CP, _TORCH, _TORCH_DEVICE
    global _ENGINE, _BACKEND_LABEL, _DEVICE, _TOTAL, _PROBE_KERNEL_ERROR
    with _LOCK:
        _PROBED = False
        _AVAILABLE = False
        _ERROR = ""
        _CP = None
        _TORCH = None
        _TORCH_DEVICE = None
        _ENGINE = "cpu"
        _BACKEND_LABEL = ""
        _DEVICE = ""
        _TOTAL = 0
        _PROBE_KERNEL_ERROR = ""


def available() -> bool:
    """True when a usable GPU runtime/device is present and enabled."""
    if not is_enabled():
        return False
    _probe()
    return _AVAILABLE


def backend_name() -> str:
    """Active accelerator API: ``"cupy"``, ``"torch"``, or ``"cpu"``."""
    _probe()
    return _ENGINE if _ENGINE in ("cupy", "torch") else "cpu"


def backend_label() -> str:
    """Human-readable backend/vendor label, e.g. ``"PyTorch XPU"``."""
    _probe()
    if _AVAILABLE and _BACKEND_LABEL:
        return _BACKEND_LABEL
    if _AVAILABLE and _ENGINE == "cupy":
        return "CuPy CUDA"
    return ""


def cp_module():
    """Return the imported ``cupy`` module when the CuPy backend is active."""
    if not available():
        return None
    return _CP if _ENGINE == "cupy" else None


def torch_module():
    """Return the imported ``torch`` module when the PyTorch backend is active."""
    if not available():
        return None
    return _TORCH if _ENGINE == "torch" else None


def torch_device():
    if not available() or _ENGINE != "torch":
        return None
    return _TORCH_DEVICE


def array_module():
    """Return whichever array module implements the active GPU backend."""
    if not available():
        return None
    if _ENGINE == "cupy":
        return _CP
    if _ENGINE == "torch":
        from . import torch_compat
        if _TORCH_DEVICE is not None:
            torch_compat.set_device(_TORCH_DEVICE)
        return torch_compat
    return None


def status() -> GpuStatus:
    # Always probe the hardware/runtime so the UI can offer the toggle even when
    # the user has disabled acceleration in preferences.
    _probe()
    free_b, total_b = 0, _TOTAL
    if _AVAILABLE and _ENGINE == "cupy" and _CP is not None:
        try:
            free_b, total_b = _CP.cuda.Device(0).mem_info
        except Exception:
            free_b, total_b = 0, _TOTAL
    elif _AVAILABLE and _ENGINE == "torch" and _TORCH is not None:
        free_b, total_b = _torch_mem_info(_TORCH, _TORCH_DEVICE, _BACKEND_LABEL)
        if total_b == 0:
            total_b = _TOTAL
    enabled = bool(_AVAILABLE and is_enabled())
    reason = _ERROR if not _AVAILABLE else ("" if enabled else "disabled in preferences")
    return GpuStatus(bool(_AVAILABLE), enabled, _DEVICE,
                     int(free_b), int(total_b), reason,
                     backend=(_BACKEND_LABEL if _AVAILABLE else ""))


def device_name() -> str:
    _probe()
    return _DEVICE


def error_detail() -> str:
    _probe()
    if _PROBE_KERNEL_ERROR:
        return f"{_ERROR}: {_PROBE_KERNEL_ERROR}"
    return _ERROR


def free_pool() -> None:
    """Return cached GPU blocks to the driver (helps under WDDM commit pressure)."""
    with _LOCK:
        engine = _ENGINE
        cp = _CP
    if engine == "torch":
        _torch_empty_cache()
        return
    if cp is None:
        return
    try:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def trim_pool(max_keep_mb: int = 768, min_free_mb: int = 640) -> None:
    """Free cached GPU blocks only when memory is tight, preserving warm speed.

    Calling free_all_blocks after every preview destroyed warm-kernel/allocation
    performance (next preview paid full allocation again).  Keeping a bounded
    pool gives fast interactive edits while still releasing memory under pressure.
    """
    with _LOCK:
        engine = _ENGINE
        cp = _CP
        torch_mod = _TORCH
        torch_dev = _TORCH_DEVICE
        label = _BACKEND_LABEL
    if engine == "torch":
        free_b, total_b = _torch_mem_info(torch_mod, torch_dev, label)
        if total_b > 0 and free_b < min_free_mb * 1024 * 1024:
            _torch_empty_cache()
        return
    if cp is None:
        return
    try:
        pool = cp.get_default_memory_pool()
        try:
            pool_total = int(pool.total_bytes())
        except Exception:
            pool_total = 0
        free_b, _total = cp.cuda.Device(0).mem_info
        if pool_total > max_keep_mb * 1024 * 1024 or int(free_b) < min_free_mb * 1024 * 1024:
            pool.free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def note_success() -> None:
    global _FAIL_STREAK, _COOLDOWN_UNTIL
    with _LOCK:
        _FAIL_STREAK = 0
        _COOLDOWN_UNTIL = 0.0


def note_failure() -> None:
    """Track repeated GPU failures; back off briefly so edits use CPU immediately."""
    global _FAIL_STREAK, _COOLDOWN_UNTIL
    with _LOCK:
        _FAIL_STREAK += 1
        if _FAIL_STREAK >= 2:
            _COOLDOWN_UNTIL = time.monotonic() + _COOLDOWN_S


def in_cooldown() -> bool:
    with _LOCK:
        return _COOLDOWN_UNTIL > time.monotonic()


def min_pixels() -> int:
    """Below this pixel count the CPU path is faster (kernel launch/transfer overhead)."""
    try:
        return max(1, int(os.environ.get("DARKFRAME_GPU_MIN_PIXELS", _MIN_PIXELS)))
    except ValueError:
        return _MIN_PIXELS


def should_use(pixels: int, requested: bool = True) -> bool:
    """Decide whether a frame of ``pixels`` should take the GPU path."""
    if not requested or not available():
        return False
    if int(pixels) < min_pixels() or in_cooldown():
        return False
    # Leave headroom for the desktop compositor; a 24 MP frame needs ~290 MB
    # input + working buffers.  If the GPU is nearly full, CPU is still fast
    # enough for a single preview.
    need = max(160 * 1024 * 1024, int(pixels) * 64)
    if _ENGINE == "cupy":
        cp = _CP
        if cp is not None:
            try:
                free_b, _total = cp.cuda.Device(0).mem_info
                if int(free_b) < need:
                    return False
            except Exception:
                return False
    elif _ENGINE == "torch":
        free_b, total_b = _torch_mem_info(_TORCH, _TORCH_DEVICE, _BACKEND_LABEL)
        if total_b > 0:
            if free_b < need and str(getattr(_TORCH_DEVICE, "type", "")) != "cpu":
                return False
        elif _torch_unknown_mem_device(_TORCH_DEVICE) and int(pixels) > _unknown_mem_pixel_limit():
            # DirectML has no reliable free-memory query; gate large frames so a
            # 24 MP render can't exhaust shared WDDM memory mid-pipeline.
            return False
    return True
