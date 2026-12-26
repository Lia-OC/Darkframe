"""PyTorch compatibility layer exposing the CuPy array API subset used by the
Darkframe GPU engine.

NVIDIA GPUs keep using the native CuPy/CUDA kernels in :mod:`gpu_ops`; this
module lets the exact same stage code run on any PyTorch-supported device
(AMD ROCm/HIP, Intel XPU, DirectML for AMD/Intel on Windows, Apple MPS, and
CUDA when CuPy is not installed).  Only the operations actually used by
``gpu_ops.py``/``gpu_pipeline.py`` are implemented, with focus on matching
CuPy/NumPy semantics (float32 math, symmetric padding, reflect Gaussian blur)
so GPU/CPU parity stays in the same range as the CuPy backend.

The module is never imported unless the GPU probe selected the PyTorch backend.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

IS_TORCH_BACKEND = True
ndarray = torch.Tensor

float32 = torch.float32
float64 = torch.float64
int32 = torch.int32
int64 = torch.int64
uint8 = torch.uint8
bool_ = torch.bool

_DEVICE = torch.device("cpu")


def set_device(device) -> None:
    global _DEVICE
    _DEVICE = torch.device(device)


def get_device():
    return _DEVICE


# CuPy ndarray parity for the handful of method calls in gpu_ops.py.
if not hasattr(torch.Tensor, "astype"):
    def _tensor_astype(self, dtype, copy: bool = False):
        out = self.to(dtype=dtype)
        return out.clone() if copy else out
    torch.Tensor.astype = _tensor_astype
if not hasattr(torch.Tensor, "copy"):
    def _tensor_copy(self):
        return self.clone()
    torch.Tensor.copy = _tensor_copy


def to_type(x, dtype):
    return x.to(dtype=dtype)


def _t(x, like=None):
    if isinstance(x, torch.Tensor):
        t = x
        if t.device != _DEVICE:
            t = t.to(_DEVICE)
        if like is not None and t.dtype != like.dtype:
            t = t.to(like.dtype)
        return t
    if like is not None:
        return torch.as_tensor(x, dtype=like.dtype, device=like.device)
    if isinstance(x, (bool, np.bool_)):
        return torch.as_tensor(bool(x), device=_DEVICE)
    return torch.as_tensor(x, dtype=torch.float32, device=_DEVICE)


def asarray(x, dtype=None):
    if isinstance(x, torch.Tensor):
        t = x
        if t.device != _DEVICE:
            t = t.to(_DEVICE)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        elif dtype is None and t.is_floating_point() and t.dtype != torch.float32:
            t = t.to(torch.float32)
        return t
    if isinstance(x, (int, float, bool, np.number, np.bool_)):
        return torch.tensor(x, dtype=dtype or (torch.bool if isinstance(x, (bool, np.bool_)) else torch.float32),
                            device=_DEVICE)
    t = torch.as_tensor(x, device=_DEVICE)
    try:
        # StageCache arrays are frozen read-only; sharing their buffer emits a
        # PyTorch warning and is an aliasing hazard if a later op writes in place.
        if hasattr(x, "flags") and not x.flags.writeable:
            t = t.clone()
    except Exception:
        pass
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype)
    elif dtype is None and t.is_floating_point() and t.dtype != torch.float32:
        t = t.to(torch.float32)
    return t


def array(x, dtype=None, copy: bool = True):
    t = asarray(x, dtype=dtype)
    return t.clone() if copy else t


def asnumpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def ascontiguousarray(x, dtype=None):
    if not isinstance(x, torch.Tensor):
        return asarray(x, dtype=dtype).contiguous()
    t = x
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype)
    return t.contiguous()


def empty(shape, dtype=None):
    return torch.empty(shape, dtype=dtype or torch.float32, device=_DEVICE)


def empty_like(x, dtype=None):
    return torch.empty_like(x, dtype=dtype or x.dtype)


def zeros(shape, dtype=None):
    return torch.zeros(shape, dtype=dtype or torch.float32, device=_DEVICE)


def zeros_like(x, dtype=None):
    return torch.zeros_like(x, dtype=dtype or x.dtype)


def ones(shape, dtype=None):
    return torch.ones(shape, dtype=dtype or torch.float32, device=_DEVICE)


def arange(stop, dtype=None):
    return torch.arange(stop, dtype=dtype or torch.float32, device=_DEVICE)


def _bound(b, x):
    if isinstance(b, torch.Tensor):
        return b.to(device=x.device, dtype=x.dtype)
    return b


def clip(x, a, b):
    x = _t(x)
    return torch.clamp(x, min=_bound(a, x), max=_bound(b, x))


def maximum(x, y, out=None):
    x = _t(x)
    y = _t(y, like=x)
    r = torch.maximum(x, y)
    if out is not None:
        out.copy_(r)
        return out
    return r


def minimum(x, y, out=None):
    x = _t(x)
    y = _t(y, like=x)
    r = torch.minimum(x, y)
    if out is not None:
        out.copy_(r)
        return out
    return r


def where(cond, a, b):
    c = _t(cond)
    if c.dtype != torch.bool:
        c = c != 0
    if isinstance(a, torch.Tensor):
        ta = _t(a)
        tb = _t(b, like=ta) if isinstance(b, torch.Tensor) else _t(b, like=ta)
    elif isinstance(b, torch.Tensor):
        tb = _t(b)
        ta = _t(a, like=tb)
    else:
        ta = _t(a)
        tb = _t(b, like=ta)
    return torch.where(c, ta, tb)


def stack(tensors, axis=0):
    ts = list(tensors)
    ref = None
    for v in ts:
        if isinstance(v, torch.Tensor):
            ref = v
            break
    out = []
    for v in ts:
        if isinstance(v, torch.Tensor):
            out.append(_t(v, like=ref))
        else:
            out.append(_t(v, like=ref) if ref is not None else _t(v))
    return torch.stack(out, dim=int(axis))


def concatenate(tensors, axis=0):
    ts = list(tensors)
    ref = ts[0] if isinstance(ts[0], torch.Tensor) else None
    out = [_t(v, like=ref) if ref is not None else _t(v) for v in ts]
    return torch.cat(out, dim=int(axis))


def _sym_indices(length: int, pad_left: int, pad_right: int):
    idx = torch.arange(-pad_left, length + pad_right, device=_DEVICE)
    period = 2 * length
    m = torch.remainder(idx, period)
    out = torch.where(m < length, m, period - 1 - m)
    return out.to(torch.long)


def _pad_indices(length: int, pad_left: int, pad_right: int, mode: str):
    idx = torch.arange(-pad_left, length + pad_right, device=_DEVICE)
    if length <= 1:
        return torch.zeros_like(idx, dtype=torch.long)
    if mode == "symmetric":          # numpy/cupy "symmetric": repeats edge (abc|cba)
        period = 2 * length
        m = torch.remainder(idx, period)
        out = torch.where(m < length, m, period - 1 - m)
    elif mode in ("reflect", "mirror"):  # numpy/cupy "reflect": mirror without edge repeat
        period = 2 * (length - 1)
        m = torch.remainder(idx, period)
        out = torch.where(m < length, m, period - m)
    elif mode in ("nearest", "edge", "replicate"):
        out = idx.clamp(0, length - 1)
    elif mode in ("wrap", "circular"):
        out = torch.remainder(idx, length)
    else:
        raise ValueError(f"Unsupported pad mode: {mode!r}")
    return out.to(torch.long)


def _pad_pairs(pad_width):
    """Return ((before_y, after_y), (before_x, after_x)) from NumPy-style specs."""
    if isinstance(pad_width, (int, np.integer)):
        p = (int(pad_width), int(pad_width))
        return p, p
    pw = list(pad_width)
    if not pw:
        return (0, 0), (0, 0)
    if isinstance(pw[0], (int, np.integer)):
        if len(pw) == 1:
            p = (int(pw[0]), int(pw[0]))
            return p, p
        p = (int(pw[0]), int(pw[1]))
        return p, p
    axis_pairs = []
    for item in pw:
        if isinstance(item, (int, np.integer)):
            axis_pairs.append((int(item), int(item)))
        else:
            vals = list(item)
            if len(vals) == 1:
                axis_pairs.append((int(vals[0]), int(vals[0])))
            else:
                axis_pairs.append((int(vals[0]), int(vals[1])))
    if len(axis_pairs) == 1:
        return axis_pairs[0], axis_pairs[0]
    return axis_pairs[0], axis_pairs[1]


def pad(img, pad_width, mode: str = "symmetric", value: float = 0.0):
    """CuPy/NumPy-compatible spatial padding for 2-D or HWC arrays."""
    x = _t(img)
    if x.ndim < 2:
        raise ValueError("pad expects at least a 2-D array")
    p0, p1 = _pad_pairs(pad_width)
    mode = str(mode).lower()
    if mode in ("constant",):
        t = x.unsqueeze(0).unsqueeze(0) if x.ndim == 2 else x.permute(2, 0, 1).unsqueeze(0)
        t = F.pad(t, [p1[0], p1[1], p0[0], p0[1]], mode="constant", value=float(value))
        return t[0, 0] if x.ndim == 2 else t[0].permute(1, 2, 0)
    equivalents = {"edge": "replicate", "nearest": "replicate", "wrap": "circular",
                   "mirror": "reflect", "symmetric": "symmetric", "reflect": "reflect",
                   "replicate": "replicate", "circular": "circular"}
    mode = equivalents.get(mode, mode)
    if mode not in ("symmetric", "reflect", "replicate", "circular"):
        raise ValueError(f"Unsupported pad mode: {mode!r}")
    if p1[0] or p1[1]:
        x = x.index_select(1, _pad_indices(x.shape[1], p1[0], p1[1], mode))
    if p0[0] or p0[1]:
        x = x.index_select(0, _pad_indices(x.shape[0], p0[0], p0[1], mode))
    return x


def cumsum(x, axis=0):
    return torch.cumsum(_t(x), dim=int(axis))


def broadcast_to(x, shape):
    x = _t(x)
    return x.expand(*shape)


def rot90(x, k=1):
    return torch.rot90(_t(x), int(k), dims=(0, 1))


def flip(x, axis=None):
    t = _t(x)
    if axis is None:
        dims = tuple(range(t.ndim))
    elif isinstance(axis, (tuple, list)):
        dims = tuple(int(a) for a in axis)
    else:
        dims = (int(axis),)
    return torch.flip(t, dims=dims)


def mod(x, y):
    x = _t(x)
    return torch.remainder(x, _t(y, like=x))


def exp(x):
    return torch.exp(_t(x))


def sqrt(x):
    return torch.sqrt(_t(x))


def tan(x):
    return torch.tan(_t(x))


def floor(x):
    return torch.floor(_t(x))


def abs(x):
    return torch.abs(_t(x))


def power(x, y):
    x = _t(x)
    return torch.pow(x, _t(y, like=x))


def maximum_scalar(x, v):
    return maximum(x, v)


class RawKernel:  # pragma: no cover - guard: torch backend never compiles CUDA C
    def __init__(self, *args, **kwargs):
        raise RuntimeError("RawKernel is unavailable on the PyTorch GPU backend")


# ---------------------------------------------------------------------------
# scipy.ndimage.gaussian_filter replacement (separable, reflect/symmetric)
# ---------------------------------------------------------------------------
def _gauss_kernel(sigma: float):
    radius = max(1, int(4.0 * float(sigma) + 0.5))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=_DEVICE)
    k = torch.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum().clamp_min(1e-20), radius


def _resize_spatial(x, new_h: int, new_w: int):
    if x.ndim == 2:
        t = x.unsqueeze(0).unsqueeze(0)
        out = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
        return out[0, 0]
    t = x.permute(2, 0, 1).unsqueeze(0)
    out = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return out[0].permute(1, 2, 0)


def _gauss_axis_direct(x, sigma: float, axis: int, mode: str = "symmetric"):
    k, r = _gauss_kernel(sigma)
    channels = 1 if x.ndim == 2 else x.shape[2]
    p0, p1 = (0, 0), (0, 0)
    if axis == 0:
        p0 = (r, r)
    else:
        p1 = (r, r)
    xp = pad(x, (p0, p1), mode=mode)
    inp = xp.unsqueeze(0).unsqueeze(0) if x.ndim == 2 else xp.permute(2, 0, 1).unsqueeze(0)
    if axis == 1:
        w = k.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    else:
        w = k.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    out = F.conv2d(inp, w, groups=channels)
    return out[0, 0] if x.ndim == 2 else out[0].permute(1, 2, 0)


def _gauss_axis(x, axis: int, sigma: float, mode: str = "reflect"):
    s = float(sigma)
    if s <= 0.05:
        return x
    h, w = x.shape[:2]
    if s >= 8.0 and min(h, w) >= 128:
        fac = min(8, max(2, int(s // 4.0)))
        sh, sw = max(16, h // fac), max(16, w // fac)
        small = _resize_spatial(x, sh, sw)
        small = _gauss_axis_direct(small, s / fac, axis, mode=mode)
        return _resize_spatial(small, h, w)
    return _gauss_axis_direct(x, s, axis, mode=mode)


def gaussian_filter(img, sigma, mode: str = "reflect"):
    x = _t(img)
    if isinstance(sigma, (int, float, np.floating)):
        sig = (float(sigma), float(sigma))
    else:
        vals = [float(v) for v in sigma]
        sig = (vals[0] if len(vals) > 0 else 0.0,
               vals[1] if len(vals) > 1 else 0.0)
    # scipy.ndimage mode names -> pad semantics.  `reflect` in scipy is
    # half-sample symmetric (edge repeated); `mirror` is whole-sample reflect.
    scipy_modes = {"reflect": "symmetric", "symmetric": "symmetric",
                   "mirror": "reflect", "nearest": "nearest", "edge": "nearest",
                   "constant": "constant", "wrap": "wrap", "circular": "wrap"}
    pad_mode = scipy_modes.get(str(mode).lower(), str(mode).lower())
    # CuPy's tuple sigma for HWC images is (sy, sx, 0) -> no channel blur.
    h, w = x.shape[:2]
    if sig[0] >= 8.0 and sig[1] >= 8.0 and min(h, w) >= 128:
        # Downsample once before both separable axes instead of resizing twice per axis.
        fac = min(8, max(2, int(min(sig[0], sig[1]) // 4.0)))
        sh, sw = max(16, h // fac), max(16, w // fac)
        small = _resize_spatial(x, sh, sw)
        small = _gauss_axis_direct(small, sig[1] / fac, 1, mode=pad_mode)
        small = _gauss_axis_direct(small, sig[0] / fac, 0, mode=pad_mode)
        return _resize_spatial(small, h, w)
    if sig[1] > 0.05:
        x = _gauss_axis(x, 1, sig[1], mode=pad_mode)
    if sig[0] > 0.05:
        x = _gauss_axis(x, 0, sig[0], mode=pad_mode)
    return x


class _NdImage:
    gaussian_filter = staticmethod(gaussian_filter)


ndimage = _NdImage()


def _bilateral_torch(src, radius: int, inv2sc: float, inv2ss: float):
    """Chunked 2-D bilateral filter matching the CUDA kernel's math/borders."""
    src = _t(src)
    if src.ndim != 2:
        raise ValueError("bilateral expects a 2-D luminance plane")
    h, w = src.shape
    r = int(radius)
    padded = F.pad(src.unsqueeze(0).unsqueeze(0), (r, r, r, r), mode="replicate")[0, 0]
    dst = torch.empty_like(src)
    step = max(1, 500_000 // max(1, int(w)))
    inv2ss_f = float(inv2ss)
    inv2sc_f = float(inv2sc)
    spatial = [math.exp(-(d * d) * inv2ss_f) for d in range(-r, r + 1)]
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        center = src[y0:y1]
        acc = torch.zeros_like(center)
        wsum = torch.zeros_like(center)
        for dy_i, dy in enumerate(range(-r, r + 1)):
            wy = spatial[dy_i]
            row = padded[y0 + r + dy:y1 + r + dy]
            for dx_i, dx in enumerate(range(-r, r + 1)):
                v = row[:, r + dx:r + dx + w]
                d = v - center
                wt = (wy * spatial[dx_i]) * torch.exp(-d * d * inv2sc_f)
                acc += wt * v
                wsum += wt
        dst[y0:y1] = acc / wsum.clamp_min(1e-20)
    return dst
