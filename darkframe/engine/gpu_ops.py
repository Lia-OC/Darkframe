"""GPU implementations of the hot develop-pipeline operations.

Every function here takes and returns float32 arrays from the active GPU array
module: CuPy on NVIDIA (native NVRTC RawKernels) or :mod:`torch_compat` on any
PyTorch-supported vendor GPU (AMD ROCm/HIP, Intel XPU, DirectML, Apple MPS,
PyTorch CUDA).  The math mirrors ``darkframe.engine.ops`` closely so the GPU and
CPU paths produce the same look; small floating-point differences are expected.
Functions that would need a feature not yet ported return ``None`` so the
pipeline can run that stage on the CPU and copy the frame back.
"""
from __future__ import annotations

import math

import numpy as np

from . import gpu, ops

cp = None
cndi = None
LUMA = None
_F32 = float
_IS_TORCH = False
_BOUND_BACKEND = None
_BOUND_DEVICE = None


def _bind_backend() -> bool:
    """Bind (or rebind) the array module chosen by the GPU probe.

    Importing this module must be safe on CPU-only hosts (tools/tests import it
    while DARKFRAME_GPU=0); the old unconditional ``import cupy`` + ``cp.asarray``
    at import time raised there.  Re-binding also lets backend parity tests and
    an in-process GPU/CPU switch use the matching array module and device.
    """
    global cp, cndi, LUMA, _F32, _IS_TORCH, _BOUND_BACKEND, _BOUND_DEVICE
    global _SRGB_LUT_GPU, _BILATERAL_KERNEL, _REMAP_KERNELS
    name = gpu.backend_name()
    target_dev = str(gpu.torch_device()) if name == "torch" else None
    if _BOUND_BACKEND == name and _BOUND_DEVICE == target_dev and cp is not None:
        return True
    _BOUND_BACKEND = name
    _BOUND_DEVICE = target_dev
    _SRGB_LUT_GPU = None
    _BILATERAL_KERNEL = None
    _REMAP_KERNELS = None
    if name == "torch":
        from . import torch_compat as _cp
        from .torch_compat import ndimage as _cndi
        td = gpu.torch_device()
        if td is not None:
            _cp.set_device(td)
    elif name == "cupy":
        try:
            import cupy as _cp
            from cupyx.scipy import ndimage as _cndi
        except Exception:
            cp = cndi = LUMA = None
            _F32 = float
            _IS_TORCH = False
            _BOUND_DEVICE = None
            return False
    else:
        # CPU/no probe yet: keep the module importable without touching CUDA.
        cp = cndi = LUMA = None
        _F32 = float
        _IS_TORCH = False
        _BOUND_DEVICE = None
        return False
    cp = _cp
    cndi = _cndi
    _F32 = float if getattr(cp, "IS_TORCH_BACKEND", False) else cp.float32
    _IS_TORCH = bool(getattr(cp, "IS_TORCH_BACKEND", False))
    try:
        LUMA = cp.asarray([0.2126, 0.7152, 0.0722], dtype=cp.float32)
    except Exception:
        # CuPy installed but no usable CUDA device: leave the module importable.
        cp = cndi = LUMA = None
        _F32 = float
        _IS_TORCH = False
        _BOUND_DEVICE = None
        return False
    return True


_bind_backend()


def _astype(x, dtype, copy: bool = False):
    if _IS_TORCH:
        return cp.to_type(x, dtype)
    return x.astype(dtype, copy=copy)


def _clone(x):
    return x.clone() if _IS_TORCH else x.copy()


def _numel(x) -> int:
    return int(x.numel()) if _IS_TORCH else int(x.size)


def _sm(e0, e1, x):
    inv = _F32(1.0 / (float(e1) - float(e0) + 1e-12))
    t = cp.clip((x - _F32(e0)) * inv, _F32(0.0), _F32(1.0))
    return t * t * (_F32(3.0) - _F32(2.0) * t)


def luma(rgb):
    if rgb.ndim == 3:
        return rgb[..., 0] * _F32(0.2126) + rgb[..., 1] * _F32(0.7152) + rgb[..., 2] * _F32(0.0722)
    return rgb * _F32(0.2126 + 0.7152 + 0.0722)


def _resize_bilinear(img, sh: int, sw: int):
    h, w = img.shape[:2]
    if h == sh and w == sw:
        return img
    # Pixel-centre mapping matching cv2.resize INTER_LINEAR (edge clamped).
    ys = (cp.arange(sh, dtype=cp.float32) + _F32(0.5)) * _F32(h / float(sh)) - _F32(0.5)
    xs = (cp.arange(sw, dtype=cp.float32) + _F32(0.5)) * _F32(w / float(sw)) - _F32(0.5)
    ys = cp.clip(ys, _F32(0.0), _F32(h - 1))
    xs = cp.clip(xs, _F32(0.0), _F32(w - 1))
    y0 = cp.floor(ys).astype(cp.int32)
    x0 = cp.floor(xs).astype(cp.int32)
    y1 = cp.minimum(y0 + 1, h - 1)
    x1 = cp.minimum(x0 + 1, w - 1)
    wy = (ys - y0.astype(cp.float32))[:, None]
    wx = (xs - x0.astype(cp.float32))[None, :]
    if img.ndim == 3:
        wy = wy[..., None]
        wx = wx[..., None]
    a = img[y0[:, None], x0[None, :]]
    b = img[y0[:, None], x1[None, :]]
    c = img[y1[:, None], x0[None, :]]
    d = img[y1[:, None], x1[None, :]]
    top = a + (b - a) * wx
    bot = c + (d - c) * wx
    return (top + (bot - top) * wy).astype(cp.float32, copy=False)


def _downsample2(img):
    h, w = img.shape[:2]
    if h % 2 or w % 2:
        # crop to even then mean 2x2; matches INTER_AREA closely for thumbnails
        hh, ww = h - (h % 2), w - (w % 2)
        if hh < 2 or ww < 2:
            return img
        img = img[:hh, :ww]
    if img.ndim == 3:
        return (img[0::2, 0::2] + img[1::2, 0::2] + img[0::2, 1::2] + img[1::2, 1::2]) * _F32(0.25)
    return (img[0::2, 0::2] + img[1::2, 0::2] + img[0::2, 1::2] + img[1::2, 1::2]) * _F32(0.25)


def blur(img, sigma: float):
    s = float(sigma)
    if s <= 0.05:
        return img.copy()
    h, w = img.shape[:2]
    if s >= 8.0 and min(h, w) >= 128:
        scale = min(8, max(2, int(s // 4.0)))
        sw, sh = max(16, w // scale), max(16, h // scale)
        small = _resize_bilinear(img, sh, sw)
        small = cndi.gaussian_filter(
            small,
            sigma=(s / scale, s / scale, 0.0) if small.ndim == 3 else (s / scale, s / scale),
            mode="reflect",
        )
        return _resize_bilinear(small, h, w)
    return cndi.gaussian_filter(
        img,
        sigma=(s, s, 0.0) if img.ndim == 3 else (s, s),
        mode="reflect",
    )


def blur2d(img, sigma: float):
    s = float(sigma)
    if s <= 0.05:
        return img.copy()
    # For RGB arrays blur only the spatial axes; sigma=s would also blur the
    # channel axis and mix colours.  mode="reflect" matches cv2 BORDER_REFLECT.
    sig = (s, s, 0) if img.ndim >= 3 else s
    return cndi.gaussian_filter(img, sigma=sig, mode="reflect")


def _lut_cp(lut):
    return lut if isinstance(lut, cp.ndarray) else cp.asarray(lut, dtype=cp.float32)


def _chunks(h: int, w: int, target: int = 1_000_000):
    step = max(1, min(h, max(1, target // max(1, w))))
    for y in range(0, h, step):
        yield slice(y, min(h, y + step))


def _inplace(arr, fn, target: int = 1_000_000):
    h, w = arr.shape[:2]
    for sl in _chunks(h, w, target):
        arr[sl] = fn(arr[sl])
    return arr


def _apply_lut_raw(x, lut):
    lut_cp = lut
    n = _numel(lut_cp)
    pos = cp.clip(x, _F32(0.0), _F32(1.0)) * _F32(n - 1)
    if n >= 4096:
        idx = (pos + _F32(0.5)).astype(cp.int32)
        return lut_cp[cp.clip(idx, 0, n - 1)]
    i0 = pos.astype(cp.int32)
    frac = pos - i0.astype(cp.float32)
    i1 = cp.minimum(i0 + 1, n - 1)
    y0 = lut_cp[i0]
    y1 = lut_cp[i1]
    return y0 + (y1 - y0) * frac


def apply_lut(x, lut):
    lut_cp = _lut_cp(lut)
    if x.ndim >= 2 and _numel(x) > 2_000_000:
        out = cp.empty_like(x)
        h, w = x.shape[:2]
        for sl in _chunks(h, w):
            out[sl] = _apply_lut_raw(x[sl], lut_cp)
        return out
    return _apply_lut_raw(x, lut_cp)


def apply_lut_inplace(arr, lut):
    lut_cp = _lut_cp(lut)
    return _inplace(arr, lambda a: _apply_lut_raw(a, lut_cp))


def apply_curve_channel(ch, points):
    if not points or len(points) < 2:
        return ch
    lut = ops._curve_lut_for(points)
    if lut is None:
        return ch
    return apply_lut(ch, lut)


def apply_s_curve(img, strength: float):
    if abs(strength) < 1e-4:
        return img
    k = _F32(float(strength) * 0.9)
    x = cp.clip(img, _F32(0.0), _F32(1.0))
    o = (x - _F32(0.5)) * (_F32(1.0) + k) + _F32(0.5)
    if k > 0:
        o = o + (x * (_F32(1.0) - x) * (_F32(2.0) * x - _F32(1.0))) * (_F32(0.35) * k)
    return cp.clip(o, _F32(0.0), _F32(1.0))


def rgb_to_hsv(rgb):
    x = cp.clip(rgb, _F32(0.0), _F32(1.0))
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = cp.maximum(cp.maximum(r, g), b)
    mn = cp.minimum(cp.minimum(r, g), b)
    diff = mx - mn
    s = cp.where(mx > _F32(1e-8), diff / cp.maximum(mx, _F32(1e-8)), _F32(0.0))
    safe = cp.maximum(diff, _F32(1e-8))
    rc = (mx - r) / safe
    gc = (mx - g) / safe
    bc = (mx - b) / safe
    h = cp.where(mx == r, bc - gc, cp.where(mx == g, _F32(2.0) + rc - bc, _F32(4.0) + gc - rc))
    h = cp.where(diff > _F32(1e-8), h * _F32(60.0), _F32(0.0))
    h = cp.mod(h + _F32(360.0), _F32(360.0))
    return cp.stack([h.astype(cp.float32), s.astype(cp.float32), mx.astype(cp.float32)], axis=-1)


def hsv_to_rgb(hsv):
    h = cp.mod(hsv[..., 0], _F32(360.0))
    s = cp.clip(hsv[..., 1], _F32(0.0), _F32(1.0))
    v = hsv[..., 2]
    c = v * s
    hp = h / _F32(60.0)
    x = c * (_F32(1.0) - cp.abs(cp.mod(hp, _F32(2.0)) - _F32(1.0)))
    z = cp.zeros_like(c)
    sector = cp.floor(hp).astype(cp.int32) % 6
    r1 = cp.where(sector == 0, c, cp.where(sector == 1, x, cp.where(sector == 2, z, cp.where(sector == 3, z, cp.where(sector == 4, x, c)))))
    g1 = cp.where(sector == 0, x, cp.where(sector == 1, c, cp.where(sector == 2, c, cp.where(sector == 3, x, cp.where(sector == 4, z, z)))))
    b1 = cp.where(sector == 0, z, cp.where(sector == 1, z, cp.where(sector == 2, x, cp.where(sector == 3, c, cp.where(sector == 4, c, x)))))
    m = v - c
    return cp.clip(cp.stack([r1 + m, g1 + m, b1 + m], axis=-1), _F32(0.0), _F32(1.0)).astype(cp.float32)


def apply_saturation(img, factor: float):
    if abs(factor - 1.0) < 1e-4:
        return img
    f = _F32(factor)
    l = luma(img)[..., None]
    out = l + (img - l) * f
    return cp.clip(out, _F32(0.0), _F32(1.0))


def apply_hue_rotate(img, degrees: float):
    if abs(degrees) < 1e-3:
        return img
    hsv = rgb_to_hsv(img)
    hsv = hsv.copy()
    hsv[..., 0] = cp.mod(hsv[..., 0] + _F32(degrees), _F32(360.0))
    return hsv_to_rgb(hsv)


def apply_brightness(img, value: float):
    if abs(value) < 1e-4:
        return img
    g = _F32(2.0 ** (-value / 100.0))
    return cp.clip(cp.power(cp.clip(img, _F32(0.0), _F32(1.0)), g), _F32(0.0), _F32(1.0))


def apply_white_balance_matrix(linear_rgb, matrix):
    if matrix is None:
        return linear_rgb
    m = np.asarray(matrix, dtype=np.float32)
    if linear_rgb.ndim != 3 or linear_rgb.shape[2] < 3:
        r, g, b = linear_rgb[..., 0], linear_rgb[..., 1], linear_rgb[..., 2]
        o0 = r * _F32(m[0, 0]) + g * _F32(m[0, 1]) + b * _F32(m[0, 2])
        o1 = r * _F32(m[1, 0]) + g * _F32(m[1, 1]) + b * _F32(m[1, 2])
        o2 = r * _F32(m[2, 0]) + g * _F32(m[2, 1]) + b * _F32(m[2, 2])
        return cp.maximum(cp.stack([o0, o1, o2], axis=-1), _F32(0.0))
    h, w = linear_rgb.shape[:2]
    out = cp.empty_like(linear_rgb)
    m00, m01, m02 = _F32(m[0, 0]), _F32(m[0, 1]), _F32(m[0, 2])
    m10, m11, m12 = _F32(m[1, 0]), _F32(m[1, 1]), _F32(m[1, 2])
    m20, m21, m22 = _F32(m[2, 0]), _F32(m[2, 1]), _F32(m[2, 2])
    for sl in _chunks(h, w):
        r, g, b = linear_rgb[sl][..., 0], linear_rgb[sl][..., 1], linear_rgb[sl][..., 2]
        out[sl][..., 0] = r * m00 + g * m01 + b * m02
        out[sl][..., 1] = r * m10 + g * m11 + b * m12
        out[sl][..., 2] = r * m20 + g * m21 + b * m22
    return cp.maximum(out, _F32(0.0), out=out)


def apply_exposure(linear_rgb, ev: float):
    if not ev:
        return linear_rgb
    return linear_rgb * _F32(2.0 ** float(ev))


_SRGB_LUT_GPU = None


def linear_to_srgb_extended(x):
    """GPU port of rawio.linear_to_srgb_extended using the exact CPU 16384-entry LUT."""
    global _SRGB_LUT_GPU
    if _SRGB_LUT_GPU is None:
        from . import rawio
        _SRGB_LUT_GPU = cp.asarray(rawio._get_linear_to_srgb_lut(), dtype=cp.float32)
    lut_cp = _SRGB_LUT_GPU
    n = _F32(_numel(lut_cp) - 1)
    h, w = x.shape[:2]
    out = cp.empty_like(x)
    slope = _F32(1.055 / 2.4)
    for sl in _chunks(h, w):
        xc = cp.clip(x[sl], _F32(0.0), _F32(4.0))
        lin = cp.clip(xc, _F32(0.0), _F32(1.0))
        idx = cp.clip((lin * n + _F32(0.5)).astype(cp.int32), 0, _numel(lut_cp) - 1)
        out[sl] = lut_cp[idx] + cp.maximum(xc - _F32(1.0), _F32(0.0)) * slope
    return out


def camera_look_tone(img, return_headroom: bool = False):
    lut = ops._CAMERA_LOOK_LUT
    if lut is None:
        lut = ops.curve_lut(ops.CAMERA_LOOK_CURVE)
        ops._CAMERA_LOOK_LUT = lut
    lut_cp = cp.asarray(lut, dtype=cp.float32)
    eps = _F32(1e-5)
    e0 = _F32(ops.CAMERA_LOOK_SHOULDER)
    one_m_e0 = _F32(1.0 - ops.CAMERA_LOOK_SHOULDER)
    h, w = img.shape[:2]
    out = cp.empty_like(img)
    headroom = cp.empty_like(img) if return_headroom else None
    for sl in _chunks(h, w):
        s = img[sl]
        l = cp.maximum(luma(s), _F32(0.0))
        new_l = _apply_lut_raw(l, lut_cp)
        excess = cp.maximum(l - _F32(1.0), _F32(0.0))
        new_l = new_l + excess * _F32(0.45)
        if headroom is not None:
            pre_ratio = cp.clip((new_l + eps) / (l + eps), _F32(0.0), _F32(12.0))
        # Vectorized C1 shoulder — no per-chunk host syncs.
        t = cp.maximum(new_l - e0, _F32(0.0)) / one_m_e0
        t = _F32(1.0) - cp.exp(-t)
        shoulder = e0 + t * one_m_e0
        new_l = cp.where(new_l > e0, shoulder, new_l)
        ratio = cp.clip((new_l + eps) / (l + eps), _F32(0.0), _F32(12.0))
        out[sl] = cp.maximum(s * (ratio[..., None] if s.ndim == 3 else ratio), _F32(0.0))
        if headroom is not None:
            # Headroom exists only where the source luma actually exceeded 1.0;
            # midtones in a block that also contains clipped pixels get exactly 0.
            overload = (l > _F32(1.0))
            hr = cp.maximum(s * (pre_ratio[..., None] if s.ndim == 3 else pre_ratio) - _F32(1.0), _F32(0.0))
            if s.ndim == 3:
                hr = hr * overload[..., None]
            else:
                hr = hr * overload
            headroom[sl] = hr
    if return_headroom:
        if headroom is not None and (_numel(headroom) == 0 or float(headroom.max()) <= 1e-5):
            headroom = None
        return out, headroom
    return out


def highlight_shadow(img, highlight: float, shadow: float):
    if abs(highlight) < 1e-4 and abs(shadow) < 1e-4:
        return img
    src = cp.maximum(img, _F32(0.0))
    blk = src.copy()
    l = luma(blk)
    lc = cp.clip(l, _F32(0.0), _F32(1.0))
    lc_orig = lc
    hl = float(highlight)
    sh = float(shadow)
    if sh > 0:
        w = (_F32(1.0) - _sm(0.0, 0.55, lc)) * _F32((sh / 100.0) * 0.55 * 0.55) * (_F32(1.0) - lc)
        blk = blk + cp.maximum(_F32(1.0) - blk, _F32(0.0)) * w[..., None]
    elif sh < 0:
        w = (_F32(1.0) - _sm(0.0, 0.5, lc)) * _F32((-sh / 100.0) * 0.5)
        blk = blk * (_F32(1.0) - w)[..., None]
    if hl < 0:
        strength = _F32(min(1.0, -hl / 100.0))
        has_excess = bool(float(blk.max()) > 1.0 + 1e-5) if _numel(blk) else False
        if has_excess:
            blk = cp.minimum(blk, _F32(1.0))
            ex = cp.maximum(src - _F32(1.0), _F32(0.0))
        else:
            ex = None
        w = _sm(0.55, 1.0, lc_orig) * (_F32(0.42) * strength)
        pull = cp.maximum(blk - _F32(0.5), _F32(0.0)) * w[..., None]
        blk = blk - pull
        if ex is not None:
            denom = _F32(1.0) + _F32(1.6) * strength * ex
            ex = ex / denom
            ex = ex * (_F32(1.0) - _F32(0.65) * strength)
            blk = blk + ex
    elif hl > 0:
        w = _sm(0.6, 1.0, lc_orig) * _F32((hl / 100.0) * 0.4)
        blk = blk + cp.maximum(_F32(1.0) - blk, _F32(0.0)) * w[..., None]
    return cp.clip(blk, _F32(0.0), _F32(1.0))


def white_black_levels(img, white: float, black: float):
    if abs(white) < 1e-4 and abs(black) < 1e-4:
        return img
    blk = cp.array(img, dtype=cp.float32, copy=True)
    if black > 0:
        b = black / 100.0 * 0.18
        blk = blk - _F32(b)
        blk = cp.clip(blk / _F32(1.0 - b), _F32(0.0), _F32(1.0))
    elif black < 0:
        b = -black / 100.0 * 0.15
        blk = blk * _F32(1.0 - b) + _F32(b)
    if white > 0:
        w = _F32(white / 100.0 * 0.25)
        t = cp.power(cp.clip(blk, _F32(0.0), _F32(1.0)), _F32(2.5))
        blk = cp.clip(blk + t * w, _F32(0.0), _F32(1.0))
    elif white < 0:
        w = _F32(-white / 100.0 * 0.2)
        t = cp.power(cp.clip(blk, _F32(0.0), _F32(1.0)), _F32(2.5))
        blk = cp.clip(blk - t * w, _F32(0.0), _F32(1.0))
    return cp.clip(blk, _F32(0.0), _F32(1.0))


def box_filter(img, k: int):
    """O(1)-per-pixel box average with reflect borders and separable window sums.

    Two 1-D window passes keep intermediate prefix-sum magnitudes small, so
    float32 stays accurate even for large frames and small kernels (a single 2-D
    summed-area table lost ~0.02 on 6 MP frames for k=5).
    """
    k = int(k)
    if k <= 1:
        return img
    r = k // 2
    h, w = img.shape[:2]
    padx = cp.pad(img, ((0, 0), (r, r)), mode="symmetric")
    cx = cp.cumsum(padx, axis=1)
    cx = cp.concatenate([cp.zeros((h, 1), dtype=cx.dtype), cx], axis=1)
    rowsum = cx[:, k:k + w] - cx[:, 0:w]
    pady = cp.pad(rowsum, ((r, r), (0, 0)), mode="symmetric")
    cy = cp.cumsum(pady, axis=0)
    cy = cp.concatenate([cp.zeros((1, w), dtype=cy.dtype), cy], axis=0)
    total = cy[k:k + h, :] - cy[0:h, :]
    return (total * _F32(1.0 / (k * k))).astype(cp.float32)


def guided_filter_gray(I, radius: int, eps: float = 0.02):
    src = cp.ascontiguousarray(I, dtype=cp.float32)
    h, w = src.shape[:2]
    r = max(2, int(round(radius)))
    if r >= 20 and min(h, w) >= 512:
        small = _downsample2(src)
        k = max(3, (r // 2) * 2 + 1)
        mean_I = box_filter(small, k)
        mean_II = box_filter(small * small, k)
        var_I = cp.maximum(mean_II - mean_I * mean_I, _F32(0.0))
        a = var_I / (var_I + _F32(eps))
        b = mean_I - a * mean_I
        mean_a = box_filter(a, k)
        mean_b = box_filter(b, k)
        a_up = _resize_bilinear(mean_a, h, w)
        b_up = _resize_bilinear(mean_b, h, w)
        return cp.clip(a_up * src + b_up, _F32(0.0), _F32(1.0))
    k = r * 2 + 1
    mean_I = box_filter(src, k)
    mean_II = box_filter(src * src, k)
    var_I = cp.maximum(mean_II - mean_I * mean_I, _F32(0.0))
    a = var_I / (var_I + _F32(eps))
    b = mean_I - a * mean_I
    mean_a = box_filter(a, k)
    mean_b = box_filter(b, k)
    return cp.clip(mean_a * src + mean_b, _F32(0.0), _F32(1.0))


def clarity(img, value: float):
    if abs(value) < 1e-4:
        return img
    rad = max(5, int(round(min(img.shape[:2]) / 65.0)))
    l = cp.clip(luma(img), _F32(0.0), _F32(1.0))
    base = guided_filter_gray(l, rad, eps=0.020)
    detail = l - base
    mid = _F32(1.0) - cp.abs(l * _F32(2.0) - _F32(1.0))
    delta = detail * mid * _F32((value / 100.0) * 1.15)
    return cp.clip(img + delta[..., None], _F32(0.0), _F32(1.0))


def clarity_color(img, value: float):
    if abs(value) < 1e-4:
        return img
    rad = max(5, int(round(min(img.shape[:2]) / 65.0)))
    l = cp.clip(luma(img), _F32(0.0), _F32(1.0))
    base = guided_filter_gray(l, rad, eps=0.022)
    detail = l - base
    mid = _F32(1.0) - cp.abs(l * _F32(2.0) - _F32(1.0))
    gain = (detail * mid) / (l + _F32(0.08)) * _F32((value / 100.0) * 1.35) + _F32(1.0)
    gain = cp.clip(gain, _F32(0.55), _F32(1.65))
    return cp.clip(img * gain[..., None], _F32(0.0), _F32(1.0))


def local_dlighting(img, strength: float, focus: str = "shadow"):
    if strength <= 1e-4:
        return img
    src = img
    s32 = _F32(strength)
    rad = max(14, int(round(min(src.shape[:2]) / 16.0)))
    l = cp.clip(luma(src), _F32(0.0), _F32(1.0))
    base = guided_filter_gray(l, rad, eps=0.025)
    expo = float(1.0 - 0.56 * strength) if focus != "highlight" else 1.0
    if abs(expo - 1.0) > 1e-4:
        lut = np.power(np.linspace(0.0, 1.0, 4096, dtype=np.float32), np.float32(expo))
        new_base = apply_lut(base, lut)
    else:
        new_base = cp.clip(base, _F32(0.0), _F32(1.0))
    detail = l - base
    if focus == "both" or focus == "highlight":
        hl_w = _sm(0.62, 1.0, new_base) * _F32(strength * 0.32) * (new_base - _F32(0.48))
        new_base = new_base - hl_w
    detail = detail * _F32(1.0 - 0.08 * strength)
    new_base = cp.clip(new_base + detail, _F32(0.0), _F32(1.0))
    eps = _F32(1e-4)
    ratio = cp.clip((new_base + eps) / (l + eps), _F32(0.25), _F32(4.0))
    out = cp.clip(src * ratio[..., None], _F32(0.0), _F32(1.0))
    shadow_ratio = cp.clip((ratio - _F32(1.04)) * _F32(1.2), _F32(0.0), _F32(1.0))
    if float(shadow_ratio.max()) > 0.05:
        out_l = luma(out)[..., None]
        gain = _F32(1.0) + shadow_ratio * (_F32(0.14) * s32)
        out = cp.clip(out_l + (out - out_l) * gain[..., None], _F32(0.0), _F32(1.0))
    return out


def apply_adl(img, level: str):
    from ..model.adjustments import ADL_STRENGTH
    if level == "auto":
        step = max(1, min(img.shape[:2]) // 160)
        s = ops._adaptive_adl_strength(cp.asnumpy(img[::step, ::step]))
    else:
        s = ADL_STRENGTH.get(level, 0.0)
    if s <= 1e-4:
        return img
    max_v = float(img.max()) if _numel(img) else 0.0
    has_excess = max_v > 1.0 + 1e-5
    work = cp.clip(img, _F32(0.0), _F32(1.0)) if has_excess else img
    out = local_dlighting(work, s, focus="both")
    if has_excess:
        for c in range(3):
            ex = cp.maximum(img[..., c] - _F32(1.0), _F32(0.0)) * _sm(0.90, 1.0, out[..., c])
            out[..., c] = out[..., c] + ex
    out = highlight_shadow(out, -24.0 * s, 10.0 * s)
    return out


def luma_usm(img, amount: float, radius: float, threshold: float = 0.0):
    amt = float(max(-0.85, float(amount)))
    if abs(amt) <= 1e-4 or radius <= 0:
        return img
    l = cp.maximum(luma(img), _F32(1e-5))
    d = blur2d(l, radius)
    d = l - d
    if threshold > 0:
        th = _F32(float(threshold) / 255.0)
        d = d * _sm(0.0, th, cp.abs(d))
    d = cp.clip(d * _F32(amt) + l, _F32(0.0), _F32(1.0))
    ratio = cp.clip(d / l, _F32(0.25), _F32(4.0))
    return cp.clip(img * ratio[..., None], _F32(0.0), _F32(1.0))


def _vignette_darken(img, strength: float):
    if strength <= 1e-4:
        return img
    h, w = img.shape[:2]
    cx, cy = max((w - 1) / 2.0, 1.0), max((h - 1) / 2.0, 1.0)
    xr = ((cp.arange(w, dtype=cp.float32) - _F32(cx)) / _F32(cx)) ** 2
    yr = ((cp.arange(h, dtype=cp.float32) - _F32(cy)) / _F32(cy)) ** 2
    r2 = (yr[:, None] + xr[None, :]) * _F32(0.5)
    gain = cp.clip(_F32(1.0) - _F32(strength) * r2, _F32(0.25), _F32(1.0))
    return cp.clip(img * gain[..., None], _F32(0.0), _F32(1.0))


def _color_blender_active(blender: dict) -> bool:
    return any(isinstance(v, dict) and abs(v.get("hue", 0)) + abs(v.get("saturation", 0)) + abs(v.get("brightness", 0)) > 0.05
               for v in (blender or {}).values())


def _s_curve_inplace(arr, strength: float):
    if abs(strength) < 1e-4:
        return arr
    return _inplace(arr, lambda a: apply_s_curve(a, strength))


def _saturation_inplace(arr, factor: float):
    if abs(factor - 1.0) < 1e-4:
        return arr
    return _inplace(arr, lambda a: apply_saturation(a, factor))


def _brightness_inplace(arr, value: float):
    if abs(value) < 1e-4:
        return arr
    return _inplace(arr, lambda a: apply_brightness(a, value))


def _hue_inplace(arr, degrees: float):
    if abs(degrees) < 1e-3:
        return arr
    return _inplace(arr, lambda a: apply_hue_rotate(a, degrees))


def _highlight_shadow_inplace(arr, hl: float, sh: float):
    if abs(hl) < 1e-4 and abs(sh) < 1e-4:
        return arr
    return _inplace(arr, lambda a: highlight_shadow(a, hl, sh))


def _wb_levels_inplace(arr, white: float, black: float):
    if abs(white) < 1e-4 and abs(black) < 1e-4:
        return arr
    return _inplace(arr, lambda a: white_black_levels(a, white, black))


def _curve_inplace(arr, points):
    if not points or len(points) < 2:
        return arr
    lut = ops._curve_lut_for(points)
    if lut is None:
        return arr
    return apply_lut_inplace(arr, lut)


def _grading_active(grading: dict) -> bool:
    if not isinstance(grading, dict) or not grading:
        return False
    return any(isinstance(b, dict) and any(abs(b.get(k, 0)) > 0.05
               for k in ("hue", "chroma", "brightness"))
               for b in (grading.get("shadow", {}), grading.get("midtone", {}), grading.get("highlight", {})))


def apply_picture_control(img, pc: dict, ctx: dict):
    """GPU Picture Control; returns None for exotic styles left to the CPU path."""
    name = pc.get("name", "camera")
    if name == "camera":
        if ctx.get("is_raw"):
            cam_pc = str(ctx.get("pc_camera") or "").strip().upper()
            style = ops._PC_CAMERA_MAP.get(cam_pc) or (cam_pc.lower() if cam_pc.lower() in ops.PC_STYLES else "standard")
        else:
            style = "none"
    else:
        style = name
    if style == "auto" or style not in ops.PC_STYLES and style != "none":
        return None
    hl = float(pc.get("highlight", 0.0))
    sh = float(pc.get("shadow", 0.0))
    excess = cp.maximum(img - _F32(1.0), _F32(0.0)) if hl < -1e-4 else None
    out = cp.clip(img, _F32(0.0), _F32(1.0))

    warm = 0.0
    green_boost = 0.0
    style_clarity = 0.0
    style_vignette = 0.0
    style_tint = None
    split_sh = None
    split_hi = None
    is_mono = style in ops.MONOCHROME_STYLES
    creative_mono_tone = None

    if style in ops.PC_STYLES:
        st = ops.PC_STYLES[style]
        if st.get("creative_mono"):
            return None
        if is_mono:
            return None
        curve = st.get("curve")
        if curve:
            _curve_inplace(out, curve)
        _s_curve_inplace(out, st.get("contrast", 0.0))
        sat = st.get("sat", 1.0)
        if abs(sat - 1.0) > 1e-4:
            _saturation_inplace(out, sat)
        warm = st.get("warm", 0.0)
        green_boost = st.get("green_boost", 0.0)
        style_clarity = float(st.get("clarity", 0.0))
        style_vignette = float(st.get("vignette", 0.0))
        style_tint = st.get("tint")
        split_sh = st.get("split_sh")
        split_hi = st.get("split_hi")

    if warm:
        warm_gain = cp.asarray([1.0 + 0.04 * warm, 1.0 + 0.008 * warm, 1.0 - 0.038 * warm], dtype=cp.float32)
        wdelta = warm_gain - cp.asarray(1.0, dtype=cp.float32)
        def _warm(a):
            w_l = cp.clip(luma(a), _F32(0.0), _F32(1.0))
            hl_guard = (_F32(1.0) - _sm(0.82, 1.0, w_l) * _F32(0.65))[..., None]
            return cp.clip(a * (_F32(1.0) + wdelta * hl_guard), _F32(0.0), _F32(1.0))
        _inplace(out, _warm)
    if green_boost:
        def _green(a):
            hsv = rgb_to_hsv(a)
            h, s = hsv[..., 0], hsv[..., 1]
            gmask = cp.clip(_F32(1.0) - cp.abs(cp.mod(h - _F32(120.0) + _F32(180.0), _F32(360.0)) - _F32(180.0)) / _F32(60.0), _F32(0.0), _F32(1.0))
            return hsv_to_rgb(cp.stack([h, cp.clip(s * (_F32(1.0) + _F32(green_boost) * gmask), _F32(0.0), _F32(1.0)), hsv[..., 2]], axis=-1))
        _inplace(out, _green)
    if style_tint is not None:
        tint_cp = cp.asarray(style_tint, dtype=cp.float32)
        _inplace(out, lambda a: cp.clip(a * tint_cp, _F32(0.0), _F32(1.0)))
    if split_sh is not None or split_hi is not None:
        sh_cp = cp.asarray(split_sh, dtype=cp.float32) if split_sh is not None else None
        hi_cp = cp.asarray(split_hi, dtype=cp.float32) if split_hi is not None else None
        def _split(a):
            l_st = cp.clip(luma(a), _F32(0.0), _F32(1.0))
            o = a
            if sh_cp is not None:
                w_s = (_F32(1.0) - _sm(0.0, 0.55, l_st))[..., None]
                o = o + w_s * sh_cp
            if hi_cp is not None:
                w_h = _sm(0.45, 1.0, l_st)[..., None]
                o = o + w_h * hi_cp
            return cp.clip(o, _F32(0.0), _F32(1.0))
        _inplace(out, _split)
    if abs(style_clarity) > 1e-4:
        out = clarity_color(out, style_clarity)
    if style_vignette > 1e-4:
        out = _vignette_darken(out, style_vignette)

    cm = pc.get("color_mode", "mode1")
    if cm != "mode1":
        return None
    quick = float(pc.get("quick", 0.0))
    if abs(quick) > 1e-4:
        _s_curve_inplace(out, quick * 0.012)
        _saturation_inplace(out, 1.0 + quick * 0.02)
    if abs(hl) > 1e-4 or abs(sh) > 1e-4:
        if excess is not None and float(excess.max()) > 1e-5:
            hh, ww = out.shape[:2]
            for sl in _chunks(hh, ww):
                out[sl] = out[sl] + excess[sl] * _sm(0.90, 1.0, out[sl])
        _highlight_shadow_inplace(out, hl, sh)
    bright = float(pc.get("brightness", 0.0))
    if abs(bright) > 1e-4:
        _brightness_inplace(out, bright)
    contrast = float(pc.get("contrast", 0.0))
    if abs(contrast) > 1e-4:
        _s_curve_inplace(out, contrast * 0.010)
    wl = float(pc.get("white_level", 0.0))
    bl = float(pc.get("black_level", 0.0))
    if abs(wl) > 1e-4 or abs(bl) > 1e-4:
        _wb_levels_inplace(out, wl, bl)
    sat = float(pc.get("saturation", 0.0))
    if abs(sat) > 1e-4:
        _saturation_inplace(out, 1.0 + sat / 100.0)
    hue = float(pc.get("hue", 0.0))
    if abs(hue) > 1e-4:
        _hue_inplace(out, hue * 0.6)
    rs = float(ctx.get("radius_scale", 1.0))
    cl = float(pc.get("clarity", 0.0))
    if abs(cl) > 1e-4:
        out = clarity_color(out, cl)
    sharp = float(pc.get("sharpening", 0.0))
    if abs(sharp) > 1e-4:
        out = luma_usm(out, sharp / 9.0 * 1.25, 0.8 * rs, 0.0)
    quick_sharp = float(pc.get("quick_sharp", 0.0))
    if abs(quick_sharp) > 1e-4:
        amt = (quick_sharp / 100.0 * 1.0) if quick_sharp > 0 else (quick_sharp / 100.0 * 0.75)
        out = luma_usm(out, amt, 1.2 * rs, 0.0)
    mid_sharp = float(pc.get("mid_sharp", 0.0))
    if abs(mid_sharp) > 1e-4:
        out = luma_usm(out, mid_sharp / 9.0 * 1.2, 3.5 * rs, 0.0)
    if _color_blender_active(pc.get("blender") or {}):
        return None
    if _grading_active(pc.get("grading") or {}):
        return None
    curve = pc.get("curve") or []
    if curve and len(curve) >= 2:
        _curve_inplace(out, curve)
    apply_deg = float(pc.get("apply", 100.0))
    if apply_deg < 99.99:
        alpha = _F32(max(0.0, apply_deg) / 100.0)
        out = cp.clip(img, _F32(0.0), _F32(1.0)) * (_F32(1.0) - alpha) + out * alpha
    return cp.clip(out, _F32(0.0), _F32(1.0))


def apply_levels_curves(img, lc: dict):
    src = img
    in_black = float(lc.get("in_black", 0.0)) / 255.0
    in_white = float(lc.get("in_white", 255.0)) / 255.0
    gamma = max(0.05, float(lc.get("gamma", 1.0)))
    out_black = float(lc.get("out_black", 0.0)) / 255.0
    out_white = float(lc.get("out_white", 255.0)) / 255.0
    do_levels = (abs(in_black) > 1e-5 or abs(in_white - 1.0) > 1e-5 or abs(gamma - 1.0) > 1e-4
                 or abs(out_black) > 1e-5 or abs(out_white - 1.0) > 1e-5)
    lut_rgb = ops._curve_lut_for(lc.get("rgb") or [])
    ch_luts = []
    for i, ch in enumerate(("red", "green", "blue")):
        lut = ops._curve_lut_for(lc.get(ch) or [])
        if lut is not None:
            ch_luts.append((i, lut))
    if not (do_levels or lut_rgb is not None or ch_luts):
        return cp.clip(src, _F32(0.0), _F32(1.0)).astype(cp.float32)
    hh, ww = src.shape[:2]
    out = cp.empty_like(src)
    inv_g = _F32(1.0 / gamma)
    span = _F32(max(in_white - in_black, 1e-4))
    lut_rgb_cp = cp.asarray(lut_rgb, dtype=cp.float32) if lut_rgb is not None else None
    ch_lut_cp = [(i, cp.asarray(lut, dtype=cp.float32)) for i, lut in ch_luts]
    for sl in _chunks(hh, ww):
        o = src[sl]
        if do_levels:
            o = cp.clip((o - _F32(in_black)) / span, _F32(0.0), _F32(1.0))
            if abs(gamma - 1.0) > 1e-4:
                o = cp.power(o, inv_g)
            if abs(out_black) > 1e-5 or abs(out_white - 1.0) > 1e-5:
                o = cp.clip(o * _F32(out_white - out_black) + _F32(out_black), _F32(0.0), _F32(1.0))
        else:
            o = cp.clip(o, _F32(0.0), _F32(1.0))
        if lut_rgb_cp is not None:
            o = _apply_lut_raw(o, lut_rgb_cp)
        for i, lut in ch_lut_cp:
            o = cp.array(o, dtype=cp.float32, copy=True)
            o[..., i] = _apply_lut_raw(o[..., i], lut)
        out[sl] = cp.clip(o, _F32(0.0), _F32(1.0))
    return out


def lch_is_active(lch: dict) -> bool:
    master = lch.get("master") or []
    if not ops._is_identity_curve(master):
        return True
    for group in (lch.get("lightness") or {}, lch.get("chroma") or {}):
        if any(not ops._is_identity_curve(v) for v in group.values()):
            return True
    for v in (lch.get("hue") or {}).values():
        if len(v) >= 2 and not (ops._is_flat_midline(v) if ops._is_centered_hue_curve(v) else ops._is_identity_curve(v)):
            return True
    return False


def apply_light_color(img, lc: dict):
    b = float(lc.get("brightness", 0.0))
    c = float(lc.get("contrast", 0.0))
    hl = float(lc.get("highlight", 0.0))
    sh = float(lc.get("shadow", 0.0))
    dl = float(lc.get("dlighting_hs", 0.0))
    sat = float(lc.get("saturation", 0.0))
    if (abs(b) < 1e-4 and abs(c) < 1e-4 and abs(hl) < 1e-4 and abs(sh) < 1e-4
            and abs(dl) < 1e-4 and abs(sat) < 1e-4):
        return img
    out = cp.array(img, dtype=cp.float32, copy=True)
    if abs(b) > 1e-4:
        _brightness_inplace(out, b)
    if abs(c) > 1e-4:
        _s_curve_inplace(out, c * 0.010)
    if abs(hl) > 1e-4 or abs(sh) > 1e-4:
        _highlight_shadow_inplace(out, -hl, sh)
    if abs(dl) > 1e-4:
        if dl > 0:
            out = local_dlighting(out, dl / 100.0 * 0.9, focus="both")
        else:
            out = local_dlighting(out, -dl / 100.0 * 0.6, focus="highlight")
    if abs(sat) > 1e-4:
        _saturation_inplace(out, 1.0 + sat / 100.0)
    return cp.clip(out, _F32(0.0), _F32(1.0))


def apply_color_booster(img, cb: dict):
    amount = float(cb.get("amount", 0.0))
    if abs(amount) < 1e-4:
        return img
    kind = cb.get("type", "nature")
    hsv = rgb_to_hsv(img)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    a = amount / 100.0
    skin_d = cp.mod(h - _F32(25.0) + _F32(180.0), _F32(360.0)) - _F32(180.0)
    if kind == "people":
        skin = cp.exp(-(skin_d / _F32(18.0)) ** 2) * cp.exp(-((s - _F32(0.45)) / _F32(0.30)) ** 2)
        weight = _F32(1.0) - _F32(0.75) * skin
    else:
        g_d = cp.mod(h - _F32(120.0) + _F32(180.0), _F32(360.0)) - _F32(180.0)
        b_d = cp.mod(h - _F32(215.0) + _F32(180.0), _F32(360.0)) - _F32(180.0)
        y_d = cp.mod(h - _F32(55.0) + _F32(180.0), _F32(360.0)) - _F32(180.0)
        nat = _F32(0.55) + _F32(0.45) * (cp.exp(-(g_d / _F32(40.0)) ** 2)
                                         + cp.exp(-(b_d / _F32(35.0)) ** 2)
                                         + cp.exp(-(y_d / _F32(25.0)) ** 2))
        weight = cp.clip(nat, _F32(0.0), _F32(1.4)) * (_F32(1.0) - _F32(0.5) * cp.exp(-(skin_d / _F32(15.0)) ** 2))
    chroma_gate = cp.clip((s - _F32(0.04)) / _F32(0.25), _F32(0.0), _F32(1.0))
    s2 = cp.clip(s * (_F32(1.0) + _F32(a * 0.9) * weight * chroma_gate), _F32(0.0), _F32(1.0))
    v2 = cp.clip(v * (_F32(1.0) + _F32(a * 0.06) * weight), _F32(0.0), _F32(1.0))
    return hsv_to_rgb(cp.stack([h, s2, v2], axis=-1).astype(cp.float32))


# ---------------------------------------------------------------------------
# Noise reduction (bilateral + chroma blur; NLM/astro/moire stay on CPU)
# ---------------------------------------------------------------------------

_BILATERAL_KERNEL = None


def _bilateral_kernel():
    global _BILATERAL_KERNEL
    if _BILATERAL_KERNEL is None:
        code = r"""
        extern "C" __global__
        void bilateral2d(const float* src, float* dst, int h, int w, int radius,
                         float inv2sc, float inv2ss) {
            int x = blockIdx.x * blockDim.x + threadIdx.x;
            int y = blockIdx.y * blockDim.y + threadIdx.y;
            if (x >= w || y >= h) return;
            float center = src[(long long)y * w + x];
            float sum = 0.0f, wsum = 0.0f;
            for (int dy = -radius; dy <= radius; ++dy) {
                int yy = y + dy;
                if (yy < 0) yy = 0; else if (yy >= h) yy = h - 1;
                for (int dx = -radius; dx <= radius; ++dx) {
                    int xx = x + dx;
                    if (xx < 0) xx = 0; else if (xx >= w) xx = w - 1;
                    float v = src[(long long)yy * w + xx];
                    float d = v - center;
                    float ws = expf(-(float)(dx*dx + dy*dy) * inv2ss);
                    float wr = expf(-d * d * inv2sc);
                    float wt = ws * wr;
                    sum += wt * v;
                    wsum += wt;
                }
            }
            dst[(long long)y * w + x] = sum / fmaxf(wsum, 1e-20f);
        }
        """
        _BILATERAL_KERNEL = cp.RawKernel(code, "bilateral2d")
    return _BILATERAL_KERNEL


def _bilateral(y, d: int, sigma_color: float, sigma_space: float):
    radius = max(1, int(d) // 2)
    h, w = y.shape[:2]
    src = cp.ascontiguousarray(y, dtype=cp.float32)
    inv2sc = _F32(1.0 / (2.0 * max(sigma_color, 1e-6) ** 2))
    inv2ss = _F32(1.0 / (2.0 * max(sigma_space, 1e-6) ** 2))
    if _IS_TORCH:
        return cp._bilateral_torch(src, radius, inv2sc, inv2ss)
    dst = cp.empty_like(src)
    kern = _bilateral_kernel()
    bx, by = 16, 16
    grid = ((w + bx - 1) // bx, (h + by - 1) // by)
    kern(grid, (bx, by), (src, dst, h, w, radius, inv2sc, inv2ss))
    return dst


def _rgb_to_ycc(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = _F32(0.299) * r + _F32(0.587) * g + _F32(0.114) * b
    cr = (r - y) * _F32(0.713) + _F32(0.5)
    cb = (b - y) * _F32(0.564) + _F32(0.5)
    return y, cr, cb


def _ycc_to_rgb(y, cr, cb):
    r = y + (cr - _F32(0.5)) / _F32(0.713)
    b = y + (cb - _F32(0.5)) / _F32(0.564)
    g = (y - _F32(0.299) * r - _F32(0.114) * b) / _F32(0.587)
    return cp.stack([r, g, b], axis=-1)


def apply_noise_reduction(img, nr: dict, ctx: dict):
    """Returns None when the selected combination needs the CPU path."""
    ai_model = str(nr.get("ai_model", "") or "").strip().lower()
    try:
        ai_blend = float(nr.get("ai_blend", 50.0))
    except (TypeError, ValueError):
        ai_blend = 50.0
    if ai_model in ("nafnet", "nind") and ai_blend > 1e-4:
        # Neural models run locally via ONNX Runtime / OpenCV on the CPU side
        # (the GPU pipeline falls back at this stage to ops.apply_noise_reduction).
        return None
    luma_amt = float(nr.get("luminance", 0.0))
    color_amt = float(nr.get("color", 0.0))
    moire = float(nr.get("moire", 0.0))
    edge_amt = float(nr.get("edge", 0.0))
    astro = float(nr.get("astro", 0.0))
    method = str(nr.get("method", "better"))
    sharp = float(nr.get("sharpness", 0.0))
    if astro > 1e-4 or moire > 1e-4 or method == "better2013":
        return None
    out = img
    if luma_amt > 1e-4 or edge_amt > 1e-4:
        base_strength = min(1.0, luma_amt / 100.0)
        strength = min(1.0, max(luma_amt, 0.65 * edge_amt) / 100.0)
        y, cr, cb = _rgb_to_ycc(cp.clip(out, _F32(0.0), _F32(1.0)))
        if method == "faster":
            y = _bilateral(y, 3, 0.02 + 0.10 * strength, 2.0 + 4.0 * strength)
        elif method == "camera_compatible":
            y = _bilateral(y, 5, 0.02 + 0.12 * strength, 2.0 + 4.5 * strength)
        else:
            y = _bilateral(y, 5, 0.02 + 0.06 * strength, 2.0 + 3.5 * strength)
            y = _bilateral(y, 5, 0.015 + 0.045 * strength, 2.0 + 3.0 * strength)
        smooth = cp.clip(_ycc_to_rgb(y, cr, cb), _F32(0.0), _F32(1.0))
        if edge_amt > 1e-4:
            lo = luma(out)
            edge_grad = cp.abs(lo - blur(lo, 1.4))
            edge_w = cp.clip(edge_grad * _F32(10.0), _F32(0.0), _F32(1.0)) * _F32((edge_amt / 100.0) * 0.75)
            blend = cp.clip(_F32(base_strength) + edge_w, _F32(0.0), _F32(1.0))[..., None]
            out = out * (_F32(1.0) - blend) + smooth * blend
        else:
            bs = _F32(base_strength)
            out = out * (_F32(1.0) - bs) + smooth * bs
    if color_amt > 1e-4:
        c_strength = min(1.0, color_amt / 100.0)
        rs = min(2.5, float(ctx.get("radius_scale", 1.0)))
        # Match CPU ops.apply_noise_reduction: 3 px sigma cap + min(rs, 1.0) so
        # GPU chroma NR doesn't bleed colour across edges on 24 MP frames.
        sig = min(3.0, (1.5 + 8.0 * c_strength) * min(rs, 1.0))
        y, cr0, cb0 = _rgb_to_ycc(cp.clip(out, _F32(0.0), _F32(1.0)))
        cb = blur2d(cb0, sig)
        cr = blur2d(cr0, sig)
        cs = _F32(c_strength)
        cr_b = cr0 * (_F32(1.0) - cs) + cr * cs
        cb_b = cb0 * (_F32(1.0) - cs) + cb * cs
        out = cp.clip(_ycc_to_rgb(y, cr_b, cb_b), _F32(0.0), _F32(1.0))
    if abs(sharp) > 1e-4:
        out = luma_usm(out, sharp / 100.0 * 0.8, 0.8 * float(ctx.get("radius_scale", 1.0)), 0.0)
    return cp.clip(out, _F32(0.0), _F32(1.0)).astype(cp.float32)


def apply_sharpness(img, sharp: dict, ctx: dict):
    mode = sharp.get("mode", "sharpening")
    rs = float(ctx.get("radius_scale", 1.0))
    if mode == "sharpening":
        amt = float(sharp.get("amount", 0.0))
        if amt <= 1e-4:
            return img
        return luma_usm(img, amt / 100.0 * 1.5, 0.85 * rs, 0.0)
    if mode == "unsharp":
        amount = float(sharp.get("amount", 0.0))
        radius = float(sharp.get("radius", 1.0))
        threshold = float(sharp.get("threshold", 0.0))
        if amount <= 1e-4 or radius <= 0:
            return img
        out = img
        chans = sharp.get("channels") or {"rgb": 100.0}
        for ch, val in chans.items():
            v = float(val)
            if v <= 0:
                continue
            if ch == "rgb":
                out = luma_usm(out, amount / 100.0 * (v / 100.0), radius * rs, threshold)
            else:
                idxs = {"red": (0,), "green": (1,), "blue": (2,),
                        "cyan": (1, 2), "magenta": (0, 2), "yellow": (0, 1)}.get(ch)
                if idxs is None:
                    continue
                out = cp.array(out, dtype=cp.float32, copy=True)
                w = amount / 100.0 * (v / 100.0)
                for idx in idxs:
                    out[..., idx] = _usm_channel(out[..., idx], w, radius * rs, threshold)
        return out
    return img


def _usm_channel(ch, amount: float, radius: float, threshold: float = 0.0):
    amt = _F32(max(-0.85, float(amount)))
    if abs(float(amt)) <= 1e-4 or radius <= 0:
        return ch
    d = blur2d(ch, radius)
    d = ch - d
    if threshold > 0:
        th = _F32(float(threshold) / 255.0)
        d = d * _sm(0.0, th, cp.abs(d))
    d = cp.clip(d * amt + ch, _F32(0.0), _F32(1.0))
    return d


def apply_geometry_basic(img, geom: dict):
    """Rotate/flip/crop on GPU; returns None when straighten/perspective is active."""
    if abs(float(geom.get("straighten", 0.0))) > 1e-4 or abs(float(geom.get("perspective_h", 0.0))) > 1e-4 \
            or abs(float(geom.get("perspective_v", 0.0))) > 1e-4:
        return None
    out = img
    rot = int(geom.get("rotation", 0)) % 360
    if rot:
        k = {90: 3, 180: 2, 270: 1}.get(rot, 0)
        if k:
            out = cp.ascontiguousarray(cp.rot90(out, k))
    if geom.get("flip_h"):
        out = cp.ascontiguousarray(cp.flip(out, axis=1))
    if geom.get("flip_v"):
        out = cp.ascontiguousarray(cp.flip(out, axis=0))
    x0, y0, cw, ch = ops._crop_after_rotation(geom, out.shape[1], out.shape[0])
    if (x0, y0, cw, ch) != (0, 0, out.shape[1], out.shape[0]):
        out = out[y0:y0 + ch, x0:x0 + cw]
    return cp.ascontiguousarray(out, dtype=cp.float32)


# ---------------------------------------------------------------------------
# Lens corrections (radial remap / lateral CA / vignette / PF / axial CA / diffraction)
# ---------------------------------------------------------------------------

_REMAP_SRC = r"""
__device__ inline int reflect_i(int i, int n) {
    int period = 2 * n;
    int m = i % period;
    if (m < 0) m += period;
    if (m >= n) m = period - 1 - m;
    return m;
}
__device__ inline float cubic_w(float x) {
    const float a = -0.75f;
    float d = fabsf(x);
    if (d <= 1.0f) return ((a + 2.0f) * d - (a + 3.0f)) * d * d + 1.0f;
    if (d < 2.0f) return ((a * d - 5.0f * a) * d + 8.0f * a) * d - 4.0f * a;
    return 0.0f;
}
extern "C" __global__
void remap_rgb_bicubic(const float* src, float* dst, const float* mx, const float* my, int h, int w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int p = y * w + x;
    float fx = mx[p], fy = my[p];
    int ix = (int)floorf(fx), iy = (int)floorf(fy);
    float wx[4], wy[4];
    int xs[4], ys[4];
    for (int k = 0; k < 4; ++k) {
        int kx = ix - 1 + k, ky = iy - 1 + k;
        wx[k] = cubic_w(fx - (float)kx);
        wy[k] = cubic_w(fy - (float)ky);
        xs[k] = reflect_i(kx, w);
        ys[k] = reflect_i(ky, h);
    }
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int row = ys[j] * w;
        float wyj = wy[j];
        for (int i = 0; i < 4; ++i) {
            float wt = wyj * wx[i];
            int q = (row + xs[i]) * 3;
            r += src[q] * wt;
            g += src[q + 1] * wt;
            b += src[q + 2] * wt;
        }
    }
    int o = p * 3;
    dst[o] = fminf(fmaxf(r, 0.0f), 1.0f);
    dst[o + 1] = fminf(fmaxf(g, 0.0f), 1.0f);
    dst[o + 2] = fminf(fmaxf(b, 0.0f), 1.0f);
}
extern "C" __global__
void remap_plane_bicubic(const float* src, float* dst, const float* mx, const float* my, int h, int w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int p = y * w + x;
    float fx = mx[p], fy = my[p];
    int ix = (int)floorf(fx), iy = (int)floorf(fy);
    float wx[4], wy[4];
    int xs[4], ys[4];
    for (int k = 0; k < 4; ++k) {
        int kx = ix - 1 + k, ky = iy - 1 + k;
        wx[k] = cubic_w(fx - (float)kx);
        wy[k] = cubic_w(fy - (float)ky);
        xs[k] = reflect_i(kx, w);
        ys[k] = reflect_i(ky, h);
    }
    float v = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int row = ys[j] * w;
        float wyj = wy[j];
        for (int i = 0; i < 4; ++i) {
            v += src[row + xs[i]] * wyj * wx[i];
        }
    }
    dst[p] = fminf(fmaxf(v, 0.0f), 1.0f);
}
extern "C" __global__
void remap_plane_bilinear(const float* src, float* dst, const float* mx, const float* my, int h, int w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int p = y * w + x;
    float fx = mx[p], fy = my[p];
    int ix = (int)floorf(fx), iy = (int)floorf(fy);
    float tx = fx - (float)ix, ty = fy - (float)iy;
    int xa = reflect_i(ix, w), xb = reflect_i(ix + 1, w);
    int ya = reflect_i(iy, h), yb = reflect_i(iy + 1, h);
    float v00 = src[ya * w + xa], v01 = src[ya * w + xb];
    float v10 = src[yb * w + xa], v11 = src[yb * w + xb];
    float top = v00 + (v01 - v00) * tx;
    float bot = v10 + (v11 - v10) * tx;
    dst[p] = fminf(fmaxf(top + (bot - top) * ty, 0.0f), 1.0f);
}
"""

_REMAP_KERNELS = None


def _remap_kernels():
    global _REMAP_KERNELS
    if _REMAP_KERNELS is None:
        _REMAP_KERNELS = (cp.RawKernel(_REMAP_SRC, "remap_rgb_bicubic"),
                          cp.RawKernel(_REMAP_SRC, "remap_plane_bicubic"),
                          cp.RawKernel(_REMAP_SRC, "remap_plane_bilinear"))
    return _REMAP_KERNELS


def _remap_rgb(src, mx, my):
    h, w = src.shape[:2]
    dst = cp.empty_like(src)
    kern = _remap_kernels()[0]
    bx, by = 16, 8
    grid = ((w + bx - 1) // bx, (h + by - 1) // by)
    kern(grid, (bx, by), (cp.ascontiguousarray(src, dtype=cp.float32), dst,
                          cp.ascontiguousarray(mx, dtype=cp.float32),
                          cp.ascontiguousarray(my, dtype=cp.float32), h, w))
    return dst


def _remap_plane(src, mx, my):
    h, w = src.shape[:2]
    dst = cp.empty((h, w), dtype=cp.float32)
    kern = _remap_kernels()[1]
    bx, by = 16, 8
    grid = ((w + bx - 1) // bx, (h + by - 1) // by)
    kern(grid, (bx, by), (cp.ascontiguousarray(src, dtype=cp.float32), dst,
                          cp.ascontiguousarray(mx, dtype=cp.float32),
                          cp.ascontiguousarray(my, dtype=cp.float32), h, w))
    return dst


def _remap_plane_bilinear(src, mx, my):
    h, w = src.shape[:2]
    dst = cp.empty((h, w), dtype=cp.float32)
    kern = _remap_kernels()[2]
    bx, by = 16, 8
    grid = ((w + bx - 1) // bx, (h + by - 1) // by)
    kern(grid, (bx, by), (cp.ascontiguousarray(src, dtype=cp.float32), dst,
                          cp.ascontiguousarray(mx, dtype=cp.float32),
                          cp.ascontiguousarray(my, dtype=cp.float32), h, w))
    return dst


def apply_lens_corrections(img, lens: dict, ctx: dict):
    """GPU port of ops.apply_lens_corrections (all modes); returns None on unexpected input."""
    from .lens_profiles import lookup_lens_profile
    need_geom = (abs(float(lens.get("distortion", 0.0))) > 1e-4
                 or bool(lens.get("fisheye"))
                 or lens.get("auto_distortion", "off") != "off")
    lat = float(lens.get("lateral_ca", 0.0))
    vig = float(lens.get("vignette", 0.0))
    pf = float(lens.get("pf_flare", 0.0))
    ax = float(lens.get("axial_ca", 0.0))
    diff = float(lens.get("diffraction", 0.0))
    if not (need_geom or abs(lat) > 1e-4 or abs(vig) > 1e-4
            or abs(pf) > 1e-4 or abs(ax) > 1e-4 or abs(diff) > 1e-4):
        return img
    if _IS_TORCH and (need_geom or abs(lat) > 1e-4):
        return None
    out = img
    h, w = out.shape[:2]
    profile = lookup_lens_profile(
        ctx.get("lens", ""), focal_mm=ctx.get("focal_mm"),
        min_fl=ctx.get("lens_min_fl"), max_fl=ctx.get("lens_max_fl"))
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    half = max(w, h) / 2.0
    nx, ny, _cx, _cy, _half = ops._radial_axes(h, w)
    if need_geom:
        nx_g = cp.asarray(nx, dtype=cp.float32)
        ny_g = cp.asarray(ny, dtype=cp.float32)
        r2 = (ny_g * ny_g)[:, None] + (nx_g * nx_g)[None, :]
        auto = lens.get("auto_distortion", "off")
        manual_k = -float(lens.get("distortion", 0.0)) / 100.0 * 0.08
        if bool(lens.get("fisheye")):
            f = 0.75
            r = cp.sqrt(r2) + _F32(1e-6)
            rd = cp.clip(r, _F32(0.0), _F32(1.45))
            rs = cp.where(r > _F32(1e-6), cp.tan(cp.minimum(rd * _F32(f), _F32(1.2))) / _F32(math.tan(f)) / cp.maximum(r, _F32(1e-6)) * r, _F32(0.0))
            scale = cp.clip(rs / cp.maximum(r, _F32(1e-6)), _F32(0.2), _F32(4.0))
        elif auto != "off" and profile is not None:
            r = cp.sqrt(r2) + _F32(1e-6)
            mult = 1.0 if auto == "on" else 0.6
            pa = profile.a * mult
            pb = profile.b * mult + manual_k
            pc = profile.c * mult
            pd = 1.0 - pa - pb - pc
            scale = r2 * r * _F32(pa) + r2 * _F32(pb) + r * _F32(pc) + _F32(pd)
            r_corner = float(math.hypot(w / max(w, h), h / max(w, h)))
            edge_scale = pa * (r_corner ** 3) + pb * (r_corner ** 2) + pc * r_corner + pd
            if edge_scale > 1.0:
                scale = scale / _F32(edge_scale)
        else:
            k = manual_k + (ops._auto_distortion_k(auto, ctx) if auto != "off" else 0.0)
            scale = _F32(1.0) + _F32(k) * r2 + _F32(0.35 * k) * (r2 * r2)
            if k > 0.0:
                r2_corner = float((w / max(w, h)) ** 2 + (h / max(w, h)) ** 2)
                edge_scale = 1.0 + k * r2_corner + 0.35 * k * r2_corner * r2_corner
                scale = scale / _F32(max(edge_scale, 1.0))
        map_x = (nx_g[None, :] * scale * _F32(half) + _F32(cx)).astype(cp.float32)
        map_y = (ny_g[:, None] * scale * _F32(half) + _F32(cy)).astype(cp.float32)
        out = _remap_rgb(out, map_x, map_y)
        del map_x, map_y, scale, r2
    if abs(lat) > 1e-4:
        nx_g = cp.asarray(nx, dtype=cp.float32)
        ny_g = cp.asarray(ny, dtype=cp.float32)
        strength = lat / 100.0
        if profile is not None and (abs(profile.tca_r - 1.0) > 1e-6 or abs(profile.tca_b - 1.0) > 1e-6):
            sr = 1.0 + (profile.tca_r - 1.0) * strength * 2.0
            sb = 1.0 + (profile.tca_b - 1.0) * strength * 2.0
            chans = []
            for i, sc_c in enumerate((sr, 1.0, sb)):
                if abs(sc_c - 1.0) < 1e-6:
                    chans.append(out[..., i])
                    continue
                mx = cp.broadcast_to((cx + nx_g * _F32(sc_c * half)).astype(cp.float32)[None, :], (h, w))
                my = cp.broadcast_to((cy + ny_g * _F32(sc_c * half)).astype(cp.float32)[:, None], (h, w))
                chans.append(_remap_plane_bilinear(out[..., i], mx, my))
            out = cp.clip(cp.stack(chans, axis=-1), _F32(0.0), _F32(1.0))
        else:
            k = strength * 0.0025
            r = cp.sqrt((ny_g * ny_g)[:, None] + (nx_g * nx_g)[None, :]) + _F32(1e-6)
            chans = []
            for i, sgn in enumerate((1.0, 0.0, -1.0)):
                if sgn == 0.0:
                    chans.append(out[..., i])
                    continue
                sc = _F32(1.0) + _F32(k * sgn) * r
                mx = (nx_g[None, :] * sc * _F32(half) + _F32(cx)).astype(cp.float32)
                my = (ny_g[:, None] * sc * _F32(half) + _F32(cy)).astype(cp.float32)
                chans.append(_remap_plane_bilinear(out[..., i], mx, my))
            out = cp.clip(cp.stack(chans, axis=-1), _F32(0.0), _F32(1.0))
    if abs(vig) > 1e-4:
        cx_v, cy_v = max((w - 1) / 2.0, 1.0), max((h - 1) / 2.0, 1.0)
        xr = ((cp.arange(w, dtype=cp.float32) - _F32(cx_v)) / _F32(cx_v)) ** 2
        yr = ((cp.arange(h, dtype=cp.float32) - _F32(cy_v)) / _F32(cy_v)) ** 2
        r2 = (yr[:, None] + xr[None, :]) * _F32(0.5)
        use_profile_vig = profile is not None and abs(profile.vig_k1) > 1e-4 and vig > 0.0
        frac = _F32(vig / 100.0)
        if use_profile_vig:
            falloff = _F32(1.0) + (_F32(profile.vig_k1) * r2 + _F32(profile.vig_k2) * r2 * r2) * frac * _F32(1.4)
            falloff = cp.clip(falloff, _F32(0.35), _F32(1.5))
            gain = _F32(1.0) / falloff
        else:
            gain = _F32(1.0) + frac * _F32(0.65) * r2
        out = cp.clip(out * gain[..., None], _F32(0.0), _F32(1.0))
    if abs(pf) > 1e-4 or abs(ax) > 1e-4:
        hsv = rgb_to_hsv(out)
        h_, s_, v_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        purple = cp.exp(-((cp.mod(h_ - _F32(290.0) + _F32(180.0), _F32(360.0)) - _F32(180.0)) / _F32(28.0)) ** 2)
        green = cp.exp(-((cp.mod(h_ - _F32(120.0) + _F32(180.0), _F32(360.0)) - _F32(180.0)) / _F32(25.0)) ** 2)
        if abs(pf) > 1e-4:
            m = purple * cp.clip((v_ - _F32(0.55)) / _F32(0.3), _F32(0.0), _F32(1.0)) * cp.clip(s_ / _F32(0.25), _F32(0.0), _F32(1.0))
            s2 = cp.clip(s_ * (_F32(1.0) - _F32(0.85 * (pf / 100.0)) * m), _F32(0.0), _F32(1.0))
            out = hsv_to_rgb(cp.stack([h_, s2, v_], axis=-1))
            hsv = rgb_to_hsv(out)
            h_, s_, v_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        if abs(ax) > 1e-4:
            edge = cp.abs(luma(out) - blur2d(luma(out), 1.5))
            em = cp.clip(edge * _F32(14.0), _F32(0.0), _F32(1.0))
            m = (purple + green) * em * _F32(ax / 100.0)
            s2 = cp.clip(hsv[..., 1] * (_F32(1.0) - _F32(0.7) * m), _F32(0.0), _F32(1.0))
            out = hsv_to_rgb(cp.stack([hsv[..., 0], s2, hsv[..., 2]], axis=-1))
    if abs(diff) > 1e-4:
        ap = ctx.get("aperture")
        ap_scale = max(0.85, min(2.0, float(ap) / 11.0)) if isinstance(ap, (int, float)) and ap >= 9.0 else 1.0
        out = luma_usm(out, diff / 100.0 * 0.9, 1.0 * ap_scale * float(ctx.get("radius_scale", 1.0)), 0.0)
    return cp.clip(out, _F32(0.0), _F32(1.0)).astype(cp.float32)
