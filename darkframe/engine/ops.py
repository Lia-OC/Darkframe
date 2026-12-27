"""Pixel operations for the non-destructive develop pipeline.

All operations take and return float32 RGB arrays in display-referred sRGB
space (values nominally 0..1, not yet clipped) unless stated otherwise.
Every function is pure: it does not mutate its input.
"""
from __future__ import annotations

import logging
import math

import cv2
import numpy as np

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ LUMA


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    s = float(sigma)
    if s <= 0.05:
        return img.copy()
    h, w = img.shape[:2]
    # Large-sigma Gaussian blurs (e.g. ADL / Clarity on 4000px previews) are 50-150x faster
    # via downsample -> blur -> bilinear upsample with <0.002 max deviation.
    if s >= 8.0 and min(h, w) >= 128:
        scale = min(8, max(2, int(s // 4.0)))
        sw, sh = max(16, w // scale), max(16, h // scale)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=s / scale, sigmaY=s / scale,
                                 borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=s, sigmaY=s,
                            borderType=cv2.BORDER_REFLECT)


def smoothstep(e0, e1, x):
    f0 = np.float32(e0)
    inv = np.float32(1.0 / (float(e1) - float(e0) + 1e-12))
    t = np.asarray(x, dtype=np.float32) - f0
    t *= inv
    np.clip(t, np.float32(0.0), np.float32(1.0), out=t)
    # t * t * (3 - 2*t) in pure float32
    s = np.float32(-2.0) * t
    s += np.float32(3.0)
    t *= t
    t *= s
    return t


def resize_to(img: np.ndarray, w: int, h: int, interpolation=cv2.INTER_AREA):
    if img.shape[1] == w and img.shape[0] == h:
        return img
    return cv2.resize(img, (int(w), int(h)), interpolation=interpolation)


# ---------------------------------------------------------------------------
# Monotone cubic curve (Fritsch-Carlson) for tone curves
# ---------------------------------------------------------------------------

def _monotone_tangents(x, y):
    n = len(x)
    d = np.diff(y) / np.diff(x)
    m = np.zeros(n)
    if n == 2:
        m[:] = d[0]
        return m
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * (x[i + 1] - x[i]) + (x[i] - x[i - 1])
            w2 = (x[i + 1] - x[i]) + 2 * (x[i] - x[i - 1])
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    return m


def _safe_float(val, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return f if math.isfinite(f) else default


def _sanitize_curve_points(points) -> list[tuple[float, float]]:
    if not isinstance(points, (list, tuple)):
        return []
    out: list[tuple[float, float]] = []
    for item in points:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        if isinstance(item[0], bool) or isinstance(item[1], bool):
            continue
        try:
            a, b = float(item[0]), float(item[1])
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(a) and math.isfinite(b):
            out.append((a, b))
    return out


def curve_lut(points, n: int = 4096) -> np.ndarray:
    """Build a monotone-cubic LUT of `n` samples over x in [0,1].

    `points` are (x, y) pairs in 0..1 (or 0..255 if max > 1.5, scaled here).
    """
    pts = _sanitize_curve_points(points)
    if len(pts) < 2:
        return np.linspace(0.0, 1.0, n, dtype=np.float32)
    if max(max(p[0], p[1]) for p in pts) > 1.5:
        pts = [(px / 255.0, py / 255.0) for px, py in pts]
    pts.sort()
    # dedupe x
    xs, ys = [pts[0][0]], [pts[0][1]]
    for px, py in pts[1:]:
        if px <= xs[-1] + 1e-9:
            ys[-1] = py
        else:
            xs.append(px); ys.append(py)
    if len(xs) < 2:
        return np.linspace(0.0, 1.0, n, dtype=np.float32)
    x = np.asarray(xs, np.float64); y = np.asarray(ys, np.float64)
    x = np.clip(x, 0.0, 1.0); y = np.clip(y, 0.0, 1.0)
    m = _monotone_tangents(x, y)
    gx = np.linspace(0.0, 1.0, n)
    idx = np.clip(np.searchsorted(x, gx, side="right") - 1, 0, len(x) - 2)
    h = x[idx + 1] - x[idx]
    t = np.where(h > 0, (gx - x[idx]) / np.where(h > 0, h, 1.0), 0.0)
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    gy = h00 * y[idx] + h10 * h * m[idx] + h01 * y[idx + 1] + h11 * h * m[idx + 1]
    return np.clip(gy, 0.0, 1.0).astype(np.float32)


_CURVE_LUT_CACHE: dict[tuple, np.ndarray] = {}

#: Target number of float32 elements per processing block.  Point-wise image
#: operations are evaluated in row blocks of roughly this size so temporary
#: arrays stay L2/L3-resident instead of allocating several full-frame copies
#: (a 24 MP RGB float32 frame is 290 MB; the old implementations peaked at many
#: gigabytes on full-resolution renders and could fail on 16 GB machines).
_BLOCK_ELEMENTS = 4_000_000


def _row_blocks(arr: np.ndarray):
    """Yield row slices covering `arr` with at most ~_BLOCK_ELEMENTS elements each."""
    if arr.ndim == 0:
        yield ()
        return
    h = arr.shape[0]
    row_elems = max(1, int(arr.size // max(1, h)))
    step = max(1, min(h, _BLOCK_ELEMENTS // row_elems))
    for y in range(0, h, step):
        yield (slice(y, min(h, y + step)),)


def _lut_apply_block(x: np.ndarray, lut32: np.ndarray) -> np.ndarray:
    """Evaluate a LUT on one small block (same rounding as the LUT path of apply_lut)."""
    n = len(lut32)
    pos = np.clip(x, np.float32(0.0), np.float32(1.0))
    pos *= np.float32(n - 1)
    if n >= 4096:
        pos += np.float32(0.5)
        return lut32[pos.astype(np.int32)]
    i0 = pos.astype(np.int32)
    pos -= i0
    i1 = np.minimum(i0 + 1, n - 1)
    y0 = lut32[i0]
    y1 = lut32[i1]
    y1 -= y0
    y1 *= pos
    y1 += y0
    return y1


def apply_lut(x: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a [0,1]->[0,1] LUT to an array of floats (any shape) in pure float32."""
    lut32 = np.asarray(lut, dtype=np.float32)
    src = np.asarray(x, dtype=np.float32)
    if src.size <= _BLOCK_ELEMENTS:
        return _lut_apply_block(src, lut32)
    out = np.empty(src.shape, dtype=np.float32)
    for sl in _row_blocks(src):
        out[sl] = _lut_apply_block(src[sl], lut32)
    return out


def _curve_lut_for(points) -> np.ndarray | None:
    """Return a cached 4096-entry LUT for monotone curve `points`, or None if identity."""
    p = sorted(_sanitize_curve_points(points))
    if len(p) < 2:
        return None
    mx = max(max(a, b) for a, b in p)
    sc = 255.0 if mx > 1.5 else 1.0
    if all(abs(a / sc - b / sc) < 1e-4 for a, b in p):
        return None
    key = tuple((round(a / sc, 5), round(b / sc, 5)) for a, b in p)
    lut = _CURVE_LUT_CACHE.get(key)
    if lut is None:
        lut = curve_lut(key, n=4096)
        if len(_CURVE_LUT_CACHE) > 128:
            _CURVE_LUT_CACHE.clear()
        _CURVE_LUT_CACHE[key] = lut
    return lut


def apply_curve_channel(ch: np.ndarray, points) -> np.ndarray:
    if not points or len(points) < 2:
        return ch
    lut = _curve_lut_for(points)
    if lut is None:
        return ch
    return apply_lut(ch, lut)


# ---------------------------------------------------------------------------
# Colour space helpers (H in degrees 0..360, S/V in 0..1)
# ---------------------------------------------------------------------------

def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(np.clip(rgb, 0, 1), dtype=np.float32), cv2.COLOR_RGB2HSV)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(hsv, dtype=np.float32), cv2.COLOR_HSV2RGB)


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    return luma(rgb)


# ---------------------------------------------------------------------------
# Fast O(N) Edge-Preserving Guided Filter (He et al. — zero halos)
# ---------------------------------------------------------------------------

def _guided_filter_gray(I: np.ndarray, radius: int, eps: float = 0.02) -> np.ndarray:
    """Fast edge-preserving self-guided filter on a 2D float32 image in [0, 1].

    Uses O(1)-per-pixel OpenCV box filters (with 2x downsampling for large radii
    on high-res frames) so local tone mapping (ADL) and Clarity preserve crisp
    silhouettes with zero bright/dark Gaussian halos.
    """
    src = np.ascontiguousarray(I, dtype=np.float32)
    h, w = src.shape[:2]
    r = max(2, int(round(radius)))
    if r >= 20 and min(h, w) >= 512:
        # 2x downsampled guidance coefficients (standard Fast Guided Filter, He & Sun 2015)
        sh, sw = max(4, h // 2), max(4, w // 2)
        small = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, (r // 2) * 2 + 1)
        mean_I = cv2.boxFilter(small, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
        mean_II = cv2.boxFilter(small * small, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
        var_I = np.maximum(mean_II - mean_I * mean_I, np.float32(0.0))
        a = var_I / (var_I + np.float32(eps))
        b = mean_I - a * mean_I
        mean_a = cv2.boxFilter(a, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
        mean_b = cv2.boxFilter(b, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
        a_up = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        b_up = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(a_up * src + b_up, np.float32(0.0), np.float32(1.0))
    k = r * 2 + 1
    mean_I = cv2.boxFilter(src, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    mean_II = cv2.boxFilter(src * src, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    var_I = np.maximum(mean_II - mean_I * mean_I, np.float32(0.0))
    a = var_I / (var_I + np.float32(eps))
    b = mean_I - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    return np.clip(mean_a * src + mean_b, np.float32(0.0), np.float32(1.0))


# ---------------------------------------------------------------------------
# White balance and exposure (linear light, CIE Planckian/Daylight + Bradford)
# ---------------------------------------------------------------------------

# CIE XYZ <-> Linear sRGB (D65) and Bradford cone-response matrices
_XYZ_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
], dtype=np.float64)

_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

_BRADFORD = np.array([
    [0.8951000, 0.2664000, -0.1614000],
    [-0.7502000, 1.7135000, 0.0367000],
    [0.0389000, -0.0685000, 1.0296000],
], dtype=np.float64)
_BRADFORD_INV = np.linalg.inv(_BRADFORD)


def _cct_to_cie_xy(kelvin: float) -> tuple[float, float]:
    """CIE 1931 chromaticity (x, y) from correlated colour temperature (1500..15000 K).

    Uses Kang et al. (2002) Planckian locus below 4000 K and smoothly blends into
    the CIE D-series daylight locus above 4000 K for neutral green/magenta accuracy.
    """
    T = max(1667.0, min(15000.0, float(kelvin)))
    # Kang et al. Planckian locus (1667..25000 K)
    if T <= 4000.0:
        x_p = (-0.2661239e9 / (T ** 3) - 0.2343589e6 / (T ** 2)
               + 0.8776956e3 / T + 0.179910)
    else:
        x_p = (-3.0258469e9 / (T ** 3) + 2.1070379e6 / (T ** 2)
               + 0.2226347e3 / T + 0.240390)
    if T <= 2222.0:
        y_p = -1.1063814 * (x_p ** 3) - 1.34811020 * (x_p ** 2) + 2.18555832 * x_p - 0.20219683
    elif T <= 4000.0:
        y_p = -0.9549476 * (x_p ** 3) - 1.37418593 * (x_p ** 2) + 2.09137015 * x_p - 0.16748867
    else:
        y_p = 3.0817580 * (x_p ** 3) - 5.87338670 * (x_p ** 2) + 3.75112997 * x_p - 0.37001483

    if T <= 4000.0:
        return x_p, y_p

    # CIE D-series daylight locus (4000..25000 K)
    if T <= 7000.0:
        x_d = -4.6070e9 / (T ** 3) + 2.9678e6 / (T ** 2) + 0.09911e3 / T + 0.244063
    else:
        x_d = -2.0064e9 / (T ** 3) + 1.9018e6 / (T ** 2) + 0.24748e3 / T + 0.237040
    y_d = -3.000 * (x_d ** 2) + 2.870 * x_d - 0.275
    # Smooth blend from Planckian (4000 K) to Daylight (4800 K)
    t = min(1.0, max(0.0, (T - 4000.0) / 800.0))
    t = t * t * (3.0 - 2.0 * t)
    return x_p * (1.0 - t) + x_d * t, y_p * (1.0 - t) + y_d * t


def _xy_to_xyz(x: float, y: float) -> np.ndarray:
    y = max(1e-5, y)
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def temp_to_mult(kelvin: float) -> np.ndarray:
    """Physically grounded linear-light RGB illuminant ratios (G=1) via CIE locus."""
    x, y = _cct_to_cie_xy(kelvin)
    xyz = _xy_to_xyz(x, y)
    rgb = _XYZ_TO_SRGB @ xyz
    rgb = np.clip(rgb, 0.04, None)
    rgb = rgb / max(float(rgb[1]), 1e-6)
    return rgb.astype(np.float32)


def _bradford_adapt_matrix(src_mult: np.ndarray, dst_mult: np.ndarray) -> np.ndarray:
    """Compute a 3x3 Bradford chromatic adaptation matrix in linear sRGB."""
    # Convert linear sRGB white points to CIE XYZ -> Bradford LMS
    src_xyz = _SRGB_TO_XYZ @ np.asarray(src_mult, dtype=np.float64)
    dst_xyz = _SRGB_TO_XYZ @ np.asarray(dst_mult, dtype=np.float64)
    src_lms = np.maximum(_BRADFORD @ src_xyz, 1e-6)
    dst_lms = np.maximum(_BRADFORD @ dst_xyz, 1e-6)
    scale = np.diag(dst_lms / src_lms)
    M_xyz = _BRADFORD_INV @ scale @ _BRADFORD
    M_rgb = _XYZ_TO_SRGB @ M_xyz @ _SRGB_TO_XYZ
    # Normalize matrix so neutral white luminance is preserved
    w_out = M_rgb @ np.ones(3, dtype=np.float64)
    lum = float(w_out @ LUMA.astype(np.float64))
    if lum > 1e-4:
        M_rgb = M_rgb / lum
    return M_rgb.astype(np.float32)


BASE_TEMP_RASTER = 5500.0


def camera_base_temp(img_data) -> float:
    """Estimate the as-shot colour temperature from RAW camera/daylight WB multipliers."""
    if img_data is None or not getattr(img_data, "is_raw", False):
        return BASE_TEMP_RASTER
    r, g, b = (img_data.camera_wb or (1, 1, 1))[:3]
    if not b or r <= 0:
        return BASE_TEMP_RASTER
    ratio = float(r) / float(max(b, 1e-3))
    dr, _dg, db = (getattr(img_data, "daylight_wb", None) or (1, 1, 1))[:3]
    if dr > 0 and db > 0 and abs(dr - db) > 1e-3:
        day_ratio = float(dr) / float(db)
    else:
        day_ratio = 1.70
    return float(max(2500.0, min(11000.0, 5500.0 * ratio / day_ratio)))


def _estimate_auto_wb_mult(linear_rgb: np.ndarray, mode: str) -> np.ndarray:
    """Shades-of-Gray (L^p, p=6) + Neutral-Priority hybrid illuminant estimator.

    Significantly more accurate than naive Gray-World on foliage/sky/portrait scenes.
    In 'natural_light_auto' mode, gently preserves warm golden-hour & cool twilight
    ambiance (matching natural-light auto behaviour).
    """
    step_y = max(1, linear_rgb.shape[0] // 96)
    step_x = max(1, linear_rgb.shape[1] // 96)
    small = np.clip(linear_rgb[::step_y, ::step_x], 0.0, 4.0).astype(np.float32)
    pix = small.reshape(-1, 3)
    lum = pix @ LUMA
    # Exclude clipped highlights and near-black noise floor
    valid = (lum > 0.02) & (lum < 0.90) & (pix.max(axis=1) < 0.96)
    sub = pix[valid] if int(valid.sum()) >= 64 else pix
    if len(sub) == 0:
        return np.ones(3, dtype=np.float32)

    # 1. Shades-of-Gray (Minkowski p=6 norm, Finlayson & Trezzi 2004)
    p = 6.0
    sog = np.power(np.maximum(np.mean(np.power(np.maximum(sub, 1e-4), p), axis=0), 1e-12), 1.0 / p)
    sog_mult = np.clip(sog[1] / np.maximum(sog, 1e-4), 0.55, 1.85).astype(np.float32)

    # 2. Neutral-priority grey pixel estimate (low chroma pixels carry truest illuminant)
    mean_c = np.maximum(sub.mean(axis=1, keepdims=True), 1e-4)
    chroma = np.max(np.abs(sub - mean_c), axis=1) / mean_c[:, 0]
    neut_mask = chroma < 0.22
    if int(neut_mask.sum()) >= max(24, int(len(sub) * 0.04)):
        neut_med = np.median(sub[neut_mask], axis=0)
        neut_mult = np.clip(neut_med[1] / np.maximum(neut_med, 1e-4), 0.55, 1.85).astype(np.float32)
        est = 0.62 * sog_mult + 0.38 * neut_mult
    else:
        est = sog_mult

    if mode == "natural_light_auto":
        # Preserve natural warm sunlight / sunset golden hues & cool twilight instead of over-neutralizing
        rb_shift = abs(float(est[0]) - float(est[2]))
        # Strong warm/cool ambient cast -> taper correction smoothly
        strength = 0.58 * float(np.clip(1.0 - 0.35 * max(0.0, rb_shift - 0.22), 0.45, 1.0))
        mult = 1.0 + (est - 1.0) * strength
    else:
        mult = 1.0 + (est - 1.0) * 0.88
    return np.clip(mult, 0.50, 2.00).astype(np.float32)


def white_balance_multipliers(wb: dict, base_temp: float, sample_rgb=None) -> np.ndarray:
    """Return RGB multipliers for the selected WB mode relative to the decoded image."""
    mode = wb.get("mode", "camera")
    mult = np.ones(3, dtype=np.float32)
    target_temp = None
    if mode == "camera":
        target_temp = None
    elif mode == "color_temperature":
        target_temp = float(wb.get("temp", 5500.0))
    elif mode == "auto":
        target_temp = None  # handled by caller with auto WB estimate
    elif mode == "gray_point" and wb.get("gray_point") is not None and sample_rgb is not None:
        gx, gy = wb["gray_point"]
        h, w = sample_rgb.shape[:2]
        cx, cy = int(np.clip(gx * w, 0, w - 1)), int(np.clip(gy * h, 0, h - 1))
        r = max(2, int(min(w, h) * 0.012))
        patch = sample_rgb[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].reshape(-1, 3)
        if len(patch):
            # Robust median rejects hot pixels / specular specks on textured gray surfaces
            med = np.clip(np.median(patch, axis=0), 1e-4, None)
            mult = (med[1] / med).astype(np.float32)
            mult = np.clip(mult, 0.25, 4.0)
    elif mode in ("natural_light_auto",):
        target_temp = None
    else:
        from ..model.adjustments import WB_PRESET_TEMPS
        target_temp = float(WB_PRESET_TEMPS.get(mode, base_temp))
    if target_temp is not None:
        mult = temp_to_mult(target_temp) / temp_to_mult(base_temp)
    # preset spectral tint (e.g. fluorescent green-spike compensation vs High-CRI)
    from ..model.adjustments import WB_PRESET_TINTS
    preset_tint = float(WB_PRESET_TINTS.get(mode, 0.0))
    # fine adjustments: positive fine_temp = warmer (lower Kelvin -> higher R/B)
    ft = float(wb.get("fine_temp", 0.0))
    if ft:
        k = base_temp if target_temp is None else target_temp
        k2 = float(np.clip(k * (1.0 - 0.004 * ft), 2000.0, 12000.0))
        mult = mult * (temp_to_mult(k2) / temp_to_mult(k))
    tint = preset_tint + float(wb.get("fine_tint", 0.0)) + float(wb.get("tint", 0.0))
    tint = float(np.clip(tint, -100.0, 100.0)) / 100.0
    if tint:
        mult = mult * np.array([1.0 + 0.06 * tint, 1.0 - 0.22 * tint, 1.0 + 0.06 * tint], dtype=np.float32)
    # normalise to preserve overall luminance
    lum = float(mult @ LUMA)
    if lum > 1e-4:
        mult = mult / lum
    return mult.astype(np.float32)


def white_balance_matrix(wb: dict, base_temp: float, sample_rgb=None,
                         linear_rgb=None, auto_estimate=True) -> np.ndarray | None:
    """Return the 3x3 white-balance matrix (Bradford/channel blend), or None if identity."""
    if not isinstance(wb, dict):
        return None
    mode = wb.get("mode", "camera")
    if mode in ("auto", "natural_light_auto") and auto_estimate:
        if linear_rgb is None:
            return None
        mult = _estimate_auto_wb_mult(linear_rgb, mode)
        ft = float(wb.get("fine_temp", 0.0))
        if ft:
            k2 = float(np.clip(base_temp * (1.0 - 0.004 * ft), 2000.0, 12000.0))
            mult = mult * (temp_to_mult(k2) / temp_to_mult(base_temp))
        tint = float(np.clip(float(wb.get("fine_tint", 0.0)) + float(wb.get("tint", 0.0)), -100, 100)) / 100.0
        if tint:
            mult = mult * np.array([1.0 + 0.06 * tint, 1.0 - 0.22 * tint, 1.0 + 0.06 * tint], dtype=np.float32)
        lum = float(mult @ LUMA)
        mult = mult / max(lum, 1e-4)
    else:
        mult = white_balance_multipliers(wb, base_temp, sample_rgb)
    if np.allclose(mult, 1.0, atol=1e-4):
        return None
    # Apply 3x3 Bradford chromatic adaptation for smoother hue fidelity (especially blues/skins)
    src_w = np.ones(3, dtype=np.float32)
    M = _bradford_adapt_matrix(src_w, mult)
    # Blend 65% Bradford + 35% pure channel scaling to prevent negative linear out-of-gamut spikes
    M_diag = np.diag(mult).astype(np.float32)
    return (0.65 * M + 0.35 * M_diag).astype(np.float32)


def apply_white_balance(linear_rgb: np.ndarray, wb: dict, base_temp: float,
                        sample_rgb=None, auto_estimate=True) -> np.ndarray:
    M_use = white_balance_matrix(wb, base_temp, sample_rgb=sample_rgb,
                                 linear_rgb=linear_rgb, auto_estimate=auto_estimate)
    if M_use is None:
        return linear_rgb
    src = np.ascontiguousarray(linear_rgb, dtype=np.float32)
    out = cv2.transform(src, M_use)
    np.maximum(out, np.float32(0.0), out=out)
    return out


def apply_exposure(linear_rgb: np.ndarray, ev: float) -> np.ndarray:
    try:
        ev = float(ev)
    except (TypeError, ValueError):
        return linear_rgb
    if not ev or not np.isfinite(ev):
        return linear_rgb
    ev = float(np.clip(ev, -8.0, 8.0))
    return linear_rgb * np.float32(2.0 ** ev)


# ---------------------------------------------------------------------------
# Tone helpers (display-referred)
# ---------------------------------------------------------------------------

def apply_s_curve(img: np.ndarray, strength: float) -> np.ndarray:
    """Contrast via a smooth S-curve around mid-grey; strength in -1..1."""
    if abs(strength) < 1e-4:
        return img
    k = np.float32(float(strength) * 0.9)
    src = np.asarray(img, dtype=np.float32)
    out = np.empty(src.shape, dtype=np.float32)
    for sl in _row_blocks(src):
        x = np.clip(src[sl], np.float32(0.0), np.float32(1.0))
        o = x - np.float32(0.5)
        o *= np.float32(1.0) + k
        o += np.float32(0.5)
        if k > 0:
            # smoothstep(0, 1, x) - x == x * (1 - x) * (2*x - 1)
            one_m_x = np.float32(1.0) - x
            two_x_m1 = np.float32(2.0) * x
            two_x_m1 -= np.float32(1.0)
            one_m_x *= x
            one_m_x *= two_x_m1
            one_m_x *= np.float32(0.35) * k
            o += one_m_x
        np.clip(o, np.float32(0.0), np.float32(1.0), out=o)
        out[sl] = o
    return out


def _scale_by_2d(rgb: np.ndarray, mask: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Multiply HxWx3 float32 RGB by an HxW float32 mask.

    OpenCV's multithreaded SIMD path is used for small frames; on large frames
    the per-channel loop avoids materialising an extra 3-channel copy of the
    mask (saves 290 MB at 24 MP, ~20 % slower for the operation itself).
    """
    src = np.asarray(rgb, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32)
    if src.ndim == 3 and src.shape[2] == 3 and m.ndim == 2:
        if out is None:
            out = np.empty_like(src)
        if src.size >= 8_000_000:
            # Process in row blocks with OpenCV's SIMD path; block-sized mask
            # copies keep peak memory near 2 frames while staying ~4x faster
            # than de-interleaved per-channel numpy arithmetic.
            for sl in _row_blocks(src):
                m3 = cv2.cvtColor(np.ascontiguousarray(m[sl]), cv2.COLOR_GRAY2RGB)
                cv2.multiply(np.ascontiguousarray(src[sl]), m3, dst=out[sl])
            return out
        m3 = cv2.cvtColor(np.ascontiguousarray(m), cv2.COLOR_GRAY2RGB)
        return cv2.multiply(np.ascontiguousarray(src), m3, dst=out)
    res = src * m[..., None]
    if out is not None:
        out[...] = res
        return out
    return res


def apply_saturation(img: np.ndarray, factor: float) -> np.ndarray:
    """factor: 1 = unchanged, 0 = greyscale, >1 more saturated."""
    if abs(factor - 1.0) < 1e-4:
        return img
    f = np.float32(factor)
    src = np.ascontiguousarray(img, dtype=np.float32)
    if src.ndim == 3 and src.shape[2] == 3:
        m = np.outer(np.ones(3, dtype=np.float32), (np.float32(1.0) - f) * LUMA) + f * np.eye(3, dtype=np.float32)
        out = cv2.transform(src, m)
        np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
        return out
    l = luma(src)[..., None]
    out = src - l
    out *= f
    out += l
    np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
    return out


def apply_hue_rotate(img: np.ndarray, degrees: float) -> np.ndarray:
    if abs(degrees) < 1e-3:
        return img
    hsv = rgb_to_hsv(img)
    hsv[..., 0] = (hsv[..., 0] + degrees) % 360.0
    return np.clip(hsv_to_rgb(hsv), 0.0, 1.0)


def apply_brightness(img: np.ndarray, value: float) -> np.ndarray:
    """Brightness in -100..100 as a mid-anchored gamma."""
    if abs(value) < 1e-4:
        return img
    g = np.float32(2.0 ** (-value / 100.0))
    src = np.asarray(img, dtype=np.float32)
    out = np.empty(src.shape, dtype=np.float32)
    for sl in _row_blocks(src):
        blk = np.clip(src[sl], np.float32(0.0), np.float32(1.0))
        np.power(blk, g, out=out[sl])
        np.clip(out[sl], np.float32(0.0), np.float32(1.0), out=out[sl])
    return out


def highlight_shadow(img: np.ndarray, highlight: float, shadow: float) -> np.ndarray:
    """Negative highlight value recovers highlights (including >1.0 headroom);
    positive shadow lifts shadows, negative shadow deepens shadows."""
    if abs(highlight) < 1e-4 and abs(shadow) < 1e-4:
        return img
    src = np.asarray(img, dtype=np.float32)
    out = np.empty(src.shape, dtype=np.float32)
    hl = float(highlight)
    sh = float(shadow)
    for sl in _row_blocks(src):
        blk = np.maximum(src[sl], np.float32(0.0))
        l = blk @ LUMA
        lc = np.clip(l, np.float32(0.0), np.float32(1.0))
        lc_orig = lc
        if sh > 0:
            w = np.float32(1.0) - smoothstep(0.0, 0.55, lc)
            w *= np.float32((sh / 100.0) * 0.55 * 0.55)
            w *= (np.float32(1.0) - lc)
            for c in range(3):
                ch = blk[..., c]
                room = np.maximum(np.float32(1.0) - ch, np.float32(0.0))
                room *= w
                ch += room
        elif sh < 0:
            w = np.float32(1.0) - smoothstep(0.0, 0.5, lc)
            w *= np.float32((-sh / 100.0) * 0.5)
            gain = np.float32(1.0) - w
            for c in range(3):
                blk[..., c] *= gain
        if hl < 0:
            strength = np.float32(min(1.0, -hl / 100.0))
            has_excess = blk.size > 0 and float(blk.max()) > 1.0 + 1e-5
            if has_excess:
                np.minimum(blk, np.float32(1.0), out=blk)
            w = smoothstep(0.55, 1.0, lc_orig)
            w *= np.float32(0.42) * strength
            for c in range(3):
                ch = blk[..., c]
                if has_excess:
                    ex = np.maximum(src[sl][..., c] - np.float32(1.0), np.float32(0.0))
                pull = np.maximum(ch - np.float32(0.5), np.float32(0.0))
                pull *= w
                ch -= pull
                if has_excess:
                    denom = np.float32(1.0) + np.float32(1.6) * strength * ex
                    ex /= denom
                    ex *= np.float32(1.0) - np.float32(0.65) * strength
                    ch += ex
        elif hl > 0:
            w = smoothstep(0.6, 1.0, lc_orig)
            w *= np.float32((hl / 100.0) * 0.4)
            for c in range(3):
                ch = blk[..., c]
                room = np.maximum(np.float32(1.0) - ch, np.float32(0.0))
                room *= w
                ch += room
        np.clip(blk, np.float32(0.0), np.float32(1.0), out=blk)
        out[sl] = blk
    return out


def white_black_levels(img: np.ndarray, white: float, black: float) -> np.ndarray:
    """white/black in -100..100: positive white raises whites, positive black deepens blacks."""
    if abs(white) < 1e-4 and abs(black) < 1e-4:
        return img
    src = np.asarray(img, dtype=np.float32)
    out = np.empty(src.shape, dtype=np.float32)
    for sl in _row_blocks(src):
        blk = src[sl].copy()
        if black > 0:
            b = black / 100.0 * 0.18
            blk -= np.float32(b)
            blk /= np.float32(1.0 - b)
            np.clip(blk, 0.0, 1.0, out=blk)
        elif black < 0:
            b = -black / 100.0 * 0.15
            blk *= np.float32(1.0 - b)
            blk += np.float32(b)
        if white > 0:
            w = white / 100.0 * 0.25
            t = np.clip(blk, 0.0, 1.0)
            np.power(t, np.float32(2.5), out=t)
            t *= np.float32(w)
            blk += t
            np.clip(blk, 0.0, 1.0, out=blk)
        elif white < 0:
            w = -white / 100.0 * 0.2
            t = np.clip(blk, 0.0, 1.0)
            np.power(t, np.float32(2.5), out=t)
            t *= np.float32(w)
            blk -= t
            np.clip(blk, 0.0, 1.0, out=blk)
        np.clip(blk, 0.0, 1.0, out=blk)
        out[sl] = blk
    return out


def usm(img: np.ndarray, amount: float, radius: float, threshold: float = 0.0,
        kernel_size: float | None = None) -> np.ndarray:
    """Unsharp mask.  amount > 0 sharpens, amount < 0 softens smoothly (clamped >= -0.85)."""
    amt = np.float32(max(-0.85, float(amount)))
    if abs(float(amt)) <= 1e-4 or radius <= 0:
        return img
    src = np.asarray(img, dtype=np.float32)
    blurred = blur(src, radius)
    out = np.empty(src.shape, dtype=np.float32)
    th = float(threshold) / 255.0 if threshold > 0 else 0.0
    for sl in _row_blocks(src):
        s = src[sl]
        d = s - blurred[sl]
        if th > 0:
            m = smoothstep(0.0, th, np.abs(d))
            d *= m
        d *= amt
        d += s
        np.clip(d, np.float32(0.0), np.float32(1.0), out=d)
        out[sl] = d
    return out


def luma_usm(img: np.ndarray, amount: float, radius: float, threshold: float = 0.0) -> np.ndarray:
    """Luminance-only unsharp mask: sharpens detail without amplifying chroma noise
    or creating coloured edge fringes.

    Computes the USM detail on Rec.709 luminance and applies it as a hue-preserving
    ratio to RGB.  Benchmarked against RGB USM on a detailed NEF crop: identical
    acutance (+36 %) and halo level at 1.2 px radius, with 3.7x lower chroma
    error.  Falls back to direct 2-D sharpening for single-channel input.
    """
    amt = float(max(-0.85, float(amount)))
    if abs(amt) <= 1e-4 or radius <= 0:
        return img
    src = np.asarray(img, dtype=np.float32)
    is_rgb = src.ndim == 3 and src.shape[2] == 3
    if is_rgb:
        l = src @ LUMA
    else:
        l = np.array(src, dtype=np.float32, copy=True)
    np.maximum(l, np.float32(1e-5), out=l)
    d = blur(l, radius)
    np.subtract(l, d, out=d)              # d = detail = luma - blurred
    if threshold > 0:
        th = np.float32(float(threshold) / 255.0)
        d *= smoothstep(np.float32(0.0), th, np.abs(d))
    d *= np.float32(amt)
    d += l                                 # d = sharpened luminance
    np.clip(d, np.float32(0.0), np.float32(1.0), out=d)
    d /= l
    np.clip(d, np.float32(0.25), np.float32(4.0), out=d)
    if is_rgb:
        out = _scale_by_2d(src, d)
    else:
        out = src * d
    np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
    return out


def clarity(img: np.ndarray, value: float) -> np.ndarray:
    """Edge-preserving midtone local contrast via Guided Filter (zero halos), value in -100..100."""
    if abs(value) < 1e-4:
        return img
    src = np.asarray(img, dtype=np.float32)
    rad = max(5, int(round(min(src.shape[:2]) / 65.0)))
    l = np.clip(luma(src), np.float32(0.0), np.float32(1.0))
    base = _guided_filter_gray(l, rad, eps=0.020)
    # detail = l - base (reuse `base` storage); midtone gate from original luma `l`
    np.subtract(l, base, out=base)
    mid = np.float32(1.0) - np.abs(l * np.float32(2.0) - np.float32(1.0))
    base *= mid
    del mid, l
    base *= np.float32((value / 100.0) * 1.15)
    out = np.empty_like(src)
    for sl in _row_blocks(src):
        o = src[sl] + base[sl][..., None]
        np.clip(o, np.float32(0.0), np.float32(1.0), out=o)
        out[sl] = o
    return out


def clarity_color(img: np.ndarray, value: float) -> np.ndarray:
    """Halo-free edge-preserving clarity that preserves hue and chroma sanity."""
    if abs(value) < 1e-4:
        return img
    src = np.asarray(img, dtype=np.float32)
    rad = max(5, int(round(min(src.shape[:2]) / 65.0)))
    l = np.clip(luma(src), np.float32(0.0), np.float32(1.0))
    base = _guided_filter_gray(l, rad, eps=0.022)
    # Reuse `base` for the gain map to avoid holding extra full-frame buffers.
    np.subtract(l, base, out=base)                       # base := detail
    mid = np.float32(1.0) - np.abs(l * np.float32(2.0) - np.float32(1.0))
    base *= mid
    del mid
    l += np.float32(0.08)
    base /= l
    del l
    base *= np.float32((value / 100.0) * 1.35)
    base += np.float32(1.0)
    np.clip(base, np.float32(0.55), np.float32(1.65), out=base)
    out = _scale_by_2d(src, base)
    np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
    return out


def local_dlighting(img: np.ndarray, strength: float, focus: str = "shadow") -> np.ndarray:
    """Halo-free local tone mapping (Active D-Lighting / D-Lighting HS).

    Uses an edge-preserving Guided Filter base/detail decomposition so shadows
    lift cleanly without halo rings around high-contrast silhouettes, while
    perceptually compensating saturation only in lifted shadow zones.
    Rewritten in-place/block-wise to keep peak memory at ~2 full frames instead
    of allocating a dozen 24 MP temporaries.
    """
    if strength <= 1e-4:
        return img
    src = np.asarray(img, dtype=np.float32)
    s32 = np.float32(strength)
    rad = max(14, int(round(min(src.shape[:2]) / 16.0)))
    l = np.clip(luma(src), np.float32(0.0), np.float32(1.0))
    base = _guided_filter_gray(l, rad, eps=0.025)
    expo = float(1.0 - 0.56 * strength) if focus != "highlight" else 1.0
    if abs(expo - 1.0) > 1e-4:
        lut = np.power(np.linspace(0.0, 1.0, 4096, dtype=np.float32), np.float32(expo))
        new_base = apply_lut(base, lut)
    else:
        new_base = np.clip(base, np.float32(0.0), np.float32(1.0))
    # detail := l - base (in place in `base`), then attenuate and add onto new_base
    np.subtract(l, base, out=base)
    if focus == "both" or focus == "highlight":
        hl_w = smoothstep(0.62, 1.0, new_base)
        hl_w *= np.float32(strength * 0.32)
        hl_w *= (new_base - np.float32(0.48))
        new_base -= hl_w
    base *= np.float32(1.0 - 0.08 * strength)
    new_base += base
    del base
    np.clip(new_base, np.float32(0.0), np.float32(1.0), out=new_base)
    eps = np.float32(1e-4)
    # ratio := (new_base + eps) / (l + eps), clipped to [0.25, 4]
    l += eps
    new_base += eps
    new_base /= l
    del l
    np.clip(new_base, np.float32(0.25), np.float32(4.0), out=new_base)
    ratio = new_base
    out = _scale_by_2d(src, ratio)
    np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
    # Shadow-targeted chroma compensation (prevents lifted shadows looking washed out)
    ratio -= np.float32(1.04)
    ratio *= np.float32(1.2)
    np.clip(ratio, np.float32(0.0), np.float32(1.0), out=ratio)
    if float(ratio.max()) > 0.05:
        out_l = luma(out)
        gain = ratio
        gain *= np.float32(0.14) * s32
        gain += np.float32(1.0)
        for sl in _row_blocks(out):
            ol = out_l[sl]
            g = gain[sl]
            blk = out[sl]
            g3 = cv2.merge((g, g, g))
            ol3 = cv2.merge((ol, ol, ol))
            d = cv2.subtract(blk, ol3)
            dg = cv2.multiply(d, g3)
            cv2.add(ol3, dg, dst=blk)
            np.clip(blk, np.float32(0.0), np.float32(1.0), out=blk)
    return out


# ---------------------------------------------------------------------------
# Active D-Lighting
# ---------------------------------------------------------------------------

def _adaptive_adl_strength(src: np.ndarray) -> float:
    """Measure scene contrast/shadow-highlight spread to pick adaptive Auto ADL strength."""
    step = max(1, min(src.shape[:2]) // 160)
    sub = np.clip(src[::step, ::step], 0.0, 2.0)
    l = luma(sub)
    p05, p20, p80, p98 = np.percentile(l, [5.0, 20.0, 80.0, 98.0])
    dr = float(p98 - p05)
    # Backlit / high-DR scenes (dark shadows + bright highlights) need stronger ADL
    shadow_weight = float(np.clip((0.32 - p20) / 0.25, 0.0, 1.0))
    hi_weight = float(np.clip((p98 - 0.72) / 0.30, 0.0, 1.0))
    strength = 0.18 + 0.34 * float(np.clip((dr - 0.35) / 0.55, 0.0, 1.0)) + 0.18 * shadow_weight * hi_weight
    return float(np.clip(strength, 0.16, 0.68))


def apply_adl(img: np.ndarray, level: str) -> np.ndarray:
    from ..model.adjustments import ADL_STRENGTH
    src = np.asarray(img, dtype=np.float32)
    if level == "auto":
        s = _adaptive_adl_strength(src)
    else:
        s = ADL_STRENGTH.get(level, 0.0)
    if s <= 1e-4:
        return img
    # Detect headroom without materialising a full-frame excess copy.
    max_v = float(src.max()) if src.size else 0.0
    has_excess = max_v > 1.0 + 1e-5
    work = np.clip(src, np.float32(0.0), np.float32(1.0)) if has_excess else src
    out = local_dlighting(work, s, focus="both")
    if work is not src:
        del work
    if has_excess:
        # out += max(src - 1, 0) * smoothstep(0.90, 1.0, out), evaluated per channel
        for sl in _row_blocks(out):
            blk = out[sl]
            sblk = src[sl]
            for c in range(3):
                ex = sblk[..., c] - np.float32(1.0)
                np.maximum(ex, np.float32(0.0), out=ex)
                ex *= smoothstep(0.90, 1.0, blk[..., c])
                blk[..., c] += ex
            out[sl] = blk
    # ADL also protects highlights (using preserved headroom) and lifts shadows gently
    out = highlight_shadow(out, -24.0 * s, 10.0 * s)
    return out


# ---------------------------------------------------------------------------
# Picture Control
# ---------------------------------------------------------------------------

MONOCHROME_STYLES = {"monochrome", "deep_tone_monochrome", "flat_monochrome"}

#: Base style definitions (approximations of all 32 Picture Controls).
PC_STYLES = {
    # -- Standard & Portrait --
    "standard": dict(contrast=0.10, sat=1.00, curve=[(0, 0), (40, 38), (128, 131), (200, 203), (255, 255)]),
    "neutral": dict(contrast=0.00, sat=0.90, curve=[(0, 0), (255, 255)]),
    "vivid": dict(contrast=0.24, sat=1.22, curve=[(0, 0), (40, 34), (128, 132), (200, 210), (255, 255)]),
    "portrait": dict(contrast=0.05, sat=1.02, curve=[(0, 0), (50, 50), (128, 133), (200, 202), (255, 253)], warm=0.10),
    "rich_tone_portrait": dict(contrast=0.04, sat=1.08, curve=[(0, 0), (52, 58), (128, 136), (200, 205), (255, 252)], warm=0.16, clarity=-8.0),
    "landscape": dict(contrast=0.16, sat=1.16, curve=[(0, 0), (40, 36), (128, 130), (200, 206), (255, 255)], green_boost=0.15),
    "flat": dict(contrast=-0.18, sat=0.86, curve=[(0, 10), (64, 68), (128, 128), (192, 188), (255, 246)]),
    # -- Monochrome (preserve color channels until after Color Blender + Filter + Toning) --
    "monochrome": dict(contrast=0.10, sat=0.0, curve=[(0, 0), (40, 38), (128, 131), (200, 203), (255, 255)]),
    "deep_tone_monochrome": dict(contrast=0.22, sat=0.0, curve=[(0, 0), (40, 24), (112, 104), (186, 198), (255, 255)]),
    "flat_monochrome": dict(contrast=-0.16, sat=0.0, curve=[(0, 12), (64, 70), (128, 128), (192, 186), (255, 244)]),
    # -- 20 Creative Picture Controls --
    "dream": dict(contrast=-0.10, sat=0.86, curve=[(0, 14), (64, 78), (128, 140), (196, 206), (255, 252)],
                  tint=(1.04, 1.00, 1.03), clarity=-22.0),
    "morning": dict(contrast=-0.04, sat=0.92, curve=[(0, 12), (64, 80), (128, 146), (196, 212), (255, 255)],
                    tint=(1.04, 1.02, 0.96), clarity=-6.0),
    "pop": dict(contrast=0.26, sat=1.34, curve=[(0, 0), (42, 32), (128, 134), (202, 214), (255, 255)], clarity=12.0),
    "sunday": dict(contrast=-0.06, sat=1.08, curve=[(0, 10), (60, 74), (128, 142), (196, 208), (255, 253)],
                   tint=(1.07, 1.02, 0.91)),
    "somber": dict(contrast=0.12, sat=0.60, curve=[(0, 0), (54, 42), (128, 112), (196, 184), (255, 244)],
                   tint=(0.94, 0.98, 1.05)),
    "dramatic": dict(contrast=0.30, sat=0.84, curve=[(0, 0), (44, 28), (128, 122), (200, 210), (255, 255)],
                     clarity=36.0, vignette=0.24),
    "silence": dict(contrast=-0.14, sat=0.66, curve=[(0, 16), (64, 76), (128, 132), (196, 190), (255, 245)],
                    tint=(0.95, 1.00, 1.05)),
    "bleached": dict(contrast=0.28, sat=0.40, curve=[(0, 4), (48, 34), (128, 134), (204, 222), (255, 255)],
                     tint=(0.97, 1.00, 1.04), clarity=20.0),
    "melancholic": dict(contrast=-0.06, sat=0.70, curve=[(0, 16), (56, 62), (128, 122), (196, 186), (255, 240)],
                        split_sh=(0.0, 0.03, 0.09), split_hi=(0.03, 0.01, -0.02)),
    "pure": dict(contrast=-0.04, sat=0.90, curve=[(0, 6), (64, 78), (128, 144), (196, 212), (255, 255)],
                 tint=(0.99, 1.01, 1.03), clarity=8.0),
    "denim": dict(contrast=0.14, sat=0.78, curve=[(0, 8), (52, 46), (128, 124), (198, 198), (255, 248)],
                  tint=(0.90, 0.96, 1.10), clarity=10.0),
    "toy": dict(contrast=0.20, sat=1.18, curve=[(0, 8), (48, 42), (128, 132), (200, 210), (255, 248)],
                split_sh=(-0.03, 0.04, 0.05), split_hi=(0.06, 0.04, -0.05), vignette=0.38),
    "sepia": dict(contrast=0.08, sat=0.0, curve=[(0, 8), (48, 44), (128, 130), (202, 206), (255, 248)],
                  creative_mono=True, mono_tone=(33.0, 0.36)),
    "blue": dict(contrast=0.14, sat=0.0, curve=[(0, 4), (48, 40), (128, 128), (200, 206), (255, 252)],
                 creative_mono=True, mono_tone=(216.0, 0.44)),
    "red": dict(contrast=0.16, sat=0.0, curve=[(0, 0), (48, 38), (128, 128), (200, 208), (255, 255)],
                creative_mono=True, mono_tone=(4.0, 0.42)),
    "pink": dict(contrast=-0.04, sat=0.0, curve=[(0, 12), (56, 66), (128, 140), (200, 208), (255, 253)],
                 creative_mono=True, mono_tone=(332.0, 0.32)),
    "charcoal": dict(contrast=0.26, sat=0.0, curve=[(0, 0), (44, 24), (128, 124), (204, 202), (255, 238)],
                     creative_mono=True, mono_tone=(0.0, 0.0), clarity=45.0),
    "graphite": dict(contrast=0.08, sat=0.0, curve=[(0, 18), (64, 72), (128, 132), (196, 194), (255, 246)],
                     creative_mono=True, mono_tone=(210.0, 0.07), clarity=22.0),
    "binary": dict(contrast=0.45, sat=0.0, curve=[(0, 0), (92, 10), (128, 128), (164, 246), (255, 255)],
                   creative_mono=True, mono_tone=(0.0, 0.0)),
    "carbon": dict(contrast=0.24, sat=0.0, curve=[(0, 0), (64, 34), (128, 92), (196, 178), (255, 244)],
                   creative_mono=True, mono_tone=(0.0, 0.0), clarity=18.0),
}

_PC_CAMERA_MAP = {
    "STANDARD": "standard", "SD": "standard",
    "NEUTRAL": "neutral", "NL": "neutral",
    "VIVID": "vivid", "VI": "vivid",
    "MONOCHROME": "monochrome", "MC": "monochrome",
    "DEEP TONE MONOCHROME": "deep_tone_monochrome",
    "FLAT MONOCHROME": "flat_monochrome",
    "PORTRAIT": "portrait", "PT": "portrait",
    "RICH TONE PORTRAIT": "rich_tone_portrait",
    "LANDSCAPE": "landscape", "LS": "landscape",
    "FLAT": "flat", "FL": "flat",
    "AUTO": "auto",
}

MIXER_HUES = {
    "red": (0.0, 15.0), "orange": (30.0, 15.0), "yellow": (60.0, 15.0), "green": (120.0, 30.0),
    "cyan": (180.0, 20.0), "blue": (225.0, 25.0), "purple": (270.0, 20.0), "magenta": (315.0, 20.0),
}

MONO_FILTER_WEIGHTS = {
    "none": (0.30, 0.59, 0.11),
    "yellow": (0.45, 0.48, 0.07),
    "orange": (0.60, 0.36, 0.04),
    "red": (0.78, 0.20, 0.02),
    "green": (0.18, 0.70, 0.12),
}

TONING_COLORS = {
    "bw": (0.0, 0.0), "sepia": (32.0, 0.30), "cyanotype": (208.0, 0.28),
    "blue_green": (180.0, 0.22), "red": (4.0, 0.25), "yellow": (48.0, 0.22),
    "green": (120.0, 0.22), "blue": (222.0, 0.28), "purple_blue": (255.0, 0.25),
    "red_purple": (325.0, 0.22),
}


def _auto_tone_curve(img: np.ndarray):
    """Simple auto-levels control points based on luminance percentiles."""
    l = luma(img)
    lo, hi = np.percentile(l, [1.0, 99.0])
    lo = float(max(0.0, min(0.35, lo)))
    hi = float(min(1.0, max(0.65, hi)))
    if hi - lo < 0.2:
        return [(0, 0), (255, 255)]
    pts = [(0, 0)]
    for x in (64, 128, 192):
        xs = (x / 255.0 - lo) / (hi - lo)
        ys = 0.5 + (xs - 0.5) * 1.12
        pts.append((x, int(round(np.clip(ys * 255, 0, 255)))))
    pts.append((255, 255))
    return pts


def _apply_color_blender(img: np.ndarray, blender: dict) -> np.ndarray:
    active = {k: v for k, v in blender.items()
            if isinstance(v, dict)
            and abs(v.get("hue", 0)) + abs(v.get("saturation", 0)) + abs(v.get("brightness", 0)) > 0.05}
    if not active:
        return img
    hsv = rgb_to_hsv(img)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    dh = np.zeros_like(h); ds = np.zeros_like(s); dv = np.zeros_like(v)
    for name, params in active.items():
        centre, width = MIXER_HUES.get(name, (0.0, 20.0))
        dist = np.abs((h - centre + 180.0) % 360.0 - 180.0)
        mask = np.clip(1.0 - dist / (width * 1.8), 0.0, 1.0)
        mask = mask * mask * (3 - 2 * mask) * np.clip(s * 3.0, 0.0, 1.0)
        dh += mask * params.get("hue", 0.0) * 0.30
        ds += mask * params.get("saturation", 0.0) / 100.0
        dv += mask * params.get("brightness", 0.0) / 100.0 * 0.35
    hsv = np.stack([(h + dh) % 360.0, np.clip(s * (1.0 + ds), 0.0, 1.0),
                    np.clip(v * (1.0 + dv), 0.0, 1.2)], axis=-1).astype(np.float32)
    return np.clip(hsv_to_rgb(hsv), 0.0, 1.0)


def _apply_color_grading(img: np.ndarray, grading: dict) -> np.ndarray:
    if not isinstance(grading, dict):
        return img
    sh = grading.get("shadow") or {}
    mid = grading.get("midtone") or {}
    hi = grading.get("highlight") or {}
    if not all(isinstance(b, dict) for b in (sh, mid, hi)):
        return img
    if not any(abs(b.get(k, 0)) > 0.05 for b in (sh, mid, hi) for k in ("hue", "chroma", "brightness")):
        return img
    l = np.clip(luma(img), 0.0, 1.0)
    balance = float(grading.get("balance", 0.0)) / 100.0
    blending = float(np.clip(grading.get("blending", 50.0), 0.0, 100.0)) / 100.0
    pivot = 0.5 + 0.2 * balance
    # Blending widens (1.0) or tightens (0.0) the smooth overlap between tonal zones
    spread = 0.22 + 0.38 * blending
    w_sh = np.clip(1.0 - smoothstep(max(0.0, pivot - spread), min(1.0, pivot + spread * 0.4), l), 0.0, 1.0)
    w_hi = np.clip(smoothstep(max(0.0, pivot - spread * 0.4), min(1.0, pivot + spread), l), 0.0, 1.0)
    w_mid = np.clip(1.0 - np.maximum(w_sh, w_hi) * 0.85, 0.0, 1.0)
    out = img.copy()
    for weights, params in ((w_sh, sh), (w_mid, mid), (w_hi, hi)):
        chroma = float(params.get("chroma", 0.0)) / 100.0
        bright = float(params.get("brightness", 0.0)) / 100.0
        hue = float(params.get("hue", 0.0))
        if abs(chroma) > 1e-4 or abs(bright) > 1e-4:
            hh = np.deg2rad(hue)
            tint_rgb = np.array([math.cos(hh), math.cos(hh - 2.094), math.cos(hh - 4.188)], dtype=np.float32)
            tint_rgb = tint_rgb / (np.linalg.norm(tint_rgb) + 1e-6) * 1.7
            tint_rgb = tint_rgb - tint_rgb @ LUMA
            w = weights * (0.45 + 0.55 * blending)
            bright_term = bright * 0.28 * (0.28 + 0.72 * out)
            out = out + w[..., None] * (chroma * tint_rgb[None, None, :] * 0.5 + bright_term)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_monochrome(img: np.ndarray, filter_name: str, toning: str) -> np.ndarray:
    wr, wg, wb = MONO_FILTER_WEIGHTS.get(filter_name, MONO_FILTER_WEIGHTS["none"])
    g = img[..., 0] * wr + img[..., 1] * wg + img[..., 2] * wb
    g = np.clip(g, 0.0, 1.0)
    hue, sat = TONING_COLORS.get(toning, (0.0, 0.0))
    if sat <= 0:
        return np.repeat(g[..., None], 3, axis=2).astype(np.float32)
    hsv = np.zeros(img.shape, dtype=np.float32)
    hsv[..., 0] = hue
    # toning is strongest in midtones and fades in deep shadows/highlights
    mid = (4.0 * g * (1.0 - g))
    hsv[..., 1] = np.clip(sat * (0.35 + 0.65 * mid), 0.0, 1.0)
    hsv[..., 2] = g
    return np.clip(hsv_to_rgb(hsv), 0.0, 1.0).astype(np.float32)


#: Default rendering tone curve for RAW files ("camera look").
#: Calibrated against D5600 in-camera Standard JPEG previews across
#: dark/indoor and bright/outdoor NEF reference frames:
#: gentle shadow toe + ~1.5x midtone lift + smooth highlight shoulder.
CAMERA_LOOK_CURVE = [
    (0.00, 0.002), (0.05, 0.052), (0.10, 0.118), (0.15, 0.194), (0.20, 0.276),
    (0.30, 0.440), (0.40, 0.600), (0.50, 0.724), (0.60, 0.822), (0.70, 0.890),
    (0.80, 0.938), (0.90, 0.970), (1.00, 1.000),
]
_CAMERA_LOOK_LUT = None

#: Display-luminance knee above which the default RAW look rolls off smoothly
#: to white (C1-continuous exponential shoulder).  Fitted against the in-camera
#: JPEGs of the D5600 reference NEFs: only the top ~5 % of tones are affected,
#: bright outdoor frames match the camera histogram better (mean quantile error
#: 0.0217 -> 0.0135 on DSC_3113) and reconstructed RAW highlight headroom above
#: 1.0 renders as gradation instead of clipping.
CAMERA_LOOK_SHOULDER = 0.85


def camera_look_tone(img: np.ndarray, return_headroom: bool = False):
    """Apply the default RAW tone curve to luminance, preserving hue/saturation.

    Values above display white (from RAW highlight reconstruction or pushed
    exposure) are rolled off through a smooth shoulder into [knee, 1.0).
    When ``return_headroom`` is True, returns ``(out, headroom)`` where
    ``headroom`` is the un-shouldered excess above 1.0 (float32 RGB, or None
    when there is none) so downstream Highlight Protection can still reclaim it.
    Evaluated block-wise so a 24 MP frame only needs the input + output buffers.
    """
    global _CAMERA_LOOK_LUT
    if _CAMERA_LOOK_LUT is None:
        _CAMERA_LOOK_LUT = curve_lut(CAMERA_LOOK_CURVE)
    src = np.asarray(img, dtype=np.float32)
    lut = _CAMERA_LOOK_LUT
    out = np.empty_like(src)
    eps = np.float32(1e-5)
    e0 = np.float32(CAMERA_LOOK_SHOULDER)
    one_m_e0 = np.float32(1.0 - CAMERA_LOOK_SHOULDER)
    headroom = None
    for sl in _row_blocks(src):
        s = src[sl]
        l = np.maximum(s @ LUMA, np.float32(0.0))
        new_l = _lut_apply_block(l, lut)
        had_excess = l.size > 0 and float(l.max()) > 1.0
        if had_excess:
            excess = np.maximum(l - np.float32(1.0), np.float32(0.0))
            excess *= np.float32(0.45)
            new_l += excess
        pre_ratio = None
        if return_headroom and had_excess:
            pre_ratio = new_l.copy()
            pre_ratio += eps
            l_eps = l + eps
            pre_ratio /= l_eps
            np.clip(pre_ratio, np.float32(0.0), np.float32(12.0), out=pre_ratio)
            overload = l > np.float32(1.0)
        if e0 < 1.0 and float(new_l.max()) > e0:
            t = new_l - e0
            t *= np.float32(1.0 / float(one_m_e0))
            np.exp(-t, out=t)
            t *= np.float32(-1.0)
            t += np.float32(1.0)
            t *= one_m_e0
            t += e0
            new_l = np.where(new_l > e0, t, new_l)
        new_l += eps
        l += eps
        new_l /= l
        np.clip(new_l, np.float32(0.0), np.float32(12.0), out=new_l)
        o = out[sl]
        if s.ndim == 3 and s.shape[2] == 3:
            for c in range(3):
                np.multiply(s[..., c], new_l, out=o[..., c])
        else:
            np.multiply(s, new_l[..., None], out=o)
        np.maximum(o, np.float32(0.0), out=o)
        if pre_ratio is not None:
            if headroom is None:
                headroom = np.zeros(src.shape, dtype=np.float32)
            hb = headroom[sl]
            for c in range(3):
                np.multiply(s[..., c], pre_ratio, out=hb[..., c])
                hb[..., c] -= np.float32(1.0)
                np.maximum(hb[..., c], np.float32(0.0), out=hb[..., c])
                np.multiply(hb[..., c], overload, out=hb[..., c])
    if return_headroom:
        if headroom is not None and float(headroom.max()) <= 1e-5:
            headroom = None
        return out, headroom
    return out


def _apply_color_mode(img: np.ndarray, color_mode: str) -> np.ndarray:
    """Apply Picture Control color mode rendering (Mode I / II / III)."""
    if color_mode == "mode2":
        # Mode II (AdobeRGB-style neutral, wider midtone restraint)
        out = apply_saturation(img, 0.94)
        return apply_s_curve(out, -0.04)
    if color_mode == "mode3":
        # Mode III (vivid landscape greens & blues)
        hsv = rgb_to_hsv(img)
        h, s = hsv[..., 0], hsv[..., 1]
        gb = (np.exp(-(((h - 120.0 + 180.0) % 360.0 - 180.0) / 45.0) ** 2)
              + np.exp(-(((h - 220.0 + 180.0) % 360.0 - 180.0) / 40.0) ** 2))
        hsv[..., 1] = np.clip(s * (1.0 + 0.16 * gb), 0.0, 1.0)
        return apply_s_curve(np.clip(hsv_to_rgb(hsv), 0.0, 1.0), 0.05)
    return img


def _apply_creative_mono(img: np.ndarray, hue: float, sat: float) -> np.ndarray:
    """Monochrome conversion with custom creative hue/saturation toning."""
    g = np.clip(luma(img), 0.0, 1.0)
    if sat <= 1e-4:
        return np.repeat(g[..., None], 3, axis=2).astype(np.float32)
    hsv = np.zeros(img.shape, dtype=np.float32)
    hsv[..., 0] = float(hue) % 360.0
    mid = 4.0 * g * (1.0 - g)
    hsv[..., 1] = np.clip(float(sat) * (0.35 + 0.65 * mid), 0.0, 1.0)
    hsv[..., 2] = g
    return np.clip(hsv_to_rgb(hsv), 0.0, 1.0).astype(np.float32)


def _apply_vignette_darken(img: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 1e-4:
        return img
    src = np.asarray(img, dtype=np.float32)
    h, w = src.shape[:2]
    cx, cy = max((w - 1) / 2.0, 1.0), max((h - 1) / 2.0, 1.0)
    xr = ((np.arange(w, dtype=np.float32) - cx) / cx) ** 2
    yr = ((np.arange(h, dtype=np.float32) - cy) / cy) ** 2
    strength = float(strength)
    out = np.empty_like(src)
    for sl in _row_blocks(src):
        ys, ye = sl[0].start, sl[0].stop
        r2 = (yr[ys:ye, None] + xr[None, :]) * np.float32(0.5)
        gain = np.float32(1.0) - np.float32(strength) * r2
        np.clip(gain, np.float32(0.25), np.float32(1.0), out=gain)
        o = out[sl]
        s = src[sl]
        for c in range(3):
            np.multiply(s[..., c], gain, out=o[..., c])
        np.clip(o, np.float32(0.0), np.float32(1.0), out=o)
    return out


def apply_picture_control(img: np.ndarray, pc: dict, ctx: dict) -> np.ndarray:
    name = pc.get("name", "camera")
    if name == "camera":
        if ctx.get("is_raw"):
            cam_pc = str(ctx.get("pc_camera") or "").strip().upper()
            style = _PC_CAMERA_MAP.get(cam_pc) or (cam_pc.lower() if cam_pc.lower() in PC_STYLES else "standard")
        else:
            style = "none"
    else:
        style = name

    hl = float(pc.get("highlight", 0.0))
    sh = float(pc.get("shadow", 0.0))
    # Preserve highlight headroom (>1.0) across the base Picture Control tone curve
    # so negative PC Highlights actually recovers real RAW highlight gradation.
    excess = np.maximum(img - 1.0, 0.0) if hl < -1e-4 else None
    out = np.clip(img, 0.0, 1.0)

    warm = 0.0
    green_boost = 0.0
    is_mono = style in MONOCHROME_STYLES
    creative_mono_tone = None
    style_clarity = 0.0
    style_vignette = 0.0
    style_tint = None
    split_sh = None
    split_hi = None

    if style == "auto":
        # Scene-adaptive Auto Picture Control: gentle tonal spread + adaptive clarity/vibrance
        pts = _auto_tone_curve(out)
        out = apply_lut(out, curve_lut([(a / 255.0, b / 255.0) for a, b in pts]))
        step = max(1, min(out.shape[:2]) // 128)
        sub_l = luma(out[::step, ::step])
        spread = float(np.percentile(sub_l, 95) - np.percentile(sub_l, 5))
        if spread < 0.62:
            out = clarity_color(out, min(14.0, (0.62 - spread) * 28.0))
        sub_s = rgb_to_hsv(out[::step, ::step])[..., 1]
        med_s = float(np.median(sub_s))
        if med_s < 0.30:
            out = apply_saturation(out, 1.0 + min(0.14, (0.30 - med_s) * 0.55))
        style = "standard"
    if style in PC_STYLES:
        st = PC_STYLES[style]
        curve = st.get("curve")
        if curve:
            out = apply_curve_channel(out, curve)
        out = apply_s_curve(out, st.get("contrast", 0.0))
        sat = st.get("sat", 1.0)
        # Keep colour channels intact until after Filter Effect for Monochrome styles!
        if not is_mono and not st.get("creative_mono") and abs(sat - 1.0) > 1e-4:
            out = apply_saturation(out, sat)
        warm = st.get("warm", 0.0)
        green_boost = st.get("green_boost", 0.0)
        style_clarity = float(st.get("clarity", 0.0))
        style_vignette = float(st.get("vignette", 0.0))
        style_tint = st.get("tint")
        split_sh = st.get("split_sh")
        split_hi = st.get("split_hi")
        if st.get("creative_mono"):
            creative_mono_tone = st.get("mono_tone", (0.0, 0.0))
    if warm and not is_mono and creative_mono_tone is None:
        # Skin-preserving subtle warmth for Portrait / Rich Tone Portrait (soft highlight roll-off)
        w_l = np.clip(luma(out), 0.0, 1.0)
        hl_guard = (1.0 - smoothstep(0.82, 1.0, w_l) * 0.65)[..., None]
        warm_gain = np.array([1.0 + 0.04 * warm, 1.0 + 0.008 * warm, 1.0 - 0.038 * warm], dtype=np.float32)
        out = np.clip(out * (1.0 + (warm_gain - 1.0) * hl_guard), 0.0, 1.0)
    if green_boost and not is_mono and creative_mono_tone is None:
        hsv = rgb_to_hsv(out)
        h, s = hsv[..., 0], hsv[..., 1]
        gmask = np.clip(1.0 - np.abs((h - 120.0 + 180.0) % 360.0 - 180.0) / 60.0, 0, 1)
        hsv[..., 1] = np.clip(s * (1.0 + green_boost * gmask), 0, 1)
        out = np.clip(hsv_to_rgb(hsv), 0, 1)
    if style_tint is not None and not is_mono and creative_mono_tone is None:
        out = np.clip(out * np.asarray(style_tint, dtype=np.float32)[None, None, :], 0.0, 1.0)
    if (split_sh is not None or split_hi is not None) and not is_mono and creative_mono_tone is None:
        l_st = np.clip(luma(out), 0.0, 1.0)
        if split_sh is not None:
            w_s = (1.0 - smoothstep(0.0, 0.55, l_st))[..., None]
            out = out + w_s * np.asarray(split_sh, dtype=np.float32)[None, None, :]
        if split_hi is not None:
            w_h = smoothstep(0.45, 1.0, l_st)[..., None]
            out = out + w_h * np.asarray(split_hi, dtype=np.float32)[None, None, :]
        out = np.clip(out, 0.0, 1.0)
    if abs(style_clarity) > 1e-4:
        out = clarity_color(out, style_clarity)
    if style_vignette > 1e-4:
        out = _apply_vignette_darken(out, style_vignette)

    # Color mode (Mode I / II / III)
    cm = pc.get("color_mode", "mode1")
    if not is_mono and creative_mono_tone is None and cm in ("mode2", "mode3"):
        out = _apply_color_mode(out, cm)

    # ---- detailed settings ----
    quick = float(pc.get("quick", 0.0))
    if abs(quick) > 1e-4:
        out = apply_s_curve(out, quick * 0.012)
        if not is_mono and creative_mono_tone is None:
            out = apply_saturation(out, 1.0 + quick * 0.02)
    # highlights / shadows / brightness / contrast
    if abs(hl) > 1e-4 or abs(sh) > 1e-4:
        if excess is not None and float(excess.max()) > 1e-5:
            out = out + excess * smoothstep(0.90, 1.0, out)
        out = highlight_shadow(out, hl, sh)
    bright = float(pc.get("brightness", 0.0))
    if abs(bright) > 1e-4:
        out = apply_brightness(out, bright)
    contrast = float(pc.get("contrast", 0.0))
    if abs(contrast) > 1e-4:
        out = apply_s_curve(out, contrast * 0.010)
    wl = float(pc.get("white_level", 0.0))
    bl = float(pc.get("black_level", 0.0))
    if abs(wl) > 1e-4 or abs(bl) > 1e-4:
        out = white_black_levels(out, wl, bl)
    # saturation & hue
    sat = float(pc.get("saturation", 0.0))
    if abs(sat) > 1e-4 and not is_mono and creative_mono_tone is None:
        out = apply_saturation(out, 1.0 + sat / 100.0)
    hue = float(pc.get("hue", 0.0))
    if abs(hue) > 1e-4 and not is_mono and creative_mono_tone is None:
        out = apply_hue_rotate(out, hue * 0.6)
    # clarity / sharpening (sharpening & mid_sharp use the camera-style 0..9 scale)
    cl = float(pc.get("clarity", 0.0))
    if abs(cl) > 1e-4:
        out = clarity_color(out, cl)
    sharp = float(pc.get("sharpening", 0.0))
    if abs(sharp) > 1e-4:
        out = luma_usm(out, sharp / 9.0 * 1.25, 0.8 * ctx.get("radius_scale", 1.0), 0.0)
    quick_sharp = float(pc.get("quick_sharp", 0.0))
    if abs(quick_sharp) > 1e-4:
        amt = (quick_sharp / 100.0 * 1.0) if quick_sharp > 0 else (quick_sharp / 100.0 * 0.75)
        out = luma_usm(out, amt, 1.2 * ctx.get("radius_scale", 1.0), 0.0)
    mid_sharp = float(pc.get("mid_sharp", 0.0))
    if abs(mid_sharp) > 1e-4:
        out = luma_usm(out, mid_sharp / 9.0 * 1.2, 3.5 * ctx.get("radius_scale", 1.0), 0.0)
    # colour blender (runs BEFORE monochrome conversion so channel tweaks affect B&W separation!)
    out = _apply_color_blender(out, pc.get("blender", {}))
    # monochrome handling (filter effect uses full RGB colour channels, then applies toning)
    if is_mono:
        out = apply_monochrome(out, pc.get("filter", "none"), pc.get("toning", "bw"))
    elif creative_mono_tone is not None:
        out = _apply_creative_mono(out, creative_mono_tone[0], creative_mono_tone[1])
    out = _apply_color_grading(out, pc.get("grading", {}))
    # custom tone curve
    curve = pc.get("curve") or []
    if curve and len(curve) >= 2:
        out = apply_curve_channel(out, curve)
    # apply degree (Effect Level, 0..100%)
    apply_deg = float(pc.get("apply", 100.0))
    if apply_deg < 99.99:
        alpha = max(0.0, apply_deg) / 100.0
        base_c = np.clip(img, 0.0, 1.0)
        out = base_c * (1 - alpha) + out * alpha
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Levels & Curves
# ---------------------------------------------------------------------------

def auto_contrast_levels(rgb: np.ndarray, low_pct: float = 0.3, high_pct: float = 99.7) -> tuple[float, float]:
    """Compute auto-contrast (in_black, in_white) in 0..255 from luminance percentiles."""
    l = np.clip(luma(rgb), 0.0, 1.0)
    lo, hi = np.percentile(l, [low_pct, high_pct])
    in_b = float(np.clip(round(lo * 255.0), 0, 200))
    in_w = float(np.clip(round(hi * 255.0), max(in_b + 10.0, 55.0), 255))
    return in_b, in_w


def sample_rgb_patch(rgb: np.ndarray, nx: float, ny: float) -> tuple[float, float, float]:
    """Sample mean RGB (0..255) in a small patch around normalised coordinates (nx, ny)."""
    h, w = rgb.shape[:2]
    cx, cy = int(np.clip(nx * w, 0, w - 1)), int(np.clip(ny * h, 0, h - 1))
    r = max(1, int(min(w, h) * 0.008))
    patch = rgb[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].reshape(-1, 3)
    m = np.clip(patch.mean(axis=0), 0.0, 1.0) * 255.0
    return float(m[0]), float(m[1]), float(m[2])

def apply_levels_curves(img: np.ndarray, lc: dict) -> np.ndarray:
    src = np.asarray(img, dtype=np.float32)
    in_black = float(lc.get("in_black", 0.0)) / 255.0
    in_white = float(lc.get("in_white", 255.0)) / 255.0
    gamma = max(0.05, float(lc.get("gamma", 1.0)))
    out_black = float(lc.get("out_black", 0.0)) / 255.0
    out_white = float(lc.get("out_white", 255.0)) / 255.0
    do_levels = (abs(in_black) > 1e-5 or abs(in_white - 1.0) > 1e-5 or abs(gamma - 1.0) > 1e-4
                 or abs(out_black) > 1e-5 or abs(out_white - 1.0) > 1e-5)
    lut_rgb = _curve_lut_for(lc.get("rgb") or [])
    ch_luts: list[tuple[int, np.ndarray]] = []
    for i, ch in enumerate(("red", "green", "blue")):
        lut = _curve_lut_for(lc.get(ch) or [])
        if lut is not None:
            ch_luts.append((i, lut))
    if not (do_levels or lut_rgb is not None or ch_luts):
        return np.clip(src, 0.0, 1.0).astype(np.float32)
    inv_gamma = np.float32(1.0 / gamma)
    span = np.float32(max(in_white - in_black, 1e-4))
    ob = np.float32(out_black)
    ow = np.float32(out_white)
    out = np.empty_like(src)
    for sl in _row_blocks(src):
        o = src[sl]
        if do_levels:
            o = np.clip((o - np.float32(in_black)) / span, np.float32(0.0), np.float32(1.0))
            if abs(gamma - 1.0) > 1e-4:
                np.power(o, inv_gamma, out=o)
            if abs(out_black) > 1e-5 or abs(out_white - 1.0) > 1e-5:
                o *= (ow - ob)
                o += ob
                np.clip(o, np.float32(0.0), np.float32(1.0), out=o)
        else:
            o = np.clip(o, np.float32(0.0), np.float32(1.0))
        if lut_rgb is not None:
            o = _lut_apply_block(o, lut_rgb)
        for i, lut in ch_luts:
            o = o.copy() if o is src[sl] else o
            o[..., i] = _lut_apply_block(o[..., i], lut)
        np.clip(o, np.float32(0.0), np.float32(1.0), out=o)
        out[sl] = o
    return out


# ---------------------------------------------------------------------------
# LCH editor
# ---------------------------------------------------------------------------

# (center_deg, half_width_deg) with circular wraparound (reds wrap around 0/360)
LCH_BANDS = {
    "all": None,
    "reds": (0.0, 22.0),
    "oranges": (30.0, 18.0),
    "yellows": (60.0, 20.0),
    "greens": (120.0, 45.0),
    "cyans": (182.0, 22.0),
    "blues": (227.0, 28.0),
    "purples": (272.0, 22.0),
    "magentas": (315.0, 25.0),
}


def _lch_band_mask(h: np.ndarray, band: str) -> np.ndarray:
    rng = LCH_BANDS.get(band)
    if rng is None:
        return np.ones_like(h, dtype=np.float32)
    centre, half = rng
    dist = np.abs((h - centre + 180.0) % 360.0 - 180.0)
    mask = np.clip(1.0 - dist / max(half, 8.0), 0.0, 1.0)
    return (mask * mask * (3.0 - 2.0 * mask)).astype(np.float32)


def _apply_curve_to_x(x: np.ndarray, points) -> np.ndarray:
    """Evaluate a curve given in 0..1 domain at values x (0..1)."""
    if not points or len(points) < 2:
        return x
    lut = curve_lut(points)
    return apply_lut(x, lut)


def _is_identity_curve(pts) -> bool:
    p = sorted(_sanitize_curve_points(pts))
    if len(p) < 2:
        return True
    sc = 255.0 if max(max(a, b) for a, b in p) > 1.5 else 1.0
    return all(abs(a / sc - b / sc) < 1e-4 for a, b in p)


def _is_flat_midline(pts) -> bool:
    p = _sanitize_curve_points(pts)
    if len(p) < 2:
        return True
    sc = 255.0 if max(max(a, b) for a, b in p) > 1.5 else 1.0
    return all(abs(b / sc - 0.5) < 1e-4 for _, b in p)


def _is_centered_hue_curve(pts) -> bool:
    """True for Midline shift hue curves (y=0.5 is zero shift).

    Only treats a curve as an absolute diagonal hue map when its endpoints sit
    near the diagonal (0,0) -> (1,1).
    """
    p = sorted(_sanitize_curve_points(pts))
    if len(p) < 2:
        return False
    sc = 255.0 if max(max(a, b) for a, b in p) > 1.5 else 1.0
    y0, y1 = p[0][1] / sc, p[-1][1] / sc
    x0, x1 = p[0][0] / sc, p[-1][0] / sc
    is_diag = (x0 < 0.15 and y0 < 0.15 and x1 > 0.85 and y1 > 0.85)
    return not is_diag


def apply_lch(img: np.ndarray, lch: dict) -> np.ndarray:
    master = lch.get("master") or []
    light_curves = lch.get("lightness") or {}
    chroma_curves = lch.get("chroma") or {}
    hue_curves = lch.get("hue") or {}
    has_master = not _is_identity_curve(master)
    has_light = any(not _is_identity_curve(v) for v in light_curves.values())
    has_chroma = any(not _is_identity_curve(v) for v in chroma_curves.values())
    has_hue = any(
        (len(v) >= 2 and not (_is_flat_midline(v) if _is_centered_hue_curve(v) else _is_identity_curve(v)))
        for v in hue_curves.values()
    )
    if not (has_master or has_light or has_chroma or has_hue):
        return img
    hsv = rgb_to_hsv(img)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    l = luma(img)
    if has_master:
        new_l = _apply_curve_to_x(np.clip(l, 0, 1), master)
        ratio = (new_l + 1e-4) / (l + 1e-4)
        rgb = img * np.clip(ratio, 0.05, 8.0)[..., None]
        img = np.clip(rgb, 0.0, 1.0)
        hsv = rgb_to_hsv(img)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        l = luma(img)
    # Per-colour-band lightness curves (Color Lightness)
    exclude_gray = bool(lch.get("exclude_gray"))
    for band, pts in light_curves.items():
        if _is_identity_curve(pts):
            continue
        mask = _lch_band_mask(h, band)
        if band != "all" or exclude_gray:
            mask = mask * np.clip(s * 3.0, 0.0, 1.0)
        new_l = _apply_curve_to_x(np.clip(l, 0, 1), pts)
        ratio = (new_l + 1e-4) / (l + 1e-4)
        blended_ratio = 1.0 + (np.clip(ratio, 0.2, 4.0) - 1.0) * mask
        img = np.clip(img * blended_ratio[..., None], 0.0, 1.0)
        hsv = rgb_to_hsv(img)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        l = luma(img)
    target_l = l.copy()
    if exclude_gray:
        gray = (s < 0.08)
    else:
        gray = np.zeros_like(s, dtype=bool)
    changed_ch = False
    for band, pts in chroma_curves.items():
        if _is_identity_curve(pts):
            continue
        mask = _lch_band_mask(h, band)
        s_new = _apply_curve_to_x(np.clip(s, 0, 1), pts)
        s = s * (1.0 - mask) + np.where(gray, s, s_new) * mask
        s = np.clip(s, 0.0, 1.0)
        changed_ch = True
    hue_range = float(lch.get("hue_range", 60.0))
    for band, pts in hue_curves.items():
        if len(pts) < 2:
            continue
        centered = _is_centered_hue_curve(pts)
        if (centered and _is_flat_midline(pts)) or (not centered and _is_identity_curve(pts)):
            continue
        mask = _lch_band_mask(h, band)
        if centered:
            # Hue curve: midline y=0.5 is 0 shift; range is +-hue_range/2
            y = _apply_curve_to_x(np.clip(h / 360.0, 0, 1), pts)
            shift = (y - 0.5) * hue_range
            h = (h + np.where(gray, 0.0, shift) * mask) % 360.0
        else:
            shifted = _apply_curve_to_x(np.clip(h / 360.0, 0, 1), pts) * 360.0
            h = (h + np.where(gray, 0.0, shifted - h) * mask) % 360.0
        changed_ch = True
    if not changed_ch:
        return np.clip(img, 0.0, 1.0).astype(np.float32)
    hsv = np.stack([h, np.clip(s, 0, 1), np.clip(v, 0, 1.3)], axis=-1).astype(np.float32)
    out = np.clip(hsv_to_rgb(hsv), 0.0, 1.0)
    # Restore perceptual luminance after HSV hue/chroma edits
    out_l = luma(out)
    l_ratio = np.clip((target_l + 1e-4) / (out_l + 1e-4), 0.65, 1.5)
    out = np.clip(out * l_ratio[..., None], 0.0, 1.0)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Light & Color palette (Brightness, Contrast, Highlight/Shadow protection,
# D-Lighting HS, Saturation)
# ---------------------------------------------------------------------------

def apply_light_color(img: np.ndarray, lc: dict) -> np.ndarray:
    out = img
    b = float(lc.get("brightness", 0.0))
    if abs(b) > 1e-4:
        out = apply_brightness(out, b)
    c = float(lc.get("contrast", 0.0))
    if abs(c) > 1e-4:
        out = apply_s_curve(out, c * 0.010)
    hl = float(lc.get("highlight", 0.0))
    sh = float(lc.get("shadow", 0.0))
    if abs(hl) > 1e-4 or abs(sh) > 1e-4:
        out = highlight_shadow(out, -hl, sh)
    dl = float(lc.get("dlighting_hs", 0.0))
    if abs(dl) > 1e-4:
        # D-Lighting HS range 0..100 (shadow lift) or negative for highlight
        if dl > 0:
            out = local_dlighting(out, dl / 100.0 * 0.9, focus="both")
        else:
            out = local_dlighting(out, -dl / 100.0 * 0.6, focus="highlight")
    sat = float(lc.get("saturation", 0.0))
    if abs(sat) > 1e-4:
        out = apply_saturation(out, 1.0 + sat / 100.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Color Booster
# ---------------------------------------------------------------------------

def apply_color_booster(img: np.ndarray, cb: dict) -> np.ndarray:
    amount = float(cb.get("amount", 0.0))
    if abs(amount) < 1e-4:
        return img
    kind = cb.get("type", "nature")
    hsv = rgb_to_hsv(img)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    a = amount / 100.0
    skin_d = (h - 25.0 + 180.0) % 360.0 - 180.0
    if kind == "people":
        # protect skin tones (roughly 10..50 deg with wraparound, moderate saturation)
        skin = np.exp(-(skin_d / 18.0) ** 2) * np.exp(-((s - 0.45) / 0.30) ** 2)
        weight = 1.0 - 0.75 * skin
    else:
        # nature: boost greens, blues, yellows more than skin tones
        g_d = (h - 120.0 + 180.0) % 360.0 - 180.0
        b_d = (h - 215.0 + 180.0) % 360.0 - 180.0
        y_d = (h - 55.0 + 180.0) % 360.0 - 180.0
        nat = 0.55 + 0.45 * (np.exp(-(g_d / 40.0) ** 2) + np.exp(-(b_d / 35.0) ** 2)
                             + np.exp(-(y_d / 25.0) ** 2))
        weight = np.clip(nat, 0.0, 1.4) * (1.0 - 0.5 * np.exp(-(skin_d / 15.0) ** 2))
    chroma_gate = np.clip((s - 0.04) / 0.25, 0.0, 1.0)
    s2 = np.clip(s * (1.0 + a * 0.9 * weight * chroma_gate), 0.0, 1.0)
    v2 = np.clip(v * (1.0 + a * 0.06 * weight), 0.0, 1.0)
    hsv = np.stack([h, s2, v2], axis=-1).astype(np.float32)
    return np.clip(hsv_to_rgb(hsv), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Sharpness adjustment
# ---------------------------------------------------------------------------

def apply_sharpness(img: np.ndarray, sharp: dict, ctx: dict) -> np.ndarray:
    mode = sharp.get("mode", "sharpening")
    rs = ctx.get("radius_scale", 1.0)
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
                # RGB/luminance sharpening is done in luminance to avoid chroma fringes
                out = luma_usm(out, amount / 100.0 * (v / 100.0), radius * rs, threshold)
            else:
                # channel weights: R/G/B sharpen one channel, C/M/Y sharpen the
                # complementary pair (cyan = G+B, magenta = R+B, yellow = R+G)
                idxs = {"red": (0,), "green": (1,), "blue": (2,),
                        "cyan": (1, 2), "magenta": (0, 2), "yellow": (0, 1)}.get(ch)
                if idxs is None:
                    continue
                out = np.array(out, dtype=np.float32, copy=True)
                w = amount / 100.0 * (v / 100.0)
                for idx in idxs:
                    out[..., idx] = usm(out[..., idx], w, radius * rs, threshold)
        return out
    return img


# ---------------------------------------------------------------------------
# Noise reduction
# ---------------------------------------------------------------------------

def apply_noise_reduction(img: np.ndarray, nr: dict, ctx: dict) -> np.ndarray:
    luma_amt = float(nr.get("luminance", 0.0))
    color_amt = float(nr.get("color", 0.0))
    moire = float(nr.get("moire", 0.0))
    edge_amt = float(nr.get("edge", 0.0))
    astro = float(nr.get("astro", 0.0))
    method = str(nr.get("method", "better"))
    out = img
    # Optional neural denoise (Auto-Edit NAFNet/NIND).  On success it replaces
    # luma/chroma/edge classical filtering; on failure we transparently run
    # the classical path using the luminance/color/edge values stored beside
    # the AI selection so exports never fail just because a model is missing.
    ai_model = str(nr.get("ai_model", "") or "").strip().lower()
    try:
        ai_blend = float(nr.get("ai_blend", 50.0))
    except (TypeError, ValueError):
        ai_blend = 50.0
    if ai_model in ("nafnet", "nind") and ai_blend > 1e-4:
        try:
            from . import neural_denoise
            neural = neural_denoise.denoise_rgb(out, ai_model, blend=ai_blend / 100.0)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("Neural denoise %s failed: %s", ai_model, exc)
            neural = None
        if neural is not None:
            out = np.ascontiguousarray(neural, dtype=np.float32)
            # Neural denoise works on full RGB; skip the classical luma/chroma/
            # edge/astro/moire stages.  Sharpness below still applies normally.
            luma_amt = color_amt = edge_amt = astro = moire = 0.0
        else:
            _LOG.info("Neural denoise %s unavailable; falling back to classical noise reduction", ai_model)
    if luma_amt > 1e-4 or edge_amt > 1e-4:
        base_strength = min(1.0, luma_amt / 100.0)
        strength = min(1.0, max(luma_amt, 0.65 * edge_amt) / 100.0)
        # All luma denoisers operate on the Y channel of YCrCb (perceptual luma):
        # this avoids the colour blotching of RGB bilateral filtering and
        # preserves chroma edges.  Kernel parameters were tuned against a
        # synthetic-noise + real NEF texture benchmark (tools/bench_denoise.py):
        # smaller range sigmas protect fine texture at high strengths.
        ycc = cv2.cvtColor(np.ascontiguousarray(np.clip(out, 0, 1), dtype=np.float32), cv2.COLOR_RGB2YCrCb)
        y = np.ascontiguousarray(ycc[..., 0], dtype=np.float32)
        if method == "faster":
            y = cv2.bilateralFilter(y, 3, sigmaColor=0.02 + 0.10 * strength,
                                    sigmaSpace=2.0 + 4.0 * strength)
        elif method == "better2013":
            # Non-local means on luminance (5x5 template / 9x9 search gives the
            # same PSNR as 7x7/15x15 at ~1/3 the runtime).
            y_u8 = np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)
            h_param = max(1.0, 2.0 + 22.0 * strength)
            y_den = cv2.fastNlMeansDenoising(y_u8, None, h=h_param,
                                             templateWindowSize=5, searchWindowSize=9)
            y = y_den.astype(np.float32) / 255.0
        elif method == "camera_compatible":
            # Luminance-channel bilateral matching in-camera NR character
            y = cv2.bilateralFilter(y, 5, sigmaColor=0.02 + 0.12 * strength,
                                    sigmaSpace=2.0 + 4.5 * strength)
        else:
            # "better": two-pass edge-preserving luma bilateral (progressive
            # range sigmas keep edges crisp while flattening sensor noise)
            y = cv2.bilateralFilter(y, 5, sigmaColor=0.02 + 0.06 * strength,
                                    sigmaSpace=2.0 + 3.5 * strength)
            y = cv2.bilateralFilter(y, 5, sigmaColor=0.015 + 0.045 * strength,
                                    sigmaSpace=2.0 + 3.0 * strength)
        ycc[..., 0] = y
        smooth = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)
        if edge_amt > 1e-4:
            # Edge NR: apply targeted smoothing along high-contrast edge halos (without smearing flat zones if luma=0)
            edge_grad = np.abs(luma(out) - blur(luma(out), 1.4))
            edge_w = np.clip(edge_grad * 10.0, 0.0, 1.0) * (edge_amt / 100.0) * 0.75
            blend = np.clip(base_strength + edge_w, 0.0, 1.0)[..., None]
            out = out * (1.0 - blend) + smooth * blend
        else:
            out = out * (1.0 - base_strength) + smooth * base_strength
    if astro > 1e-4:
        # Astro NR works standalone: removes isolated hot-pixel spikes without blurring stars,
        # plus gentle dark-current pedestal suppression in deep shadows.
        a = min(1.0, astro / 100.0)
        med = cv2.medianBlur(np.ascontiguousarray(np.clip(out, 0, 1), dtype=np.float32), 3)
        diff = out - med
        # Isolated hot pixels are sharply brighter than all 8 neighbours in darker sky
        dark_mask = (1.0 - smoothstep(0.08, 0.35, luma(med)))[..., None]
        hot = np.clip((diff - (0.06 - 0.04 * a)) / 0.08, 0.0, 1.0) * dark_mask * a
        out = out * (1.0 - hot) + med * hot
        # Subtle dark-sky pedestal clean
        out = np.clip(out - (a * 0.010) * dark_mask, 0.0, 1.0)
    if color_amt > 1e-4 or moire > 1e-4:
        ycc = cv2.cvtColor(np.ascontiguousarray(np.clip(out, 0, 1), dtype=np.float32), cv2.COLOR_RGB2YCrCb)
        c_strength = min(1.0, color_amt / 100.0)
        rs = min(2.5, float(ctx.get("radius_scale", 1.0)))
        # Cap chroma blur radius: at full-resolution radius_scale=1 and the old
        # 9.5 px sigma bled colour across boundaries (24 MP smear); 3 px still
        # removes chroma noise without visible colour fringes.
        sig = min(3.0, (1.5 + 8.0 * c_strength) * min(rs, 1.0))
        cb = cv2.GaussianBlur(ycc[..., 1], (0, 0), sig)
        cr = cv2.GaussianBlur(ycc[..., 2], (0, 0), sig)
        if moire > 1e-4:
            # cv2.medianBlur only accepts CV_32F for ksize 3 or 5
            k = 3 if moire < 50 else 5
            reps = 1 if moire < 25 else (2 if moire < 75 else 3)
            for _ in range(reps):
                cb = cv2.medianBlur(np.ascontiguousarray(cb, dtype=np.float32), k)
                cr = cv2.medianBlur(np.ascontiguousarray(cr, dtype=np.float32), k)
            c_strength = max(c_strength, min(1.0, moire / 100.0))
        ycc[..., 1] = ycc[..., 1] * (1 - c_strength) + cb * c_strength
        ycc[..., 2] = ycc[..., 2] * (1 - c_strength) + cr * c_strength
        out = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)
    sharp = float(nr.get("sharpness", 0.0))
    if abs(sharp) > 1e-4:
        out = luma_usm(out, sharp / 100.0 * 0.8, 0.8 * ctx.get("radius_scale", 1.0), 0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Lens corrections
# ---------------------------------------------------------------------------

def _radial_grid(h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    nx = (xx - cx) / (max(w, h) / 2.0)
    ny = (yy - cy) / (max(w, h) / 2.0)
    return xx, yy, nx, ny, cx, cy


def _radial_axes(h: int, w: int):
    """1-D normalised radial axes (same coordinates as _radial_grid, without full-frame x/y grids)."""
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    half = max(w, h) / 2.0
    nx = ((np.arange(w, dtype=np.float32) - np.float32(cx)) / np.float32(half)).astype(np.float32)
    ny = ((np.arange(h, dtype=np.float32) - np.float32(cy)) / np.float32(half)).astype(np.float32)
    return nx, ny, cx, cy, half


def _radial_remap_map(h: int, w: int, nx, ny, cx, cy, half, scale: np.ndarray):
    """Build (map_x, map_y) from a 2-D radial scale field, reusing `scale` for map_y."""
    map_x = nx[None, :] * scale
    map_x *= np.float32(half)
    map_x += np.float32(cx)
    map_x = map_x.astype(np.float32, copy=False)
    scale *= ny[:, None]
    scale *= np.float32(half)
    scale += np.float32(cy)
    map_y = scale.astype(np.float32, copy=False)
    return map_x, map_y


def _auto_distortion_k(auto: str, ctx: dict) -> float:
    """Parametric barrel/pincushion estimate from focal length and zoom range."""
    fl = ctx.get("focal_mm")
    fl_min = ctx.get("lens_min_fl")
    fl_max = ctx.get("lens_max_fl")
    base = -0.045 if auto == "on" else -0.025
    if isinstance(fl, (int, float)) and fl > 0:
        if isinstance(fl_min, (int, float)) and isinstance(fl_max, (int, float)) and fl_max > fl_min + 1.0:
            # Zoom lens: strong barrel at wide end, mild pincushion near tele end
            t = max(0.0, min(1.0, (fl - fl_min) / (fl_max - fl_min)))
            k = -0.055 * (1.0 - t) + 0.015 * t
            return k if auto == "on" else k * 0.6
        if fl <= 24.0:
            return -0.055 if auto == "on" else -0.032
        if fl <= 35.0:
            return -0.032 if auto == "on" else -0.018
        if fl >= 85.0:
            return 0.012 if auto == "on" else 0.008
    return base


def apply_lens_corrections(img: np.ndarray, lens: dict, ctx: dict) -> np.ndarray:
    if not isinstance(lens, dict):
        return img
    if not isinstance(ctx, dict):
        ctx = {}
    distortion = _safe_float(lens.get("distortion", 0.0), 0.0)
    fisheye = bool(lens.get("fisheye"))
    auto = lens.get("auto_distortion", "off")
    if not isinstance(auto, str):
        auto = "off"
    need_geom = abs(distortion) > 1e-4 or fisheye or auto != "off"
    lat = _safe_float(lens.get("lateral_ca", 0.0), 0.0)
    vig = _safe_float(lens.get("vignette", 0.0), 0.0)
    pf = _safe_float(lens.get("pf_flare", 0.0), 0.0)
    ax = _safe_float(lens.get("axial_ca", 0.0), 0.0)
    diff = _safe_float(lens.get("diffraction", 0.0), 0.0)
    if not (need_geom or abs(lat) > 1e-4 or abs(vig) > 1e-4
            or abs(pf) > 1e-4 or abs(ax) > 1e-4 or abs(diff) > 1e-4):
        return img

    from .lens_profiles import lookup_lens_profile

    out = img
    h, w = out.shape[:2]
    try:
        profile = lookup_lens_profile(
            ctx.get("lens", ""),
            focal_mm=ctx.get("focal_mm"),
            min_fl=ctx.get("lens_min_fl"),
            max_fl=ctx.get("lens_max_fl"),
        )
    except Exception:
        profile = None
    if need_geom:
        nx, ny, cx, cy, half = _radial_axes(h, w)
        r2 = (ny * ny)[:, None] + (nx * nx)[None, :]
        manual_k = -distortion / 100.0 * 0.08
        if fisheye:
            f = 0.75
            r = np.sqrt(r2) + np.float32(1e-6)
            rd = np.clip(r, 0.0, 1.45)
            rs = np.where(r > 1e-6, np.tan(np.minimum(rd * f, 1.2)) / np.tan(f) / np.maximum(r, 1e-6) * r, 0.0)
            rs = np.clip(rs / np.maximum(r, 1e-6), 0.2, 4.0)
            del r
            map_x, map_y = _radial_remap_map(h, w, nx, ny, cx, cy, half, rs.astype(np.float32))
        elif auto != "off" and profile is not None:
            # Calibrated PTLens distortion model: r_src = r * (a*r^3 + b*r^2 + c*r + d)
            r = np.sqrt(r2) + np.float32(1e-6)
            mult = 1.0 if auto == "on" else 0.6
            pa = profile.a * mult
            pb = profile.b * mult + manual_k
            pc = profile.c * mult
            pd = 1.0 - pa - pb - pc
            scale = r2 * r
            scale *= np.float32(pa)
            scale += r2 * np.float32(pb)
            scale += r * np.float32(pc)
            scale += np.float32(pd)
            # Prevent black corners on strong pincushion correction
            r_corner = float(math.hypot(w / max(w, h), h / max(w, h)))
            edge_scale = pa * (r_corner ** 3) + pb * (r_corner ** 2) + pc * r_corner + pd
            if edge_scale > 1.0:
                scale /= np.float32(edge_scale)
            del r
            map_x, map_y = _radial_remap_map(h, w, nx, ny, cx, cy, half, scale.astype(np.float32))
        else:
            k = manual_k + (_auto_distortion_k(auto, ctx) if auto != "off" else 0.0)
            scale = 1.0 + k * r2 + 0.35 * k * r2 * r2
            if k > 0.0:
                # Auto-zoom slightly during pincushion correction so corners stay inside valid image data
                r2_corner = float((w / max(w, h)) ** 2 + (h / max(w, h)) ** 2)
                edge_scale = 1.0 + k * r2_corner + 0.35 * k * r2_corner * r2_corner
                scale = scale / max(edge_scale, 1.0)
            map_x, map_y = _radial_remap_map(h, w, nx, ny, cx, cy, half, scale.astype(np.float32))
        del r2
        out = cv2.remap(out, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        del map_x, map_y
        out = np.clip(out, 0.0, 1.0)
    if abs(lat) > 1e-4:
        nx, ny, cx, cy, half = _radial_axes(h, w)
        strength = lat / 100.0
        if profile is not None and (abs(profile.tca_r - 1.0) > 1e-6 or abs(profile.tca_b - 1.0) > 1e-6):
            sr = 1.0 + (profile.tca_r - 1.0) * strength * 2.0
            sb = 1.0 + (profile.tca_b - 1.0) * strength * 2.0
            chans = []
            for i, sc_c in enumerate((sr, 1.0, sb)):
                if abs(sc_c - 1.0) < 1e-6:
                    chans.append(out[..., i]); continue
                mx = np.empty((h, w), dtype=np.float32)
                mx[:] = (cx + nx * np.float32(sc_c * half)).astype(np.float32)
                my = np.empty((h, w), dtype=np.float32)
                my[:] = (cy + ny * np.float32(sc_c * half)).astype(np.float32)[:, None]
                chans.append(cv2.remap(out[..., i], mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
                del mx, my
            out = np.clip(np.stack(chans, axis=-1), 0.0, 1.0)
        else:
            k = strength * 0.0025
            r = np.sqrt((ny * ny)[:, None] + (nx * nx)[None, :]) + np.float32(1e-6)
            chans = []
            for i, sgn in enumerate((1.0, 0.0, -1.0)):
                if sgn == 0.0:
                    chans.append(out[..., i]); continue
                sc = np.float32(1.0) + np.float32(k * sgn) * r
                map_x, map_y = _radial_remap_map(h, w, nx, ny, cx, cy, half, sc)
                chans.append(cv2.remap(out[..., i], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
                del map_x, map_y
            del r
            out = np.clip(np.stack(chans, axis=-1), 0.0, 1.0)
    if abs(vig) > 1e-4:
        cx_v, cy_v = max((w - 1) / 2.0, 1.0), max((h - 1) / 2.0, 1.0)
        xr = ((np.arange(w, dtype=np.float32) - cx_v) / cx_v) ** 2
        yr = ((np.arange(h, dtype=np.float32) - cy_v) / cy_v) ** 2
        use_profile_vig = profile is not None and abs(profile.vig_k1) > 1e-4 and vig > 0.0
        frac = np.float32(vig / 100.0)
        vig_out = np.empty_like(out)
        for sl in _row_blocks(out):
            ys, ye = sl[0].start, sl[0].stop
            r2 = (yr[ys:ye, None] + xr[None, :]) * np.float32(0.5)
            if use_profile_vig:
                falloff = np.float32(1.0) + (np.float32(profile.vig_k1) * r2
                                             + np.float32(profile.vig_k2) * r2 * r2) * frac * np.float32(1.4)
                np.clip(falloff, np.float32(0.35), np.float32(1.5), out=falloff)
                np.divide(np.float32(1.0), falloff, out=falloff)
                gain = falloff
            else:
                gain = np.float32(1.0) + frac * np.float32(0.65) * r2
            o = vig_out[sl]
            s = out[sl]
            for c in range(3):
                np.multiply(s[..., c], gain, out=o[..., c])
            np.clip(o, np.float32(0.0), np.float32(1.0), out=o)
        out = vig_out
    if abs(pf) > 1e-4 or abs(ax) > 1e-4:
        hsv = rgb_to_hsv(out)
        h_, s_, v_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        purple = np.exp(-(((h_ - 290.0 + 180.0) % 360.0 - 180.0) / 28.0) ** 2)
        green = np.exp(-(((h_ - 120.0 + 180.0) % 360.0 - 180.0) / 25.0) ** 2)
        if abs(pf) > 1e-4:
            m = purple * np.clip((v_ - 0.55) / 0.3, 0.0, 1.0) * np.clip(s_ / 0.25, 0, 1)
            hsv[..., 1] = np.clip(s_ * (1.0 - 0.85 * (pf / 100.0) * m), 0, 1)
            out = np.clip(hsv_to_rgb(hsv), 0, 1)
            hsv = rgb_to_hsv(out)
        if abs(ax) > 1e-4:
            # axial CA shows as purple/green fringes anywhere; desaturate chroma noise of those hues
            edge = np.abs(luma(out) - blur(luma(out), 1.5))
            em = np.clip(edge * 14.0, 0.0, 1.0)
            m = (purple + green) * em * (ax / 100.0)
            hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 - 0.7 * m), 0.0, 1.0)
            out = np.clip(hsv_to_rgb(hsv), 0.0, 1.0)
    if abs(diff) > 1e-4:
        ap = ctx.get("aperture")
        ap_scale = max(0.85, min(2.0, float(ap) / 11.0)) if isinstance(ap, (int, float)) and not isinstance(ap, bool) and math.isfinite(float(ap)) and ap >= 9.0 else 1.0
        radius_scale = _safe_float(ctx.get("radius_scale", 1.0), 1.0)
        if radius_scale <= 0.0:
            radius_scale = 1.0
        out = luma_usm(out, diff / 100.0 * 0.9, ap_scale * radius_scale, 0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Geometry: rotation, straighten, perspective, crop
# ---------------------------------------------------------------------------

def _crop_after_rotation(geom: dict, w: int, h: int):
    if not isinstance(geom, dict):
        return 0, 0, w, h
    crop = geom.get("crop")
    if not isinstance(crop, (list, tuple)) or len(crop) != 4:
        return 0, 0, w, h
    vals = [_safe_float(v, float("nan")) for v in crop]
    if not all(math.isfinite(v) for v in vals):
        return 0, 0, w, h
    x, y, cw, ch = vals
    x0 = int(round(x * w)); y0 = int(round(y * h))
    x1 = int(round((x + cw) * w)); y1 = int(round((y + ch) * h))
    x0 = max(0, min(max(0, w - 2), x0)); y0 = max(0, min(max(0, h - 2), y0))
    x1 = max(x0 + 2, min(w, x1)); y1 = max(y0 + 2, min(h, y1))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def _largest_inscribed_scale(H: np.ndarray, w: float, h: float) -> float:
    """Largest centered aspect-preserving box scale s in (0, 1] inside H([0..w]x[0..h])."""
    corners = np.array([[[0.0, 0.0]], [[w, 0.0]], [[w, h]], [[0.0, h]]], dtype=np.float64)
    quad = cv2.perspectiveTransform(corners, H.astype(np.float64)).reshape(4, 2)
    cx, cy = w / 2.0, h / 2.0

    def inside_quad(px: float, py: float) -> bool:
        signs = []
        for i in range(4):
            ax, ay = quad[i]
            bx, by = quad[(i + 1) % 4]
            signs.append((bx - ax) * (py - ay) - (by - ay) * (px - ax))
        return all(v >= -1e-6 for v in signs) or all(v <= 1e-6 for v in signs)

    def box_fits(s: float) -> bool:
        hw, hh = (w * s) / 2.0, (h * s) / 2.0
        return (inside_quad(cx - hw, cy - hh) and inside_quad(cx + hw, cy - hh)
                and inside_quad(cx + hw, cy + hh) and inside_quad(cx - hw, cy + hh))

    if box_fits(1.0):
        return 1.0
    lo, hi = 1e-4, 1.0
    if not box_fits(lo):
        # No centered aspect-preserving box fits inside the valid quad.
        return 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if box_fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def apply_geometry(img: np.ndarray, geom: dict, ctx: dict) -> np.ndarray:
    if not isinstance(geom, dict):
        return img
    out = img
    try:
        rot = int(geom.get("rotation", 0)) % 360
    except (TypeError, ValueError, OverflowError):
        rot = 0
    if rot:
        # rotation is clockwise degrees (90 = 90 CW -> np.rot90 k=3; 270 = 90 CCW -> k=1)
        k = {90: 3, 180: 2, 270: 1}.get(rot, 0)
        if k:
            out = np.ascontiguousarray(np.rot90(out, k))
    if geom.get("flip_h"):
        out = np.ascontiguousarray(out[:, ::-1])
    if geom.get("flip_v"):
        out = np.ascontiguousarray(out[::-1, :])
    angle = max(-180.0, min(180.0, _safe_float(geom.get("straighten", 0.0), 0.0)))
    ph = max(-100.0, min(100.0, _safe_float(geom.get("perspective_h", 0.0), 0.0)))
    pv = max(-100.0, min(100.0, _safe_float(geom.get("perspective_v", 0.0), 0.0)))
    include_no_data = bool(geom.get("include_no_data", False))
    h, w = out.shape[:2]
    if abs(angle) > 1e-4 or abs(ph) > 1e-4 or abs(pv) > 1e-4:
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
        # True 2D keystone corrections:
        # perspective_v (vertical keystone): tilts top edge horizontally vs bottom edge
        if abs(pv) > 1e-4:
            dv = (pv / 100.0) * w * 0.22
            src[0, 0] += dv; src[1, 0] -= dv; src[3, 0] -= dv; src[2, 0] += dv
        # perspective_h (horizontal keystone): tilts left edge vertically vs right edge
        if abs(ph) > 1e-4:
            dh = (ph / 100.0) * h * 0.22
            src[0, 1] += dh; src[3, 1] -= dh; src[1, 1] -= dh; src[2, 1] += dh
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        if not include_no_data:
            # Zoom into the largest valid inscribed rectangle so there are zero
            # empty corners and zero mirrored artefacts; use BORDER_REPLICATE so
            # cubic filter taps right on the edge never ring against black.
            scale = _largest_inscribed_scale(H, float(w), float(h))
            if scale <= 1e-6:
                # Degenerate geometry: show honest no-data corners instead of a
                # frame filled with replicated edge pixels.
                out = cv2.warpPerspective(out, H, (w, h), flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
            else:
                if scale < 0.9999:
                    inv_s = 1.0 / scale
                    S = np.array([[inv_s, 0.0, cx * (1.0 - inv_s)],
                                  [0.0, inv_s, cy * (1.0 - inv_s)],
                                  [0.0, 0.0, 1.0]], dtype=np.float64)
                    H = S @ H
                out = cv2.warpPerspective(out, H, (w, h), flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_REPLICATE)
        else:
            out = cv2.warpPerspective(out, H, (w, h), flags=cv2.INTER_CUBIC,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
        out = np.clip(out, 0.0, 1.0)
    x0, y0, cw, ch = _crop_after_rotation(geom, out.shape[1], out.shape[0])
    if (x0, y0, cw, ch) != (0, 0, out.shape[1], out.shape[0]):
        out = out[y0:y0 + ch, x0:x0 + cw]
    return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Retouch: spots, colour control points, red-eye, dust-off
# ---------------------------------------------------------------------------

def _heal_masked_roi(roi: np.ndarray, mask: np.ndarray, r: float) -> np.ndarray:
    """Frequency-split texture-preserving healing for spots and freehand retouch strokes.

    1. Telea inpainting reconstructs smooth low-frequency colour/luminance seamlessly.
    2. A best-matching nearby clean texture donor (chosen around the perimeter strictly
       outside the mask) grafts natural micro-texture/grain back into the healed area
       so skin, grass, fabric, and film grain don't turn into blurry smudges.
    """
    rh, rw = roi.shape[:2]
    u8 = np.ascontiguousarray(np.clip(roi * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., ::-1])
    inp_r = max(3, min(18, int(round(r * 0.30))))
    inp = cv2.inpaint(u8, mask, inp_r, cv2.INPAINT_TELEA)
    base_rgb = inp[..., ::-1].astype(np.float32) / 255.0

    # Extract high-frequency micro-texture from the cleanest nearby perimeter patch
    tex_sigma = max(1.5, min(6.0, r * 0.35))
    roi_smooth = cv2.GaussianBlur(roi, (0, 0), tex_sigma, borderType=cv2.BORDER_REFLECT)
    roi_hf = roi - roi_smooth

    mask_bool = mask > 0
    k_ring = max(3, int(round(r * 0.6)) | 1)
    ring = (cv2.dilate(mask, np.ones((k_ring, k_ring), np.uint8), iterations=1) > 0) & (~mask_bool)
    if ring.any():
        ring_mean = roi[ring].mean(axis=0)
        # Search compass shifts cleanly outside the 2*r stroke/spot width
        best_score = 1e9
        best_hf = None
        ys, xs = np.nonzero(mask_bool)
        for mult in (2.35, 3.1):
            shift_d = max(5, int(round(r * mult)))
            for dy_s, dx_s in ((0, shift_d), (0, -shift_d), (shift_d, 0), (-shift_d, 0),
                               (shift_d, shift_d), (-shift_d, shift_d), (shift_d, -shift_d), (-shift_d, -shift_d)):
                sy = np.clip(ys + dy_s, 0, rh - 1)
                sx = np.clip(xs + dx_s, 0, rw - 1)
                # Reject offsets that overlap heavily with the damaged mask itself
                if float(mask_bool[sy, sx].mean()) > 0.20:
                    continue
                donor_pix = roi[sy, sx]
                # Prefer donor with close colour/luma and natural texture (not a hard edge)
                col_err = float(np.abs(donor_pix.mean(axis=0) - ring_mean).mean())
                hf_patch = roi_hf[sy, sx]
                edge_pen = float(np.percentile(np.abs(hf_patch), 95))
                score = col_err + 0.35 * edge_pen
                if score < best_score:
                    best_score = score
                    best_hf = hf_patch
            if best_hf is not None:
                break
        if best_hf is not None and best_score < 0.28:
            # Blend natural donor micro-texture onto Telea base (clamped to avoid artifacts)
            hf_img = np.zeros_like(base_rgb)
            hf_img[ys, xs] = np.clip(best_hf, -0.14, 0.14) * 0.78
            base_rgb = np.clip(base_rgb + hf_img, 0.0, 1.0)

    feather = max(1.0, min(3.5, r * 0.14))
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), feather)[..., None]
    return np.clip(roi * (1.0 - soft) + base_rgb * soft, 0.0, 1.0)


def apply_spots(img: np.ndarray, spots: list) -> np.ndarray:
    """Remove dust spots and freehand retouch strokes with texture-preserving healing.

    Entries in `spots`:
      - Single spot: {"x", "y", "r", "enabled": True}
      - Freehand stroke: {"x", "y", "r", "points": [[x0, y0], [x1, y1], ...], "enabled": True}
    """
    if not spots:
        return img
    active = [sp for sp in spots if isinstance(sp, dict) and sp.get("enabled", True)]
    if not active:
        return img
    h, w = img.shape[:2]
    out = img.astype(np.float32).copy()
    for sp in active:
        long_side = max(w, h)
        r_raw = _safe_float(sp.get("r", 0.02), -1.0)
        if r_raw <= 0.0:
            continue
        r = max(2.0, min(r_raw * long_side, float(long_side)))
        ri = int(round(min(r, 100000.0)))
        pad = max(20, min(int(round(r * 3.4)), long_side))
        pts = sp.get("points")
        px_pts = []
        if isinstance(pts, list):
            for p in pts:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    try:
                        px, py = float(p[0]), float(p[1])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(px) and math.isfinite(py):
                        px_pts.append((int(round(px * w)), int(round(py * h))))
        if len(px_pts) >= 2:
            xs = [p[0] for p in px_pts]
            ys = [p[1] for p in px_pts]
            x0, x1 = max(0, min(xs) - ri - pad), min(w, max(xs) + ri + pad + 1)
            y0, y1 = max(0, min(ys) - ri - pad), min(h, max(ys) + ri + pad + 1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            roi = out[y0:y1, x0:x1]
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            rel = np.array([[px - x0, py - y0] for px, py in px_pts], dtype=np.int32)
            cv2.polylines(mask, [rel], False, 255, thickness=max(2, ri * 2), lineType=cv2.LINE_AA)
            cv2.circle(mask, tuple(rel[0]), ri, 255, -1)
            cv2.circle(mask, tuple(rel[-1]), ri, 255, -1)
            mask = (mask > 127).astype(np.uint8) * 255
        else:
            sx = _safe_float(sp.get("x"), float("nan"))
            sy = _safe_float(sp.get("y"), float("nan"))
            if not (math.isfinite(sx) and math.isfinite(sy)):
                continue
            cx, cy = sx * w, sy * h
            x0, x1 = max(0, int(cx) - ri - pad), min(w, int(cx) + ri + pad + 1)
            y0, y1 = max(0, int(cy) - ri - pad), min(h, int(cy) + ri + pad + 1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            roi = out[y0:y1, x0:x1]
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.circle(mask, (int(round(cx)) - x0, int(round(cy)) - y0), ri, 255, -1)
        if not mask.any():
            continue
        out[y0:y1, x0:x1] = _heal_masked_roi(roi, mask, r)
    return out.astype(np.float32)


def control_point_mask_roi(img: np.ndarray, p: dict):
    """Return (y0, y1, x0, x1, mask_2d_float32) for one local control point, or None."""
    if not isinstance(p, dict):
        return None
    h, w = img.shape[:2]
    px = _safe_float(p.get("x", 0.5), float("nan"))
    py = _safe_float(p.get("y", 0.5), float("nan"))
    pr = _safe_float(p.get("r", 0.15), -1.0)
    if not (math.isfinite(px) and math.isfinite(py)) or pr <= 0.0:
        return None
    cx, cy = px * w, py * h
    radius = max(0.02, min(pr, 2.0)) * max(w, h)
    x0, x1 = max(0, int(cx - radius * 1.05)), min(w, int(cx + radius * 1.05) + 1)
    y0, y1 = max(0, int(cy - radius * 1.05)), min(h, int(cy + radius * 1.05) + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    spatial = np.clip(1.0 - d ** 2, 0.0, 1.0) ** 1.5
    roi = img[y0:y1, x0:x1]
    sample = p.get("sample")
    if sample is not None:
        try:
            sample_arr = np.asarray(sample, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            sample_arr = np.array([], dtype=np.float32)
        if sample_arr.size != 3 or not np.isfinite(sample_arr).all():
            sample = None
    if sample is None:
        ix, iy = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
        sample = np.clip(img[max(0, iy - 2):iy + 3, max(0, ix - 2):ix + 3].reshape(-1, 3).mean(axis=0), 0, 1)
    sample = np.asarray(sample, dtype=np.float32).reshape(-1)
    diff = roi - sample[None, None, :]
    dist = np.sqrt((diff[..., 0] * 0.5) ** 2 + (diff[..., 1] * 0.8) ** 2 + (diff[..., 2] * 0.5) ** 2)
    tol = _safe_float(p.get("tolerance", 0.35), 0.35)
    colour_gate = np.clip(1.0 - (dist / max(tol, 0.05)) ** 2, 0.0, 1.0)
    if p.get("colour_gate", True):
        mask = spatial * (0.25 + 0.75 * colour_gate)
    else:
        mask = spatial
    return y0, y1, x0, x1, np.clip(mask, 0.0, 1.0).astype(np.float32)


def control_point_full_mask(img: np.ndarray, p: dict) -> np.ndarray:
    """Return full-frame HxW float32 control-point mask (0..1) for 'Show Affected Area'."""
    h, w = img.shape[:2]
    full = np.zeros((h, w), dtype=np.float32)
    res = control_point_mask_roi(img, p)
    if res is not None:
        y0, y1, x0, x1, mask = res
        full[y0:y1, x0:x1] = mask
    return full


def apply_control_points(img: np.ndarray, points: list) -> np.ndarray:
    """Local colour control-point adjustments.

    Each point: {x, y, r (radius normalised to long edge), brightness (-100..100),
    contrast, saturation, hue, warmth, sample: [r,g,b] (optional), enabled}.
    The mask is the product of a radial falloff and a colour-similarity gate to
    the sampled colour at the point.
    """
    if not points:
        return img
    out = img.astype(np.float32).copy()
    for p in points:
        if not isinstance(p, dict) or not p.get("enabled", True):
            continue
        res = control_point_mask_roi(out, p)
        if res is None:
            continue
        y0, y1, x0, x1, mask = res
        roi = out[y0:y1, x0:x1]
        adj = roi.copy()
        br = max(-1.0, min(1.0, _safe_float(p.get("brightness", 0.0)) / 100.0))
        co = max(-1.0, min(1.0, _safe_float(p.get("contrast", 0.0)) / 100.0))
        sa = max(-1.0, min(1.0, _safe_float(p.get("saturation", 0.0)) / 100.0))
        hu = max(-180.0, min(180.0, _safe_float(p.get("hue", 0.0))))
        wa = max(-1.0, min(1.0, _safe_float(p.get("warmth", 0.0)) / 100.0))
        if abs(br) > 1e-4:
            adj = np.clip(adj + br * 0.35 * (0.25 + 0.75 * (1.0 - luma(adj))[..., None]), 0.0, 1.0)
            if br > 0:
                adj = np.clip(adj + br * 0.12 * (1.0 - adj), 0.0, 1.0)
        if abs(co) > 1e-4:
            l = luma(adj)[..., None]
            adj = np.clip(l + (adj - l) * (1.0 + co * 0.6) + co * 0.25 * (adj - 0.5), 0.0, 1.0)
        if abs(sa) > 1e-4:
            l = luma(adj)[..., None]
            adj = np.clip(l + (adj - l) * (1.0 + sa), 0.0, 1.0)
        if abs(hu) > 1e-4:
            hsv = rgb_to_hsv(adj)
            hsv[..., 0] = (hsv[..., 0] + hu * 0.5) % 360.0
            adj = np.clip(hsv_to_rgb(hsv), 0.0, 1.0)
        if abs(wa) > 1e-4:
            adj = np.clip(adj * np.array([1.0 + 0.12 * wa, 1.0, 1.0 - 0.12 * wa], dtype=np.float32), 0.0, 1.0)
        out[y0:y1, x0:x1] = roi * (1.0 - mask[..., None]) + adj * mask[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _detect_auto_red_eyes(img: np.ndarray) -> list[dict]:
    """Context-aware automatic red-eye pupil detector.

    Filters candidate red blobs by compactness/circularity AND checks the
    surrounding eye/face annulus for skin-tone or dark-iris/lash context so
    isolated red background LEDs/berries do not falsely trigger.
    """
    hh, ww = img.shape[:2]
    hsv = rgb_to_hsv(img)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red_excess = img[..., 0] - 0.5 * (img[..., 1] + img[..., 2])
    red = ((h < 16.0) | (h > 344.0)) & (s > 0.42) & (v > 0.16) & (red_excess > 0.14)
    if not red.any():
        return []
    num, _labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), 8)
    if num <= 1:
        return []

    # Precompute YCrCb skin probability map + luminance for surrounding eye/face context check
    ycc = cv2.cvtColor(np.ascontiguousarray(np.clip(img, 0, 1), dtype=np.float32), cv2.COLOR_RGB2YCrCb)
    skin_mask = ((ycc[..., 1] > 0.505) & (ycc[..., 1] < 0.66)
                 & (ycc[..., 2] > 0.39) & (ycc[..., 2] < 0.54)
                 & (ycc[..., 0] > 0.16))
    lum = ycc[..., 0]
    found: list[dict] = []
    long_side = max(ww, hh)
    for i in range(1, num):
        x, y, w_, h_, area = stats[i]
        if area < 9 or area > (ww * hh) * 0.015:
            continue
        if w_ > ww * 0.18 or h_ > hh * 0.18:
            continue
        aspect = w_ / max(1.0, float(h_))
        if not (0.55 <= aspect <= 1.85):
            continue
        # Circularity / fill check: pupils are compact blobs, not thin streaks
        r_eq = 0.5 * max(w_, h_)
        fill = float(area) / max(1.0, math.pi * r_eq * r_eq)
        if fill < 0.35:
            continue
        cx, cy = x + w_ * 0.5, y + h_ * 0.5
        # Inspect surrounding annulus (1.4r..4.2r) for skin-tone face OR dark iris/eyelash ring
        r_out = max(6, int(round(r_eq * 4.2)))
        ax0, ax1 = max(0, int(cx) - r_out), min(ww, int(cx) + r_out + 1)
        ay0, ay1 = max(0, int(cy) - r_out), min(hh, int(cy) + r_out + 1)
        yy, xx = np.mgrid[ay0:ay1, ax0:ax1].astype(np.float32)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ann = (dist >= r_eq * 1.35) & (dist <= r_eq * 4.2)
        if ann.any():
            skin_frac = float(skin_mask[ay0:ay1, ax0:ax1][ann].mean())
            inner_ann = (dist >= r_eq * 1.15) & (dist <= r_eq * 2.2)
            # Eye context: requires surrounding face skin tone OR a neutral-dark iris + bright sclera/skin ring
            inner_lum = lum[ay0:ay1, ax0:ax1][inner_ann] if inner_ann.any() else np.empty(0, dtype=np.float32)
            inner_sat = s[ay0:ay1, ax0:ax1][inner_ann] if inner_ann.any() else np.empty(0, dtype=np.float32)
            dark_neutral_iris = float(((inner_lum < 0.24) & (inner_sat < 0.35)).mean()) if inner_lum.size else 0.0
            outer_bright = float(((lum[ay0:ay1, ax0:ax1][ann] > 0.55) & (s[ay0:ay1, ax0:ax1][ann] < 0.35)).mean())
            has_eye_context = (skin_frac >= 0.12) or (dark_neutral_iris >= 0.25 and (skin_frac >= 0.05 or outer_bright >= 0.15))
            if not has_eye_context:
                continue
        found.append({
            "x": cx / ww,
            "y": cy / hh,
            "r": max(0.008, max(w_, h_) / long_side * 0.80),
        })
    return found


def apply_red_eye(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Remove red-eye pupils (Auto + Manual coexist) while preserving bright specular catchlights."""
    if not isinstance(cfg, dict):
        return img
    regions: list[dict] = []
    for mr in (cfg.get("regions") or []):
        if not isinstance(mr, dict):
            continue
        rx = _safe_float(mr.get("x"), float("nan"))
        ry = _safe_float(mr.get("y"), float("nan"))
        rr = _safe_float(mr.get("r", 0.02), -1.0)
        if math.isfinite(rx) and math.isfinite(ry) and rr > 0.0:
            regions.append({"x": rx, "y": ry, "r": min(rr, 0.5)})
    if cfg.get("auto"):
        auto_regs = _detect_auto_red_eyes(img)
        for ar in auto_regs:
            # Merge auto candidates that do not overlap an existing manual pick
            overlaps = any(
                math.hypot(ar["x"] - mr["x"], ar["y"] - mr["y"])
                < max(ar["r"], mr["r"]) * 1.2
                for mr in regions
            )
            if not overlaps:
                regions.append(ar)
    if not regions:
        return img
    out = img.astype(np.float32).copy()
    hh, ww = img.shape[:2]
    for reg in regions:
        cx, cy = reg["x"] * ww, reg["y"] * hh
        r = max(3.0, reg["r"] * max(ww, hh))
        x0, x1 = max(0, int(cx - r * 1.5)), min(ww, int(cx + r * 1.5) + 1)
        y0, y1 = max(0, int(cy - r * 1.5)), min(hh, int(cy + r * 1.5) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
        spatial = np.clip(1.0 - d ** 2, 0.0, 1.0)
        roi = out[y0:y1, x0:x1]
        hsv = rgb_to_hsv(np.clip(roi, 0, 1))
        h_, s_, v_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        red_ex = roi[..., 0] - 0.5 * (roi[..., 1] + roi[..., 2])
        red = (((h_ < 22.0) | (h_ > 338.0)) & (s_ > 0.24) & (red_ex > 0.06)).astype(np.float32)
        # Preserve tiny bright white specular catchlights inside the pupil so eyes stay alive!
        catchlight = ((v_ > 0.86) & (s_ < 0.24)).astype(np.float32)
        red = np.clip(cv2.GaussianBlur(red, (0, 0), 1.3) * (1.0 - catchlight), 0.0, 1.0)
        mask = np.clip(spatial * red, 0.0, 1.0)
        # Natural deep neutral pupil (scaled from green/blue channels rather than glowing red channel)
        pupil_l = np.clip((0.55 * roi[..., 1] + 0.45 * roi[..., 2]) * 0.48, 0.0, 0.35)
        fixed = np.repeat(pupil_l[..., None], 3, axis=2)
        out[y0:y1, x0:x1] = roi * (1.0 - mask[..., None]) + fixed * mask[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_dust_off(img: np.ndarray, dust: dict, ctx: dict) -> np.ndarray:
    """Reference-based sensor dust removal.  `dust` = {ref: path, intensity: 0..100}.

    Detects localized dark dust spots in the uniform white/sky Dust Off reference
    frame relative to its local smoothed background, then inpaints those exact
    sensor coordinates on the target image (avoiding false positives from scene content).
    """
    if not isinstance(dust, dict) or not dust.get("ref"):
        return img
    if not isinstance(ctx, dict):
        return img
    ref = ctx.get("dust_ref")
    if ref is None:
        return img
    if ref.shape[:2] != img.shape[:2]:
        ref = cv2.resize(ref, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    ref_l = luma(np.clip(ref, 0.0, 1.0))
    sigma = max(8.0, min(img.shape[:2]) / 35.0)
    local_bg = blur(ref_l, sigma)
    # Dust specks on sensor cast small localized dark shadows on the reference frame
    dark_drop = local_bg - ref_l
    intensity = max(0.0, min(100.0, _safe_float(dust.get("intensity", 50.0), 50.0)))
    thr = max(0.015, 0.14 - intensity / 100.0 * 0.115)
    mask = (blur(dark_drop, 0.8) > thr).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    # Guard against huge masks if the user accidentally picked a busy non-reference photo
    if mask.sum() == 0 or (mask > 0).mean() > 0.12:
        return img
    u8 = np.ascontiguousarray(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., ::-1])
    inp = cv2.inpaint(u8, mask, 3, cv2.INPAINT_TELEA)
    rgb = inp[..., ::-1].astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.0)[..., None]
    return np.clip(img * (1 - soft) + rgb * soft, 0, 1).astype(np.float32)


# ---------------------------------------------------------------------------
# Portrait enhancements
# ---------------------------------------------------------------------------

def apply_skin_softening(img: np.ndarray, level: str, ctx: dict) -> np.ndarray:
    if not isinstance(ctx, dict):
        ctx = {}
    if level == "natural":
        cam = str(ctx.get("skin_softening_camera") or "").strip().lower()
        # Camera skin-softening metadata is not parsed yet; use the standard
        # middle level so "Original Value" is not a silent no-op.
        level = cam if cam in ("weak", "standard", "strong") else "standard"
    if not isinstance(level, str):
        return img
    strength = {"off": 0.0, "weak": 0.30, "standard": 0.52, "strong": 0.74}.get(level, 0.0)
    if strength <= 1e-4:
        return img
    ycc = cv2.cvtColor(np.ascontiguousarray(np.clip(img, 0, 1), dtype=np.float32), cv2.COLOR_RGB2YCrCb)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    # skin chroma range (Cr 0.53..0.63, Cb 0.42..0.52 in normalised YCrCb)
    skin = (smoothstep(0.50, 0.535, cr) * (1 - smoothstep(0.63, 0.67, cr))
            * smoothstep(0.38, 0.42, cb) * (1 - smoothstep(0.52, 0.56, cb))
            * smoothstep(0.15, 0.35, y))
    skin = cv2.GaussianBlur(skin.astype(np.float32), (0, 0), max(2.0, min(img.shape[:2]) / 150.0))
    # Edge-detail protection keeps eyes, eyelashes, eyebrows & lip edges razor-sharp
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge_protect = 1.0 - smoothstep(0.08, 0.28, grad)
    sigma = max(2.5, min(img.shape[:2]) / 140.0)
    smooth = cv2.bilateralFilter(np.ascontiguousarray(img, dtype=np.float32), 7,
                                 sigmaColor=0.06, sigmaSpace=sigma * 2)
    smooth = blur(smooth, sigma * 0.75)
    m = np.clip(skin * edge_protect * strength, 0.0, 1.0)[..., None]
    out = img * (1 - m) + smooth * m
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_portrait_balance(img: np.ndarray, balance: dict) -> np.ndarray:
    if not isinstance(balance, dict):
        return img
    b = max(-100.0, min(100.0, _safe_float(balance.get("brightness", 0.0), 0.0)))
    hshift = max(-100.0, min(100.0, _safe_float(balance.get("hue", 0.0), 0.0)))
    if abs(b) < 1e-4 and abs(hshift) < 1e-4:
        return img
    ycc = cv2.cvtColor(np.ascontiguousarray(np.clip(img, 0, 1), dtype=np.float32), cv2.COLOR_RGB2YCrCb)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    skin = (smoothstep(0.50, 0.535, cr) * (1 - smoothstep(0.63, 0.67, cr))
            * smoothstep(0.38, 0.42, cb) * (1 - smoothstep(0.52, 0.56, cb)))
    skin = cv2.GaussianBlur(skin.astype(np.float32), (0, 0), 3.0)
    if abs(b) > 1e-4:
        y = y + (b / 100.0) * 0.12 * skin
    if abs(hshift) > 1e-4:
        # shift hue by moving Cr/Cb around the chroma origin slightly
        ang = math.radians(hshift * 0.5)
        ca, sa = math.cos(ang), math.sin(ang)
        cr2 = 0.5 + (cr - 0.5) * ca - (cb - 0.5) * sa
        cb2 = 0.5 + (cr - 0.5) * sa + (cb - 0.5) * ca
        cr = cr + (cr2 - cr) * skin
        cb = cb + (cb2 - cb) * skin
    ycc[..., 0] = np.clip(y, 0, 1)
    ycc[..., 1] = np.clip(cr, 0, 1)
    ycc[..., 2] = np.clip(cb, 0, 1)
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0).astype(np.float32)
