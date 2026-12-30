"""Offline Smart Auto-Edit engine: analyzes image tone, color cast, focus,
noise, and scene structure (including trading cards / documents / text) to
propose and synthesize clean, non-destructive Darkframe adjustments.

100% local & deterministic (NumPy + OpenCV only; zero network calls).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..model import adjustments as A
from . import ops

AUTO_MODES: list[tuple[str, str]] = [
    ("auto", "Auto Detect"),
    ("general", "General Photo (Balanced)"),
    ("card_document", "Card / Document / Text"),
    ("portrait", "Portrait / People"),
    ("landscape", "Landscape / Outdoor / Nature"),
    ("outdoor_urban", "Outdoor / Urban"),
    ("low_light", "Low Light / Night"),
    ("macro_product", "Macro / Product / Hardware"),
]

MODE_LABELS: dict[str, str] = dict(AUTO_MODES)

#: Default Auto-Edit strength: a natural starting point that leaves headroom for
#: a stronger look. 100% applies the full recipe; most photos look best at 60%.
DEFAULT_STRENGTH: float = 60.0


@dataclass
class ImageAnalysis:
    mean_luma: float
    median_luma: float
    p01: float
    p05: float
    p25: float
    p75: float
    p95: float
    p99: float
    clip_hi: float          # fraction > 0.985
    clip_lo: float          # fraction < 0.02
    dynamic_span: float     # p99 - p01
    backlit_score: float    # simultaneous shadows + bright highlights
    wb_rb_log2: float       # >0 warm (R>B), <0 cool (B>R)
    wb_gm_log2: float       # >0 green cast, <0 magenta cast
    wb_confidence: float    # 0..1
    mean_sat: float
    p90_sat: float
    sharpness_score: float  # 0..100 (noise-compensated)
    focus_label: str        # "Sharp" | "Slightly Soft" | "Soft"
    noise_score: float      # 0..100 (Immerkaer MAD + ISO)
    noise_label: str        # "Low" | "Moderate" | "High"
    skin_fraction: float
    sky_fraction: float
    foliage_fraction: float
    dof_ratio: float        # center sharpness / border sharpness
    card_rect_found: bool
    card_area_frac: float
    text_density: float     # 0..1 localized high-contrast stroke density
    tilt_deg: float         # detected subtle tilt in [-8, +8] degrees
    detected_scene: str     # key from AUTO_MODES (never "auto")
    iso: int | None = None
    keystone_h: float = 0.0
    keystone_v: float = 0.0
    card_crop: tuple[float, float, float, float] | None = None
    hardware_detected: bool = False
    card_quad: tuple[tuple[float, float], ...] | None = None
    sky_soft_fraction: float = 0.0   # open sky incl. pale/hazy blue sky (0..1)
    outdoor_detected: bool = False   # outdoor (landscape / nature / urban) cue
    p002: float = 0.0                # 0.2 % black tail (Auto Levels clipping budget)
    p998: float = 1.0                # 99.8 % white tail (Auto Levels clipping budget)
    p999: float = 1.0                # 99.9 % luma tail (spatial weighting)
    clip_luma: float = 0.0           # fraction of luma >= 0.985 (true blown highlights)
    clip_all: float = 0.0            # fraction of all three channels >= 0.985
    mxp95: float = 1.0               # 95 % max-RGB-channel tail (per-channel headroom)
    mxp99: float = 1.0
    mxp998: float = 1.0
    mxp999: float = 1.0
    center_luma: float = 0.0         # median luma inside the central subject ellipse
    subject_luma: float = 0.0        # median luma of dominant subject ROI (card/skin/centre)
    subject_p95: float = 0.0         # p95 luma inside the subject ROI


@dataclass
class AutoEditProposal:
    detected_scene: str
    used_mode: str
    strength: float
    analysis: ImageAnalysis
    findings: list[str] = field(default_factory=list)
    changes_summary: list[str] = field(default_factory=list)
    adjustments: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        lbl = MODE_LABELS.get(self.used_mode, self.used_mode)
        top = ", ".join(self.changes_summary[:3]) if self.changes_summary else "Balanced"
        return f"{lbl}: {top}"


def _downsample_for_analysis(rgb: np.ndarray, max_side: int = 720) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    # Resize first and clip only the (much smaller) working buffer: clipping a
    # full 24 MP float32 array first doubled peak memory during Auto-Edit.
    src = np.asarray(rgb)
    if src.dtype != np.float32:
        src = src.astype(np.float32)
    if longest > max_side:
        scale = max_side / float(longest)
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        src = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
        src = np.clip(np.nan_to_num(src, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    else:
        src = np.clip(np.nan_to_num(src, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return np.ascontiguousarray(src, dtype=np.float32)


def _detail_density_metrics(gray_u8: np.ndarray) -> tuple[float, float, float, int]:
    """Measure fine-structure density for hardware/electronics vs flat print scenes.

    Returns (edge_density, dense_block_fraction, line_density_per_100kpx, long_lines).
    A circuit board or PC interior is packed with short straight edges and dense
    micro-contrast; a card/slab/document has a calm low-detail background and
    mostly smooth artwork/paper inside its frame.
    """
    h, w = gray_u8.shape[:2]
    blur = cv2.GaussianBlur(gray_u8, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 135)
    edge_density = float((edges > 0).mean())

    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy)
    bs = 16
    hh, ww = (h // bs) * bs, (w // bs) * bs
    if hh >= bs and ww >= bs:
        blocks = gm[:hh, :ww].reshape(hh // bs, bs, ww // bs, bs).mean(axis=(1, 3))
        dense_blocks = float((blocks > 35.0).mean())
    else:
        dense_blocks = 0.0

    min_len = max(20, int(min(h, w) * 0.06))
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180.0, threshold=40,
                            minLineLength=min_len, maxLineGap=6)
    n_lines = 0
    long_lines = 0
    long_thresh = min(h, w) * 0.18
    if lines is not None:
        arr = lines.reshape(-1, 4)
        n_lines = int(len(arr))
        for x1, y1, x2, y2 in arr:
            if math.hypot(float(x2 - x1), float(y2 - y1)) >= long_thresh:
                long_lines += 1
    line_density = float(n_lines) / max(1.0, (h * w) / 1.0e5)
    return edge_density, dense_blocks, line_density, long_lines


def _structure_negatives(gray_u8: np.ndarray) -> tuple[float, float]:
    """Return (flat-block fraction, Sobel-orientation entropy) for hardware gating.

    Electronics scenes have dense oriented edges across the frame; bookshelves,
    blinds and flat artwork have large flat blocks and/or very low orientation
    diversity, which protects the hardware detector from structured non-hardware.
    """
    h, w = gray_u8.shape[:2]
    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy)
    bs = 16
    hh, ww = (h // bs) * bs, (w // bs) * bs
    if hh >= bs and ww >= bs:
        blocks = gm[:hh, :ww].reshape(hh // bs, bs, ww // bs, bs).mean(axis=(1, 3))
        flat_frac = float((blocks < 4.0).mean())
    else:
        flat_frac = 1.0
    a = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    m = gm > 20.0
    if int(m.sum()) < 64:
        return flat_frac, 0.0
    hist, _ = np.histogram(a[m], bins=18, range=(0.0, 180.0), weights=gm[m])
    p = hist.astype(np.float64) / max(float(hist.sum()), 1e-9)
    p = p[p > 0.0]
    orient_entropy = float(-(p * np.log2(p)).sum())
    return flat_frac, orient_entropy


def _hardware_evidence(edge_density: float, dense_blocks: float, line_density: float,
                       long_lines: int, paper_frac: float, sat_frac: float,
                       dark_frac: float, hue_entropy: float,
                       landscape_cue: bool = False) -> float:
    """Score 0..1 for electronics/hardware scene structure (PCBs, PC interiors, GPUs)."""
    # A page/white paper background is flat and bright — do not turn pure documents
    # or bright product-on-white into hardware just because text is dense.
    paper_like = paper_frac >= 0.70
    if paper_like and (hue_entropy < 2.2):
        # Dense printed text on neutral paper (newspapers, book pages, documents)
        # has high edge/line density too; never classify it as electronics.
        return 0.0
    score = 0.0
    # 1) Very dense fine straight-edged structure across the frame (motherboards,
    #    case interiors): edge density ~5x higher than a card/slab photo.
    if edge_density >= 0.060 and line_density >= 40.0 and long_lines >= 4:
        score += 0.60
    # 2) Dense micro-contrast plus many long straight edges (liquid coolers, metal).
    if dense_blocks >= 0.45 and line_density >= 22.0 and long_lines >= 3:
        score += 0.55
    # 3) Smooth dark metal with colourful accents and long hard edges (GPUs).
    if (dense_blocks >= 0.55 and long_lines >= 8
            and (sat_frac >= 0.20 or dark_frac >= 0.12 or hue_entropy >= 4.2)):
        score += 0.50
    if paper_like and edge_density < 0.10:
        score = 0.0
    return float(min(1.0, score))


def _skin_coherence(mask: np.ndarray) -> tuple[float, float, float, float]:
    """Return (largest blob area fraction, aspect, fill, total blobs area fraction)."""
    m = (mask.astype(np.uint8)) * 255
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    best_area = 0
    best_aspect = 9.0
    best_fill = 0.0
    total_blob = 0
    total = max(1, mask.size)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        if area >= max(8, int(total * 0.001)):
            total_blob += area
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area > best_area:
            best_area = area
            best_aspect = max(bw, bh) / max(1, min(bw, bh))
            best_fill = area / max(1, bw * bh)
    return (float(best_area) / total, float(best_aspect),
            float(best_fill), float(total_blob) / total)


def _gray_edge_cast(lin: np.ndarray, valid: np.ndarray) -> tuple[float, float, bool]:
    """First-order Gray-Edge illuminant estimate (van de Weijer et al. 2007).

    Works on linear-light spatial gradients rather than absolute surface colours,
    so large coloured objects (sky, foliage, painted walls) bias it less than
    Grey-World/Shades-of-Gray. Returns (rb_log2, gm_log2, available).
    """
    if lin.ndim != 3 or lin.shape[0] < 4 or lin.shape[1] < 4:
        return 0.0, 0.0, False
    vx = valid[:, 1:] & valid[:, :-1]
    vy = valid[1:, :] & valid[:-1, :]
    dx = np.abs(lin[:, 1:, :] - lin[:, :-1, :])
    dy = np.abs(lin[1:, :, :] - lin[:-1, :, :])
    gx = dx[vx]
    gy = dy[vy]
    if gx.size == 0 or gy.size == 0:
        return 0.0, 0.0, False
    g = np.concatenate([gx.reshape(-1, 3), gy.reshape(-1, 3)], axis=0)
    if len(g) > 200000:
        g = g[:: max(1, len(g) // 200000)]
    g = g[g.max(axis=1) > 0.002]
    if len(g) < 128:
        return 0.0, 0.0, False
    p = 6.0
    m = np.power(np.mean(np.power(g + 1e-8, p), axis=0), 1.0 / p)
    rb = math.log2(float(m[0] + 1e-7) / float(m[2] + 1e-7))
    gm = math.log2(float(m[1] + 1e-7) / math.sqrt(float(m[0] * m[2]) + 1e-14))
    return float(np.clip(rb, -1.5, 1.5)), float(np.clip(gm, -0.8, 0.8)), True


def _estimate_wb_cast(rgb: np.ndarray) -> tuple[float, float, float]:
    """Hybrid color-constancy WB estimator (Shades-of-Gray + neutral patch + Gray-Edge agreement).

    Returns (rb_log2, gm_log2, confidence):
      - rb_log2 > 0 means image is warm (excess R vs B)
      - gm_log2 > 0 means image has a green cast (excess G vs sqrt(R*B))
    """
    lin = np.power(np.clip(rgb, 0.0, 1.0), np.float32(2.2))
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    valid = (mx > 0.04) & (mx < 0.96)
    if int(valid.sum()) < 64:
        return 0.0, 0.0, 0.0

    # 1. Shades of Gray (Minkowski norm p=6) on non-clipped pixels
    vals = lin[valid]
    p = 6.0
    m_norm = np.power(np.mean(np.power(vals, p), axis=0) + 1e-8, 1.0 / p)
    sog_rb = math.log2(float(m_norm[0] + 1e-6) / float(m_norm[2] + 1e-6))
    sog_gm = math.log2(float(m_norm[1] + 1e-6) / math.sqrt(float(m_norm[0] * m_norm[2]) + 1e-12))

    # 2. Neutral mid-to-bright patch check (protects colorful subjects like yellow Pokémon cards!)
    sat = (mx - mn) / np.maximum(mx, 1e-5)
    neutral = valid & (sat < 0.22) & (mx > 0.28)
    n_frac = float(neutral.mean())
    if n_frac >= 0.025:
        n_mean = lin[neutral].mean(axis=0)
        n_rb = math.log2(float(n_mean[0] + 1e-6) / float(n_mean[2] + 1e-6))
        n_gm = math.log2(float(n_mean[1] + 1e-6) / math.sqrt(float(n_mean[0] * n_mean[2]) + 1e-12))
        w_n = min(0.75, 0.45 + n_frac * 1.5)
        rb = w_n * n_rb + (1.0 - w_n) * sog_rb
        gm = w_n * n_gm + (1.0 - w_n) * sog_gm
        conf = min(1.0, 0.55 + n_frac * 2.0)
    else:
        # Highly saturated scene with few neutral pixels -> stay conservative
        rb = sog_rb * 0.55
        gm = sog_gm * 0.55
        conf = 0.45

    # 3. Gray-Edge cross-check / confidence damping: when the gradient-based
    # estimator disagrees (ambiguous mixed/colourful lighting), scale the cast
    # estimate back instead of over-neutralising a scene that was intentionally
    # warm/cool. Agreeing estimators preserve the full correction.
    ge_rb, ge_gm, ge_ok = _gray_edge_cast(lin, valid)
    if ge_ok and (abs(rb) > 0.35 or abs(gm) > 0.25):
        disagreement = 0.5 * (abs(rb - ge_rb) + abs(gm - ge_gm))
        agree = math.exp(-disagreement / 0.30)
        damp = 0.5 + 0.5 * agree
        rb *= damp
        gm *= damp

    return float(np.clip(rb, -1.5, 1.5)), float(np.clip(gm, -0.8, 0.8)), float(conf)


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) polygon points as [TL, TR, BR, BL]."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).ravel()
    tl = p[int(np.argmin(s))]
    br = p[int(np.argmax(s))]
    tr = p[int(np.argmin(d))]
    bl = p[int(np.argmax(d))]
    return np.stack([tl, tr, br, bl], axis=0)


def _quad_keystone_and_crop(quad: np.ndarray, w: int, h: int) -> tuple[float, float, tuple[float, float, float, float]]:
    """Compute (keystone_h, keystone_v, norm_crop) from an ordered [TL, TR, BR, BL] card quad."""
    tl, tr, br, bl = _order_quad_corners(quad)
    top_len = float(math.hypot(tr[0] - tl[0], tr[1] - tl[1]))
    bot_len = float(math.hypot(br[0] - bl[0], br[1] - bl[1]))
    left_len = float(math.hypot(bl[0] - tl[0], bl[1] - tl[1]))
    right_len = float(math.hypot(br[0] - tr[0], br[1] - tr[1]))

    # Analytical inverse of ops.apply_geometry keystone mapping (dv = pv/100 * w * 0.22).
    # The simple edge-length ratio under-corrects by ~40% after the projective warp,
    # so calibrate the gain (verified on synthetic trapezoid + card images).
    ratio_v = (bot_len - top_len) / max(bot_len + top_len, 1e-5)
    ratio_h = (right_len - left_len) / max(right_len + left_len, 1e-5)
    pv = float(np.clip(ratio_v / 0.27 * 100.0, -45.0, 45.0))
    ph = float(np.clip(ratio_h / 0.27 * 100.0, -45.0, 45.0))

    # Normalized tight bounding crop with gentle 2.5% breathing margin around card edges
    xs = [tl[0], tr[0], br[0], bl[0]]
    ys = [tl[1], tr[1], br[1], bl[1]]
    x0 = min(xs) / max(float(w), 1.0)
    x1 = max(xs) / max(float(w), 1.0)
    y0 = min(ys) / max(float(h), 1.0)
    y1 = max(ys) / max(float(h), 1.0)
    pad_x = max(0.015, (x1 - x0) * 0.025)
    pad_y = max(0.015, (y1 - y0) * 0.025)
    cx0 = max(0.0, x0 - pad_x)
    cy0 = max(0.0, y0 - pad_y)
    cx1 = min(1.0, x1 + pad_x)
    cy1 = min(1.0, y1 + pad_y)
    crop = (round(cx0, 4), round(cy0, 4), round(max(0.05, cx1 - cx0), 4), round(max(0.05, cy1 - cy0), 4))
    return round(ph, 1), round(pv, 1), crop


def _detect_card_and_text(gray_u8: np.ndarray) -> tuple[
    bool, float, float, float, tuple[int, int, int, int] | None, float, float,
    tuple[float, float, float, float] | None, tuple[tuple[float, float], ...] | None
]:
    """Detect rectangular card/slab/document contours, text density, tilt, keystone, and crop ROI."""
    h, w = gray_u8.shape[:2]
    img_area = float(h * w)
    blur = cv2.GaussianBlur(gray_u8, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 135)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best_rect = None
    best_quad = None
    best_box = None
    best_area = 0.0
    best_tilt = 0.0

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
        area = float(cv2.contourArea(cnt))
        frac = area / max(img_area, 1.0)
        if frac < 0.08 or frac > 0.90:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        rect = cv2.minAreaRect(cnt)
        (_cx, _cy), (rw, rh), ang = rect
        if min(rw, rh) < 20:
            continue
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        rectangularity = area / max(rw * rh, 1.0)
        if 1.0 <= aspect <= 2.15 and rectangularity >= 0.72:
            # Normalize tilt angle relative to nearest 0/90 axis into [-45, +45]
            tilt = float(ang)
            if tilt > 45.0:
                tilt -= 90.0
            elif tilt < -45.0:
                tilt += 90.0
            if abs(tilt) <= 12.0 and area > best_area:
                # Geometry from the raw contour's minimum-area box (robust to
                # approxPolyDP corner drift); use a tighter hull approximation only
                # for keystone estimation.
                box = cv2.boxPoints(rect).astype(np.float32)
                approx = cv2.approxPolyDP(cnt, 0.015 * peri, True)
                if len(approx) != 4 or not cv2.isContourConvex(approx):
                    approx = box.reshape(-1, 1, 2)
                best_area = area
                best_rect = cv2.boundingRect(box)
                best_box = box
                best_quad = approx.copy()
                best_tilt = tilt

    keystone_h = 0.0
    keystone_v = 0.0
    card_crop = None
    card_quad_norm = None
    if best_quad is not None and best_box is not None:
        card_quad_norm = tuple(
            (float(pt[0]) / max(float(w), 1.0), float(pt[1]) / max(float(h), 1.0))
            for pt in best_quad.reshape(-1, 2)
        )
        # Keystone from the actual contour quad (rectangle gets 0 keystone).
        keystone_h, keystone_v, _ = _quad_keystone_and_crop(best_quad.reshape(-1, 2), w, h)
        # Crop from the stable rotated bounding box with generous 4% margin so
        # card edges / slab borders aren't clipped.
        tl, tr, br, bl = _order_quad_corners(best_box)
        xs = [tl[0], tr[0], br[0], bl[0]]
        ys = [tl[1], tr[1], br[1], bl[1]]
        x0 = min(xs) / max(float(w), 1.0)
        x1 = max(xs) / max(float(w), 1.0)
        y0 = min(ys) / max(float(h), 1.0)
        y1 = max(ys) / max(float(h), 1.0)
        pad_x = max(0.02, (x1 - x0) * 0.04)
        pad_y = max(0.02, (y1 - y0) * 0.04)
        cx0 = max(0.0, x0 - pad_x)
        cy0 = max(0.0, y0 - pad_y)
        cx1 = min(1.0, x1 + pad_x)
        cy1 = min(1.0, y1 + pad_y)
        card_crop = (float(round(cx0, 4)), float(round(cy0, 4)),
                     float(round(max(0.05, cx1 - cx0), 4)),
                     float(round(max(0.05, cy1 - cy0), 4)))

    # Localized text/fine-stroke density inside card ROI (or center 65% of image)
    if best_rect is not None:
        rx, ry, rw, rh = best_rect
        roi = gray_u8[max(0, ry):min(h, ry + rh), max(0, rx):min(w, rx + rw)]
    else:
        y0, y1 = int(h * 0.15), int(h * 0.85)
        x0, x1 = int(w * 0.15), int(w * 0.85)
        roi = gray_u8[y0:y1, x0:x1]

    if roi.size < 256:
        text_density = 0.0
        text_ok = False
    else:
        # Morphological gradient highlights crisp printed text strokes & card borders
        k_txt = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        grad = cv2.morphologyEx(roi, cv2.MORPH_GRADIENT, k_txt)
        _, bw = cv2.threshold(grad, 28, 255, cv2.THRESH_BINARY)
        # Measure fraction of 16x16 blocks with text-like stroke density (between 10% and 62% edge fill)
        bh, bw_im = bw.shape[:2]
        cell = 16
        text_blocks = 0
        total_blocks = 0
        for yy in range(0, bh - cell + 1, cell):
            for xx in range(0, bw_im - cell + 1, cell):
                total_blocks += 1
                fill = float(bw[yy:yy + cell, xx:xx + cell].mean()) / 255.0
                if 0.10 <= fill <= 0.62:
                    text_blocks += 1
        text_density = text_blocks / max(total_blocks, 1)
        # Real printed text/labels have small stroke components; thin noise or
        # large artwork/keyboard shapes produce median component area <=2 px.
        n_comp, labels, stats_c, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        areas_c = stats_c[1:, cv2.CC_STAT_AREA] if n_comp > 1 else np.array([], dtype=np.int32)
        if areas_c.size:
            med_area = float(np.median(areas_c))
            ink_frac = float((bw > 0).mean())
            text_ok = (ink_frac >= 0.012
                       and ((med_area >= 8.0 and areas_c.size >= 8)
                            or (areas_c.size >= 80 and med_area >= 2.0)))
        else:
            text_ok = False
        if not text_ok:
            text_density = 0.0

    # Fallback horizon/edge tilt via HoughLinesP if no card rect found
    if best_rect is None:
        lines = cv2.HoughLinesP(edges, 1, math.pi / 180.0, threshold=65,
                                minLineLength=max(40, int(min(w, h) * 0.16)), maxLineGap=12)
        if lines is not None and len(lines) >= 3:
            angles = []
            weights = []
            for ln in np.asarray(lines).reshape(-1, 4)[:40]:
                x1, y1, x2, y2 = [float(v) for v in ln]
                length = math.hypot(x2 - x1, y2 - y1)
                a = math.degrees(math.atan2(y2 - y1, x2 - x1))
                # Snap near-horizontal or near-vertical lines to residual tilt
                if abs(a) <= 8.0:
                    angles.append(a); weights.append(length)
                elif abs(abs(a) - 90.0) <= 8.0:
                    res = (a - 90.0) if a > 0 else (a + 90.0)
                    angles.append(res); weights.append(length)
            if len(angles) >= 3:
                # Weighted median for robustness against outliers
                order = np.argsort(angles)
                cum = np.cumsum([weights[i] for i in order])
                mid = cum[-1] * 0.5
                idx = int(np.searchsorted(cum, mid))
                best_tilt = float(angles[order[min(idx, len(order) - 1)]])

    best_tilt = float(np.clip(best_tilt, -8.0, 8.0))
    return (
        (best_rect is not None),
        float(best_area / max(img_area, 1.0)),
        float(text_density),
        best_tilt,
        best_rect,
        keystone_h,
        keystone_v,
        card_crop,
        card_quad_norm,
    )


def analyze_image(rgb: np.ndarray, meta: dict | None = None) -> ImageAnalysis:
    """Inspect a float32 RGB [0,1] image and compute comprehensive NR-IQA & scene metrics."""
    small = _downsample_for_analysis(rgb, max_side=720)
    if getattr(small, "ndim", 3) == 2:
        small = small[..., None]
    # Analysis must never crash on degenerate previews (1-px images, NaN/Inf
    # pixels from a corrupt decoder or an extreme experimental pipeline).
    small = np.asarray(small, dtype=np.float32)
    if small.ndim != 3 or small.shape[2] < 3:
        small = np.broadcast_to(small[..., :1], (small.shape[0], small.shape[1], 3)).astype(np.float32)
    small = np.clip(np.nan_to_num(small[..., :3], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    h, w = small.shape[:2]
    l = np.clip(ops.luma(small), 0.0, 1.0)
    gray_f = l * 255.0
    gray_u8 = np.clip(gray_f + 0.5, 0, 255).astype(np.uint8)

    # 1. Exposure & dynamic range
    pcts = np.percentile(l, [0.2, 1, 5, 25, 50, 75, 95, 99, 99.8, 99.9])
    p002, p01, p05, p25, p50, p75, p95, p99, p998, p999 = [float(v) for v in pcts]
    _mx = small.max(axis=2)
    mxp95, mxp99, mxp998, mxp999 = [float(v) for v in np.percentile(_mx, [95, 99, 99.8, 99.9])]
    mean_l = float(l.mean())
    clip_hi = float((_mx >= 0.985).mean())
    clip_luma = float((l >= 0.985).mean())
    clip_all = float((small.min(axis=2) >= 0.985).mean())
    clip_lo = float((l <= 0.02).mean())
    dyn_span = max(0.0, p99 - p01)
    dark_frac = float((l < 0.20).mean())
    bright_frac = float((l > 0.78).mean())
    backlit = float(min(1.0, 2.5 * min(dark_frac, bright_frac)))

    # 2. White balance cast
    wb_rb, wb_gm, wb_conf = _estimate_wb_cast(small)

    # 3. Color & saturation
    hsv = ops.rgb_to_hsv(small)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mean_sat = float(sat.mean())
    p90_sat = float(np.percentile(sat, 90))
    p99_sat = float(np.percentile(sat, 99))
    mono = p99_sat < 0.04
    hh, _ = np.histogram(hue, bins=36, range=(0.0, 360.0))
    hp = hh.astype(np.float64) / max(1, int(hh.sum()))
    hp = hp[hp > 0]
    hue_entropy = float(-(hp * np.log2(hp)).sum())

    # 4. Noise estimation via Immerkaer 3x3 kernel + robust MAD
    k_noise = np.array([[1.0, -2.0, 1.0],
                        [-2.0, 4.0, -2.0],
                        [1.0, -2.0, 1.0]], dtype=np.float32)
    resp = cv2.filter2D(gray_f, cv2.CV_32F, k_noise)
    med_r = float(np.median(resp))
    mad_r = float(np.median(np.abs(resp - med_r)))
    sigma_est = 1.4826 * mad_r / 6.0  # ~0.3 clean, ~1.5-3.0 moderate, >4.5 noisy
    iso = None
    if meta and meta.get("iso"):
        try:
            iso = int(meta["iso"])
        except (TypeError, ValueError):
            iso = None
    iso_boost = 0.0
    if iso is not None and iso >= 1600:
        iso_boost = min(35.0, math.log2(iso / 800.0) * 14.0)
    noise_score = float(np.clip(sigma_est * 12.0 + iso_boost, 0.0, 100.0))
    noise_label = "High" if noise_score >= 48.0 else ("Moderate" if noise_score >= 22.0 else "Low")

    # 5. Focus / Sharpness — always measured on the canonical 720 px analysis
    # image so UI (1400 px), batch (1200 px) and thumbnails agree on sharpness.
    if h >= 8 and w >= 8:
        y0, y1 = int(h * 0.12), max(int(h * 0.88), int(h * 0.12) + 1)
        x0, x1 = int(w * 0.12), max(int(w * 0.88), int(w * 0.12) + 1)
    else:
        # Tiny images have no border margin to crop into a centre window.
        y0, y1, x0, x1 = 0, h, 0, w
    center = gray_f[y0:y1, x0:x1]
    lap_c = cv2.Laplacian(center, cv2.CV_32F)
    lap_var = max(0.0, float(lap_c.var()) - (sigma_est * 4.5) ** 2)
    gx = cv2.Sobel(center, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(center, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(np.sqrt(gx * gx + gy * gy)))
    # Log-normalized sharpness index in 0..100 (typical well-focused photo ~60..85, soft <45)
    sharp_score = float(np.clip(
        math.log1p(lap_var) * 7.5 + min(26.0, tenengrad * 0.50),
        0.0, 100.0,
    ))
    focus_label = "Sharp" if sharp_score >= 60.0 else ("Slightly Soft" if sharp_score >= 42.0 else "Soft")

    # Center vs border sharpness ratio (shallow DOF / macro cue)
    lap_all = cv2.Laplacian(gray_f, cv2.CV_32F)
    border_mask = np.ones((h, w), dtype=bool)
    border_mask[y0:y1, x0:x1] = False
    center_var_s = float(cv2.Laplacian(center, cv2.CV_32F).var())
    border_var = float(lap_all[border_mask].var()) if border_mask.any() else center_var_s
    dof_ratio = float((center_var_s + 1.0) / (border_var + 1.0))

    # 6. Scene cues: skin (YCrCb + HSV sanity), sky (upper blue), foliage (green), card/document
    rgb_u8 = np.clip(small * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb)
    yc_c = ycrcb[y0:y1, x0:x1]
    hue_c = hue[y0:y1, x0:x1]
    sat_c = sat[y0:y1, x0:x1]
    val_c = val[y0:y1, x0:x1]
    # Neutral warm-grey metal/desk surfaces pass the classic YCrCb skin rule and
    # caused hardware shots (GPU backplates, copper heatsinks, anime card art) to
    # be misread as people. Require believable skin chroma/saturation and a
    # compact face/arm-sized blob instead of scattered warm pixels.
    skin_mask = ((yc_c[..., 1] >= 133) & (yc_c[..., 1] <= 173)
                 & (yc_c[..., 2] >= 77) & (yc_c[..., 2] <= 127)
                 & (yc_c[..., 0] >= 50)
                 & (sat_c >= 0.18) & (sat_c <= 0.68)
                 & (val_c >= 0.22) & (hue_c <= 55.0))
    skin_frac = float(skin_mask.mean())
    skin_blob, skin_aspect, skin_fill, skin_total = _skin_coherence(skin_mask)
    if skin_mask.any():
        lap_s = cv2.Laplacian(yc_c[..., 0].astype(np.float32), cv2.CV_32F)
        skin_texture = float(np.abs(lap_s[skin_mask]).mean())
    else:
        skin_texture = 99.0
    # Wood tabletops are smooth, warm and fill nearly the whole crop; reject masks
    # filling almost everything with almost no colour diversity or skin texture.
    wood_like = (skin_frac > 0.85 and hue_entropy < 1.25 and skin_texture < 4.0)
    single_face = (skin_blob >= 0.045 and skin_aspect <= 2.4 and skin_fill >= 0.28)
    group_faces = (skin_blob >= 0.018 and skin_total >= 0.08
                   and skin_aspect <= 4.0 and skin_fill >= 0.25)
    coherent_skin = (
        not mono and not wood_like and skin_texture <= 18.0
        and ((skin_frac >= 0.13 and single_face)
             or (skin_frac >= 0.09 and group_faces))
    )

    top_h = max(1, int(h * 0.45))
    sky_mask = ((hue[:top_h] >= 185.0) & (hue[:top_h] <= 245.0)
                & (sat[:top_h] >= 0.16) & (val[:top_h] >= 0.35))
    sky_frac = float(sky_mask.mean())
    # Wider "open sky" mask: also catches pale / hazy blue sky and bright
    # overcast sky that the strict mask misses (common in autumn, coastal and
    # city photos).  Requiring blue dominance keeps neutral white paper/walls
    # out, and a smooth sky region distinguishes real sky from patterned desk
    # mats / studio backdrops.
    red_t = small[:top_h, :, 0]
    grn_t = small[:top_h, :, 1]
    blu_t = small[:top_h, :, 2]
    blue_dom_t = ((blu_t > red_t * 1.02) & (blu_t > grn_t * 0.96)
                  & (val[:top_h] >= 0.30))
    sky_soft_mask = ((hue[:top_h] >= 178.0) & (hue[:top_h] <= 258.0)
                     & (sat[:top_h] >= 0.055) & (val[:top_h] >= 0.38)
                     & blue_dom_t)
    sky_soft_frac = float(sky_soft_mask.mean())
    sky_smooth_frac = 0.0
    if h >= 8 and w >= 8:
        lap_t = cv2.blur(np.abs(lap_all), (15, 15))
        sky_smooth_frac = float((sky_soft_mask & (lap_t[:top_h] < 6.0)).mean())
    fol_mask = ((hue >= 62.0) & (hue <= 162.0) & (sat >= 0.18) & (val >= 0.12))
    fol_frac = float(fol_mask.mean())

    # Flat paper/neutral-bright background + low edge density distinguishes
    # cards/slabs/documents from textured macro/product scenes.
    paper_frac = float(((sat < 0.14) & (val > 0.62)).mean())
    dark_frac = float((val < 0.18).mean())
    sat_frac = float((sat > 0.45).mean())
    edge_density, dense_blocks, line_density, long_lines = _detail_density_metrics(gray_u8)
    flat_frac, orient_entropy = _structure_negatives(gray_u8)

    # --- Outdoor scene cues (HSV colour + structure, after Funt et al. /
    # ExG-style vegetation & sky-block heuristics) -------------------------
    # 1) Vegetation-dominated frame: green foliage/lawn covers a meaningful
    #    share of the photo.  Foliage texture is organic and produces dense
    #    Canny/Hough edges just like a PCB, so colour is the reliable veto for
    #    the hardware detector (hedges, woodland, gardens, lawns).
    natural_foliage_cue = bool(fol_frac >= 0.18)
    # 2) Outdoor urban / cityscape: visible sky + some vegetation/trees, with
    #    dense architectural detail (windows, roofs, kerbs, sculpture facets)
    #    that can otherwise look PCB-dense when the sky is only a thin band.
    urban_outdoor_cue = bool(
        sky_frac >= 0.10 and 0.04 <= fol_frac < 0.20
        and (edge_density >= 0.085 or dense_blocks >= 0.65 or line_density >= 80.0)
    )
    # 3) Open sky outdoors without much green (desert/coast/autumn haze): a
    #    broad smooth blue-ish sky region, or blue sky plus at least a little
    #    vegetation.  Neutral white paper/snow/studio backdrops are excluded by
    #    the hue/blue-dominance test above.
    sky_outdoor_cue = bool(
        (sky_soft_frac >= 0.18 and sky_smooth_frac >= 0.08)
        or (sky_soft_frac >= 0.16 and sky_smooth_frac >= 0.12)
        or (sky_soft_frac >= 0.16 and fol_frac >= 0.05)
    )
    legacy_landscape_cue = bool(
        (sky_frac >= 0.18 and fol_frac >= 0.12)
        or (sky_frac + fol_frac >= 0.38)
        or (sky_frac >= 0.20 and mean_sat >= 0.28)
    )
    outdoor_cue = bool(natural_foliage_cue or urban_outdoor_cue
                       or sky_outdoor_cue or legacy_landscape_cue)
    if outdoor_cue and mean_l < 0.16 and sat_frac >= 0.50 and clip_hi >= 0.08:
        # Near-black LED/neon close-ups with clipped saturated colour can
        # imitate a sky gradient; let low-light/product handling take them.
        outdoor_cue = False
    landscape_cue = outdoor_cue
    hardware_evidence = _hardware_evidence(
        edge_density, dense_blocks, line_density, long_lines,
        paper_frac, sat_frac, dark_frac, hue_entropy, landscape_cue)
    card_found, card_area, text_density, tilt_deg, card_rect, kh, kv, card_crop, card_quad = _detect_card_and_text(gray_u8)
    # A flat bright neutral scene (snow, white studio backdrop, high-key wall)
    # is not a document unless there is real text/line structure or a detected
    # page frame; skin/landscape cues exclude it.  Previously dense_doc fired on
    # paper_frac/sat alone and pushed snow/studio/portrait shots into the text
    # sharpening recipe.
    dense_doc = bool(paper_frac >= 0.70 and mean_sat < 0.10 and hue_entropy < 2.2
                     and not landscape_cue and not coherent_skin
                     and (text_density >= 0.12 or line_density >= 8.0)
                     and edge_density >= 0.003)
    if dense_doc:
        hardware_evidence = 0.0
    # Outdoor scenes (foliage, open sky, cityscapes with sky/trees) must never
    # be turned into hardware/macro.  The previous "overwhelming PCB structure"
    # exception let dense hedge/foliage texture and city roofs through because
    # both produce high Canny/Hough edge counts.  Outdoor evidence now vetoes
    # hardware unconditionally; real PC/PCB shots have no natural sky/foliage
    # cue (verified across D5600 hardware corpus + synthetic motherboard).
    if outdoor_cue:
        hardware_evidence = 0.0
    # Structured non-electronics (bookshelves, blinds, large flat art) have many
    # flat blocks and/or almost no orientation diversity.
    if flat_frac >= 0.22 and orient_entropy <= 2.4:
        hardware_evidence = 0.0
    hardware = hardware_evidence >= 0.55

    card_roi_p50 = p50
    if card_found and card_rect is not None:
        rx, ry, rw, rh = card_rect
        card_l = l[max(0, ry):min(h, ry + rh), max(0, rx):min(w, rx + rw)]
        if card_l.size >= 64:
            card_roi_p50 = float(np.median(card_l))
    # A card on a dark desk/table has a low full-frame p50, so judge content
    # brightness from the detected card ROI when available.
    card_content_ok = bool(max(p50, card_roi_p50) >= 0.20
                           and (text_density >= 0.22
                                or (paper_frac >= 0.35 and mean_sat <= 0.12
                                    and card_roi_p50 >= 0.65 and card_area >= 0.20
                                    and not landscape_cue and not coherent_skin)
                                or (card_roi_p50 >= 0.60 and card_area >= 0.15)))
    card_frame = bool(card_found and not hardware and card_content_ok)
    if not card_frame:
        card_area = 0.0
        card_rect = None
        card_crop = None
        card_quad = None
        kh = kv = 0.0
        if hardware:
            # A motherboard/PCB contour is not a card tilt cue; keep straighten off.
            tilt_deg = 0.0

    # If a card/slab frame is detected, measure subject median luma inside the card ROI
    # so a bright white table/wall behind a Pokémon card doesn't skew exposure metering!
    if card_frame and card_rect is not None:
        p50 = float(0.65 * card_roi_p50 + 0.35 * p50)

    # Subject-aware metering: central ellipse plus card/skin ROI luma.  Drives
    # exposure headroom and backlit shadow fill so a bright background does
    # not starve a dark subject of lift.
    cyy, cxx = np.ogrid[:h, :w]
    ell = (((cxx - (w - 1) * 0.5) / max(w * 0.30, 1.0)) ** 2
           + ((cyy - (h - 1) * 0.5) / max(h * 0.36, 1.0)) ** 2) <= 1.0
    if int(ell.sum()) >= 64:
        ell_l = l[ell]
        center_luma = float(np.median(ell_l))
        subject_p95 = float(np.percentile(ell_l, 95))
    else:
        center_luma = p50
        subject_p95 = p95
    subject_luma = center_luma
    if card_frame and card_rect is not None:
        rx, ry, rw, rh = card_rect
        card_l = l[max(0, ry):min(h, ry + rh), max(0, rx):min(w, rx + rw)]
        if card_l.size >= 64:
            subject_luma = float(np.median(card_l))
            subject_p95 = float(np.percentile(card_l, 95))
    elif coherent_skin and int(skin_mask.sum()) >= 64:
        skin_l = l[y0:y1, x0:x1][skin_mask]
        skin_med = float(np.median(skin_l))
        if skin_med < center_luma - 0.02:
            subject_luma = skin_med
            subject_p95 = float(np.percentile(skin_l, 95))

    # 7. Scene classification
    bright_flat_card = (
        not hardware
        and not outdoor_cue
        and paper_frac >= 0.22
        and edge_density <= 0.060
        and text_density >= 0.20
        and mean_sat <= 0.30
        and p50 >= 0.42
        and hue_entropy <= 4.6
    )
    card_scene = (
        (card_frame and (text_density >= 0.22
                         or (card_area >= 0.18 and paper_frac >= 0.20)))
        or bright_flat_card
        or dense_doc
        or (text_density >= 0.55 and p50 >= 0.56 and mean_sat < 0.34
            and paper_frac >= 0.18 and edge_density <= 0.075
            and not outdoor_cue and not hardware)
    )
    if not card_scene:
        # Hough line tilt is only meaningful for cards/documents; textured
        # landscapes (e.g. a rock skyline) otherwise trigger false straightening.
        tilt_deg = 0.0
    # Real skin (a face, smooth compact skin region) keeps portrait priority even
    # outdoors; warm autumn foliage / city sculptures pass the colour skin mask
    # but are textured and not face-shaped, so they must not steal outdoor shots.
    strong_portrait = bool(
        coherent_skin and (single_face or skin_frac >= 0.30
                           or (skin_texture <= 14.0 and edge_density < 0.09))
        # Foliage-dominated frames (autumn trees) can form a compact warm
        # 'face-shaped' blob; real skin is smoother than sunlit leaves.
        and not (fol_frac >= 0.20 and sky_frac < 0.05 and skin_texture > 13.5)
    )
    if card_scene:
        scene = "card_document"
    elif hardware:
        scene = "macro_product"
    elif strong_portrait and (sky_frac < 0.05 or skin_frac <= 0.50):
        scene = "portrait"
    elif outdoor_cue:
        scene = "outdoor_urban" if urban_outdoor_cue else "landscape"
    elif mean_l < 0.26 or (mean_l < 0.38 and noise_score >= 42.0):
        scene = "low_light"
    elif (coherent_skin and not card_frame and not hardware
          and (sky_frac < 0.05 or skin_frac <= 0.50)):
        scene = "portrait"
    elif not mono and dof_ratio >= 2.2:
        scene = "macro_product"
    else:
        scene = "general"

    return ImageAnalysis(
        mean_luma=mean_l, median_luma=p50,
        p01=p01, p05=p05, p25=p25, p75=p75, p95=p95, p99=p99,
        p002=p002, p998=p998, p999=p999,
        clip_luma=clip_luma, clip_all=clip_all,
        mxp95=mxp95, mxp99=mxp99, mxp998=mxp998, mxp999=mxp999,
        center_luma=center_luma, subject_luma=subject_luma, subject_p95=subject_p95,
        clip_hi=clip_hi, clip_lo=clip_lo, dynamic_span=dyn_span, backlit_score=backlit,
        wb_rb_log2=wb_rb, wb_gm_log2=wb_gm, wb_confidence=wb_conf,
        mean_sat=mean_sat, p90_sat=p90_sat,
        sharpness_score=sharp_score, focus_label=focus_label,
        noise_score=noise_score, noise_label=noise_label,
        skin_fraction=skin_frac, sky_fraction=sky_frac, foliage_fraction=fol_frac,
        dof_ratio=dof_ratio,
        card_rect_found=card_frame, card_area_frac=card_area,
        text_density=text_density, tilt_deg=tilt_deg,
        detected_scene=scene, iso=iso,
        keystone_h=kh, keystone_v=kv,
        card_crop=(tuple(float(v) for v in card_crop) if card_crop is not None else None),
        hardware_detected=hardware,
        card_quad=(tuple(card_quad) if card_quad is not None else None),
        sky_soft_fraction=sky_soft_frac,
        outdoor_detected=outdoor_cue,
    )


def _scale_val(val: float, s: float, default: float = 0.0) -> float:
    return float(default + (val - default) * s)


def _map_card_crop_through_warp(rgb: np.ndarray, card_crop, geom: dict,
                                card_quad=None):
    """Map a pre-warp card ROI (bbox or quad) through straighten/keystone into post-warp space."""
    if not card_crop and not card_quad:
        return card_crop
    ang = float(geom.get("straighten", 0.0))
    ph = float(geom.get("perspective_h", 0.0))
    pv = float(geom.get("perspective_v", 0.0))
    if abs(ang) < 1e-4 and abs(ph) < 1e-4 and abs(pv) < 1e-4:
        return card_crop
    H, W = rgb.shape[:2]
    # Work at <=720 px analysis resolution: a full-frame float32 RGB mask plus
    # warped copy was ~580 MB transient at 24 MP for a preview-only auto-crop.
    scale = min(1.0, 720.0 / max(H, W, 1))
    W2 = max(1, int(round(W * scale)))
    H2 = max(1, int(round(H * scale)))
    mask = np.zeros((H2, W2), dtype=np.float32)
    if card_quad:
        poly = np.array([[float(x) * W2, float(y) * H2] for x, y in card_quad],
                        dtype=np.float32)
        cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 1.0)
    elif card_crop:
        x, y, w, h = [float(v) for v in card_crop]
        x0 = max(0, min(W2 - 1, int(round(x * W2))))
        x1 = max(x0 + 1, min(W2, int(round((x + w) * W2))))
        y0 = max(0, min(H2 - 1, int(round(y * H2))))
        y1 = max(y0 + 1, min(H2, int(round((y + h) * H2))))
        mask[y0:y1, x0:x1] = 1.0
    else:
        return card_crop
    g2 = {"straighten": ang, "perspective_h": ph, "perspective_v": pv,
          "include_no_data": False}
    try:
        warped = ops.apply_geometry(np.repeat(mask[..., None], 3, axis=2), g2,
                                    {"width": W2, "height": H2})
    except Exception:
        return card_crop
    ys, xs = np.where(warped[..., 0] > 0.30)
    if xs.size < 10:
        return card_crop
    # Tight pad (1.5% of frame) covers resampling fringes without wasting the crop.
    pad = 0.015
    nx0 = max(0.0, float(xs.min()) / max(W2, 1) - pad)
    nx1 = min(1.0, float(xs.max() + 1) / max(W2, 1) + pad)
    ny0 = max(0.0, float(ys.min()) / max(H2, 1) - pad)
    ny1 = min(1.0, float(ys.max() + 1) / max(H2, 1) + pad)
    return (round(nx0, 4), round(ny0, 4),
            round(max(0.05, nx1 - nx0), 4), round(max(0.05, ny1 - ny0), 4))


def _tail_fraction_mx(info: ImageAnalysis, y: float) -> float:
    """Fraction of pixels whose max RGB channel is at/above display value `y`."""
    xs = [info.p75, info.mxp95, info.mxp99, info.mxp998, info.mxp999]
    fs = [25.0, 5.0, 1.0, 0.2, 0.1]
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        f0, f1 = fs[i], fs[i + 1]
        if x1 < x0:
            x0, x1, f0, f1 = x1, x0, f1, f0
        if y <= x1:
            if x1 - x0 < 1e-6:
                return float(min(f0, f1)) / 100.0
            t = max(0.0, min(1.0, (y - x0) / (x1 - x0)))
            return float(f0 + (f1 - f0) * t) / 100.0
    return 0.0


def _predicted_clip_fraction(info: ImageAnalysis, ev: float) -> float:
    """Estimate any-channel clipped fraction after a linear-light gain of +`ev` stops."""
    lin_985 = ((0.985 + 0.055) / 1.055) ** 2.4
    lin_thr = lin_985 * (2.0 ** (-float(ev)))
    y_thr = ((1.055 * (lin_thr ** (1.0 / 2.4)) - 0.055) if lin_thr > 0.0031308
             else (12.92 * lin_thr))
    return _tail_fraction_mx(info, float(y_thr))


def propose_edits(rgb: np.ndarray, mode: str = "auto", strength: float = DEFAULT_STRENGTH,
                  include_straighten: bool = False, meta: dict | None = None,
                  base_adj: dict | None = None,
                  include_card_crop: bool = False,
                  ai_denoise: bool = False,
                  ai_model: str = "nafnet",
                  geometry_applied: bool = False) -> AutoEditProposal:
    """Inspect `rgb` and propose a complete, non-destructive Darkframe adjustment tree.

    Preserves user geometry (rotation/crop), retouch spots/control points, and lens
    corrections from `base_adj` so Auto-Edit never discards manual framing or retouching.
    """
    info = analyze_image(rgb, meta=meta)
    used_mode = info.detected_scene if (not mode or mode == "auto") else mode
    if used_mode not in MODE_LABELS:
        used_mode = "general"
    try:
        strength_f = float(strength)
    except (TypeError, ValueError):
        strength_f = DEFAULT_STRENGTH
    if not math.isfinite(strength_f):
        strength_f = DEFAULT_STRENGTH
    s = float(np.clip(strength_f, 0.0, 100.0)) / 100.0
    if s <= 0.0:
        zero_adj = (A.normalize(copy.deepcopy(base_adj)) if base_adj is not None
                    else A.normalize(A.default_adjustments()))
        return AutoEditProposal(
            detected_scene=info.detected_scene,
            used_mode=used_mode,
            strength=0.0,
            analysis=info,
            findings=[f"Scene: {MODE_LABELS.get(used_mode, used_mode)}"],
            changes_summary=["Auto-Edit strength 0% — no changes applied"],
            adjustments=zero_adj,
        )

    # Start clean from defaults while preserving user's framing/retouch/lens settings
    adj = A.default_adjustments()
    if base_adj is not None:
        nb = A.normalize(base_adj)
        adj["geometry"]["rotation"] = nb["geometry"]["rotation"]
        adj["geometry"]["flip_h"] = bool(nb["geometry"].get("flip_h", False))
        adj["geometry"]["flip_v"] = bool(nb["geometry"].get("flip_v", False))
        adj["geometry"]["include_no_data"] = bool(nb["geometry"].get("include_no_data", False))
        adj["geometry"]["crop"] = copy.deepcopy(nb["geometry"]["crop"])
        adj["geometry"]["aspect"] = nb["geometry"]["aspect"]
        adj["geometry"]["custom_aspect"] = copy.deepcopy(nb["geometry"].get("custom_aspect"))
        adj["geometry"]["perspective_h"] = nb["geometry"]["perspective_h"]
        adj["geometry"]["perspective_v"] = nb["geometry"]["perspective_v"]
        adj["geometry"]["straighten"] = nb["geometry"]["straighten"]
        adj["retouch"] = copy.deepcopy(nb["retouch"])
        adj["lens"] = copy.deepcopy(nb["lens"])
        adj["portrait"]["red_eye"] = copy.deepcopy(nb["portrait"].get("red_eye") or {"auto": False, "regions": []})
        if isinstance(nb.get("enabled"), dict):
            for _sk, _sv in nb["enabled"].items():
                if _sk in adj.get("enabled", {}):
                    adj["enabled"][_sk] = bool(_sv)

    findings: list[str] = []
    changes: list[str] = []
    flat_image = bool(info.dynamic_span < 0.04)  # solid / featureless frames: no tonal edits

    # ---- Diagnostic findings ----
    if used_mode == "card_document":
        if info.card_rect_found:
            findings.append(f"Detected card/document frame (~{int(round(info.card_area_frac * 100))}% of frame)")
        else:
            findings.append("Optimizing for crisp text readability, flat tone & glare control")
    else:
        findings.append(f"Scene: {MODE_LABELS.get(used_mode, used_mode)}")
        if used_mode == "macro_product" and info.hardware_detected:
            findings.append("Electronics / hardware detail pattern detected")

    if info.median_luma < 0.34:
        findings.append("Underexposed midtones")
    elif info.median_luma > 0.66:
        findings.append("Bright / slightly overexposed midtones")
    if info.clip_luma > 0.03:
        findings.append("Bright glare / highlight clipping detected")
    if info.backlit_score > 0.35:
        findings.append("High dynamic range (deep shadows + bright highlights)")
    if (info.wb_confidence >= 0.45 and abs(info.wb_rb_log2) > 0.10
            and not (used_mode == "macro_product" and info.hardware_detected)):
        findings.append("Warm color cast" if info.wb_rb_log2 > 0 else "Cool color cast")
    if info.focus_label != "Sharp":
        findings.append(f"Focus appears {info.focus_label.lower()} (score {int(round(info.sharpness_score))}/100)")
    if info.noise_score >= 28.0:
        iso_txt = f", ISO {info.iso}" if info.iso else ""
        findings.append(f"{info.noise_label} noise floor detected{iso_txt}")
    if abs(info.tilt_deg) >= 0.6:
        findings.append(f"Subtle tilt detected ({info.tilt_deg:+.1f}°)")

    # ---- 1. Exposure compensation ----
    # Auto-Edit protects the photographer's exposure rather than normalizing every
    # frame to a bright mid-grey. Targets sit slightly below the old values, the
    # log2 gain is gentler and a deadband leaves already-balanced frames alone.
    target_mid = {
        "card_document": 0.51,
        "portrait": 0.42,
        "landscape": 0.42,
        "outdoor_urban": 0.42,
        # Low-light shots are intentionally dark: keep the night mood, lift gently.
        "low_light": 0.26,
        "macro_product": 0.40,
        "general": 0.42,
    }[used_mode]
    cur_mid = max(0.06, info.median_luma * 0.65 + info.mean_luma * 0.35)
    if (info.backlit_score > 0.20 and info.subject_luma > 0.0
            and info.subject_luma < info.mean_luma - 0.05):
        # Backlit: meter the subject zone instead of letting the bright
        # background drag the exposure down.
        cur_mid = max(0.06, info.median_luma * 0.45 + info.mean_luma * 0.25
                      + info.subject_luma * 0.30)
    ev_gain = {
        "card_document": 0.32,
        "portrait": 0.38,
        "landscape": 0.36,
        "outdoor_urban": 0.36,
        "low_light": 0.48,
        "macro_product": 0.34,
        "general": 0.36,
    }[used_mode]
    # High-key detection: bright snow / fog / white-studio frames whose p95
    # sits below the old 0.85 threshold were previously darkened toward
    # mid-grey.  Include the high-key cluster (median > 0.65, p95 > 0.78).
    high_key = bool(used_mode != "low_light" and info.clip_luma < 0.01 and (
        info.p95 > 0.85 or (info.median_luma > 0.65 and info.p95 > 0.78)))
    span_tail = max(0.0, info.p998 - info.p002)
    protect_shadows = bool(
        info.backlit_score > 0.32
        or (used_mode == "portrait" and info.p25 < 0.26 and info.median_luma < 0.30))
    low_contrast_ok = bool(span_tail < 0.68 and info.clip_hi <= 0.005
                           and info.clip_lo <= 0.03 and not high_key
                           and not protect_shadows)
    clip_guard = max(info.clip_luma, info.clip_hi * 0.35)
    low_key_outdoor = bool(used_mode in ("landscape", "outdoor_urban")
                           and (info.clip_lo > 0.05 or info.median_luma < 0.26))
    raw_ev = 0.0 if flat_image else math.log2(target_mid / cur_mid) * ev_gain
    if raw_ev > 0:
        # Highlight-aware headroom: positive EV is capped by where the image's
        # bright tones already sit. Previously only clipping was checked, so a
        # frame with p95 ~0.85 could receive +0.3 EV and gain several % of newly
        # clipped whites; it now gets only a token lift.
        _subj_headroom = bool(
            info.backlit_score > 0.30 and info.subject_luma > 0.0
            and (info.card_rect_found or info.skin_fraction >= 0.09)
            and info.subject_luma < info.mean_luma - 0.04
            and info.subject_p95 < info.p95 - 0.05)
        _cap_p95 = info.subject_p95 if _subj_headroom else info.p95
        max_safe_ev = max(0.0, (0.82 - _cap_p95) * 1.4)
        if not _subj_headroom:
            if info.p99 >= 0.92:
                max_safe_ev = 0.0
            elif info.p99 >= 0.86:
                max_safe_ev = min(max_safe_ev, max(0.0, (0.985 - info.p99) * 6.0))
        if clip_guard >= 0.020:
            max_safe_ev = 0.0
        elif clip_guard >= 0.010:
            max_safe_ev = min(max_safe_ev, 0.04)
        elif clip_guard >= 0.004:
            max_safe_ev = min(max_safe_ev, 0.10)
        # Per-mode headroom: keep dark scenes atmospheric instead of turning night
        # into day, and keep hardware/detail shots from washing out.
        mode_lift = {
            "low_light": 0.38 + 0.12 * float(np.clip((info.mean_luma - 0.05) / 0.05, 0.0, 1.0)),
            "portrait": 0.50,
            "landscape": 0.45,
            "outdoor_urban": 0.45,
            "macro_product": 0.35,
            "general": 0.45,
            "card_document": 0.30,
        }[used_mode]
        raw_ev = min(raw_ev, max_safe_ev, mode_lift, 0.75)
        if used_mode == "macro_product" and info.hardware_detected:
            # Hardware is about accurate rendition; don't aggressively lift a
            # screenshot/dark product shot into clipping.
            raw_ev = min(raw_ev, 0.05)
        if low_key_outdoor:
            raw_ev = min(raw_ev, 0.05)
        # Predicted-clip budget: the lift may newly clip at most ~0.2 % of
        # pixels (any channel, from the max-channel tails), so the 99-99.9 %
        # tail cannot slip into clipping when the p95/p99 gates look safe.
        if raw_ev > 0.0:
            _budget = info.clip_hi + 0.002
            if _predicted_clip_fraction(info, raw_ev) > _budget:
                _lo, _hi = 0.0, raw_ev
                for _ in range(16):
                    _mid = 0.5 * (_lo + _hi)
                    if _predicted_clip_fraction(info, _mid) > _budget:
                        _hi = _mid
                    else:
                        _lo = _mid
                raw_ev = _lo
    else:
        raw_ev = max(raw_ev, -0.75)
        # Hardware is about accurate rendition: don't darken a motherboard/PC shot
        # as a whole just because some specular highlights clip — Highlight
        # Protection below handles those without changing component colours.
        if used_mode == "macro_product" and info.hardware_detected:
            raw_ev = max(raw_ev, -0.05)
        # High-key scenes (snow, white studio/bright paper) with no clipping are
        # already correctly exposed — don't drag them down toward mid-grey.
        if high_key and used_mode != "card_document":
            raw_ev = 0.0
        if used_mode == "card_document" and info.median_luma > 0.75:
            raw_ev = max(raw_ev, -0.12)
    # Expanding a pale low-contrast frame already restores perceived contrast;
    # stacking negative EV on top over-darkened hazy skies and white cards.
    if low_contrast_ok and raw_ev < 0.0:
        raw_ev = 0.0
    # Deadband: avoid visibly moving exposure for frames already in a natural range.
    if abs(raw_ev) < 0.11:
        raw_ev = 0.0
    ev = round(_scale_val(raw_ev, s), 2)
    ev_applied = ev if abs(ev) >= 0.05 else 0.0
    if abs(ev) >= 0.05:
        adj["exposure"]["ev"] = ev
        changes.append(f"Exposure {ev:+.2f} EV")

    # ---- 2. White Balance neutralization ----
    # Motherboards/PC hardware are colour-critical: leave as-shot WB alone instead of
    # chasing the cast of RGB lighting/desk mats (it made red slots magenta/orange).
    wb_enabled = not (used_mode == "macro_product" and info.hardware_detected)
    wb_damp = {
        "portrait": 0.55,
        "card_document": 0.80,
        "landscape": 0.40,   # preserve golden-hour warmth / natural sky tones
        "outdoor_urban": 0.42,  # keep golden-hour / architectural lighting
        "low_light": 0.65,   # noisy colour: gentle only
        "macro_product": 0.50,
        "general": 0.58,
    }[used_mode]
    if info.wb_confidence < 0.45:
        wb_damp *= 0.5
    if used_mode in ("general", "landscape", "outdoor_urban") and info.p90_sat > 0.60:
        wb_damp *= 0.4   # colourful/neon scene: grey-world is unreliable
    # Deadband avoids shifting genuinely warm/cool scenes for tiny casts.
    def _dead(v: float, band: float) -> float:
        return math.copysign(max(0.0, abs(v) - band), v)
    eff_rb = _dead(info.wb_rb_log2, 0.03)
    eff_gm = _dead(info.wb_gm_log2, 0.025)
    raw_ft = 0.0 if (flat_image or not wb_enabled) else -eff_rb * 50.0 * info.wb_confidence * wb_damp
    raw_tint = 0.0 if (flat_image or not wb_enabled) else eff_gm * 44.0 * info.wb_confidence * wb_damp
    raw_ft = float(np.clip(raw_ft, -26.0, 26.0))
    raw_tint = float(np.clip(raw_tint, -16.0, 16.0))
    if abs(raw_ft) < 2.0:
        raw_ft = 0.0
    if abs(raw_tint) < 2.0:
        raw_tint = 0.0
    ft = round(_scale_val(raw_ft, s), 1)
    tn = round(_scale_val(raw_tint, s), 1)
    if abs(ft) >= 2.0 or abs(tn) >= 2.0:
        adj["white_balance"]["fine_temp"] = ft
        adj["white_balance"]["fine_tint"] = tn
        parts = []
        if abs(ft) >= 2.0:
            parts.append(f"Temp {ft:+.0f}")
        if abs(tn) >= 2.0:
            parts.append(f"Tint {tn:+.0f}")
        changes.append("White Balance " + ", ".join(parts))

    # ---- 3. Auto Levels (contrast restoration with a 0.2% clipping budget) ----
    # Inspired by RawTherapee/darktable Auto Levels and AutoLevels: measure the
    # 0.2%/99.8% tail range, and for genuinely low-contrast frames expand that
    # range with a bounded gain (max 1.30x) while compensating gamma so the
    # median stays put. This improves hazy/flat photos without the old mistake
    # of forcing in_white to 238-240 on every normal image (blow-out). High-key
    # and clipped frames only get gentle black-point cleanup.
    auto_levels_gain = 1.0
    lvl_hl_eff = 0.0   # predicted max-channel p95 after Auto Levels gain/gamma
    # Gate on the unscaled raw EV so moving Strength up never makes the Auto
    # Levels block drop out (old non-monotonic 90% -> 100% discontinuity).
    levels_allowed = bool(
        (not flat_image) and used_mode != "low_light"
        and ((low_contrast_ok and abs(raw_ev) < 0.35)
             or ((not low_contrast_ok) and abs(raw_ev) < 0.12)))
    normal_levels_ok = bool((info.dynamic_span < 0.88 or used_mode == "card_document")
                            and (info.p01 < 0.30 or used_mode == "card_document"))
    if levels_allowed and (low_contrast_ok or normal_levels_ok):
        # Gentle black-point cleanup only when the frame actually has a dark
        # floor; high-key / backlit / preview-lifted frames keep their blacks.
        if high_key or protect_shadows or info.p01 >= 0.10:
            in_b = 0.0
        elif used_mode == "card_document":
            in_b = max(0.0, min(8.0, (info.p01 - 0.01) * 255.0 * 0.70))
        elif used_mode == "portrait":
            in_b = max(0.0, min(5.0, (info.p01 - 0.015) * 255.0 * 0.30))
        elif used_mode == "macro_product":
            # Hardware/PCB shots often have legitimate deep blacks; heavy black
            # point stretch crushes dark components and shifts their colour.
            in_b = max(0.0, min(4.0, (info.p01 - 0.015) * 255.0 * 0.25))
        else:
            in_b = max(0.0, min(6.0, (info.p01 - 0.015) * 255.0 * 0.45))
        in_w = 255.0
        gamma_lvl = 1.0
        tm = float(np.clip(info.median_luma, 0.06, 0.94))
        if abs(ev_applied) > 1e-4:
            # Account for exposure already applied before Levels so gamma
            # compensation keeps the post-EV median where it should be.
            _lin_m = (((tm + 0.055) / 1.055) ** 2.4) if tm > 0.04045 else (tm / 12.92)
            _lin_m *= 2.0 ** float(ev_applied)
            tm = (1.055 * (_lin_m ** (1.0 / 2.4)) - 0.055) if _lin_m > 0.0031308 else (12.92 * _lin_m)
            tm = float(np.clip(tm, 0.06, 0.94))

        def _median_gamma(ib: float, iw: float) -> float:
            b01, w01 = ib / 255.0, iw / 255.0
            p50n = (info.median_luma - b01) / max(w01 - b01, 1e-4)
            if 0.02 < p50n < 0.98 and 0.02 < tm < 0.98:
                return float(np.clip(math.log(p50n) / math.log(tm), 0.80, 1.50))
            return 1.0

        if low_contrast_ok:
            target_span = {
                "card_document": 0.70, "portrait": 0.68, "landscape": 0.74,
                "outdoor_urban": 0.72, "macro_product": 0.70, "general": 0.72,
            }[used_mode]
            gain_des = min(1.30, max(1.0, target_span / max(span_tail, 0.04)))
            if gain_des > 1.03:
                win = 1.0 / gain_des
                slack = max(0.0, win - span_tail)
                # Properly clamped centred window: previous code clamped only
                # w_lvl without moving b_lvl, so high-key frames exceeded the
                # advertised 1.30x gain (effective 1.82x) and got crushed.
                b_lvl = min(max(0.0, info.p002 - slack * 0.5),
                            max(0.0, 1.0 - win))
                w_lvl = min(1.0, b_lvl + win)
                if w_lvl < info.p998 - 1e-6:
                    w_lvl = min(1.0, info.p998 + 1e-3)
                    b_lvl = max(0.0, w_lvl - win)
                # Recompute gamma after moving the window so the median is
                # preserved instead of drifting down on bright hazy frames.
                in_b = b_lvl * 255.0
                in_w = w_lvl * 255.0
                gamma_lvl = _median_gamma(in_b, in_w)
                # Highlight-headroom guard: the window is derived from LUMA
                # tails but applied per RGB channel.  Raise the white point
                # until max-channel p95 maps <=0.94 (contrast headroom) and
                # max-channel p99.8 maps <=0.985 (0.2% any-channel budget),
                # then re-solve gamma to keep the median.
                for _ in range(3):
                    changed_win = False
                    for _tail, _cap in ((info.mxp95, 0.94), (info.mxp998, 0.985)):
                        if _tail <= b_lvl + 1e-6:
                            continue
                        _y = ((_tail - b_lvl) / max(w_lvl - b_lvl, 1e-4)) ** (1.0 / max(gamma_lvl, 0.05))
                        if _y <= _cap + 1e-4:
                            continue
                        _y_max = _cap ** gamma_lvl
                        _w_req = b_lvl + (_tail - b_lvl) / max(_y_max, 1e-4)
                        if _w_req > w_lvl + 1e-5:
                            w_lvl = min(1.0, _w_req)
                            in_w = w_lvl * 255.0
                            gamma_lvl = _median_gamma(in_b, in_w)
                            changed_win = True
                    if not changed_win:
                        break
                lvl_hl_eff = float(np.clip(
                    ((info.mxp95 - b_lvl) / max(w_lvl - b_lvl, 1e-4))
                    ** (1.0 / max(gamma_lvl, 0.05)), 0.0, 1.0))
                auto_levels_gain = min(gain_des, 1.0 / max(w_lvl - b_lvl, 1e-4))
        else:
            if info.p99 < 0.94 and info.clip_hi <= 0.005 and info.p998 >= 0.86:
                # Gentle white cleanup only when the image genuinely has a
                # near-white tone to anchor; still capped at 252 (<=1.2 % stretch).
                in_w = min(255.0, max(252.0, (info.p99 + 0.02) * 255.0))
            if in_b > 0.0 or in_w < 254.9:
                gamma_lvl = _median_gamma(in_b, in_w)
        b_scaled = round(_scale_val(in_b, s, 0.0), 1)
        w_scaled = round(_scale_val(in_w, s, 255.0), 1)
        g_scaled = round(1.0 + (gamma_lvl - 1.0) * s, 3)
        if b_scaled >= 3.0 or w_scaled < 254.0 or abs(g_scaled - 1.0) >= 0.01:
            adj["levels_curves"]["in_black"] = b_scaled
            adj["levels_curves"]["in_white"] = max(b_scaled + 20.0, w_scaled)
            if abs(g_scaled - 1.0) >= 0.01:
                adj["levels_curves"]["gamma"] = g_scaled
            changes.append(f"Levels {int(round(b_scaled))}–{int(round(adj['levels_curves']['in_white']))}")

    # ---- 4. Dynamic Range / Glare / Shadow-Highlight Recovery ----
    # Auto-Edit intentionally does not use Active D-Lighting: its guided-filter
    # shadow expansion lifts midtones across the whole frame and, stacked with
    # positive EV and shadow lift, made Auto-Edit look over-bright. Targeted
    # Highlight Protection + Shadow Lift below recover dynamic range without
    # changing the overall exposure.
    hl_prot = 0.0
    sh_prot = 0.0
    hardware_glare = bool(used_mode == "macro_product" and info.hardware_detected
                          and info.mxp998 > 0.82)
    if info.clip_luma > 0.004 or info.p95 > 0.84 or info.mxp998 > 0.93 or lvl_hl_eff > 0.86 or hardware_glare:
        # Base highlight protection on true luma clipping and the near-white
        # tail; a single saturated RGB channel (e.g. an LED/neon) is handled by
        # the max-channel Auto Levels/EV guards.  Keep the bright-but-unclipped
        # branch gentle so high-key cards don't lose their airy exposure.
        if info.clip_luma > 0.004 or lvl_hl_eff > 0.86:
            hl_prot = min(72.0, 8.0 + info.clip_luma * 1100.0
                          + max(0.0, info.p99 - 0.90) * 90.0
                          + max(0.0, info.p95 - 0.82) * 40.0
                          + max(0.0, lvl_hl_eff - 0.86) * 180.0)
        elif info.p95 > 0.84 or info.mxp998 > 0.93:
            hl_prot = min(16.0, 4.0 + max(0.0, info.p95 - 0.84) * 60.0
                          + max(0.0, info.mxp998 - 0.93) * 80.0)
        if hardware_glare:
            hl_prot = max(hl_prot, min(32.0, 8.0 + (info.mxp998 - 0.82) * 160.0))
        if used_mode == "card_document" and hl_prot > 0.0:
            hl_prot = min(76.0, hl_prot + 2.0)
    if (info.p05 < 0.10 or info.backlit_score > 0.32
            or (used_mode in ("portrait", "low_light", "card_document") and info.p25 < 0.26)):
        # Targeted shadow fill: base on the low-tones envelope plus extra lift for
        # genuinely backlit / high-DR scenes (bright highlight area + deep shadows).
        # This replaces global Active D-Lighting expansion, which lifted the whole
        # midtone range and caused the earlier over-bright look.
        backlit_fill = max(0.0, info.backlit_score - 0.28) * 42.0
        if (info.subject_luma > 0.0 and info.backlit_score > 0.28
                and info.subject_luma < info.mean_luma - 0.04):
            backlit_fill += float(np.clip((info.p95 - info.subject_luma) * 12.0, 0.0, 8.0))
        sh_prot = min(40.0, (0.25 - min(0.25, info.p25)) * 115.0 + backlit_fill)
        if used_mode == "card_document":
            sh_prot = min(16.0, sh_prot)  # keep black text ink crisp!
        elif used_mode == "low_light":
            sh_prot = min(sh_prot, 10.0)  # moody night: only a whisper of fill
        elif used_mode == "macro_product":
            # Dark PCB/case hardware: keep blacks black and colours clean.
            sh_prot = min(sh_prot * 0.45, 8.0)
        # A bright non-backlit frame doesn't need its darks opened, but a dark
        # subject against a bright window does (pass-15 accidentally zeroed it).
        if info.median_luma > 0.62 and info.backlit_score <= 0.32:
            sh_prot = 0.0
    # An EV lift already opens shadows; don't double-lift and wash the image out.
    if ev > 0.10:
        sh_prot *= 0.25
    # True-black/dark hardware shots: a large global shadow lift washes out colour
    # and turns black backgrounds grey; keep only a gentle lift there.
    if info.clip_lo > 0.08:
        sh_prot = 0.0
    elif info.clip_lo > 0.03 or (used_mode == "macro_product" and info.p05 <= 0.01):
        sh_prot = min(sh_prot * 0.3, 6.0)
    elif used_mode == "macro_product" and info.hardware_detected and info.clip_lo > 0.006:
        sh_prot = min(sh_prot * 0.45, 6.0)
    if flat_image:
        hl_prot = sh_prot = 0.0

    hl_s = round(_scale_val(hl_prot, s), 1)
    sh_s = round(_scale_val(sh_prot, s), 1)
    if hl_s >= 4.0:
        adj["light_color"]["highlight"] = hl_s
        changes.append(f"Highlight Protection +{int(round(hl_s))}")
    if sh_s >= 4.0:
        adj["light_color"]["shadow"] = sh_s
        changes.append(f"Shadow Lift +{int(round(sh_s))}")

    # ---- 5. Picture Control (Contrast, Clarity, Saturation, Fine/Mid Sharpening) ----
    pc = adj["picture_control"]
    contrast = 0.0
    clarity = 0.0
    sat = 0.0
    pc_sharp = 0.0
    pc_mid_sharp = 0.0

    # Adaptive focus deficit factor (0.0 when tack-sharp, up to 1.0 when soft)
    softness = float(np.clip((72.0 - info.sharpness_score) / 45.0, 0.0, 1.0))
    noise_damp = float(np.clip(1.0 - info.noise_score / 105.0, 0.30, 1.0))
    hardware_mode = used_mode == "macro_product" and info.hardware_detected
    # High-key / near-clipped scenes: ease contrast and clarity pushes so bright
    # areas don't clip further.  Include the post-Auto-Levels max-channel tail.
    hl_guard = float(np.clip(
        1.0 - max(0.0, max(info.p95, lvl_hl_eff, min(info.mxp95, 0.94)) - 0.82) * 3.5,
        0.35, 1.0))

    if used_mode == "card_document":
        # Card/text recipe: enough clarity/USM for legibility without 3–6x noise
        # amplification, halos or paper-white clipping (measured on card corpus).
        contrast = 10.0 if info.dynamic_span < 0.82 else 6.0
        clarity = (12.0 + 10.0 * softness) * noise_damp
        pc_sharp = (1.8 + 1.8 * softness) * noise_damp
        pc_mid_sharp = 0.0
        if info.mean_sat < 0.10:
            sat = 0.0
        elif info.mean_sat < 0.26:
            sat = 6.0
        elif info.mean_sat > 0.55:
            sat = -5.0
    elif used_mode == "portrait":
        contrast = 5.0 if info.dynamic_span < 0.80 else 2.0
        clarity = 3.0 * noise_damp  # keep skin flattering & smooth
        pc_sharp = (1.3 + 1.0 * softness) * noise_damp
        if info.mean_sat > 0.40:
            sat = -5.0
        else:
            sat = 3.0 if info.mean_sat < 0.25 else 0.0
        if s >= 0.45:
            adj["portrait"]["skin_softening"] = "weak"
            changes.append("Skin Softening: Low")
    elif used_mode == "landscape":
        contrast = 8.0 if info.dynamic_span < 0.86 else 4.5
        clarity = (10.0 + 7.0 * softness) * noise_damp
        pc_sharp = (1.8 + 1.6 * softness) * noise_damp
        pc_mid_sharp = 1.0 * noise_damp
        # Color Booster already adds saturation; keep PC saturation small so the
        # combined gain doesn't over-saturate landscapes.
        sat = max(0.0, min(5.0, (0.36 - info.mean_sat) * 22.0))
        cb_raw = 7.0 if info.mean_sat < 0.32 else 3.0
        # Color Booster boosts value after Shadow/Highlight; ease it when the
        # frame/highlights are already near clipping.
        cb_val = round(min(10.0, _scale_val(cb_raw, s) * (0.55 + 0.45 * hl_guard)), 1)
        if cb_val >= 4.0:
            adj["color_booster"]["type"] = "nature"
            adj["color_booster"]["amount"] = cb_val
            changes.append(f"Color Booster (Nature) +{int(round(cb_val))}")
    elif used_mode == "outdoor_urban":
        # City / travel / outdoor architecture: crisp structure without pushing
        # brick, glass, sculpture or sky tint saturation; keep highlight detail
        # in bright overcast/hazy skies and open shade in streets.
        contrast = 6.5 if info.dynamic_span < 0.86 else 3.5
        clarity = (9.0 + 6.0 * softness) * noise_damp
        pc_sharp = (1.6 + 1.4 * softness) * noise_damp
        pc_mid_sharp = 0.8 * noise_damp
        sat = max(0.0, min(3.0, (0.30 - info.mean_sat) * 16.0))
    elif used_mode == "low_light":
        # Night/indoor low light: lift gently, keep contrast natural, don't
        # oversaturate noisy chroma or sharpen noise into grit.
        contrast = 3.5
        clarity = 3.5 * noise_damp
        pc_sharp = (0.8 + 0.8 * softness) * noise_damp
        sat = 3.0 if (info.mean_sat < 0.18 and info.p90_sat < 0.45) else 0.0
    elif used_mode == "macro_product":
        if hardware_mode:
            # Electronics (motherboards, GPUs, PC interiors): accurate colour and
            # readable detail matter more than "pop". Saturation and WB are left
            # untouched; clarity/contrast are moderate so blacks don't crush and
            # neon desk mats/red slots don't get pushed into garish territory.
            contrast = 4.0 if info.dynamic_span < 0.85 else 2.0
            clarity = (6.0 + 4.0 * softness) * noise_damp
            pc_sharp = (1.0 + 1.0 * softness) * noise_damp
            pc_mid_sharp = (0.5 + 0.3 * softness) * noise_damp
            sat = 0.0
        else:
            contrast = 8.0 if info.dynamic_span < 0.85 else 4.0
            clarity = (11.0 + 8.0 * softness) * noise_damp
            pc_sharp = (1.6 + 1.6 * softness) * noise_damp
            pc_mid_sharp = 0.8 * noise_damp
            sat = max(0.0, min(5.0, (0.30 - info.mean_sat) * 20.0))
    else:  # general
        contrast = 6.5 if info.dynamic_span < 0.82 else 3.5
        clarity = (8.0 + 6.0 * softness) * noise_damp
        pc_sharp = (1.2 + 1.4 * softness) * noise_damp
        pc_mid_sharp = 0.7 * noise_damp
        # Gentle colour lift only for genuinely muted frames. The old +18 boost
        # made ordinary scenes and low-light chroma look garish and blotchy.
        sat = max(0.0, min(6.0, (0.30 - info.mean_sat) * 26.0))

    # RawTherapee-style contrast/saturation coupling: restoring contrast on a
    # low-contrast frame makes colours read a little richer; modest only so
    # hazy landscapes/skin don't turn garish. Skip hardware/card/low-light/portrait.
    if (auto_levels_gain > 1.02 and not hardware_mode
            and used_mode not in ("card_document", "low_light", "portrait")):
        sat = float(min(10.0, sat + (auto_levels_gain - 1.0) * 18.0))
    # Auto Levels already restores local/global contrast on low-contrast frames;
    # don't stack the full Picture Control contrast push on top (it caused
    # median drift and clipped highlights after the Levels stage).
    if auto_levels_gain > 1.02:
        contrast *= 1.0 - 0.30 * min(1.0, (auto_levels_gain - 1.0) / 0.30)
    if low_key_outdoor:
        # Dusk/night city frame: keep the mood and protect already-crushed blacks.
        contrast *= 0.55
        clarity *= 0.55
        pc_sharp *= 0.75
    if high_key:
        # Snow/fog/white-studio: keep the airy exposure instead of pushing
        # contrast/clarity into a mid-grey look or clipping the bright tail.
        contrast *= 0.75
        clarity *= 0.75
        pc_sharp *= 0.85

    # Monochrome images don't benefit from saturation boosts (and skin detection
    # is colour-based so portrait mode isn't selected here).
    if info.mean_sat < 0.02 and info.dynamic_span > 0.04 and info.sky_fraction < 0.01:
        sat = 0.0
    if flat_image:
        contrast = clarity = sat = pc_sharp = pc_mid_sharp = 0.0
    contrast *= hl_guard
    clarity *= (0.80 + 0.20 * hl_guard)
    sat *= (0.70 + 0.30 * hl_guard)
    pc["contrast"] = round(_scale_val(contrast, s), 1)
    pc["clarity"] = round(_scale_val(clarity, s), 1)
    pc["saturation"] = round(_scale_val(sat, s), 1)
    pc["sharpening"] = round(_scale_val(pc_sharp, s), 1)
    pc["mid_sharp"] = round(_scale_val(pc_mid_sharp, s), 1)

    if abs(pc["contrast"]) >= 2.0:
        changes.append(f"Contrast {pc['contrast']:+.0f}")
    if abs(pc["clarity"]) >= 3.0:
        changes.append(f"Clarity {pc['clarity']:+.0f}")
    if abs(pc["saturation"]) >= 3.0:
        changes.append(f"Saturation {pc['saturation']:+.0f}")
    if pc["sharpening"] >= 0.8:
        changes.append(f"Sharpening +{pc['sharpening']:.1f}")

    # ---- 6. Precision Unsharp Mask for Card/Document text legibility & soft images ----
    usm_amt = 0.0
    usm_rad = 1.0
    usm_thr = int(round(np.clip(2.0 + info.noise_score * 0.16, 2.0, 16.0)))
    if used_mode == "card_document":
        # Tight radius USM crispens small printed card text & fine borders cleanly
        usm_amt = (38.0 + 42.0 * softness) * noise_damp * 0.5
        usm_rad = 0.9 if softness < 0.45 else 1.25
        usm_thr = max(usm_thr, 5)
    elif hardware_mode:
        # Skip extra USM unless clearly soft; keep threshold high so PCB traces,
        # silkscreen text and sensor noise aren't turned into crunch.
        if softness >= 0.35:
            usm_amt = (8.0 + 8.0 * softness) * noise_damp
        usm_thr = max(usm_thr, 6)
    elif used_mode == "macro_product":
        usm_amt = (13.0 + 14.0 * softness) * noise_damp
        usm_rad = 1.0
    elif used_mode == "low_light":
        if softness >= 0.45:
            usm_amt = (10.0 + 12.0 * softness) * noise_damp
        usm_thr = max(usm_thr, 6)
    elif softness >= 0.40:
        usm_amt = (10.0 + 14.0 * softness) * noise_damp
        usm_rad = 1.0
    if used_mode == "portrait" and adj["portrait"].get("skin_softening", "off") != "off":
        usm_amt *= 0.35   # avoid softening skin then re-sharpening the texture
    if info.clip_luma > 0.0 or lvl_hl_eff > 0.86:
        usm_amt *= (0.50 + 0.50 * hl_guard)   # don't add micro-clip at the bright tail
    if flat_image:
        usm_amt = 0.0

    usm_s = round(_scale_val(usm_amt, s), 1)
    if usm_s >= 8.0:
        adj["sharpness"]["mode"] = "unsharp"
        adj["sharpness"]["amount"] = float(min(90.0, usm_s))
        adj["sharpness"]["radius"] = float(usm_rad)
        adj["sharpness"]["threshold"] = float(usm_thr)
        usm_label = "Text USM" if used_mode == "card_document" else "Detail USM"
        changes.append(f"{usm_label} {int(round(usm_s))}% (R {usm_rad:.1f}, T {usm_thr})")

    # ---- 7. Adaptive Noise Reduction (scaled to measured noise floor) ----
    if (not flat_image) and (info.noise_score >= 22.0 or used_mode == "low_light"):
        nr_lum = float(np.clip((info.noise_score - 16.0) * 0.72, 0.0, 58.0))
        nr_col = float(np.clip((info.noise_score - 12.0) * 0.85, 0.0, 62.0))
        if used_mode == "card_document":
            nr_lum *= 0.65  # preserve fine printed text strokes!
        elif used_mode == "macro_product" and info.hardware_detected:
            # Keep small coloured PCB parts (red slots, capacitors, LEDs) from
            # being smeared/desaturated by heavy chroma NR on high-ISO shots.
            nr_lum *= 0.85
            nr_col = min(nr_col, 28.0)
        nr_lum_s = round(_scale_val(nr_lum, s), 1)
        nr_col_s = round(_scale_val(nr_col, s), 1)
        if nr_lum_s >= 5.0 or nr_col_s >= 6.0:
            adj["noise_reduction"]["method"] = "camera_compatible"
            adj["noise_reduction"]["luminance"] = nr_lum_s
            adj["noise_reduction"]["color"] = nr_col_s
            adj["noise_reduction"]["edge"] = 35.0 if used_mode == "card_document" else 22.0
            ai_used = False
            if ai_denoise and s > 0.0:
                _mid = str(ai_model or "nafnet").strip().lower()
                if _mid not in ("nafnet", "nind"):
                    _mid = "nafnet"
                try:
                    from . import neural_denoise as _ND
                    _ai_ok = _ND.is_available(_mid)
                except Exception:  # noqa: BLE001
                    _ai_ok = False
                if _ai_ok:
                    _blend = round(float(np.clip(50.0 * s, 0.0, 100.0)), 1)
                    adj["noise_reduction"]["ai_model"] = _mid
                    adj["noise_reduction"]["ai_blend"] = _blend
                    _ai_name = "NAFNet width-32" if _mid == "nafnet" else "NIND UNet"
                    changes.append(f"AI Denoise: {_ai_name} ({int(round(_blend))}% blend)")
                    ai_used = True
                else:
                    _ai_name = "NAFNet width-32" if _mid == "nafnet" else "NIND UNet"
                    findings.append(f"AI Denoise ({_ai_name}) unavailable — using classical noise reduction")
            if not ai_used:
                changes.append(f"Noise Reduction (Lum {int(round(nr_lum_s))}, Col {int(round(nr_col_s))})")

    # ---- 8. Optional Auto-Straighten, Card Perspective Deskew & Auto-Crop ----
    if (not flat_image) and include_straighten and 0.5 <= abs(info.tilt_deg) <= 8.0:
        # tilt_deg uses the same sign convention as ops.apply_geometry straighten
        # (verified: rotating a card +3° yields tilt -3°, applied straighten -3°
        # brings it back to 0° — negating doubles the tilt instead).
        st_delta = round(_scale_val(info.tilt_deg, s), 2)
        cur_st = float(adj["geometry"].get("straighten", 0.0) or 0.0)
        st_deg = max(-45.0, min(45.0, round(cur_st + st_delta, 2)))
        if abs(st_delta) >= 0.35:
            adj["geometry"]["straighten"] = st_deg
            changes.append(f"Auto-Straighten {st_delta:+.1f}°")

    if (not flat_image) and (include_straighten or include_card_crop) and info.card_rect_found:
        kh = round(_scale_val(info.keystone_h, s), 1)
        kv = round(_scale_val(info.keystone_v, s), 1)
        if abs(kh) >= 2.5 or abs(kv) >= 2.5:
            # Preserve any manual perspective already in base_adj: auto-deskew
            # adds to it instead of overwriting manual framing.
            cur_ph = float(adj["geometry"].get("perspective_h", 0.0) or 0.0)
            cur_pv = float(adj["geometry"].get("perspective_v", 0.0) or 0.0)
            adj["geometry"]["perspective_h"] = float(np.clip(cur_ph + kh, -45.0, 45.0))
            adj["geometry"]["perspective_v"] = float(np.clip(cur_pv + kv, -45.0, 45.0))
            changes.append(f"Auto-Deskew Card (H {kh:+.0f}, V {kv:+.0f})")

    if (not flat_image) and include_card_crop and info.card_rect_found and info.card_crop is not None and s >= 0.25 and adj["geometry"].get("crop") is None:
        if geometry_applied:
            # Baseline RGB already had the user's geometry (straighten/keystone)
            # rendered, so the detected card ROI is already in output space.
            mapped = info.card_crop
        else:
            mapped = _map_card_crop_through_warp(rgb, info.card_crop, adj["geometry"],
                                                 card_quad=info.card_quad)
        cx, cy, cw, ch = mapped
        # Scale crop strength from full-frame [0,0,1,1] to the detected card ROI.
        cx = cx * s
        cy = cy * s
        cw = 1.0 - (1.0 - cw) * s
        ch = 1.0 - (1.0 - ch) * s
        if cw < 0.96 or ch < 0.96:
            adj["geometry"]["crop"] = [round(float(cx), 4), round(float(cy), 4),
                                       round(float(cw), 4), round(float(ch), 4)]
            changes.append("Auto-Crop Card Frame")

    if not changes:
        changes.append("Image already well balanced (no major edits needed)")

    return AutoEditProposal(
        detected_scene=info.detected_scene,
        used_mode=used_mode,
        strength=float(np.clip(strength_f, 0.0, 100.0)),
        analysis=info,
        findings=findings,
        changes_summary=changes,
        adjustments=A.normalize(adj),
    )
