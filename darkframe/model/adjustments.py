"""Adjustment model.

A single `Adjustments` value object describes every non-destructive edit that
Darkframe applies to an image.  It groups controls into familiar editing
palettes (exposure, white balance, Picture Control, curves, detail and so on)
while all processing is implemented independently in this project.

The structure is plain JSON-compatible data so it can be stored in XMP
sidecars, presets and the catalog without conversion.
"""
from __future__ import annotations

import copy
import json
import math
import os
import threading
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

#: Picture Control base styles.  Each style is a set of base tone/colour
#: parameters; see engine/ops.py for the math.
STANDARD_PICTURE_CONTROLS = [
    "camera",     # keep camera Picture Control look (JPEG as shot / raw default)
    "auto",
    "standard",
    "neutral",
    "vivid",
    "portrait",
    "rich_tone_portrait",
    "landscape",
    "flat",
]

MONOCHROME_CONTROLS = [
    "monochrome",
    "deep_tone_monochrome",
    "flat_monochrome",
]

CREATIVE_PICTURE_CONTROLS = [
    "dream",
    "morning",
    "pop",
    "sunday",
    "somber",
    "dramatic",
    "silence",
    "bleached",
    "melancholic",
    "pure",
    "denim",
    "toy",
    "sepia",
    "blue",
    "red",
    "pink",
    "charcoal",
    "graphite",
    "binary",
    "carbon",
]

PICTURE_CONTROLS = STANDARD_PICTURE_CONTROLS + MONOCHROME_CONTROLS + CREATIVE_PICTURE_CONTROLS

PICTURE_CONTROL_LABELS = {
    "camera": "Camera compatible (Original)",
    "auto": "Auto",
    "standard": "Standard",
    "neutral": "Neutral",
    "vivid": "Vivid",
    "portrait": "Portrait",
    "rich_tone_portrait": "Rich Tone Portrait",
    "landscape": "Landscape",
    "flat": "Flat",
    "monochrome": "Monochrome",
    "deep_tone_monochrome": "Deep Tone Monochrome",
    "flat_monochrome": "Flat Monochrome",
    "dream": "Dream",
    "morning": "Morning",
    "pop": "Pop",
    "sunday": "Sunday",
    "somber": "Somber",
    "dramatic": "Dramatic",
    "silence": "Silence",
    "bleached": "Bleached",
    "melancholic": "Melancholic",
    "pure": "Pure",
    "denim": "Denim",
    "toy": "Toy",
    "sepia": "Sepia",
    "blue": "Blue",
    "red": "Red",
    "pink": "Pink",
    "charcoal": "Charcoal",
    "graphite": "Graphite",
    "binary": "Binary",
    "carbon": "Carbon",
}

PICTURE_CONTROL_GROUPS = [
    ("Standard", STANDARD_PICTURE_CONTROLS),
    ("Monochrome", MONOCHROME_CONTROLS),
    ("Creative Picture Controls", CREATIVE_PICTURE_CONTROLS),
]

WHITE_BALANCE_MODES = [
    ("camera", "Keep camera value"),
    ("auto", "Calculate Automatically"),
    ("natural_light_auto", "Natural Light Auto"),
    ("incandescent", "Incandescent"),
    ("fluorescent", "Fluorescent"),
    ("fluorescent_sodium", "Fluorescent — Sodium-vapor Mixed"),
    ("fluorescent_warm_white", "Fluorescent — Warm-white"),
    ("fluorescent_white", "Fluorescent — White"),
    ("fluorescent_cool_white", "Fluorescent — Cool-white"),
    ("fluorescent_day_white", "Fluorescent — Day White"),
    ("fluorescent_daylight", "Fluorescent — Daylight"),
    ("high_cri_fluorescent", "High CRI Fluorescent"),
    ("high_cri_3000", "High CRI Fluorescent — 3000 K"),
    ("high_cri_3500", "High CRI Fluorescent — 3500 K"),
    ("high_cri_4000", "High CRI Fluorescent — 4000 K"),
    ("high_cri_5000", "High CRI Fluorescent — 5000 K"),
    ("high_cri_6500", "High CRI Fluorescent — 6500 K"),
    ("direct_sunlight", "Direct Sunlight"),
    ("cloudy", "Cloudy"),
    ("shade", "Shade"),
    ("flash", "Flash"),
    ("underwater", "Underwater"),
    ("sodium", "Sodium-vapor Lamps"),
    ("color_temperature", "Color Temperature"),
    ("gray_point", "Use Gray Point"),
]

WB_PRESET_TEMPS = {
    "incandescent": 2850,
    "fluorescent": 3800,
    "fluorescent_sodium": 2700,
    "fluorescent_warm_white": 3000,
    "fluorescent_white": 3700,
    "fluorescent_cool_white": 4200,
    "fluorescent_day_white": 5000,
    "fluorescent_daylight": 6500,
    "high_cri_fluorescent": 4800,
    "high_cri_3000": 3000,
    "high_cri_3500": 3500,
    "high_cri_4000": 4000,
    "high_cri_5000": 5000,
    "high_cri_6500": 6500,
    "direct_sunlight": 5200,
    "cloudy": 6000,
    "shade": 7000,
    "flash": 5500,
    "underwater": 7500,
    "sodium": 2700,
}

#: Subtle green(-)/magenta(+) tint offsets (-100..100 scale) for non-Planckian
#: illuminants so fluorescent vs High-CRI vs sodium/underwater presets are accurate.
WB_PRESET_TINTS = {
    "fluorescent": 22.0,
    "fluorescent_sodium": 18.0,
    "fluorescent_warm_white": 24.0,
    "fluorescent_white": 26.0,
    "fluorescent_cool_white": 28.0,
    "fluorescent_day_white": 22.0,
    "fluorescent_daylight": 18.0,
    "high_cri_fluorescent": 3.0,
    "high_cri_3000": 2.0,
    "high_cri_3500": 2.0,
    "high_cri_4000": 3.0,
    "high_cri_5000": 2.0,
    "high_cri_6500": 1.0,
    "underwater": 24.0,
    "sodium": -10.0,
}

ADL_LEVELS = [
    ("off", "Off"),
    ("low", "Low"),
    ("normal", "Normal"),
    ("high", "High"),
    ("extra_high1", "Extra High 1"),
    ("extra_high2", "Extra High 2"),
    ("auto", "Auto"),
]

ADL_STRENGTH = {
    "off": 0.0, "low": 0.22, "normal": 0.42, "high": 0.62,
    "extra_high1": 0.80, "extra_high2": 1.0, "auto": 0.45,
}

NOISE_METHODS = [
    ("camera_compatible", "Camera's noise reduction"),
    ("faster", "Faster"),
    ("better", "Better Quality"),
    ("better2013", "Better Quality 2013"),
]

SOFTENING_LEVELS = [
    ("off", "Off"), ("weak", "Low"), ("standard", "Standard"),
    ("strong", "High"), ("natural", "Original Value"),
]

TONING_MODES = [
    ("bw", "B&W"), ("sepia", "Sepia"), ("cyanotype", "Cyanotype"),
    ("blue_green", "Blue-green"), ("red", "Red"), ("yellow", "Yellow"),
    ("green", "Green"), ("blue", "Blue"), ("purple_blue", "Purple-blue"),
    ("red_purple", "Reddish-purple"),
]

MONO_FILTERS = [
    ("none", "None"), ("yellow", "Yellow"), ("orange", "Orange"),
    ("red", "Red"), ("green", "Green"),
]

COLOR_MIXER_NAMES = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]

COLOR_MIXER_LABELS = {
    "red": "Red", "orange": "Orange", "yellow": "Yellow", "green": "Green",
    "cyan": "Cyan", "blue": "Blue", "purple": "Purple", "magenta": "Magenta",
}

#: Aspect-ratio presets for the crop tool.
CROP_ASPECTS = [
    ("Free", None),
    ("Original", "original"),
    ("Custom", "custom"),
    ("1 : 1", (1, 1)),
    ("16 : 9", (16, 9)),
    ("4 : 3", (4, 3)),
    ("Postcard (3 : 2)", (3, 2)),
    ("2 : 3", (2, 3)),
    ("3 : 4", (3, 4)),
    ("9 : 16", (9, 16)),
    ("Letter (11 : 8.5)", (11, 8.5)),
    ("L Size (10 : 7)", (10, 7)),
    ("A3 / A4 (1.41 : 1)", (1.4142, 1)),
    ("B4 / B5 (1.41 : 1)", (1.4142, 1)),
    ("22 × 18 (11 : 9)", (11, 9)),
    ("4P (6 : 5)", (6, 5)),
    ("6P (5 : 4)", (5, 4)),
    ("4 : 5", (4, 5)),
    ("2 : 1", (2, 1)),
]

#: User-visible adjustment sections (key -> display label) for selective copy/paste.
ADJUSTMENT_SECTIONS = [
    ("exposure", "Exposure Comp."),
    ("white_balance", "White Balance"),
    ("picture_control", "Picture Control"),
    ("active_dlighting", "Active D-Lighting"),
    ("color_booster", "Color Booster"),
    ("levels_curves", "Levels & Tone Curves"),
    ("lch", "LCH (Lightness, Chroma, Hue)"),
    ("light_color", "Light & Color"),
    ("sharpness", "Sharpness Adjustment"),
    ("noise_reduction", "Noise Reduction"),
    ("lens", "Camera and Lens Corrections"),
    ("geometry", "Adjust Composition"),
    ("retouch", "Touch-up / Retouch"),
    ("portrait", "Portrait Enhancements"),
]

USM_CHANNELS = [
    ("rgb", "RGB"),
    ("red", "Red"),
    ("green", "Green"),
    ("blue", "Blue"),
    ("cyan", "Cyan"),
    ("magenta", "Magenta"),
    ("yellow", "Yellow"),
]

LCH_HUE_RANGES = [
    (60, "±30° (60° range)"),
    (120, "±60° (120° range)"),
    (180, "±90° (180° range)"),
]


def _mixer_default():
    return {name: {"hue": 0.0, "saturation": 0.0, "brightness": 0.0}
            for name in COLOR_MIXER_NAMES}


def default_adjustments() -> dict:
    """Return a fresh default (no-op) adjustment tree."""
    return {
        "version": 2,
        # per-palette enable toggles
        "enabled": {k: True for k in (
            "exposure", "white_balance", "picture_control", "active_dlighting",
            "color_booster", "levels_curves", "lch", "light_color", "sharpness",
            "noise_reduction", "lens", "geometry", "retouch", "portrait")},
        "exposure": {"ev": 0.0},
        "white_balance": {
            "mode": "camera", "temp": 5500.0, "tint": 0.0,
            "fine_temp": 0.0, "fine_tint": 0.0, "gray_point": None,
        },
        "picture_control": {
            "name": "camera", "apply": 100.0,
            "quick": 0.0, "contrast": 0.0, "brightness": 0.0,
            "saturation": 0.0, "hue": 0.0, "clarity": 0.0,
            "quick_sharp": 0.0, "sharpening": 0.0, "mid_sharp": 0.0,
            "highlight": 0.0, "shadow": 0.0,
            "white_level": 0.0, "black_level": 0.0,
            "curve": [], "filter": "none", "toning": "bw",
            "color_mode": "mode1",
            "blender": _mixer_default(),
            "grading": {
                "shadow": {"hue": 0.0, "chroma": 0.0, "brightness": 0.0},
                "midtone": {"hue": 0.0, "chroma": 0.0, "brightness": 0.0},
                "highlight": {"hue": 0.0, "chroma": 0.0, "brightness": 0.0},
                "balance": 0.0, "blending": 50.0,
            },
        },
        "active_dlighting": "off",
        "color_booster": {"amount": 0.0, "type": "nature"},
        "levels_curves": {
            "rgb": [[0, 0], [255, 255]], "red": [[0, 0], [255, 255]],
            "green": [[0, 0], [255, 255]], "blue": [[0, 0], [255, 255]],
            "in_black": 0.0, "in_white": 255.0, "gamma": 1.0,
            "out_black": 0.0, "out_white": 255.0,
        },
        "lch": {
            "master": [],
            "lightness": {},
            "chroma": {},   # band -> [[x0,y0],[x1,y1]...] in 0..1 domain
            "hue": {},
            "hue_range": 60,
            "exclude_gray": False,
        },
        "light_color": {
            "brightness": 0.0, "contrast": 0.0, "highlight": 0.0,
            "shadow": 0.0, "dlighting_hs": 0.0, "saturation": 0.0,
        },
        "sharpness": {
            "mode": "sharpening",   # "sharpening" (quick) | "unsharp" | "off"
            "amount": 0.0, "radius": 1.0, "threshold": 0.0,
            "channels": {"rgb": 100.0},
        },
        "noise_reduction": {
            "luminance": 0.0, "color": 0.0, "sharpness": 0.0,
            "method": "better", "edge": 0.0, "astro": 0.0, "moire": 0.0,
            # Optional neural denoise override (Auto-Edit): model id "" | "nafnet" | "nind"
            # and blend percentage with the original pixels (50 = balanced default).
            "ai_model": "", "ai_blend": 50.0,
        },
        "lens": {
            "auto_distortion": "off", "distortion": 0.0,
            "lateral_ca": 0.0, "axial_ca": 0.0, "vignette": 0.0,
            "fisheye": False, "pf_flare": 0.0, "diffraction": 0.0,
        },
        "geometry": {
            "rotation": 0, "flip_h": False, "flip_v": False,
            "straighten": 0.0, "crop": None,
            "aspect": "Free", "custom_aspect": [3.0, 2.0],
            "perspective_h": 0.0, "perspective_v": 0.0,
            "include_no_data": False,
        },
        "retouch": {
            "spots": [], "control_points": [],
            "dust_off": {"ref": None, "intensity": 50.0},
            "brush_radius": 0.02, "cp_colour_gate": True,
        },
        "portrait": {
            "skin_softening": "off",
            "balance": {"brightness": 0.0, "hue": 0.0},
            "red_eye": {"auto": False, "regions": []},
            "ui_red_eye_radius": 0.02,
        },
    }


def deep_merge(base, override):
    """Recursively merge `override` into `base` (in place) and return base."""
    if not isinstance(override, dict) or not isinstance(base, dict):
        return copy.deepcopy(override)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _finite_float(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _clean_curve(val, lo: float | None = None, hi: float | None = None):
    """Validate a [[x, y], ...] curve; returns a clean list of float pairs."""
    if not isinstance(val, (list, tuple)):
        return []
    out = []
    for pt in val:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            continue
        if isinstance(pt[0], bool) or isinstance(pt[1], bool):
            continue
        try:
            x = float(pt[0]); y = float(pt[1])
        except (TypeError, ValueError, OverflowError):
            continue
        if x != x or y != y or x in (float("inf"), float("-inf")) or y in (float("inf"), float("-inf")):
            continue
        if lo is not None and x < lo:
            x = lo
        if hi is not None and x > hi:
            x = hi
        # Preserve int/float types so default trees round-trip byte-identically.
        xo = pt[0] if isinstance(pt[0], int) and float(x) == float(pt[0]) else x
        yo = pt[1] if isinstance(pt[1], int) and float(y) == float(pt[1]) else y
        out.append([xo, yo])
    return out


def _sanitize_against(base, over):
    """Recursively validate `over` against the default tree's types/shapes."""
    if isinstance(base, dict):
        out = copy.deepcopy(base)
        if not isinstance(over, dict):
            return out
        for k, v in over.items():
            if k in base:
                out[k] = _sanitize_against(base[k], v)
            else:
                out[k] = copy.deepcopy(v)  # preserve legacy/unknown keys (e.g. retouch.red_eye)
        return out
    if isinstance(base, list):
        if not isinstance(over, (list, tuple)):
            return copy.deepcopy(base)
        return copy.deepcopy(list(over))
    if isinstance(base, bool):
        return over if isinstance(over, bool) else base
    if isinstance(base, (int, float)):
        if isinstance(over, bool) or not isinstance(over, (int, float)):
            return base
        try:
            v = float(over)
        except (TypeError, ValueError, OverflowError):
            return base
        if v != v or v in (float("inf"), float("-inf")):
            return base
        return int(v) if isinstance(base, int) and not isinstance(base, bool) else v
    if isinstance(base, str):
        return over if isinstance(over, str) else base
    if base is None:
        if over is None or isinstance(over, (str, int, float, bool, list, dict)):
            return copy.deepcopy(over)
        return None
    return copy.deepcopy(base)


def normalize(adj: dict | None) -> dict:
    """Return a complete, type-safe adjustment tree: defaults merged with `adj`.

    Malformed/hand-edited/legacy trees are coerced section-by-section against
    the default schema (wrong-typed dicts/lists/scalars and nested nulls fall
    back to defaults) so a corrupt sidecar or preset can never crash develop.
    """
    d = default_adjustments()
    if isinstance(adj, dict):
        clean = {k: v for k, v in adj.items()
                 if not (v is None and isinstance(d.get(k), dict))}
        d = _sanitize_against(d, clean)
        # Backwards compatibility: migrate legacy retouch.red_eye into portrait.red_eye
        legacy_rt = d.get("retouch")
        if isinstance(legacy_rt, dict) and "red_eye" in legacy_rt:
            leg_re = legacy_rt.pop("red_eye")
            port_re = d["portrait"].setdefault("red_eye", {"auto": False, "regions": []})
            if not isinstance(port_re, dict):
                port_re = {"auto": False, "regions": []}
                d["portrait"]["red_eye"] = port_re
            if isinstance(leg_re, dict):
                if leg_re.get("auto"):
                    port_re["auto"] = True
                if leg_re.get("regions") and not port_re.get("regions"):
                    port_re["regions"] = copy.deepcopy(list(leg_re["regions"]))
        if "version" in d:
            d["version"] = 2
    # Ensure portrait.red_eye always has canonical structure
    pre = d["portrait"].setdefault("red_eye", {"auto": False, "regions": []})
    if not isinstance(pre, dict):
        pre = {"auto": False, "regions": []}
        d["portrait"]["red_eye"] = pre
    pre.setdefault("auto", False)
    if not isinstance(pre.get("regions"), list):
        pre["regions"] = []
    clean_regions = []
    for reg in pre["regions"]:
        if not isinstance(reg, dict):
            continue
        try:
            rx, ry = float(reg.get("x", 0.5)), float(reg.get("y", 0.5))
            rr = float(reg.get("r", 0.02))
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(v) for v in (rx, ry, rr)) or rr <= 0:
            continue
        item = copy.deepcopy(reg)
        item["x"] = max(0.0, min(1.0, rx))
        item["y"] = max(0.0, min(1.0, ry))
        item["r"] = max(0.001, min(0.5, rr))
        clean_regions.append(item)
    pre["regions"] = clean_regions
    # guarantee every picture-control mixer band exists
    mix = d["picture_control"].setdefault("blender", {})
    if not isinstance(mix, dict):
        mix = {}
    clean_mix = {}
    for name in COLOR_MIXER_NAMES:
        band = mix.get(name)
        if not isinstance(band, dict):
            band = {"hue": 0.0, "saturation": 0.0, "brightness": 0.0}
        band = {"hue": band.get("hue", 0.0), "saturation": band.get("saturation", 0.0),
                "brightness": band.get("brightness", 0.0)}
        clean_mix[name] = band
    d["picture_control"]["blender"] = clean_mix
    # sanitize list-shaped curves and geometry/retouch structures
    pc = d.get("picture_control") or {}
    pc["curve"] = _clean_curve(pc.get("curve"), 0.0, 255.0)
    lc_s = d.get("levels_curves") or {}
    for ch in ("rgb", "red", "green", "blue"):
        pts = _clean_curve(lc_s.get(ch), 0.0, 255.0)
        lc_s[ch] = pts if len(pts) >= 2 else [[0, 0], [255, 255]]
    lch = d.get("lch") or {}
    lch["master"] = _clean_curve(lch.get("master"), 0.0, 1.0)
    for band_key in ("lightness", "chroma", "hue"):
        bd = lch.get(band_key)
        if not isinstance(bd, dict):
            lch[band_key] = {}
            continue
        cleaned_bd = {}
        for bk, pts in bd.items():
            cpts = _clean_curve(pts, 0.0, 1.0)
            if cpts:
                cleaned_bd[str(bk)] = cpts
        lch[band_key] = cleaned_bd
    geom = d.get("geometry") or {}
    crop = geom.get("crop")
    if crop is not None:
        if (isinstance(crop, (list, tuple)) and len(crop) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in crop)):
            cv = [float(v) for v in crop]
            # NaN/inf crop values crash the geometry stage with ValueError/OverflowError.
            if all(math.isfinite(v) for v in cv) and cv[2] > 0.0 and cv[3] > 0.0:
                geom["crop"] = cv
            else:
                geom["crop"] = None
        else:
            geom["crop"] = None
    ca = geom.get("custom_aspect")
    if (not isinstance(ca, (list, tuple)) or len(ca) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       and math.isfinite(float(v)) and float(v) > 0 for v in ca)):
        geom["custom_aspect"] = [3.0, 2.0]
    else:
        geom["custom_aspect"] = [float(ca[0]), float(ca[1])]
    wb = d.get("white_balance") or {}
    gp = wb.get("gray_point")
    if gp is not None:
        _gpv = [_finite_float(v) for v in gp] if isinstance(gp, (list, tuple)) and len(gp) == 2 else None
        if _gpv is not None and all(v is not None for v in _gpv):
            wb["gray_point"] = [max(0.0, min(1.0, _gpv[0])),
                                max(0.0, min(1.0, _gpv[1]))]
        else:
            wb["gray_point"] = None
    exp = d.get("exposure") or {}
    try:
        ev = float(exp.get("ev", 0.0))
    except (TypeError, ValueError, OverflowError):
        ev = 0.0
    if not math.isfinite(ev):
        ev = 0.0
    exp["ev"] = max(-5.0, min(5.0, ev))
    sharp = d.get("sharpness") or {}
    chans = sharp.get("channels")
    clean_ch = {}
    if isinstance(chans, dict):
        for k, v in chans.items():
            if k not in ("rgb", "red", "green", "blue", "cyan", "magenta", "yellow"):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(fv):
                clean_ch[k] = fv
    sharp["channels"] = clean_ch
    rt = d.get("retouch") or {}
    spots_clean = []
    for sp in (rt.get("spots") if isinstance(rt.get("spots"), list) else []):
        if not isinstance(sp, dict):
            continue
        try:
            x = float(sp.get("x")); y = float(sp.get("y"))
            r = float(sp.get("r", 0.02))
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(v) for v in (x, y, r)) or r <= 0:
            continue
        item = copy.deepcopy(sp)
        item["x"] = max(0.0, min(1.0, x))
        item["y"] = max(0.0, min(1.0, y))
        item["r"] = max(0.0005, min(0.5, r))
        if "points" in item:
            pts = item.get("points")
            clean_pts = []
            if isinstance(pts, list):
                for p in pts:
                    if not isinstance(p, (list, tuple)) or len(p) < 2:
                        continue
                    try:
                        px, py = float(p[0]), float(p[1])
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if math.isfinite(px) and math.isfinite(py):
                        clean_pts.append([max(0.0, min(1.0, px)), max(0.0, min(1.0, py))])
            item["points"] = clean_pts
        spots_clean.append(item)
    rt["spots"] = spots_clean
    cps_clean = []
    for cp_pt in (rt.get("control_points") if isinstance(rt.get("control_points"), list) else []):
        if not isinstance(cp_pt, dict):
            continue
        try:
            x = float(cp_pt.get("x")); y = float(cp_pt.get("y"))
        except (TypeError, ValueError, OverflowError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        item = copy.deepcopy(cp_pt)
        item["x"] = max(0.0, min(1.0, x))
        item["y"] = max(0.0, min(1.0, y))
        bad_num = False
        ranges = {"r": (0.005, 1.0), "radius": (0.005, 1.0), "tolerance": (0.01, 2.0),
                  "brightness": (-100.0, 100.0), "contrast": (-100.0, 100.0),
                  "saturation": (-100.0, 100.0), "hue": (-180.0, 180.0),
                  "warmth": (-100.0, 100.0)}
        for k, (lo, hi) in ranges.items():
            if k in cp_pt:
                try:
                    fv = float(cp_pt[k])
                except (TypeError, ValueError, OverflowError):
                    bad_num = True
                    break
                if not math.isfinite(fv):
                    bad_num = True
                    break
                item[k] = max(lo, min(hi, fv))
        if bad_num:
            continue
        if "sample" in cp_pt:
            smp = cp_pt.get("sample")
            _sv = [_finite_float(v) for v in smp] if isinstance(smp, (list, tuple)) and len(smp) == 3 else None
            if _sv is not None and all(v is not None for v in _sv):
                item["sample"] = [max(0.0, min(1.0, v)) for v in _sv]
            else:
                item.pop("sample", None)
        cps_clean.append(item)
    rt["control_points"] = cps_clean
    # Clamp range-bearing scalars so corrupt/hand-edited values cannot produce
    # NaN/Inf in the develop pipeline (e.g. in_black=-1e300, amount=1e300).
    def _clamp_tree(node, bounds):
        if not isinstance(node, dict):
            return
        for k, (lo, hi) in bounds.items():
            if k in node and isinstance(node[k], (int, float)) and not isinstance(node[k], bool):
                _was_int = isinstance(node[k], int)
                try:
                    fv = float(node[k])
                except (TypeError, ValueError, OverflowError):
                    continue
                if not math.isfinite(fv):
                    fv = 0.0
                fv = max(lo, min(hi, fv))
                node[k] = int(round(fv)) if _was_int else fv

    _clamp_tree(d.get("picture_control"), {
        "apply": (0.0, 100.0), "quick": (-100.0, 100.0), "contrast": (-100.0, 100.0),
        "brightness": (-100.0, 100.0), "saturation": (-100.0, 100.0),
        "hue": (-180.0, 180.0), "clarity": (-100.0, 100.0),
        "quick_sharp": (-100.0, 100.0), "sharpening": (-100.0, 100.0),
        "mid_sharp": (-100.0, 100.0), "highlight": (-100.0, 100.0),
        "shadow": (-100.0, 100.0), "white_level": (-100.0, 100.0),
        "black_level": (-100.0, 100.0),
    })
    _clamp_tree(d.get("levels_curves"), {
        "in_black": (0.0, 255.0), "in_white": (0.0, 255.0),
        "gamma": (0.05, 20.0), "out_black": (0.0, 255.0), "out_white": (0.0, 255.0),
    })
    _clamp_tree(d.get("light_color"), {k: (-100.0, 100.0) for k in
        ("brightness", "contrast", "highlight", "shadow", "dlighting_hs", "saturation")})
    _clamp_tree(d.get("color_booster"), {"amount": (0.0, 100.0)})
    _clamp_tree(d.get("noise_reduction"), {k: (0.0, 100.0) for k in
        ("luminance", "color", "sharpness", "edge", "astro", "moire", "ai_blend")})
    if isinstance(d.get("noise_reduction"), dict):
        _ai = str(d["noise_reduction"].get("ai_model", "") or "").strip().lower()
        d["noise_reduction"]["ai_model"] = _ai if _ai in ("", "nafnet", "nind") else ""
    _clamp_tree(d.get("lens"), {k: (-100.0, 100.0) for k in
        ("distortion", "lateral_ca", "axial_ca", "vignette", "pf_flare", "diffraction")})
    _clamp_tree(d.get("sharpness"), {"amount": (0.0, 100.0), "radius": (0.1, 10.0),
                                     "threshold": (0.0, 100.0)})
    for _k, _v in list((sharp.get("channels") or {}).items()):
        try:
            _fv = float(_v)
        except (TypeError, ValueError, OverflowError):
            _fv = 0.0
        if not math.isfinite(_fv):
            _fv = 0.0
        sharp["channels"][_k] = max(0.0, min(100.0, _fv))
    _clamp_tree(d.get("geometry"), {
        "rotation": (-360.0, 360.0), "straighten": (-45.0, 45.0),
        "perspective_h": (-100.0, 100.0), "perspective_v": (-100.0, 100.0),
    })
    _clamp_tree(d.get("retouch"), {"dust_off": None} if False else {"brush_radius": (0.004, 0.2)})
    _clamp_tree((d.get("retouch") or {}).get("dust_off"), {"intensity": (0.0, 100.0)})
    _clamp_tree(d.get("portrait"), {"ui_red_eye_radius": (0.005, 0.5)})
    _clamp_tree(d.get("portrait", {}).get("balance") if isinstance(d.get("portrait"), dict) else None,
                {"brightness": (-100.0, 100.0), "hue": (-180.0, 180.0)})
    _clamp_tree(d.get("white_balance"), {
        "temp": (1500.0, 25000.0), "tint": (-150.0, 150.0),
        "fine_temp": (-100.0, 100.0), "fine_tint": (-100.0, 100.0),
    })
    _clamp_tree((d.get("picture_control") or {}).get("grading"), {"balance": (-100.0, 100.0), "blending": (0.0, 100.0)})
    _gr = (d.get("picture_control") or {}).get("grading") or {}
    for _tone in ("shadow", "midtone", "highlight"):
        _clamp_tree(_gr.get(_tone) if isinstance(_gr, dict) else None,
                    {"hue": (-180.0, 180.0), "chroma": (-100.0, 100.0), "brightness": (-100.0, 100.0)})
    for _bn, _bd in list((d.get("picture_control") or {}).get("blender", {}).items()):
        _clamp_tree(_bd, {"hue": (-180.0, 180.0), "saturation": (-100.0, 100.0), "brightness": (-100.0, 100.0)})
    _clamp_tree(d.get("lch"), {"hue_range": (0.0, 360.0)})
    return d


def copy_adjustments(adj: dict) -> dict:
    return copy.deepcopy(adj)


def is_default(adj: dict) -> bool:
    """True when `adj` is (numerically) the same as a fresh default tree."""
    cur = _strip_ui_keys(normalize(adj))
    dfl = _strip_ui_keys(default_adjustments())
    return json.dumps(cur, sort_keys=True) == json.dumps(dfl, sort_keys=True)


def adjustments_to_json(adj: dict) -> str:
    return json.dumps(normalize(adj), sort_keys=True)


def adjustments_from_json(text: str | None) -> dict:
    if not text:
        return default_adjustments()
    try:
        return normalize(json.loads(text))
    except Exception:
        return default_adjustments()


# ---------------------------------------------------------------------------
# Presets ("Record Adjustments" / "Save Adjustments")
# ---------------------------------------------------------------------------

def presets_dir() -> Path:
    from ..app_paths import app_data_root
    p = Path(app_data_root()) / "AdjustmentPresets"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def list_presets() -> list[dict]:
    out = []
    try:
        files = sorted(presets_dir().glob("*.json"))
    except OSError:
        return []
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                continue
            nm = d.get("name")
            if not isinstance(nm, str) or not nm.strip():
                nm = f.stem
            out.append({"name": nm.strip(), "path": str(f),
                        "partial": bool(d.get("partial", False))})
        except Exception:
            continue
    return out


def save_preset(name: str, adj: dict, partial: bool = False) -> Path:
    name = str(name or "Preset").strip()[:160] or "Preset"
    safe = "".join(c if c.isalnum() or c in " -_()" else "_" for c in name).strip()[:100] or "Preset"
    f = presets_dir() / f"{safe}.json"
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = json.dumps({"name": name, "partial": bool(partial), "adjustments": normalize(adj)}, indent=1)
    try:
        tmp.write_text(data, encoding="utf-8")
        os.replace(tmp, f)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return f


def load_preset(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(d, dict):
        return normalize(d.get("adjustments", d))
    return default_adjustments()


def delete_preset(path: str) -> None:
    try:
        Path(path).unlink()
    except OSError:
        pass


def new_id() -> str:
    return uuid.uuid4().hex


_UI_ONLY_KEYS = {"cp_colour_gate", "brush_radius"}


def _strip_ui_keys(obj):
    if isinstance(obj, dict):
        return {k: _strip_ui_keys(v) for k, v in obj.items()
                if not str(k).startswith("ui_") and not str(k).endswith("_ui")
                and str(k) not in _UI_ONLY_KEYS}
    if isinstance(obj, list):
        return [_strip_ui_keys(v) for v in obj]
    return obj


def modified_sections(adj: dict) -> list[str]:
    """Return section keys in `adj` that differ from default_adjustments()."""
    cur = normalize(adj)
    dfl = default_adjustments()
    changed = []
    for key, _label in ADJUSTMENT_SECTIONS:
        c_val = _strip_ui_keys(cur.get(key))
        d_val = _strip_ui_keys(dfl.get(key))
        c_en = bool(cur.get("enabled", {}).get(key, True))
        d_en = bool(dfl.get("enabled", {}).get(key, True))
        if json.dumps(c_val, sort_keys=True) != json.dumps(d_val, sort_keys=True) or c_en != d_en:
            changed.append(key)
    return changed


def extract_sections(adj: dict, sections: list[str]) -> dict:
    """Extract only the specified adjustment sections (for Copy Modified / selective presets)."""
    cur = normalize(adj)
    out: dict = {"enabled": {}}
    for key in sections:
        if key in cur:
            out[key] = copy.deepcopy(cur[key])
        if key in cur.get("enabled", {}):
            out["enabled"][key] = bool(cur["enabled"][key])
    return out


def merge_selected_adjustments(base: dict, source: dict, sections: list[str]) -> dict:
    """Copy only `sections` from `source` onto a copy of `base`."""
    res = normalize(base)
    src = normalize(source)
    for key in sections:
        if key in src:
            res[key] = copy.deepcopy(src[key])
        if key in src.get("enabled", {}):
            res["enabled"][key] = bool(src["enabled"][key])
    return res


_SECTION_SHORT = {k: lbl for k, lbl in ADJUSTMENT_SECTIONS}


def describe_diff(prev: dict | None, cur: dict | None) -> str:
    """Return a concise human-readable label describing the edit from `prev` to `cur`."""
    a = normalize(prev)
    b = normalize(cur)
    if is_default(b) and not is_default(a):
        return "Reset All Adjustments"

    changed_sections: list[str] = []
    toggled_sections: list[str] = []
    for key, _lbl in ADJUSTMENT_SECTIONS:
        a_en = bool(a.get("enabled", {}).get(key, True))
        b_en = bool(b.get("enabled", {}).get(key, True))
        a_val = _strip_ui_keys(a.get(key))
        b_val = _strip_ui_keys(b.get(key))
        if json.dumps(a_val, sort_keys=True) != json.dumps(b_val, sort_keys=True):
            changed_sections.append(key)
        elif a_en != b_en:
            toggled_sections.append(key)

    if not changed_sections and toggled_sections:
        sec = toggled_sections[0]
        state = "Enable" if b["enabled"].get(sec, True) else "Disable"
        return f"{state} {_SECTION_SHORT.get(sec, sec)}"
    if not changed_sections:
        return "Adjustment"
    if len(changed_sections) > 2:
        names = [_SECTION_SHORT.get(k, k) for k in changed_sections[:2]]
        return f"{', '.join(names)} +{len(changed_sections) - 2}"
    if len(changed_sections) == 2:
        return f"{_SECTION_SHORT.get(changed_sections[0], changed_sections[0])} & {_SECTION_SHORT.get(changed_sections[1], changed_sections[1])}"

    sec = changed_sections[0]
    va, vb = a.get(sec), b.get(sec)
    if sec == "exposure":
        return f"Exposure {float(vb.get('ev', 0.0)):+.2f} EV"
    if sec == "white_balance":
        mode = vb.get("mode", "camera")
        if mode != va.get("mode"):
            lbl = dict(WHITE_BALANCE_MODES).get(mode, mode)
            return f"WB: {lbl}"
        if mode == "color_temperature" or vb.get("temp") != va.get("temp"):
            return f"WB: {int(round(float(vb.get('temp', 5500))))} K"
        if vb.get("tint") != va.get("tint") or vb.get("fine_tint") != va.get("fine_tint"):
            return "White Balance Tint"
        return "White Balance"
    if sec == "picture_control":
        if vb.get("name") != va.get("name"):
            return f"Picture Control: {PICTURE_CONTROL_LABELS.get(vb.get('name', ''), vb.get('name', ''))}"
        for fk, flbl in (("clarity", "Clarity"), ("contrast", "Contrast"), ("brightness", "Brightness"),
                         ("saturation", "Saturation"), ("sharpening", "Sharpening"),
                         ("highlight", "PC Highlights"), ("shadow", "PC Shadows")):
            if vb.get(fk) != va.get(fk):
                return f"{flbl} {float(vb.get(fk, 0.0)):+.0f}"
        return "Picture Control"
    if sec == "active_dlighting":
        return f"Active D-Lighting: {dict(ADL_LEVELS).get(vb, vb)}"
    if sec == "color_booster":
        return f"Color Booster {float(vb.get('amount', 0.0)):.0f}"
    if sec == "light_color":
        for fk, flbl in (("brightness", "Brightness"), ("contrast", "Contrast"),
                         ("highlight", "Highlights"), ("shadow", "Shadows"),
                         ("dlighting_hs", "D-Lighting HS"), ("saturation", "Saturation")):
            if vb.get(fk) != va.get(fk):
                return f"{flbl} {float(vb.get(fk, 0.0)):+.0f}"
        return "Light & Color"
    if sec == "geometry":
        if vb.get("rotation") != va.get("rotation"):
            return f"Rotate {int(vb.get('rotation', 0)) % 360}°"
        if vb.get("flip_h") != va.get("flip_h"):
            return "Flip Horizontal"
        if vb.get("flip_v") != va.get("flip_v"):
            return "Flip Vertical"
        if vb.get("straighten") != va.get("straighten"):
            return f"Straighten {float(vb.get('straighten', 0.0)):+.1f}°"
        if vb.get("crop") != va.get("crop"):
            return "Crop" if vb.get("crop") else "Clear Crop"
        if vb.get("perspective_v") != va.get("perspective_v") or vb.get("perspective_h") != va.get("perspective_h"):
            return "Perspective Keystone"
        return "Composition"
    if sec == "retouch":
        if len(vb.get("spots") or []) != len(va.get("spots") or []):
            return f"Retouch Brush ({len(vb.get('spots') or [])})"
        if len(vb.get("control_points") or []) != len(va.get("control_points") or []):
            return f"Control Points ({len(vb.get('control_points') or [])})"
        if vb.get("control_points") != va.get("control_points"):
            return "Color Control Point"
        return "Retouch"
    if sec == "portrait":
        if vb.get("red_eye") != va.get("red_eye"):
            return "Red-Eye Removal"
        if vb.get("skin_softening") != va.get("skin_softening"):
            return f"Skin Softening: {vb.get('skin_softening')}"
        return "Portrait"
    if sec == "sharpness":
        return f"Sharpness {float(vb.get('amount', 0.0)):.0f}"
    if sec == "noise_reduction":
        if vb.get("ai_model") != va.get("ai_model"):
            _ai = str(vb.get("ai_model", "") or "")
            if _ai == "nafnet":
                return "AI Denoise: NAFNet width-32"
            if _ai == "nind":
                return "AI Denoise: NIND UNet"
            if va.get("ai_model"):
                return "AI Denoise Off"
        if vb.get("luminance") != va.get("luminance"):
            return f"Luminance NR {float(vb.get('luminance', 0.0)):.0f}"
        if vb.get("color") != va.get("color"):
            return f"Color NR {float(vb.get('color', 0.0)):.0f}"
        return "Noise Reduction"
    return _SECTION_SHORT.get(sec, sec)
