"""Offline lens optical correction profiles (Lensfun-compatible PTLens model).

Provides calibrated barrel/pincushion distortion (PTLens a/b/c
polynomial), lateral chromatic aberration (red/blue radial scaling), and
radial vignetting coefficients for popular F-mount, DX, Z-mount, and
third-party lenses, with smooth focal-length interpolation for zoom lenses.

Users may also place standard open-source Lensfun XML files into:
    %LOCALAPPDATA%/Darkframe/LensProfiles/*.xml
which are automatically loaded offline and checked before the built-in table.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import threading
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class LensCorrectionParams:
    matched_name: str
    focal_mm: float
    # PTLens radial distortion: r_src = r_dst * (a*r^3 + b*r^2 + c*r + (1 - a - b - c))
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    # Linear lateral chromatic aberration radial scale factors (relative to green = 1.0)
    tca_r: float = 1.0
    tca_b: float = 1.0
    # Radial vignetting compensation polynomial: gain = 1 / (1 + k1*r^2 + k2*r^4)
    vig_k1: float = 0.0
    vig_k2: float = 0.0
    source: str = "builtin"


# Each entry:
#   name: canonical display name
#   tokens: substrings/keywords used for flexible matching
#   fl_range: (min_fl, max_fl) in mm
#   crop_dx: True if APS-C DX lens (helps disambiguate MakerNote-only strings)
#   points: list of (focal_mm, a, b, c, tca_r, tca_b, vig_k1, vig_k2)
_BUILTIN_PROFILES: list[dict] = [
    {
        "name": "AF-P DX NIKKOR 18-55mm f/3.5-5.6G VR",
        "tokens": ("18-55", "af-p"),
        "fl_range": (18.0, 55.0),
        "points": [
            (18.0, 0.0110, -0.0480, 0.0080, 1.00055, 0.99960, -0.34, 0.08),
            (24.0, 0.0045, -0.0195, 0.0040, 1.00030, 0.99980, -0.24, 0.05),
            (35.0, 0.0010,  0.0015, 0.0010, 1.00010, 0.99995, -0.18, 0.04),
            (55.0, 0.0005,  0.0065, 0.0000, 1.00005, 1.00005, -0.20, 0.04),
        ],
    },
    {
        "name": "AF-S DX NIKKOR 18-55mm f/3.5-5.6G VR II",
        "tokens": ("18-55",),
        "fl_range": (18.0, 55.0),
        "points": [
            (18.0, 0.0105, -0.0450, 0.0060, 1.00050, 0.99965, -0.32, 0.07),
            (24.0, 0.0040, -0.0180, 0.0030, 1.00025, 0.99985, -0.22, 0.05),
            (35.0, 0.0010,  0.0020, 0.0005, 1.00010, 0.99995, -0.17, 0.03),
            (55.0, 0.0005,  0.0055, 0.0000, 1.00005, 1.00005, -0.19, 0.04),
        ],
    },
    {
        "name": "AF-P DX NIKKOR 70-300mm f/4.5-6.3G ED VR",
        "tokens": ("70-300",),
        "fl_range": (70.0, 300.0),
        "points": [
            (70.0,  0.0005, -0.0035, 0.0010, 1.00010, 0.99995, -0.18, 0.04),
            (135.0, 0.0000,  0.0065, 0.0000, 1.00015, 0.99990, -0.22, 0.05),
            (200.0, 0.0000,  0.0095, 0.0000, 1.00020, 0.99985, -0.26, 0.06),
            (300.0, 0.0000,  0.0115, 0.0000, 1.00025, 0.99980, -0.32, 0.08),
        ],
    },
    {
        "name": "AF-S DX NIKKOR 18-140mm f/3.5-5.6G ED VR",
        "tokens": ("18-140",),
        "fl_range": (18.0, 140.0),
        "points": [
            (18.0,  0.0120, -0.0520, 0.0080, 1.00060, 0.99955, -0.36, 0.09),
            (35.0,  0.0015,  0.0040, 0.0010, 1.00020, 0.99990, -0.22, 0.05),
            (70.0,  0.0000,  0.0105, 0.0000, 1.00015, 0.99990, -0.20, 0.04),
            (140.0, 0.0000,  0.0120, 0.0000, 1.00020, 0.99985, -0.25, 0.06),
        ],
    },
    {
        "name": "AF-S DX NIKKOR 18-105mm f/3.5-5.6G ED VR",
        "tokens": ("18-105",),
        "fl_range": (18.0, 105.0),
        "points": [
            (18.0,  0.0115, -0.0490, 0.0070, 1.00055, 0.99960, -0.35, 0.08),
            (35.0,  0.0010,  0.0045, 0.0005, 1.00020, 0.99990, -0.20, 0.04),
            (105.0, 0.0000,  0.0110, 0.0000, 1.00020, 0.99985, -0.24, 0.05),
        ],
    },
    {
        "name": "AF-S DX NIKKOR 35mm f/1.8G",
        "tokens": ("35mm", "1.8"),
        "fl_range": (35.0, 35.0),
        "points": [
            (35.0, 0.0040, -0.0220, 0.0020, 1.00035, 0.99975, -0.30, 0.07),
        ],
    },
    {
        "name": "AF-S NIKKOR 50mm f/1.8G",
        "tokens": ("50mm", "1.8"),
        "fl_range": (50.0, 50.0),
        "points": [
            (50.0, 0.0020, -0.0145, 0.0010, 1.00020, 0.99985, -0.28, 0.06),
        ],
    },
    {
        "name": "AF-S NIKKOR 50mm f/1.4G",
        "tokens": ("50mm", "1.4"),
        "fl_range": (50.0, 50.0),
        "points": [
            (50.0, 0.0025, -0.0160, 0.0010, 1.00025, 0.99980, -0.32, 0.08),
        ],
    },
    {
        "name": "AF-S NIKKOR 85mm f/1.8G",
        "tokens": ("85mm", "1.8"),
        "fl_range": (85.0, 85.0),
        "points": [
            (85.0, 0.0000, 0.0035, 0.0000, 1.00010, 0.99995, -0.22, 0.05),
        ],
    },
    {
        "name": "AF-S NIKKOR 24-70mm f/2.8E ED VR",
        "tokens": ("24-70", "2.8"),
        "fl_range": (24.0, 70.0),
        "points": [
            (24.0, 0.0095, -0.0390, 0.0060, 1.00045, 0.99965, -0.36, 0.09),
            (35.0, 0.0025, -0.0080, 0.0020, 1.00020, 0.99985, -0.24, 0.05),
            (50.0, 0.0005,  0.0055, 0.0005, 1.00010, 0.99995, -0.20, 0.04),
            (70.0, 0.0000,  0.0105, 0.0000, 1.00010, 0.99995, -0.22, 0.05),
        ],
    },
    {
        "name": "AF-S NIKKOR 70-200mm f/2.8E FL ED VR",
        "tokens": ("70-200", "2.8"),
        "fl_range": (70.0, 200.0),
        "points": [
            (70.0,  0.0010, -0.0060, 0.0005, 1.00010, 0.99995, -0.24, 0.05),
            (135.0, 0.0000,  0.0070, 0.0000, 1.00010, 0.99995, -0.22, 0.05),
            (200.0, 0.0000,  0.0100, 0.0000, 1.00015, 0.99990, -0.28, 0.06),
        ],
    },
    {
        "name": "AF-S NIKKOR 14-24mm f/2.8G ED",
        "tokens": ("14-24",),
        "fl_range": (14.0, 24.0),
        "points": [
            (14.0, 0.0130, -0.0480, 0.0090, 1.00050, 0.99960, -0.42, 0.12),
            (18.0, 0.0070, -0.0250, 0.0050, 1.00030, 0.99980, -0.32, 0.08),
            (24.0, 0.0020, -0.0080, 0.0015, 1.00015, 0.99990, -0.24, 0.05),
        ],
    },
    {
        "name": "NIKKOR Z 24-70mm f/4 S",
        "tokens": ("24-70", "4"),
        "fl_range": (24.0, 70.0),
        "points": [
            (24.0, 0.0080, -0.0340, 0.0050, 1.00030, 0.99980, -0.34, 0.08),
            (35.0, 0.0020, -0.0060, 0.0015, 1.00015, 0.99990, -0.22, 0.05),
            (50.0, 0.0005,  0.0045, 0.0005, 1.00008, 0.99996, -0.18, 0.04),
            (70.0, 0.0000,  0.0085, 0.0000, 1.00008, 0.99996, -0.20, 0.04),
        ],
    },
    {
        "name": "NIKKOR Z 24-120mm f/4 S",
        "tokens": ("24-120",),
        "fl_range": (24.0, 120.0),
        "points": [
            (24.0,  0.0095, -0.0410, 0.0060, 1.00035, 0.99975, -0.36, 0.09),
            (50.0,  0.0010,  0.0050, 0.0005, 1.00015, 0.99990, -0.22, 0.05),
            (120.0, 0.0000,  0.0110, 0.0000, 1.00015, 0.99990, -0.26, 0.06),
        ],
    },
    {
        "name": "NIKKOR Z DX 16-50mm f/3.5-6.3 VR",
        "tokens": ("16-50",),
        "fl_range": (16.0, 50.0),
        "points": [
            (16.0, 0.0145, -0.0620, 0.0110, 1.00050, 0.99960, -0.44, 0.12),
            (24.0, 0.0050, -0.0220, 0.0040, 1.00025, 0.99985, -0.28, 0.07),
            (35.0, 0.0010, -0.0020, 0.0010, 1.00010, 0.99995, -0.20, 0.04),
            (50.0, 0.0000,  0.0055, 0.0000, 1.00008, 0.99996, -0.22, 0.05),
        ],
    },
    {
        "name": "NIKKOR Z DX 50-250mm f/4.5-6.3 VR",
        "tokens": ("50-250",),
        "fl_range": (50.0, 250.0),
        "points": [
            (50.0,  0.0015, -0.0080, 0.0010, 1.00015, 0.99990, -0.22, 0.05),
            (135.0, 0.0000,  0.0075, 0.0000, 1.00015, 0.99990, -0.24, 0.05),
            (250.0, 0.0000,  0.0105, 0.0000, 1.00020, 0.99985, -0.30, 0.07),
        ],
    },
    {
        "name": "NIKKOR Z 14-30mm f/4 S",
        "tokens": ("14-30",),
        "fl_range": (14.0, 30.0),
        "points": [
            (14.0, 0.0135, -0.0560, 0.0100, 1.00045, 0.99965, -0.44, 0.12),
            (20.0, 0.0065, -0.0260, 0.0050, 1.00025, 0.99985, -0.30, 0.07),
            (30.0, 0.0015, -0.0050, 0.0010, 1.00010, 0.99995, -0.22, 0.05),
        ],
    },
    {
        "name": "Sigma 35mm f/1.4 DG HSM Art",
        "tokens": ("sigma", "35", "1.4"),
        "fl_range": (35.0, 35.0),
        "points": [
            (35.0, 0.0035, -0.0175, 0.0020, 1.00020, 0.99985, -0.34, 0.08),
        ],
    },
]

_XML_LOCK = threading.Lock()
_XML_CACHE_SIG: tuple | None = None
_XML_PROFILES: list[dict] = []


def lens_profiles_dir() -> Path:
    from ..app_paths import app_data_root
    p = Path(app_data_root()) / "LensProfiles"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def _parse_fl_range_from_name(name: str) -> tuple[float, float] | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*mm", name, re.I)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm", name, re.I)
    if m:
        v = float(m.group(1))
        return v, v
    return None


def load_lensfun_xml(path: str | Path) -> list[dict]:
    """Parse a standard Lensfun XML file into internal profile dicts."""
    profiles: list[dict] = []
    try:
        tree = ET.parse(str(path))
        root = tree.getroot()
    except Exception:
        return profiles

    for lens_el in root.findall(".//lens"):
        maker = (lens_el.findtext("maker") or "").strip()
        model = (lens_el.findtext("model") or "").strip()
        if not model:
            continue
        maker_in_model = bool(maker and re.search(
            r"(?<!\w)" + re.escape(maker.lower()) + r"(?!\w)", model.lower()))
        full_name = f"{maker} {model}".strip() if maker and not maker_in_model else model
        cals = lens_el.findall("calibration")
        if not cals:
            continue
        by_fl: dict[float, dict] = {}
        for cal in cals:
            for d in cal.findall("distortion"):
                try:
                    fl = float(d.attrib.get("focal", "0"))
                    if not math.isfinite(fl) or fl <= 0:
                        continue
                    mdl = (d.attrib.get("model") or "").lower()
                    if mdl == "ptlens":
                        a = float(d.attrib.get("a", 0.0))
                        b = float(d.attrib.get("b", 0.0))
                        c = float(d.attrib.get("c", 0.0))
                    elif mdl == "poly3":
                        a = 0.0
                        b = float(d.attrib.get("k1", 0.0))
                        c = 0.0
                    elif mdl == "poly5":
                        # Approximate the 5th-order radial model in the PTLens cubic form.
                        a = float(d.attrib.get("k2", 0.0))
                        b = float(d.attrib.get("k1", 0.0))
                        c = 0.0
                    else:
                        continue
                    if not all(math.isfinite(v) for v in (a, b, c)):
                        continue
                    rec = by_fl.setdefault(fl, {"a": 0.0, "b": 0.0, "c": 0.0,
                                                "tca_r": 1.0, "tca_b": 1.0, "vig_k1": 0.0, "vig_k2": 0.0,
                                                "_dist_set": False})
                    if not rec.get("_dist_set"):
                        rec["a"], rec["b"], rec["c"] = a, b, c
                        rec["_dist_set"] = True
                except (TypeError, ValueError, OverflowError):
                    continue
            for t in cal.findall("tca"):
                try:
                    fl = float(t.attrib.get("focal", "0"))
                    if not math.isfinite(fl) or fl <= 0:
                        continue
                    kr = float(t.attrib.get("kr", t.attrib.get("vr", 1.0)))
                    kb = float(t.attrib.get("kb", t.attrib.get("vb", 1.0)))
                    if not (math.isfinite(kr) and math.isfinite(kb)):
                        continue
                    rec = by_fl.setdefault(fl, {"a": 0.0, "b": 0.0, "c": 0.0,
                                                "tca_r": 1.0, "tca_b": 1.0, "vig_k1": 0.0, "vig_k2": 0.0,
                                                "_dist_set": False})
                    if abs(rec["tca_r"] - 1.0) < 1e-9 and abs(rec["tca_b"] - 1.0) < 1e-9:
                        rec["tca_r"], rec["tca_b"] = kr, kb
                except (TypeError, ValueError, OverflowError):
                    continue
            for v in cal.findall("vignetting"):
                try:
                    fl = float(v.attrib.get("focal", "0"))
                    if not math.isfinite(fl) or fl <= 0:
                        continue
                    k1 = float(v.attrib.get("k1", 0.0))
                    k2 = float(v.attrib.get("k2", 0.0))
                    if not (math.isfinite(k1) and math.isfinite(k2)):
                        continue
                    rec = by_fl.setdefault(fl, {"a": 0.0, "b": 0.0, "c": 0.0,
                                                "tca_r": 1.0, "tca_b": 1.0, "vig_k1": 0.0, "vig_k2": 0.0,
                                                "_dist_set": False})
                    if rec["vig_k1"] == 0.0 and rec["vig_k2"] == 0.0:
                        rec["vig_k1"], rec["vig_k2"] = k1, k2
                except (TypeError, ValueError, OverflowError):
                    continue
        if not by_fl:
            continue
        pts = [
            (fl, r["a"], r["b"], r["c"], r["tca_r"], r["tca_b"], r["vig_k1"], r["vig_k2"])
            for fl, r in sorted(by_fl.items())
        ]
        fls = [p[0] for p in pts]
        fl_range = _parse_fl_range_from_name(full_name) or (min(fls), max(fls))
        toks = tuple(tok for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+|\.[0-9]+)?", full_name.lower())
                     if len(tok) >= 2)
        profiles.append({
            "name": full_name,
            "tokens": toks,
            "fl_range": fl_range,
            "points": pts,
            "source": f"lensfun:{Path(path).name}",
        })
    return profiles


def _load_user_xml_profiles() -> list[dict]:
    global _XML_CACHE_SIG, _XML_PROFILES
    try:
        d = lens_profiles_dir()
        files = sorted(d.glob("*.xml"))
        sig = tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    except OSError:
        return []
    with _XML_LOCK:
        if sig == _XML_CACHE_SIG:
            return list(_XML_PROFILES)
        loaded: list[dict] = []
        for f in files:
            loaded.extend(load_lensfun_xml(f))
        _XML_CACHE_SIG = sig
        _XML_PROFILES = loaded
        return list(_XML_PROFILES)


def _interpolate_points(points: list[tuple], focal_mm: float) -> tuple[float, ...]:
    pts = sorted(points, key=lambda p: p[0])
    if len(pts) == 1 or focal_mm <= pts[0][0]:
        return pts[0][1:]
    if focal_mm >= pts[-1][0]:
        return pts[-1][1:]
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        if p0[0] <= focal_mm <= p1[0]:
            span = max(1e-6, p1[0] - p0[0])
            t = (focal_mm - p0[0]) / span
            return tuple(float(p0[j]) * (1.0 - t) + float(p1[j]) * t for j in range(1, len(p0)))
    return pts[0][1:]


def _score_profile(prof: dict, lens_low: str, min_fl: float | None, max_fl: float | None) -> float:
    if not lens_low:
        return 0.0
    name_low = prof["name"].lower()
    if lens_low == name_low:
        return 100.0
    toks = prof.get("tokens") or ()
    if not toks:
        return 0.0
    hits = [tok for tok in toks if tok in lens_low]
    # Require at least one model-identifying token (usually contains a digit,
    # e.g. "70-200mm", "16-35mm", "50mm") to match; maker names and generic
    # suffixes alone must never select a lens profile.
    model_hits = [tok for tok in hits if any(ch.isdigit() for ch in tok)]
    if not model_hits:
        return 0.0
    score = 0.0
    if len(hits) == len(toks):
        score += 60.0 + 4.0 * len(hits)
    else:
        score += 12.0 * len(hits) + 8.0 * len(model_hits)
    p_min, p_max = prof.get("fl_range", (0.0, 0.0))
    if min_fl and max_fl and p_min > 0:
        if abs(min_fl - p_min) <= 1.0 and abs(max_fl - p_max) <= 1.5:
            score += 8.0
    return score


def _finite_opt(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def lookup_lens_profile(
    lens_name: str | None,
    focal_mm: float | None = None,
    min_fl: float | None = None,
    max_fl: float | None = None,
    extra_profiles: list[dict] | None = None,
) -> LensCorrectionParams | None:
    """Look up calibrated optical correction parameters for a lens & focal length."""
    lens_low = lens_name.strip().lower() if isinstance(lens_name, str) else ""
    min_fl = _finite_opt(min_fl)
    max_fl = _finite_opt(max_fl)
    focal_mm = _finite_opt(focal_mm)
    if not lens_low and not (min_fl and max_fl):
        return None
    if (min_fl is None or max_fl is None) and lens_low:
        parsed = _parse_fl_range_from_name(lens_low)
        if parsed:
            min_fl, max_fl = parsed

    candidates: list[dict] = []
    if extra_profiles:
        candidates.extend(extra_profiles)
    candidates.extend(_load_user_xml_profiles())
    candidates.extend(_BUILTIN_PROFILES)

    best_prof = None
    best_score = 0.0
    for prof in candidates:
        sc = _score_profile(prof, lens_low, min_fl, max_fl)
        if sc > best_score:
            best_score = sc
            best_prof = prof

    if best_prof is None or best_score < 30.0:
        return None

    eff_fl = focal_mm if (focal_mm is not None and focal_mm > 0) else float(best_prof["fl_range"][0])
    a, b, c, tca_r, tca_b, vig_k1, vig_k2 = _interpolate_points(best_prof["points"], eff_fl)
    return LensCorrectionParams(
        matched_name=best_prof["name"],
        focal_mm=eff_fl,
        a=a, b=b, c=c,
        tca_r=tca_r, tca_b=tca_b,
        vig_k1=vig_k1, vig_k2=vig_k2,
        source=best_prof.get("source", "builtin"),
    )
