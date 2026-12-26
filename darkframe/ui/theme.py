"""Application styling and QPainter vector icon library.

Implements a dark matte photo-editing studio theme: neutral charcoal surfaces,
fine hairline dividers, amber active accents, and crisp 2x HiDPI vector icons
painted purely with QPainter (zero external assets, zero network access).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import threading

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap,
                           QPolygonF)
from PySide6.QtWidgets import QApplication, QStyleFactory

# ---------------------------------------------------------------------------
# Color Palette Tokens (default Studio Dark; updated live on theme switch)
# ---------------------------------------------------------------------------

BG_CANVAS = "#121315"       # Image well, Compare panes, Histogram/Curve/Nav wells
BG_BASE = "#1b1c1e"         # Browser lists, Thumb grid backdrop, Edit scroll body
BG_SURFACE = "#232426"      # MainWindow, Dialogs, Thumb cards
BG_INPUT = "#1c1e21"        # SpinBox, ComboBox, LineEdit interiors
BG_ELEVATED = "#282a2e"     # MenuBar, MainToolbar, Filter/Utility bars
BG_DOCK_TITLE = "#242629"   # Dock title bars
BG_SEC_HDR = "#2c2e32"      # Top-level collapsible section header
BG_SUB_HDR = "#232528"      # Nested sub-section header
BG_HOVER = "#34373c"        # Interactive hover fill

BORDER_HAIRLINE = "#141517" # Panel seams
BORDER_SUBTLE = "#33363b"   # Inputs, cards, groupboxes
BORDER_FOCUS = "#525861"    # Focused control borders

TEXT_PRIMARY = "#e4e6e9"
TEXT_SECONDARY = "#b8bdc4"
TEXT_MUTED = "#858b94"
TEXT_DISABLED = "#585d65"

ACCENT_AMBER = "#f5c518"       # signature amber: active tools, modified dots, stars
ACCENT_AMBER_HOVER = "#ffd43b"
ACCENT_BLUE = "#3b76bd"        # Primary action buttons, active highlights
ACCENT_BLUE_SUBTLE = "#263b57" # Selection tint
ACCENT_SLIDER = "#4d88cf"      # Slider bar fill

CLIP_HIGHLIGHT = "#ff5252"
CLIP_SHADOW = "#4e8cff"
STATUS_OK = "#46a758"
FOCUS_RED = "#ff3b30"

COLOR_BG = BG_CANVAS  # backwards compatibility

# ---------------------------------------------------------------------------
# Multi-Theme Registry & Custom Theme Derivation (100% local & offline)
# ---------------------------------------------------------------------------

def _mix_hex(c1: str, c2: str, t: float) -> str:
    a, b = QColor(c1), QColor(c2)
    t = max(0.0, min(1.0, float(t)))
    r = int(round(a.red() + (b.red() - a.red()) * t))
    g = int(round(a.green() + (b.green() - a.green()) * t))
    bl = int(round(a.blue() + (b.blue() - a.blue()) * t))
    return f"#{r:02x}{g:02x}{bl:02x}"


def _shift_hex(c: str, delta: int) -> str:
    q = QColor(c)
    r = max(0, min(255, q.red() + delta))
    g = max(0, min(255, q.green() + delta))
    b = max(0, min(255, q.blue() + delta))
    return f"#{r:02x}{g:02x}{b:02x}"


def _is_light_hex(c: str) -> bool:
    q = QColor(c)
    if not q.isValid():
        return False
    return (0.299 * q.red() + 0.587 * q.green() + 0.114 * q.blue()) > 138.0


_SEED_COLOR_KEYS = (
    "bg_canvas", "bg_base", "bg_surface", "bg_input", "bg_elevated",
    "bg_dock_title", "bg_sec_hdr", "bg_sub_hdr", "bg_hover", "bg_card",
    "border_hairline", "border_subtle", "text_primary", "text_secondary",
    "text_muted", "text_disabled", "accent", "accent_blue",
)


def _valid_hex_color(value) -> str | None:
    """Return a normalised #rrggbb colour, or None for corrupt/non-string values."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    q = QColor(text)
    if not q.isValid():
        return None
    return q.name()


BUILTIN_THEME_SEEDS: dict[str, dict] = {
    "studio_dark": {
        "name": "Studio Dark",
        "bg_canvas": "#121315",
        "bg_base": "#1b1c1e",
        "bg_surface": "#232426",
        "text_primary": "#e4e6e9",
        "accent": "#f5c518",
        "accent_blue": "#3b76bd",
    },
    "amoled": {
        "name": "AMOLED / OLED Black",
        "bg_canvas": "#000000",
        "bg_base": "#000000",
        "bg_surface": "#08090b",
        "bg_input": "#050608",
        "bg_elevated": "#0c0d10",
        "bg_dock_title": "#0a0b0e",
        "bg_sec_hdr": "#121418",
        "bg_sub_hdr": "#0b0c0f",
        "bg_hover": "#1a1d24",
        "border_hairline": "#14161c",
        "border_subtle": "#222630",
        "text_primary": "#eef0f4",
        "accent": "#f5c518",
        "accent_blue": "#3b82f6",
    },
    "light_studio": {
        "name": "Light Studio",
        "bg_canvas": "#d8dce2",
        "bg_base": "#eceff3",
        "bg_surface": "#f5f7fa",
        "bg_input": "#ffffff",
        "bg_elevated": "#e4e8ee",
        "bg_dock_title": "#e8ecf1",
        "bg_sec_hdr": "#dfe4eb",
        "bg_sub_hdr": "#e8ecf2",
        "bg_hover": "#d3d9e3",
        "border_hairline": "#c5ccd6",
        "border_subtle": "#bcc4d0",
        "text_primary": "#1c2026",
        "text_secondary": "#3e4652",
        "text_muted": "#66707f",
        "text_disabled": "#9aa3b0",
        "accent": "#c88600",
        "accent_blue": "#2563eb",
    },
    "midnight_slate": {
        "name": "Midnight Slate",
        "bg_canvas": "#0b1018",
        "bg_base": "#121924",
        "bg_surface": "#192231",
        "text_primary": "#e5ecf5",
        "accent": "#38bdf8",
        "accent_blue": "#2563eb",
    },
    "warm_darkroom": {
        "name": "Warm Darkroom",
        "bg_canvas": "#141210",
        "bg_base": "#1d1a17",
        "bg_surface": "#26221e",
        "text_primary": "#ede7df",
        "accent": "#ebaa42",
        "accent_blue": "#9c6b3b",
    },
    "high_contrast": {
        "name": "High Contrast Dark",
        "bg_canvas": "#060709",
        "bg_base": "#0d0f13",
        "bg_surface": "#15181e",
        "bg_sec_hdr": "#1e232c",
        "border_hairline": "#353c48",
        "border_subtle": "#4f5868",
        "text_primary": "#ffffff",
        "text_secondary": "#d6dce6",
        "accent": "#ffd426",
        "accent_blue": "#3b82f6",
    },
    "graphite_pro": {
        "name": "Graphite Pro",
        "bg_canvas": "#0f1114",
        "bg_base": "#17191d",
        "bg_surface": "#202328",
        "text_primary": "#e6e9ee",
        "accent": "#8ab4f8",
        "accent_blue": "#4f8ff7",
    },
    "nord_frost": {
        "name": "Nord Frost",
        "bg_canvas": "#242933",
        "bg_base": "#2e3440",
        "bg_surface": "#3b4252",
        "text_primary": "#eceff4",
        "accent": "#88c0d0",
        "accent_blue": "#5e81ac",
    },
    "forest_dark": {
        "name": "Forest Dark",
        "bg_canvas": "#0c1410",
        "bg_base": "#131e18",
        "bg_surface": "#1b2920",
        "text_primary": "#e4ede6",
        "accent": "#9bd27a",
        "accent_blue": "#4f9a86",
    },
    "plum_dark": {
        "name": "Plum Studio",
        "bg_canvas": "#120f17",
        "bg_base": "#1a1521",
        "bg_surface": "#241d2d",
        "text_primary": "#ece6f3",
        "accent": "#e08cff",
        "accent_blue": "#a78bfa",
    },
    "teal_ocean": {
        "name": "Teal Ocean",
        "bg_canvas": "#08121a",
        "bg_base": "#0e1c27",
        "bg_surface": "#142936",
        "text_primary": "#e2f0f5",
        "accent": "#2dd4bf",
        "accent_blue": "#38bdf8",
    },
    "solarized_light": {
        "name": "Solarized Light",
        "bg_canvas": "#e6dfc8",
        "bg_base": "#eee8d5",
        "bg_surface": "#fdf6e3",
        "bg_input": "#fffdf5",
        "bg_elevated": "#e6dfc8",
        "bg_dock_title": "#e9e2cd",
        "bg_sec_hdr": "#ded7c2",
        "bg_sub_hdr": "#ebe4d0",
        "bg_hover": "#d8d1ba",
        "border_hairline": "#c9c0a8",
        "border_subtle": "#b8ae93",
        "text_primary": "#073642",
        "text_secondary": "#3c5a64",
        "text_muted": "#657b83",
        "text_disabled": "#93a1a1",
        "accent": "#b58900",
        "accent_blue": "#268bd2",
    },
    "warm_paper": {
        "name": "Warm Paper (Light)",
        "bg_canvas": "#dfd8cb",
        "bg_base": "#efe9dd",
        "bg_surface": "#f8f3e9",
        "bg_input": "#fffdf8",
        "bg_elevated": "#e8e0d2",
        "bg_dock_title": "#ebe4d6",
        "bg_sec_hdr": "#e0d7c7",
        "bg_sub_hdr": "#ece5d7",
        "bg_hover": "#d6ccba",
        "border_hairline": "#c3b8a4",
        "border_subtle": "#b3a792",
        "text_primary": "#2a2218",
        "text_secondary": "#4f4333",
        "text_muted": "#74644f",
        "text_disabled": "#a3937d",
        "accent": "#b45309",
        "accent_blue": "#1d4ed8",
    },
    "contrast_light": {
        "name": "High Contrast Light",
        "bg_canvas": "#dfe3ea",
        "bg_base": "#f2f4f8",
        "bg_surface": "#ffffff",
        "bg_input": "#ffffff",
        "bg_elevated": "#e8ecf2",
        "bg_dock_title": "#edf0f5",
        "bg_sec_hdr": "#e3e8ef",
        "bg_sub_hdr": "#edf0f5",
        "bg_hover": "#d5dce7",
        "border_hairline": "#aab3c0",
        "border_subtle": "#8e99a8",
        "text_primary": "#080b10",
        "text_secondary": "#232b36",
        "text_muted": "#4c5665",
        "text_disabled": "#8a94a3",
        "accent": "#b45309",
        "accent_blue": "#0b5fd6",
    },
}

DEFAULT_THEME_ID = "studio_dark"


def derive_theme_tokens(seed: dict) -> dict:
    """Expand a compact 6-color theme seed into the full 40-token UI palette."""
    s = dict(seed) if isinstance(seed, dict) else {}
    # Corrupt custom-theme files must never leak a list/number into QColor().
    for key in _SEED_COLOR_KEYS:
        if key in s:
            safe = _valid_hex_color(s[key])
            if safe is not None:
                s[key] = safe
            else:
                s.pop(key, None)
    bg_canvas = s.get("bg_canvas", BG_CANVAS)
    bg_base = s.get("bg_base", BG_BASE)
    bg_surface = s.get("bg_surface", BG_SURFACE)
    text_primary = s.get("text_primary", TEXT_PRIMARY)
    accent = s.get("accent", ACCENT_AMBER)
    accent_blue = s.get("accent_blue", ACCENT_BLUE)
    is_light = _is_light_hex(bg_surface)

    if is_light:
        bg_input = s.get("bg_input") or _shift_hex(bg_surface, 10)
        bg_elevated = s.get("bg_elevated") or _shift_hex(bg_surface, -14)
        bg_dock_title = s.get("bg_dock_title") or _shift_hex(bg_surface, -11)
        bg_sec_hdr = s.get("bg_sec_hdr") or _shift_hex(bg_surface, -18)
        bg_sub_hdr = s.get("bg_sub_hdr") or _shift_hex(bg_surface, -10)
        bg_hover = s.get("bg_hover") or _shift_hex(bg_surface, -26)
        bg_card = s.get("bg_card") or "#ffffff"
        bg_card_hover = _shift_hex(bg_card, -8)
        bg_selected = _mix_hex(bg_surface, accent_blue, 0.16)
        border_hairline = s.get("border_hairline") or _shift_hex(bg_surface, -38)
        border_subtle = s.get("border_subtle") or _shift_hex(bg_surface, -46)
        border_focus = _shift_hex(border_subtle, -32)
        text_secondary = s.get("text_secondary") or _mix_hex(text_primary, bg_surface, 0.25)
        text_muted = s.get("text_muted") or _mix_hex(text_primary, bg_surface, 0.45)
        text_disabled = s.get("text_disabled") or _mix_hex(text_primary, bg_surface, 0.62)
        accent_hover = _shift_hex(accent, -18)
        accent_blue_subtle = _mix_hex(bg_surface, accent_blue, 0.18)
        accent_slider = accent_blue
        icon_color = _mix_hex(text_primary, bg_surface, 0.14)
        icon_hover = text_primary
        icon_disabled = text_disabled
        btn_bg = _shift_hex(bg_surface, -8)
        btn_hover = _shift_hex(bg_surface, -18)
        btn_pressed = _shift_hex(bg_surface, -28)
        btn_border = border_subtle
        menu_bg = "#ffffff"
        tab_bg = bg_elevated
        scrollbar = _shift_hex(bg_surface, -48)
        scrollbar_hover = _shift_hex(bg_surface, -72)
        status_bg = _shift_hex(bg_surface, -12)
        filmstrip_bg = _shift_hex(bg_base, -8)
        sel_text = text_primary
        # Keep histogram & curve wells dark-slate so Screen-blended RGB curves stay crisp!
        hist_bg = "#1e2128"
        hist_grid = "#2e333e"
        hist_border = border_subtle
        slider_groove = _shift_hex(bg_surface, -42)
        slider_thumb = "#ffffff"
        slider_thumb_border = _shift_hex(bg_surface, -85)
        cb_fill_off = "#ffffff"
        cb_border_off = _shift_hex(bg_surface, -75)
        cb_muted_fill = "#6b7280"
        cb_muted_border = "#4b5563"
    else:
        bg_input = s.get("bg_input") or _mix_hex(bg_base, bg_canvas, 0.25)
        bg_elevated = s.get("bg_elevated") or _shift_hex(bg_surface, 7)
        bg_dock_title = s.get("bg_dock_title") or _shift_hex(bg_surface, 2)
        bg_sec_hdr = s.get("bg_sec_hdr") or _shift_hex(bg_surface, 10)
        bg_sub_hdr = s.get("bg_sub_hdr") or _shift_hex(bg_base, 8)
        bg_hover = s.get("bg_hover") or _shift_hex(bg_surface, 18)
        bg_card = s.get("bg_card") or _shift_hex(bg_base, 6)
        bg_card_hover = _shift_hex(bg_card, 10)
        bg_selected = _mix_hex(bg_surface, accent_blue, 0.28)
        border_hairline = s.get("border_hairline") or _mix_hex(bg_canvas, bg_base, 0.45)
        border_subtle = s.get("border_subtle") or _shift_hex(bg_surface, 18)
        border_focus = _shift_hex(border_subtle, 28)
        text_secondary = s.get("text_secondary") or _mix_hex(text_primary, bg_surface, 0.24)
        text_muted = s.get("text_muted") or _mix_hex(text_primary, bg_surface, 0.48)
        text_disabled = s.get("text_disabled") or _mix_hex(text_primary, bg_surface, 0.68)
        accent_hover = _shift_hex(accent, 18)
        accent_blue_subtle = _mix_hex(bg_surface, accent_blue, 0.30)
        accent_slider = _mix_hex(accent_blue, "#ffffff", 0.16)
        icon_color = _mix_hex(text_primary, bg_surface, 0.12)
        icon_hover = "#f5f7fa"
        icon_disabled = text_disabled
        btn_bg = _shift_hex(bg_surface, 15)
        btn_hover = _shift_hex(bg_surface, 26)
        btn_pressed = _shift_hex(bg_surface, 4)
        btn_border = _shift_hex(bg_surface, 34)
        menu_bg = _shift_hex(bg_surface, 9)
        tab_bg = _shift_hex(bg_surface, -1)
        scrollbar = _shift_hex(bg_surface, 32)
        scrollbar_hover = _shift_hex(bg_surface, 54)
        status_bg = _mix_hex(bg_surface, bg_base, 0.45)
        filmstrip_bg = _mix_hex(bg_canvas, bg_base, 0.55)
        sel_text = "#ffffff"
        hist_bg = bg_canvas
        hist_grid = _shift_hex(bg_canvas, 18)
        hist_border = border_subtle
        slider_groove = _shift_hex(bg_surface, 24)
        slider_thumb = _mix_hex(text_primary, "#ffffff", 0.15)
        slider_thumb_border = bg_canvas
        cb_fill_off = bg_input
        cb_border_off = _shift_hex(bg_surface, 38)
        cb_muted_fill = _shift_hex(bg_surface, 34)
        cb_muted_border = _shift_hex(bg_surface, 52)

    return {
        "name": s.get("name", "Custom Theme"),
        "is_light": is_light,
        "bg_canvas": bg_canvas,
        "bg_base": bg_base,
        "bg_surface": bg_surface,
        "bg_input": bg_input,
        "bg_elevated": bg_elevated,
        "bg_dock_title": bg_dock_title,
        "bg_sec_hdr": bg_sec_hdr,
        "bg_sub_hdr": bg_sub_hdr,
        "bg_hover": bg_hover,
        "bg_card": bg_card,
        "bg_card_hover": bg_card_hover,
        "bg_selected": bg_selected,
        "border_hairline": border_hairline,
        "border_subtle": border_subtle,
        "border_focus": border_focus,
        "text_primary": text_primary,
        "text_secondary": text_secondary,
        "text_muted": text_muted,
        "text_disabled": text_disabled,
        "sel_text": sel_text,
        "accent": accent,
        "accent_hover": accent_hover,
        "accent_blue": accent_blue,
        "accent_blue_subtle": accent_blue_subtle,
        "accent_slider": accent_slider,
        "icon_color": icon_color,
        "icon_hover": icon_hover,
        "icon_disabled": icon_disabled,
        "btn_bg": btn_bg,
        "btn_hover": btn_hover,
        "btn_pressed": btn_pressed,
        "btn_border": btn_border,
        "menu_bg": menu_bg,
        "tab_bg": tab_bg,
        "scrollbar": scrollbar,
        "scrollbar_hover": scrollbar_hover,
        "status_bg": status_bg,
        "filmstrip_bg": filmstrip_bg,
        "hist_bg": hist_bg,
        "hist_grid": hist_grid,
        "hist_border": hist_border,
        "slider_groove": slider_groove,
        "slider_thumb": slider_thumb,
        "slider_thumb_border": slider_thumb_border,
        "cb_fill_off": cb_fill_off,
        "cb_border_off": cb_border_off,
        "cb_muted_fill": cb_muted_fill,
        "cb_muted_border": cb_muted_border,
    }


def custom_themes_path() -> str:
    from ..app_paths import app_data_root
    root = app_data_root()
    try:
        os.makedirs(root, exist_ok=True)
    except OSError:
        pass
    return os.path.join(root, "themes.json")


def load_custom_themes() -> dict[str, dict]:
    p = custom_themes_path()
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            out: dict[str, dict] = {}
            for k, v in data.items():
                if isinstance(k, str) and isinstance(v, dict):
                    out[k] = v
            return out
    except Exception:
        pass
    return {}


def _write_custom_themes(themes: dict[str, dict]) -> None:
    p = custom_themes_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(themes, fh, indent=2)
        os.replace(tmp, p)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def save_custom_theme(name: str, seed: dict) -> str:
    if not isinstance(seed, dict):
        seed = {}
    clean = (str(name or "My Theme").strip() or "My Theme")[:160]
    slug = re.sub(r"[^a-z0-9]+", "_", clean.lower()).strip("_")[:80] or "theme"
    tid = f"custom:{slug}"
    themes = load_custom_themes()
    base = seed.get("base", DEFAULT_THEME_ID)
    if not isinstance(base, str) or base not in BUILTIN_THEME_SEEDS:
        base = DEFAULT_THEME_ID
    stored = {
        "name": clean,
        "base": base,
        "bg_canvas": _valid_hex_color(seed.get("bg_canvas")) or BG_CANVAS,
        "bg_base": _valid_hex_color(seed.get("bg_base")) or BG_BASE,
        "bg_surface": _valid_hex_color(seed.get("bg_surface")) or BG_SURFACE,
        "text_primary": _valid_hex_color(seed.get("text_primary")) or TEXT_PRIMARY,
        "accent": _valid_hex_color(seed.get("accent")) or ACCENT_AMBER,
        "accent_blue": _valid_hex_color(seed.get("accent_blue")) or ACCENT_BLUE,
    }
    # Keep any optional per-token overrides that came from a valid seed.
    for key in _SEED_COLOR_KEYS:
        if key in seed:
            safe = _valid_hex_color(seed[key])
            if safe is not None:
                stored[key] = safe
    themes[tid] = stored
    _write_custom_themes(themes)
    return tid


def delete_custom_theme(theme_id: str) -> bool:
    themes = load_custom_themes()
    if theme_id in themes:
        themes.pop(theme_id)
        _write_custom_themes(themes)
        return True
    return False


def list_themes() -> list[tuple[str, str, bool]]:
    """Return [(theme_id, display_name, is_custom), ...]."""
    out: list[tuple[str, str, bool]] = [
        (tid, seed["name"], False) for tid, seed in BUILTIN_THEME_SEEDS.items()
    ]
    customs = load_custom_themes()
    sorted_customs = sorted(
        customs.items(),
        key=lambda kv: str(kv[1].get("name") or kv[0]).lower(),
    )
    for tid, seed in sorted_customs:
        raw_name = seed.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else tid
        out.append((tid, name, True))
    return out


def get_theme_seed(theme_id: str) -> dict:
    if not isinstance(theme_id, str):
        theme_id = DEFAULT_THEME_ID
    if theme_id in BUILTIN_THEME_SEEDS:
        return dict(BUILTIN_THEME_SEEDS[theme_id])
    customs = load_custom_themes()
    if theme_id in customs:
        base_id = customs[theme_id].get("base", DEFAULT_THEME_ID)
        if not isinstance(base_id, str) or base_id not in BUILTIN_THEME_SEEDS:
            base_id = DEFAULT_THEME_ID
        merged = dict(BUILTIN_THEME_SEEDS.get(base_id, BUILTIN_THEME_SEEDS[DEFAULT_THEME_ID]))
        for key, value in customs[theme_id].items():
            if key in _SEED_COLOR_KEYS:
                safe = _valid_hex_color(value)
                if safe is not None:
                    merged[key] = safe
            elif key == "name":
                if isinstance(value, str) and value.strip():
                    merged["name"] = value.strip()
        return merged
    return dict(BUILTIN_THEME_SEEDS[DEFAULT_THEME_ID])


def get_theme(theme_id: str) -> dict:
    return derive_theme_tokens(get_theme_seed(theme_id))


def theme_swatch_icon(theme_id: str, size: int = 16) -> QIcon:
    """Small colour-swatch icon (surface + accent dot) for theme menu entries."""
    try:
        t = get_theme(theme_id)
        pm = QPixmap(int(size), int(size))
        pm.fill(QColor(0, 0, 0, 0))
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(QColor(t["border_subtle"]), 1))
        p.setBrush(QColor(t["bg_surface"]))
        p.drawRoundedRect(QRectF(0.5, 0.5, size - 1.0, size - 1.0), 3.0, 3.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(t["accent"]))
        inset = size * 0.28
        p.drawEllipse(QRectF(inset, inset, size - 2 * inset, size - 2 * inset))
        p.end()
        return QIcon(pm)
    except Exception:
        return QIcon()


_CURRENT_THEME_ID: str = DEFAULT_THEME_ID
_CURRENT_THEME: dict = get_theme(DEFAULT_THEME_ID)


def current_theme_id() -> str:
    return _CURRENT_THEME_ID


def current_theme() -> dict:
    return _CURRENT_THEME


def _sync_module_tokens(t: dict) -> None:
    global BG_CANVAS, BG_BASE, BG_SURFACE, BG_INPUT, BG_ELEVATED, BG_DOCK_TITLE
    global BG_SEC_HDR, BG_SUB_HDR, BG_HOVER, BORDER_HAIRLINE, BORDER_SUBTLE, BORDER_FOCUS
    global TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED, TEXT_DISABLED
    global ACCENT_AMBER, ACCENT_AMBER_HOVER, ACCENT_BLUE, ACCENT_BLUE_SUBTLE, ACCENT_SLIDER, COLOR_BG
    BG_CANVAS = t["bg_canvas"]
    BG_BASE = t["bg_base"]
    BG_SURFACE = t["bg_surface"]
    BG_INPUT = t["bg_input"]
    BG_ELEVATED = t["bg_elevated"]
    BG_DOCK_TITLE = t["bg_dock_title"]
    BG_SEC_HDR = t["bg_sec_hdr"]
    BG_SUB_HDR = t["bg_sub_hdr"]
    BG_HOVER = t["bg_hover"]
    BORDER_HAIRLINE = t["border_hairline"]
    BORDER_SUBTLE = t["border_subtle"]
    BORDER_FOCUS = t["border_focus"]
    TEXT_PRIMARY = t["text_primary"]
    TEXT_SECONDARY = t["text_secondary"]
    TEXT_MUTED = t["text_muted"]
    TEXT_DISABLED = t["text_disabled"]
    ACCENT_AMBER = t["accent"]
    ACCENT_AMBER_HOVER = t["accent_hover"]
    ACCENT_BLUE = t["accent_blue"]
    ACCENT_BLUE_SUBTLE = t["accent_blue_subtle"]
    ACCENT_SLIDER = t["accent_slider"]
    COLOR_BG = BG_CANVAS

# ---------------------------------------------------------------------------
# Stylesheets
# ---------------------------------------------------------------------------

def build_palette_stylesheet(t: dict | None = None) -> str:
    t = t or _CURRENT_THEME
    sub_body = _mix_hex(t["bg_base"], t["bg_canvas"], 0.35) if not t["is_light"] else _shift_hex(t["bg_base"], 5)
    slider_val = _mix_hex(t["accent_blue"], t["text_primary"], 0.45)
    return f"""
QScrollArea#editScroll {{
    background: {t['bg_base']};
    border: none;
}}
QWidget#sectionHeader {{
    background: {t['bg_sec_hdr']};
    border-bottom: 1px solid {t['border_hairline']};
}}
QWidget#sectionHeader:hover {{
    background: {t['bg_hover']};
}}
QWidget#subSectionHeader {{
    background: {t['bg_sub_hdr']};
    border-left: 2px solid {t['border_subtle']};
    border-bottom: 1px solid {t['border_hairline']};
}}
QWidget#subSectionHeader:hover {{
    background: {t['bg_hover']};
}}
QWidget#sectionBody {{
    background: {t['bg_base']};
}}
QWidget#subSectionBody {{
    background: {sub_body};
}}
QWidget#editToolStrip {{
    background: {t['bg_elevated']};
    border-bottom: 1px solid {t['border_hairline']};
}}
QLabel#sliderName {{
    color: {t['text_secondary']};
    font-size: 11px;
}}
QLabel#sliderNameModified {{
    color: {t['text_primary']};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#sliderValue {{
    color: {slider_val};
}}
QLabel#autoSummaryBox {{
    background: {t['bg_input']};
    border: 1px solid {t['border_subtle']};
    border-radius: 4px;
    padding: 6px 8px;
    color: {t['text_secondary']};
    font-size: 11px;
}}
"""


def _build_qss_for_theme(t: dict) -> str:
    is_light = t["is_light"]
    alt_row = _shift_hex(t["bg_base"], -5 if is_light else 4)
    item_hover = _shift_hex(t["bg_base"], -11 if is_light else 10)
    checked_bg = _mix_hex(t["bg_surface"], t["accent"], 0.14) if is_light else _shift_hex(t["bg_surface"], 14)
    checked_border = _mix_hex(t["border_subtle"], t["accent"], 0.35)
    cta_bg = t["btn_bg"]
    cta_hover = t["btn_hover"]
    off_bg = "#e6f4ea" if is_light else "#1d2820"
    off_bdr = "#a8dab5" if is_light else "#2e4a35"
    off_fg = "#1e7e34" if is_light else "#8fd19e"
    btn_dis_bg = _shift_hex(t["bg_surface"], -3 if is_light else 0)
    inp_dis_bg = _shift_hex(t["bg_input"], -8 if is_light else -4)
    tip_bg = "#2b2f36" if is_light else _shift_hex(t["bg_surface"], 12)
    tip_fg = "#f4f6f9"
    return f"""
QMainWindow, QDialog {{
    background: {t['bg_surface']};
    color: {t['text_primary']};
}}
QWidget {{
    font-family: "Segoe UI", "Inter", "Arial", sans-serif;
    font-size: 11.5px;
    color: {t['text_primary']};
}}
QWidget:disabled {{
    color: {t['text_disabled']};
}}

/* --- Menu Bar & Menus --- */
QMenuBar {{
    background: {t['bg_elevated']};
    border-bottom: 1px solid {t['border_hairline']};
    padding: 1px 4px;
    spacing: 2px;
}}
QMenuBar::item {{
    padding: 4px 9px;
    background: transparent;
    border-radius: 3px;
    color: {t['text_primary']};
}}
QMenuBar::item:selected {{
    background: {t['bg_hover']};
}}
QMenu {{
    background: {t['menu_bg']};
    border: 1px solid {t['border_subtle']};
    padding: 4px 2px;
}}
QMenu::item {{
    padding: 5px 26px 5px 22px;
    color: {t['text_primary']};
}}
QMenu::item:selected {{
    background: {t['accent_blue']};
    color: #ffffff;
}}
QMenu::item:disabled {{
    color: {t['text_disabled']};
}}
QMenu::separator {{
    height: 1px;
    background: {t['border_subtle']};
    margin: 4px 8px;
}}

/* --- Main Toolbar --- */
QToolBar {{
    background: {t['bg_elevated']};
    border: none;
    border-bottom: 1px solid {t['border_hairline']};
    spacing: 2px;
    padding: 3px 6px;
}}
QToolBar::separator {{
    width: 1px;
    background: {t['border_subtle']};
    margin: 4px 5px;
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 4px 5px;
    color: {t['text_primary']};
}}
QToolButton:hover {{
    background: {t['bg_hover']};
    border-color: {t['border_subtle']};
}}
QToolButton:pressed {{
    background: {t['btn_pressed']};
}}
QToolButton:checked {{
    background: {checked_bg};
    border-color: {checked_border};
    border-bottom: 2px solid {t['accent']};
    color: {t['accent']};
}}
QToolButton#exportCta {{
    background: {cta_bg};
    border: 1px solid {t['btn_border']};
    border-radius: 4px;
    padding: 4px 10px;
    font-weight: 600;
    color: {t['text_primary']};
}}
QToolButton#exportCta:hover {{
    background: {cta_hover};
    border-color: {t['accent']};
    color: {t['text_primary']};
}}
QToolButton#headerBtn {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 2px;
}}
QToolButton#headerBtn:hover {{
    background: {t['bg_hover']};
    border-color: {t['border_subtle']};
}}
QToolButton#headerBtn:checked {{
    background: {checked_bg};
    border-color: {t['accent']};
}}

/* --- Status Bar --- */
QStatusBar {{
    background: {t['status_bg']};
    color: {t['text_muted']};
    border-top: 1px solid {t['border_hairline']};
    min-height: 22px;
}}
QStatusBar::item {{
    border: none;
}}
QLabel#statusMono {{
    color: {t['text_secondary']};
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 11px;
    padding: 0 8px;
}}
QLabel#statusPill {{
    color: {t['text_secondary']};
    padding: 0 8px;
    font-size: 11px;
}}
QLabel#statusAmber {{
    color: {t['accent']};
    padding: 0 8px;
    font-size: 11px;
    font-weight: 600;
}}

/* --- Dock Widgets --- */
QDockWidget {{
    color: {t['text_primary']};
    titlebar-close-icon: none;
}}
QDockWidget::title {{
    background: {t['bg_dock_title']};
    padding: 5px 8px;
    text-align: left;
    font-weight: 600;
    color: {t['text_secondary']};
    border-bottom: 1px solid {t['border_hairline']};
}}

/* --- Lists, Trees, Tables --- */
QTreeView, QListView, QListWidget, QScrollArea, QTableWidget {{
    background: {t['bg_base']};
    border: none;
    alternate-background-color: {alt_row};
    outline: none;
}}
QTreeView::item, QListWidget::item {{
    padding: 3px 4px;
    border-left: 2px solid transparent;
}}
QTreeView::item:hover, QListWidget::item:hover {{
    background: {item_hover};
}}
QTreeView::item:selected, QListWidget::item:selected {{
    background: {t['accent_blue_subtle']};
    border-left: 2px solid {t['accent']};
    color: {t['sel_text']};
}}
QHeaderView::section {{
    background: {t['bg_sec_hdr']};
    border: none;
    border-bottom: 1px solid {t['border_hairline']};
    padding: 4px 6px;
    color: {t['text_secondary']};
}}

/* --- Scrollbars --- */
QScrollBar:vertical {{
    background: {t['bg_base']};
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {t['scrollbar']};
    min-height: 26px;
    border-radius: 4px;
    margin: 2px;
}}
QScrollBar::handle:vertical:hover {{
    background: {t['scrollbar_hover']};
}}
QScrollBar::add-line, QScrollBar::sub-line,
QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
    height: 0;
    width: 0;
}}
QScrollBar:horizontal {{
    background: {t['bg_base']};
    height: 10px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {t['scrollbar']};
    min-width: 26px;
    border-radius: 4px;
    margin: 2px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {t['scrollbar_hover']};
}}

/* --- Sliders --- */
QSlider::groove:horizontal {{
    height: 3px;
    background: {t['slider_groove']};
    border-radius: 1.5px;
}}
QSlider::sub-page:horizontal {{
    background: {t['accent_slider']};
    border-radius: 1.5px;
}}
QSlider::handle:horizontal {{
    background: {t['slider_thumb']};
    border: 1px solid {t['slider_thumb_border']};
    width: 11px;
    height: 11px;
    margin: -5px 0;
    border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{
    background: {t['accent']};
}}

/* --- Inputs & Combos --- */
QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit, QPlainTextEdit, QTextEdit {{
    background: {t['bg_input']};
    border: 1px solid {t['border_subtle']};
    border-radius: 3px;
    padding: 2px 5px;
    color: {t['text_primary']};
    selection-background-color: {t['accent_blue']};
    selection-color: #ffffff;
}}
QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus {{
    border-color: {t['accent']};
}}
QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{
    background: {inp_dis_bg};
    border-color: {t['border_hairline']};
    color: {t['text_disabled']};
}}
QComboBox {{
    padding-right: 18px;
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 18px;
    border-left: 1px solid {t['border_subtle']};
    border-top-right-radius: 3px;
    border-bottom-right-radius: 3px;
    background: {t['bg_elevated']};
}}
QComboBox::drop-down:hover {{
    background: {t['bg_hover']};
}}
QComboBox QAbstractItemView {{
    background: {t['menu_bg']};
    border: 1px solid {t['border_subtle']};
    color: {t['text_primary']};
    selection-background-color: {t['accent_blue']};
    selection-color: #ffffff;
    outline: none;
    padding: 2px;
}}

/* --- Radio Buttons --- */
QRadioButton {{
    spacing: 7px;
    color: {t['text_primary']};
}}
QRadioButton::indicator {{
    width: 13px;
    height: 13px;
    border-radius: 7px;
    border: 1.5px solid {t['cb_border_off']};
    background: {t['cb_fill_off']};
}}
QRadioButton::indicator:hover {{
    border-color: {t['accent']};
    background: {t['bg_hover']};
}}
QRadioButton::indicator:checked {{
    border: 1.5px solid {t['accent']};
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.46, fx:0.5, fy:0.5,
                                stop:0 {t['accent']}, stop:0.55 {t['accent']},
                                stop:0.68 {t['cb_fill_off']}, stop:1 {t['cb_fill_off']});
}}
QRadioButton::indicator:disabled {{
    border-color: {t['border_subtle']};
    background: {inp_dis_bg};
}}

/* --- Buttons --- */
QPushButton {{
    background: {t['btn_bg']};
    border: 1px solid {t['btn_border']};
    border-radius: 3px;
    padding: 4px 10px;
    color: {t['text_primary']};
}}
QPushButton:hover {{
    background: {t['btn_hover']};
    border-color: {t['border_focus']};
}}
QPushButton:pressed {{
    background: {t['btn_pressed']};
}}
QPushButton:default, QPushButton#primaryCta {{
    background: {t['accent_blue']};
    border-color: {t['accent_slider']};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton:default:hover, QPushButton#primaryCta:hover {{
    background: {t['accent_slider']};
}}
QPushButton:checked {{
    background: {checked_bg};
    border-color: {t['accent']};
    color: {t['accent']};
}}
QPushButton:disabled {{
    background: {btn_dis_bg};
    border-color: {t['border_hairline']};
    color: {t['text_disabled']};
}}

/* --- GroupBox, Splitter, ToolTip --- */
QGroupBox {{
    border: 1px solid {t['border_subtle']};
    border-radius: 4px;
    margin-top: 10px;
    padding: 8px 8px 6px 8px;
    background: {t['bg_base']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: {t['text_secondary']};
    font-weight: 600;
}}
QSplitter::handle {{
    background: {t['border_hairline']};
    width: 2px;
    height: 2px;
}}
QSplitter::handle:hover {{
    background: {t['accent']};
}}
QToolTip {{
    background: {tip_bg};
    color: {tip_fg};
    border: 1px solid {t['border_subtle']};
    padding: 4px 7px;
    border-radius: 3px;
}}

/* --- Tabs --- */
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {t['border_hairline']};
}}
QTabBar {{
    background: {t['tab_bg']};
}}
QTabBar::tab {{
    background: {t['tab_bg']};
    color: {t['text_muted']};
    padding: 6px 14px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}}
QTabBar::tab:hover {{
    color: {t['text_primary']};
    background: {t['bg_hover']};
}}
QTabBar::tab:selected {{
    background: {t['bg_base']};
    color: {t['text_primary']};
    font-weight: 600;
    border-bottom: 2px solid {t['accent']};
}}

/* --- Named Widgets & Bars --- */
QLabel#sectionTitle {{
    font-weight: 600;
    color: {t['text_primary']};
    font-size: 11.5px;
}}
QLabel#subSectionTitle {{
    font-weight: 500;
    color: {t['text_secondary']};
    font-size: 11px;
}}
QLabel#dimLabel {{
    color: {t['text_muted']};
    font-size: 11px;
}}
QLabel#shootingStrip {{
    background: {t['bg_input']};
    border: 1px solid {t['border_subtle']};
    border-radius: 4px;
    padding: 5px 8px;
    color: {t['text_primary']};
    font-weight: 600;
    font-size: 11px;
}}
QLabel#offlineBadge {{
    background: {off_bg};
    border: 1px solid {off_bdr};
    border-radius: 3px;
    padding: 5px 8px;
    color: {off_fg};
    font-size: 11px;
}}
QLabel#previewPath {{
    background: {t['bg_input']};
    border: 1px solid {t['border_subtle']};
    border-radius: 3px;
    padding: 4px 7px;
    color: {t['text_secondary']};
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 11px;
}}
QWidget#viewerArea {{
    background: {t['bg_canvas']};
}}
QWidget#filmstrip {{
    background: {t['filmstrip_bg']};
}}
QWidget#filterBar {{
    background: {t['bg_elevated']};
    border-bottom: 1px solid {t['border_hairline']};
}}
QWidget#utilityBar {{
    background: {t['bg_elevated']};
    border-top: 1px solid {t['border_hairline']};
}}
QWidget#cropBar {{
    background: {t['bg_elevated']};
    border-top: 1px solid {t['border_subtle']};
    border-bottom: 1px solid {t['border_hairline']};
}}
QWidget#compareBar {{
    background: {t['bg_elevated']};
    border-bottom: 1px solid {t['border_hairline']};
}}
QWidget#browserSectionHeader {{
    background: {t['bg_sec_hdr']};
    border-top: 1px solid {t['border_subtle']};
    border-bottom: 1px solid {t['border_hairline']};
}}
QWidget#dockCardHeader {{
    background: {t['bg_sec_hdr']};
    border-bottom: 1px solid {t['border_hairline']};
}}
QLabel#cropHint {{
    background: rgba(18, 19, 21, 220);
    color: #e6e8ea;
    padding: 4px 8px;
    border-radius: 3px;
}}
"""


APP_STYLE = _build_qss_for_theme(_CURRENT_THEME)
PALETTE_STYLESHEET = build_palette_stylesheet(_CURRENT_THEME)


def build_palette(t: dict | None = None) -> QPalette:
    """Build a studio QPalette matching `t` so Fusion primitives look crisp."""
    t = t or _CURRENT_THEME
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(t["bg_surface"]))
    pal.setColor(QPalette.WindowText, QColor(t["text_primary"]))
    pal.setColor(QPalette.Base, QColor(t["bg_input"]))
    pal.setColor(QPalette.AlternateBase, QColor(t["bg_base"]))
    pal.setColor(QPalette.ToolTipBase, QColor("#2e3136" if not t["is_light"] else "#2b2f36"))
    pal.setColor(QPalette.ToolTipText, QColor("#eef0f2"))
    pal.setColor(QPalette.Text, QColor(t["text_primary"]))
    pal.setColor(QPalette.Button, QColor(t["btn_bg"]))
    pal.setColor(QPalette.ButtonText, QColor(t["text_primary"]))
    pal.setColor(QPalette.BrightText, QColor("#ffffff" if not t["is_light"] else "#000000"))
    pal.setColor(QPalette.Highlight, QColor(t["accent_blue"]))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.Light, QColor(t["bg_hover"]))
    pal.setColor(QPalette.Midlight, QColor(t["bg_sec_hdr"]))
    pal.setColor(QPalette.Mid, QColor(t["bg_elevated"]))
    pal.setColor(QPalette.Dark, QColor(t["border_hairline"]))
    pal.setColor(QPalette.PlaceholderText, QColor(t["text_muted"]))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(t["text_disabled"]))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(t["text_disabled"]))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(t["text_disabled"]))
    return pal


def build_dark_palette() -> QPalette:
    return build_palette(_CURRENT_THEME)


def _ensure_qss_arrows(t: dict | None = None) -> dict[str, str]:
    """Render tiny 2x HiDPI vector arrow PNGs locally with QPainter for QSS subcontrols."""
    t = t or _CURRENT_THEME
    fg = t["icon_color"]
    dis = t["icon_disabled"]
    tag = f"{fg.lstrip('#')}_{dis.lstrip('#')}"
    try:
        from PySide6.QtCore import QStandardPaths
        base_cache = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppCacheLocation)
    except Exception:
        base_cache = ""
    if not base_cache:
        base_cache = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    cache_dir = os.path.join(base_cache, "Darkframe", "qss_arrows_v2")
    os.makedirs(cache_dir, exist_ok=True)
    specs = {
        "combo_down": (12, 8, fg, [(2.2, 2.2), (6.0, 6.0), (9.8, 2.2)]),
        "combo_down_dis": (12, 8, dis, [(2.2, 2.2), (6.0, 6.0), (9.8, 2.2)]),
        "spin_up": (10, 6, fg, [(2.0, 4.4), (5.0, 1.6), (8.0, 4.4)]),
        "spin_down": (10, 6, fg, [(2.0, 1.6), (5.0, 4.4), (8.0, 1.6)]),
        "spin_up_dis": (10, 6, dis, [(2.0, 4.4), (5.0, 1.6), (8.0, 4.4)]),
        "spin_down_dis": (10, 6, dis, [(2.0, 1.6), (5.0, 4.4), (8.0, 1.6)]),
    }
    urls: dict[str, str] = {}
    for key, (w, h, col, pts) in specs.items():
        path = os.path.join(cache_dir, f"{key}_{tag}.png")
        try:
            valid = os.path.isfile(path) and os.path.getsize(path) > 16
        except OSError:
            valid = False
        if not valid:
            dpr = 2
            pm = QPixmap(w * dpr, h * dpr)
            pm.fill(Qt.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing, True)
            p.scale(dpr, dpr)
            p.setPen(QPen(QColor(col), 1.45, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in pts]))
            p.end()
            tmp = f"{path}.{os.getpid()}.tmp"
            try:
                pm.save(tmp, "PNG")
                os.replace(tmp, path)
            finally:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass
        urls[key] = path.replace("\\", "/")
    return urls


def build_app_style(t: dict | None = None) -> str:
    """Return full theme QSS augmented with crisp local QPainter chevron subcontrol rules."""
    t = t or _CURRENT_THEME
    base_qss = _build_qss_for_theme(t)
    try:
        u = _ensure_qss_arrows(t)
    except Exception:
        return base_qss
    extra = f"""
QComboBox::down-arrow {{
    image: url("{u['combo_down']}");
    width: 10px;
    height: 7px;
}}
QComboBox::down-arrow:disabled {{
    image: url("{u['combo_down_dis']}");
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 16px;
    border-left: 1px solid {t['border_subtle']};
    border-top-right-radius: 3px;
    background: {t['bg_elevated']};
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 16px;
    border-left: 1px solid {t['border_subtle']};
    border-bottom-right-radius: 3px;
    background: {t['bg_elevated']};
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {t['bg_hover']};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{u['spin_up']}");
    width: 8px;
    height: 5px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{u['spin_down']}");
    width: 8px;
    height: 5px;
}}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{
    image: url("{u['spin_up_dis']}");
}}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{
    image: url("{u['spin_down_dis']}");
}}
"""
    return base_qss + extra


def resolve_theme_id(theme_id: str | None) -> str:
    """Return a selectable theme id, falling back to the default for stale/unknown values."""
    if isinstance(theme_id, str):
        if theme_id in BUILTIN_THEME_SEEDS or theme_id in load_custom_themes():
            return theme_id
    return DEFAULT_THEME_ID


def apply_studio_theme(app: QApplication | None = None, force: bool = False,
                       theme_id: str | None = None, custom_seed: dict | None = None) -> dict:
    """Apply Fusion style + QPalette + stylesheets for `theme_id` (or live `custom_seed`)."""
    global _CURRENT_THEME_ID, _CURRENT_THEME, APP_STYLE, PALETTE_STYLESHEET
    app = app or QApplication.instance()
    changed = False
    if custom_seed is not None:
        _CURRENT_THEME = derive_theme_tokens(custom_seed)
        if theme_id:
            _CURRENT_THEME_ID = theme_id
        _sync_module_tokens(_CURRENT_THEME)
        _ICON_CACHE.clear()
        changed = True
    elif theme_id is not None:
        theme_id = resolve_theme_id(theme_id)
        if theme_id != _CURRENT_THEME_ID or force:
            _CURRENT_THEME_ID = theme_id
            _CURRENT_THEME = get_theme(theme_id)
            _sync_module_tokens(_CURRENT_THEME)
            _ICON_CACHE.clear()
            changed = True

    if app is None:
        return _CURRENT_THEME
    if not force and not changed and app.property("_darkframe_theme_applied"):
        return _CURRENT_THEME
    if not app.property("_darkframe_fusion_applied"):
        fusion = QStyleFactory.create("Fusion")
        if fusion is not None:
            app.setStyle(fusion)
        app.setProperty("_darkframe_fusion_applied", True)

    app.setPalette(build_palette(_CURRENT_THEME))
    APP_STYLE = _build_qss_for_theme(_CURRENT_THEME)
    PALETTE_STYLESHEET = build_palette_stylesheet(_CURRENT_THEME)
    qss = build_app_style(_CURRENT_THEME) + PALETTE_STYLESHEET
    if app.styleSheet() != qss:
        app.setStyleSheet(qss)
    app.setProperty("_darkframe_theme_applied", True)
    return _CURRENT_THEME


# ---------------------------------------------------------------------------
# QPainter Vector Icon Factory (2x HiDPI)
# ---------------------------------------------------------------------------

_ICON_CACHE: dict[tuple, QIcon] = {}


def draw_glyph(p: QPainter, name: str, rect: QRectF, color: QColor) -> None:
    """Paint a crisp vector glyph in `rect` (mapped from 0..20 coords)."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    sx = rect.width() / 20.0
    sy = rect.height() / 20.0
    p.translate(rect.left(), rect.top())
    p.scale(sx, sy)

    pen = QPen(color, 1.45, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    thin = QPen(color, 1.15, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    if name == "folder_open":
        path = QPainterPath()
        path.moveTo(2.5, 5.5)
        path.lineTo(7.5, 5.5)
        path.lineTo(9.2, 7.3)
        path.lineTo(16.8, 7.3)
        path.lineTo(16.8, 10.0)
        p.drawPath(path)
        poly = QPolygonF([QPointF(2.5, 5.5), QPointF(2.5, 15.8), QPointF(15.6, 15.8),
                          QPointF(18.0, 10.2), QPointF(5.2, 10.2), QPointF(2.5, 15.8)])
        p.drawPolyline(poly)

    elif name == "export":
        # Tray + upward-right arrow
        path = QPainterPath()
        path.moveTo(3.0, 11.5)
        path.lineTo(3.0, 16.5)
        path.lineTo(17.0, 16.5)
        path.lineTo(17.0, 11.5)
        p.drawPath(path)
        p.drawLine(QPointF(10.0, 12.8), QPointF(10.0, 3.6))
        p.drawPolyline(QPolygonF([QPointF(6.5, 7.0), QPointF(10.0, 3.5), QPointF(13.5, 7.0)]))

    elif name == "print":
        p.drawRect(QRectF(5.5, 2.8, 9.0, 4.2))
        p.drawRoundedRect(QRectF(2.8, 7.0, 14.4, 6.2), 1.5, 1.5)
        p.drawRect(QRectF(5.5, 11.2, 9.0, 5.8))
        p.setPen(thin)
        p.drawLine(QPointF(7.4, 13.6), QPointF(12.6, 13.6))
        p.drawLine(QPointF(7.4, 15.4), QPointF(11.4, 15.4))

    elif name == "save":
        p.drawRoundedRect(QRectF(3.2, 3.0, 13.6, 14.0), 1.4, 1.4)
        p.drawRect(QRectF(6.2, 3.0, 7.2, 4.6))
        p.drawRect(QRectF(5.8, 11.0, 8.4, 6.0))

    elif name == "view_grid":
        for r in range(3):
            for c in range(3):
                p.drawRoundedRect(QRectF(2.6 + c * 5.4, 2.6 + r * 5.4, 3.9, 3.9), 0.7, 0.7)

    elif name == "view_list":
        for r in range(3):
            y = 3.2 + r * 5.3
            p.drawRoundedRect(QRectF(2.6, y, 4.2, 3.6), 0.6, 0.6)
            p.drawLine(QPointF(8.8, y + 1.0), QPointF(17.2, y + 1.0))
            p.setPen(thin)
            p.drawLine(QPointF(8.8, y + 3.0), QPointF(14.5, y + 3.0))
            p.setPen(pen)

    elif name == "view_single":
        p.drawRoundedRect(QRectF(2.5, 3.5, 15.0, 13.0), 1.4, 1.4)
        p.setPen(thin)
        p.drawPolyline(QPolygonF([QPointF(4.0, 14.2), QPointF(8.2, 9.5), QPointF(11.2, 12.6),
                                  QPointF(13.8, 10.2), QPointF(16.2, 14.2)]))
        p.setBrush(color)
        p.drawEllipse(QPointF(13.6, 6.8), 1.1, 1.1)

    elif name == "view_compare2":
        p.drawRoundedRect(QRectF(2.4, 3.5, 6.6, 13.0), 1.0, 1.0)
        p.drawRoundedRect(QRectF(11.0, 3.5, 6.6, 13.0), 1.0, 1.0)

    elif name == "view_compare4":
        p.drawRoundedRect(QRectF(2.4, 3.0, 6.6, 6.0), 0.9, 0.9)
        p.drawRoundedRect(QRectF(11.0, 3.0, 6.6, 6.0), 0.9, 0.9)
        p.drawRoundedRect(QRectF(2.4, 11.0, 6.6, 6.0), 0.9, 0.9)
        p.drawRoundedRect(QRectF(11.0, 11.0, 6.6, 6.0), 0.9, 0.9)

    elif name == "filmstrip":
        # Distinct filmstrip roll with top/bottom sprocket holes
        p.drawRoundedRect(QRectF(2.2, 4.2, 15.6, 11.6), 1.2, 1.2)
        p.setPen(thin)
        p.drawLine(QPointF(2.4, 6.8), QPointF(17.6, 6.8))
        p.drawLine(QPointF(2.4, 13.2), QPointF(17.6, 13.2))
        p.drawLine(QPointF(7.4, 6.8), QPointF(7.4, 13.2))
        p.drawLine(QPointF(12.6, 6.8), QPointF(12.6, 13.2))
        for x in (4.6, 10.0, 15.4):
            p.drawLine(QPointF(x, 4.6), QPointF(x, 6.3))
            p.drawLine(QPointF(x, 13.7), QPointF(x, 15.4))

    elif name == "filmstrip_h":
        p.drawRoundedRect(QRectF(2.6, 2.8, 14.8, 9.4), 1.0, 1.0)
        for i in range(4):
            p.drawRect(QRectF(2.8 + i * 3.85, 14.2, 2.9, 2.9))

    elif name == "filmstrip_v":
        p.drawRoundedRect(QRectF(2.6, 2.8, 10.2, 14.4), 1.0, 1.0)
        for i in range(4):
            p.drawRect(QRectF(14.5, 2.9 + i * 3.75, 2.9, 2.8))

    elif name == "stack_pairs":
        p.drawRoundedRect(QRectF(2.5, 5.2, 11.5, 11.5), 1.2, 1.2)
        path = QPainterPath()
        path.moveTo(6.0, 5.2)
        path.lineTo(6.0, 3.2)
        path.lineTo(17.2, 3.2)
        path.lineTo(17.2, 13.8)
        path.lineTo(14.0, 13.8)
        p.drawPath(path)

    elif name in ("burst_group", "burst_stack"):
        p.drawRoundedRect(QRectF(2.4, 6.5, 10.5, 10.5), 1.0, 1.0)
        p.drawPolyline(QPolygonF([QPointF(5.2, 6.5), QPointF(5.2, 4.5), QPointF(15.2, 4.5), QPointF(15.2, 14.5), QPointF(12.9, 14.5)]))
        p.setPen(thin)
        p.drawPolyline(QPolygonF([QPointF(7.8, 4.5), QPointF(7.8, 2.6), QPointF(17.6, 2.6), QPointF(17.6, 12.2), QPointF(15.2, 12.2)]))

    elif name == "zoom_fit":
        # Four inward corner brackets
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x0 = 3.0 if dx == 0 else 17.0
            y0 = 3.0 if dy == 0 else 17.0
            sx_d = 1.0 if dx == 0 else -1.0
            sy_d = 1.0 if dy == 0 else -1.0
            p.drawPolyline(QPolygonF([QPointF(x0 + sx_d * 4.0, y0), QPointF(x0, y0), QPointF(x0, y0 + sy_d * 4.0)]))
        p.setPen(thin)
        p.drawRect(QRectF(7.0, 7.0, 6.0, 6.0))

    elif name == "zoom_fill":
        p.drawRoundedRect(QRectF(3.0, 3.0, 14.0, 14.0), 1.0, 1.0)
        p.drawLine(QPointF(10.0, 5.2), QPointF(10.0, 14.8))
        p.drawPolyline(QPolygonF([QPointF(7.8, 7.2), QPointF(10.0, 5.0), QPointF(12.2, 7.2)]))
        p.drawPolyline(QPolygonF([QPointF(7.8, 12.8), QPointF(10.0, 15.0), QPointF(12.2, 12.8)]))

    elif name == "zoom_100":
        p.drawRoundedRect(QRectF(2.2, 4.2, 15.6, 11.6), 1.6, 1.6)
        # 1 : 1 crisp vector strokes
        p.drawLine(QPointF(6.2, 7.2), QPointF(6.2, 12.8))
        p.drawLine(QPointF(5.0, 8.2), QPointF(6.2, 7.2))
        p.drawLine(QPointF(13.8, 7.2), QPointF(13.8, 12.8))
        p.drawLine(QPointF(12.6, 8.2), QPointF(13.8, 7.2))
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(10.0, 8.7), 0.9, 0.9)
        p.drawEllipse(QPointF(10.0, 11.5), 0.9, 0.9)

    elif name == "zoom_in":
        p.drawEllipse(QPointF(8.8, 8.8), 5.3, 5.3)
        p.drawLine(QPointF(12.8, 12.8), QPointF(17.2, 17.2))
        p.drawLine(QPointF(6.4, 8.8), QPointF(11.2, 8.8))
        p.drawLine(QPointF(8.8, 6.4), QPointF(8.8, 11.2))

    elif name == "zoom_out":
        p.drawEllipse(QPointF(8.8, 8.8), 5.3, 5.3)
        p.drawLine(QPointF(12.8, 12.8), QPointF(17.2, 17.2))
        p.drawLine(QPointF(6.4, 8.8), QPointF(11.2, 8.8))

    elif name == "before_after":
        p.drawRoundedRect(QRectF(2.5, 3.5, 15.0, 13.0), 1.2, 1.2)
        p.drawLine(QPointF(10.0, 2.2), QPointF(10.0, 17.8))
        fill = QColor(color)
        fill.setAlpha(70)
        p.fillRect(QRectF(3.2, 4.2, 6.3, 11.6), fill)
        p.setPen(thin)
        p.drawLine(QPointF(5.0, 10.0), QPointF(7.8, 10.0))
        p.drawLine(QPointF(12.2, 10.0), QPointF(15.0, 10.0))

    elif name == "overlay_grid":
        p.drawRect(QRectF(2.8, 2.8, 14.4, 14.4))
        p.setPen(thin)
        p.drawLine(QPointF(7.6, 2.8), QPointF(7.6, 17.2))
        p.drawLine(QPointF(12.4, 2.8), QPointF(12.4, 17.2))
        p.drawLine(QPointF(2.8, 7.6), QPointF(17.2, 7.6))
        p.drawLine(QPointF(2.8, 12.4), QPointF(17.2, 12.4))

    elif name == "focus_point":
        # Outer AF frame brackets + inner AF box
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x0 = 2.6 if dx == 0 else 17.4
            y0 = 3.2 if dy == 0 else 16.8
            sx_d = 1.0 if dx == 0 else -1.0
            sy_d = 1.0 if dy == 0 else -1.0
            p.drawPolyline(QPolygonF([QPointF(x0 + sx_d * 3.4, y0), QPointF(x0, y0), QPointF(x0, y0 + sy_d * 3.4)]))
        p.drawRect(QRectF(7.2, 7.2, 5.6, 5.6))
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(10.0, 10.0), 1.1, 1.1)

    elif name == "clip_highlights":
        poly = QPolygonF([QPointF(10.0, 3.0), QPointF(17.2, 15.8), QPointF(2.8, 15.8)])
        p.drawPolygon(poly)
        p.drawLine(QPointF(10.0, 7.8), QPointF(10.0, 11.4))
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(10.0, 13.7), 1.0, 1.0)

    elif name == "clip_shadows":
        p.drawEllipse(QPointF(10.0, 10.0), 6.8, 6.8)
        path = QPainterPath()
        path.moveTo(10.0, 3.4)
        path.arcTo(QRectF(3.4, 3.4, 13.2, 13.2), 90, 180)
        path.closeSubpath()
        c = QColor(color)
        c.setAlpha(150)
        p.fillPath(path, c)

    elif name == "rotate_ccw":
        p.drawArc(QRectF(3.8, 4.2, 12.4, 12.4), 30 * 16, 265 * 16)
        p.drawPolyline(QPolygonF([QPointF(4.0, 5.0), QPointF(4.3, 8.8), QPointF(8.0, 7.8)]))

    elif name == "rotate_cw":
        p.drawArc(QRectF(3.8, 4.2, 12.4, 12.4), -115 * 16, 265 * 16)
        p.drawPolyline(QPolygonF([QPointF(16.0, 5.0), QPointF(15.7, 8.8), QPointF(12.0, 7.8)]))

    elif name == "crop":
        p.drawPolyline(QPolygonF([QPointF(6.2, 2.5), QPointF(6.2, 13.8), QPointF(17.5, 13.8)]))
        p.drawPolyline(QPolygonF([QPointF(2.5, 6.2), QPointF(13.8, 6.2), QPointF(13.8, 17.5)]))

    elif name == "straighten":
        p.drawLine(QPointF(2.4, 12.8), QPointF(17.6, 7.2))
        p.setPen(thin)
        p.drawLine(QPointF(2.4, 15.8), QPointF(17.6, 15.8))
        p.drawLine(QPointF(6.0, 14.3), QPointF(6.0, 15.8))
        p.drawLine(QPointF(10.0, 13.5), QPointF(10.0, 15.8))
        p.drawLine(QPointF(14.0, 14.3), QPointF(14.0, 15.8))

    elif name == "retouch_brush":
        p.drawLine(QPointF(14.5, 3.2), QPointF(8.2, 11.2))
        path = QPainterPath()
        path.moveTo(8.2, 11.2)
        path.cubicTo(6.0, 12.0, 4.2, 13.5, 3.2, 16.5)
        path.cubicTo(6.8, 16.2, 8.8, 15.0, 9.6, 12.6)
        path.closeSubpath()
        c = QColor(color)
        c.setAlpha(150)
        p.fillPath(path, c)
        p.drawPath(path)

    elif name == "control_point":
        p.drawEllipse(QPointF(10.0, 10.0), 6.8, 6.8)
        p.setPen(thin)
        p.drawEllipse(QPointF(10.0, 10.0), 3.3, 3.3)
        p.drawLine(QPointF(10.0, 1.8), QPointF(10.0, 4.5))
        p.drawLine(QPointF(10.0, 15.5), QPointF(10.0, 18.2))
        p.drawLine(QPointF(1.8, 10.0), QPointF(4.5, 10.0))
        p.drawLine(QPointF(15.5, 10.0), QPointF(18.2, 10.0))
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(10.0, 10.0), 1.3, 1.3)

    elif name == "gray_point":
        # Eyedropper pipette
        p.drawLine(QPointF(12.2, 4.4), QPointF(15.6, 7.8))
        p.drawLine(QPointF(14.0, 3.2), QPointF(16.8, 6.0))
        poly = QPolygonF([QPointF(12.8, 5.2), QPointF(5.5, 12.5), QPointF(4.2, 15.8),
                          QPointF(7.5, 14.5), QPointF(14.8, 7.2)])
        p.drawPolygon(poly)

    elif name in ("revert_all", "reset_sec"):
        p.drawArc(QRectF(4.0, 4.0, 12.0, 12.0), 35 * 16, 285 * 16)
        p.drawPolyline(QPolygonF([QPointF(3.6, 5.2), QPointF(4.3, 8.8), QPointF(7.8, 7.8)]))

    elif name == "copy_adj":
        p.drawRoundedRect(QRectF(3.2, 5.6, 10.4, 11.4), 1.2, 1.2)
        p.drawPolyline(QPolygonF([QPointF(6.4, 5.6), QPointF(6.4, 3.0), QPointF(16.6, 3.0),
                                  QPointF(16.6, 14.0), QPointF(13.6, 14.0)]))
        p.setPen(thin)
        p.drawLine(QPointF(5.4, 9.6), QPointF(11.4, 9.6))
        p.drawLine(QPointF(5.4, 13.0), QPointF(11.4, 13.0))

    elif name == "slideshow":
        p.drawRoundedRect(QRectF(2.4, 3.6, 15.2, 11.0), 1.3, 1.3)
        p.drawLine(QPointF(7.5, 16.8), QPointF(12.5, 16.8))
        p.drawLine(QPointF(10.0, 14.6), QPointF(10.0, 16.8))
        tri = QPolygonF([QPointF(8.2, 6.6), QPointF(8.2, 11.6), QPointF(12.8, 9.1)])
        p.setBrush(color)
        p.drawPolygon(tri)

    elif name == "star_filled":
        pts = _star_poly(10.0, 10.2, 7.4, 3.1)
        p.setBrush(color)
        p.setPen(QPen(color, 0.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolygon(pts)

    elif name == "star_empty":
        pts = _star_poly(10.0, 10.2, 7.0, 3.0)
        p.setPen(thin)
        p.drawPolygon(pts)

    elif name == "protect_key":
        # key glyph
        p.drawEllipse(QPointF(6.6, 10.0), 3.4, 3.4)
        p.drawLine(QPointF(10.0, 10.0), QPointF(17.5, 10.0))
        p.drawLine(QPointF(14.5, 10.0), QPointF(14.5, 13.0))
        p.drawLine(QPointF(17.0, 10.0), QPointF(17.0, 12.6))

    elif name == "edited_badge":
        p.setPen(thin)
        for y, kx in ((5.4, 7.5), (10.0, 13.0), (14.6, 8.8)):
            p.drawLine(QPointF(3.0, y), QPointF(17.0, y))
            p.setBrush(color)
            p.drawEllipse(QPointF(kx, y), 1.6, 1.6)
            p.setBrush(Qt.NoBrush)

    elif name == "filter_funnel":
        poly = QPolygonF([QPointF(2.8, 3.8), QPointF(17.2, 3.8), QPointF(11.6, 10.4),
                          QPointF(11.6, 16.4), QPointF(8.4, 14.8), QPointF(8.4, 10.4)])
        p.drawPolygon(poly)

    elif name == "search":
        p.drawEllipse(QPointF(8.8, 8.8), 5.0, 5.0)
        p.drawLine(QPointF(12.6, 12.6), QPointF(16.8, 16.8))

    elif name == "clear_x":
        p.drawLine(QPointF(5.5, 5.5), QPointF(14.5, 14.5))
        p.drawLine(QPointF(14.5, 5.5), QPointF(5.5, 14.5))

    elif name == "favorite_star":
        pts = _star_poly(10.0, 10.2, 6.8, 2.9)
        p.drawPolygon(pts)

    elif name == "album_stack":
        p.drawRoundedRect(QRectF(3.0, 5.5, 12.0, 11.2), 1.2, 1.2)
        p.drawPolyline(QPolygonF([QPointF(6.2, 5.5), QPointF(6.2, 3.2), QPointF(17.2, 3.2), QPointF(17.2, 14.0), QPointF(15.0, 14.0)]))

    elif name in ("smartlist", "smartlist_filter"):
        p.drawRoundedRect(QRectF(3.0, 3.0, 14.0, 14.0), 2.0, 2.0)
        p.setPen(thin)
        p.drawLine(QPointF(6.2, 7.0), QPointF(13.8, 7.0))
        p.drawLine(QPointF(6.2, 10.2), QPointF(12.2, 10.2))
        p.drawLine(QPointF(6.2, 13.4), QPointF(10.5, 13.4))
        p.setBrush(color)
        p.drawEllipse(QPointF(14.2, 13.4), 1.3, 1.3)

    elif name == "folder_tree":
        path = QPainterPath()
        path.moveTo(2.8, 5.2)
        path.lineTo(7.8, 5.2)
        path.lineTo(9.4, 7.0)
        path.lineTo(17.2, 7.0)
        path.lineTo(17.2, 15.8)
        path.lineTo(2.8, 15.8)
        path.closeSubpath()
        p.drawPath(path)

    elif name == "folder_move":
        path = QPainterPath()
        path.moveTo(2.4, 5.0)
        path.lineTo(7.0, 5.0)
        path.lineTo(8.5, 6.8)
        path.lineTo(16.6, 6.8)
        path.lineTo(16.6, 15.4)
        path.lineTo(2.4, 15.4)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(7.2, 11.2), QPointF(13.2, 11.2))
        p.drawPolyline(QPolygonF([QPointF(10.8, 8.8), QPointF(13.2, 11.2), QPointF(10.8, 13.6)]))

    elif name == "folder_copy":
        p.drawRoundedRect(QRectF(2.8, 6.0, 10.6, 10.4), 1.2, 1.2)
        p.drawPolyline(QPolygonF([QPointF(6.0, 6.0), QPointF(6.0, 3.6), QPointF(16.8, 3.6),
                                  QPointF(16.8, 13.8), QPointF(13.4, 13.8)]))

    elif name == "explorer_open":
        p.drawRoundedRect(QRectF(3.0, 4.2, 11.8, 12.2), 1.2, 1.2)
        p.drawLine(QPointF(10.2, 9.8), QPointF(16.8, 3.2))
        p.drawPolyline(QPolygonF([QPointF(12.8, 3.2), QPointF(16.8, 3.2), QPointF(16.8, 7.2)]))

    elif name == "play":
        tri = QPolygonF([QPointF(6.2, 4.2), QPointF(6.2, 15.8), QPointF(15.6, 10.0)])
        p.setBrush(color)
        p.drawPolygon(tri)

    elif name == "stop":
        p.setBrush(color)
        p.drawRoundedRect(QRectF(5.2, 5.2, 9.6, 9.6), 1.2, 1.2)

    elif name == "plus":
        p.drawLine(QPointF(10.0, 4.5), QPointF(10.0, 15.5))
        p.drawLine(QPointF(4.5, 10.0), QPointF(15.5, 10.0))

    elif name == "minus":
        p.drawLine(QPointF(4.8, 10.0), QPointF(15.2, 10.0))

    elif name in ("pencil", "rename_edit"):
        p.drawPolygon(QPolygonF([QPointF(13.6, 3.2), QPointF(16.8, 6.4), QPointF(7.2, 16.0),
                                 QPointF(3.4, 16.6), QPointF(4.0, 12.8)]))

    elif name in ("trash", "trash_bin"):
        p.drawLine(QPointF(3.8, 5.6), QPointF(16.2, 5.6))
        p.drawLine(QPointF(7.6, 3.4), QPointF(12.4, 3.4))
        p.drawRoundedRect(QRectF(5.2, 5.6, 9.6, 11.4), 1.0, 1.0)
        p.setPen(thin)
        p.drawLine(QPointF(8.3, 8.2), QPointF(8.3, 14.5))
        p.drawLine(QPointF(11.7, 8.2), QPointF(11.7, 14.5))

    elif name == "chevron_right":
        p.drawPolyline(QPolygonF([QPointF(7.5, 5.0), QPointF(13.0, 10.0), QPointF(7.5, 15.0)]))

    elif name == "chevron_down":
        p.drawPolyline(QPolygonF([QPointF(5.0, 7.5), QPointF(10.0, 13.0), QPointF(15.0, 7.5)]))

    elif name == "swap_hv":
        p.drawLine(QPointF(4.0, 7.5), QPointF(16.0, 7.5))
        p.drawPolyline(QPolygonF([QPointF(13.2, 4.8), QPointF(16.0, 7.5), QPointF(13.2, 10.2)]))
        p.drawLine(QPointF(16.0, 12.8), QPointF(4.0, 12.8))
        p.drawPolyline(QPolygonF([QPointF(6.8, 10.1), QPointF(4.0, 12.8), QPointF(6.8, 15.5)]))

    elif name == "navigator":
        p.drawRoundedRect(QRectF(2.6, 3.6, 14.8, 12.8), 1.0, 1.0)
        p.drawRect(QRectF(5.6, 6.2, 6.4, 5.2))

    elif name == "voice_memo":
        p.drawRoundedRect(QRectF(7.6, 3.2, 4.8, 8.2), 2.4, 2.4)
        p.drawArc(QRectF(5.2, 6.4, 9.6, 7.6), 190 * 16, 160 * 16)
        p.drawLine(QPointF(10.0, 14.0), QPointF(10.0, 17.0))
        p.drawLine(QPointF(7.2, 17.0), QPointF(12.8, 17.0))

    elif name == "gpx_pin":
        path = QPainterPath()
        path.moveTo(10.0, 17.4)
        path.cubicTo(4.2, 12.2, 4.2, 7.2, 10.0, 3.0)
        path.cubicTo(15.8, 7.2, 15.8, 12.2, 10.0, 17.4)
        p.drawPath(path)
        p.drawEllipse(QPointF(10.0, 8.5), 2.1, 2.1)

    elif name in ("merge", "merge_frames"):
        p.drawRoundedRect(QRectF(3.0, 6.5, 9.5, 9.5), 1.2, 1.2)
        p.drawRoundedRect(QRectF(7.5, 3.5, 9.5, 9.5), 1.2, 1.2)

    # --- 14 Edit Palette Section Icons ---
    elif name == "sec_exposure":
        p.drawRoundedRect(QRectF(2.8, 2.8, 14.4, 14.4), 2.2, 2.2)
        p.drawLine(QPointF(4.2, 15.8), QPointF(15.8, 4.2))
        p.setPen(thin)
        p.drawLine(QPointF(5.2, 6.8), QPointF(8.8, 6.8))
        p.drawLine(QPointF(7.0, 5.0), QPointF(7.0, 8.6))
        p.drawLine(QPointF(11.4, 13.4), QPointF(15.0, 13.4))

    elif name == "sec_wb":
        # Water droplet / Kelvin emblem
        path = QPainterPath()
        path.moveTo(10.0, 2.8)
        path.cubicTo(14.5, 8.4, 15.6, 11.4, 15.6, 13.0)
        path.arcTo(QRectF(4.4, 7.4, 11.2, 11.2), 0, -180)
        path.cubicTo(4.4, 11.4, 5.5, 8.4, 10.0, 2.8)
        p.drawPath(path)

    elif name == "sec_pc":
        p.drawRoundedRect(QRectF(2.8, 3.8, 14.4, 12.4), 1.8, 1.8)
        p.drawEllipse(QPointF(10.0, 10.0), 3.8, 3.8)
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(14.8, 6.2), 0.9, 0.9)

    elif name == "sec_adl":
        p.drawEllipse(QPointF(10.0, 10.0), 6.2, 6.2)
        path = QPainterPath()
        path.moveTo(10.0, 3.8)
        path.arcTo(QRectF(3.8, 3.8, 12.4, 12.4), 90, -180)
        path.closeSubpath()
        c = QColor(color)
        c.setAlpha(130)
        p.fillPath(path, c)

    elif name == "sec_booster":
        p.drawPolygon(QPolygonF([QPointF(10.0, 2.8), QPointF(16.8, 10.0), QPointF(10.0, 17.2), QPointF(3.2, 10.0)]))
        p.setPen(thin)
        p.drawEllipse(QPointF(10.0, 10.0), 2.3, 2.3)

    elif name == "sec_lens":
        p.drawEllipse(QPointF(10.0, 10.0), 6.8, 6.8)
        p.setPen(thin)
        p.drawEllipse(QPointF(10.0, 10.0), 3.6, 3.6)
        p.drawLine(QPointF(4.2, 10.0), QPointF(15.8, 10.0))

    elif name == "sec_geometry":
        p.drawPolyline(QPolygonF([QPointF(5.5, 2.8), QPointF(5.5, 14.5), QPointF(17.2, 14.5)]))
        p.drawPolyline(QPolygonF([QPointF(2.8, 5.5), QPointF(14.5, 5.5), QPointF(14.5, 17.2)]))

    elif name == "sec_levels":
        p.drawRect(QRectF(3.0, 3.0, 14.0, 14.0))
        path = QPainterPath()
        path.moveTo(3.5, 16.5)
        path.cubicTo(7.5, 15.8, 12.5, 4.2, 16.5, 3.5)
        p.drawPath(path)

    elif name == "sec_lch":
        p.drawEllipse(QPointF(10.0, 10.0), 6.5, 6.5)
        p.setPen(thin)
        for deg in (0, 120, 240):
            rad = math.radians(deg)
            p.drawLine(QPointF(10.0, 10.0), QPointF(10.0 + 6.3 * math.cos(rad), 10.0 + 6.3 * math.sin(rad)))

    elif name == "sec_light":
        p.drawEllipse(QPointF(10.0, 10.0), 3.6, 3.6)
        for i in range(8):
            ang = math.radians(i * 45)
            p.drawLine(QPointF(10.0 + 5.3 * math.cos(ang), 10.0 + 5.3 * math.sin(ang)),
                       QPointF(10.0 + 7.2 * math.cos(ang), 10.0 + 7.2 * math.sin(ang)))

    elif name == "sec_sharpness":
        p.drawPolygon(QPolygonF([QPointF(10.0, 3.2), QPointF(16.8, 16.2), QPointF(3.2, 16.2)]))

    elif name == "sec_noise":
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        for r in range(3):
            for c in range(3):
                rad = 1.45 if (r + c) % 2 == 0 else 0.9
                p.drawEllipse(QPointF(4.8 + c * 5.2, 4.8 + r * 5.2), rad, rad)

    elif name == "sec_portrait":
        p.drawEllipse(QPointF(10.0, 7.0), 3.0, 3.0)
        path = QPainterPath()
        path.moveTo(4.0, 16.8)
        path.cubicTo(4.4, 12.5, 15.6, 12.5, 16.0, 16.8)
        p.drawPath(path)

    elif name == "sec_retouch":
        p.drawRoundedRect(QRectF(4.0, 7.2, 12.0, 5.6), 2.8, 2.8)
        p.setPen(thin)
        p.drawLine(QPointF(8.0, 7.4), QPointF(8.0, 12.6))
        p.drawLine(QPointF(12.0, 7.4), QPointF(12.0, 12.6))

    elif name == "sec_auto":
        # 4-point sparkle + companion stars (Smart Auto-Edit)
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        sp = QPainterPath()
        sp.moveTo(9.0, 2.5)
        sp.quadTo(9.4, 8.6, 15.5, 9.0)
        sp.quadTo(9.4, 9.4, 9.0, 15.5)
        sp.quadTo(8.6, 9.4, 2.5, 9.0)
        sp.quadTo(8.6, 8.6, 9.0, 2.5)
        p.drawPath(sp)
        p.drawEllipse(QPointF(15.2, 4.2), 1.3, 1.3)
        p.drawEllipse(QPointF(15.4, 15.0), 1.1, 1.1)

    elif name == "theme_palette":
        p.drawEllipse(QPointF(10.0, 10.0), 6.8, 6.8)
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        for cx, cy in ((7.2, 8.2), (10.2, 6.2), (13.2, 8.6), (12.0, 13.0)):
            p.drawEllipse(QPointF(cx, cy), 1.3, 1.3)

    else:
        p.drawRoundedRect(QRectF(4.0, 4.0, 12.0, 12.0), 2.0, 2.0)

    p.restore()


def _star_poly(cx: float, cy: float, r_outer: float, r_inner: float) -> QPolygonF:
    pts = []
    for i in range(10):
        ang = math.radians(-90 + i * 36)
        r = r_outer if i % 2 == 0 else r_inner
        pts.append(QPointF(cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return QPolygonF(pts)


def render_glyph_pixmap(name: str, size: int = 18, color: str | None = None) -> QPixmap:
    col = color or _CURRENT_THEME["icon_color"]
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    draw_glyph(p, name, QRectF(0.5, 0.5, size - 1.0, size - 1.0), QColor(col))
    p.end()
    return pm


def make_icon(name: str, size: int = 18, color: str | None = None,
              active_color: str | None = None,
              disabled_color: str | None = None) -> QIcon:
    """Return a cached 2x HiDPI QIcon with Normal, Active/Hover, On, and Disabled states."""
    t = _CURRENT_THEME
    col = color or t["icon_color"]
    act = active_color or t["accent"]
    dis = disabled_color or t["icon_disabled"]
    hov = t["icon_hover"]
    act_hov = t["accent_hover"]
    dis_on = _mix_hex(act, t["bg_surface"], 0.5)
    key = (name, int(size), col, act, dis, hov, act_hov)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    icon = QIcon()
    icon.addPixmap(render_glyph_pixmap(name, size, col), QIcon.Normal, QIcon.Off)
    icon.addPixmap(render_glyph_pixmap(name, size, hov), QIcon.Active, QIcon.Off)
    icon.addPixmap(render_glyph_pixmap(name, size, act), QIcon.Normal, QIcon.On)
    icon.addPixmap(render_glyph_pixmap(name, size, act_hov), QIcon.Active, QIcon.On)
    icon.addPixmap(render_glyph_pixmap(name, size, dis), QIcon.Disabled, QIcon.Off)
    icon.addPixmap(render_glyph_pixmap(name, size, dis_on), QIcon.Disabled, QIcon.On)
    _ICON_CACHE[key] = icon
    return icon


_APP_ICON_CACHE: QIcon | None = None


def asset_path(filename: str) -> str:
    """Resolve an asset file inside darkframe/assets/ (works in source & PyInstaller builds)."""
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", filename)
    if os.path.isfile(here):
        return here
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = os.path.join(meipass, "darkframe", "assets", filename)
        if os.path.isfile(cand):
            return cand
    return here


def app_icon() -> QIcon:
    """Return the Darkframe application window/taskbar icon (cached)."""
    global _APP_ICON_CACHE
    if _APP_ICON_CACHE is not None and not _APP_ICON_CACHE.isNull():
        return _APP_ICON_CACHE
    icon = QIcon()
    ico = asset_path("icon.ico")
    png = asset_path("icon.png")
    if os.path.isfile(ico):
        icon = QIcon(ico)
    if icon.isNull() and os.path.isfile(png):
        icon = QIcon(png)
    elif os.path.isfile(png):
        icon.addFile(png)
    _APP_ICON_CACHE = icon
    return icon


def app_logo_pixmap(size: int = 96) -> QPixmap:
    """Return a crisp smooth-scaled QPixmap of the Darkframe application logo."""
    png = asset_path("icon.png")
    if os.path.isfile(png):
        pm = QPixmap(png)
        if not pm.isNull():
            return pm.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return app_icon().pixmap(size, size)
