"""Workspace layout presets for the Darkframe main window.

Built-in presets describe panel visibility, dock sizes, filmstrip, thumbnail
size and view mode.  User-defined presets capture the full Qt window/dock state
in addition to these flags and are stored in QSettings by MainWindow.
"""
from __future__ import annotations

# Each preset:
#   name, description, shortcut,
#   left/right dock visibility + target widths, toolbar/utility bar,
#   histogram/navigator, filmstrip visible/vertical, thumb_size, view_mode, right_tab
BUILTIN_LAYOUTS: dict[str, dict] = {
    "develop": {
        "name": "Develop",
        "description": "Balanced editing layout: Browser + Adjustments panels, histogram, horizontal filmstrip.",
        "shortcut": "Ctrl+Alt+1",
        "left": True, "left_width": 260,
        "right": True, "right_width": 400,
        "toolbar": True, "utility": True,
        "histogram": True, "navigator": False,
        "filmstrip": True, "filmstrip_vertical": False,
        "thumb_size": 160, "view_mode": None, "right_tab": 0,
    },
    "browse": {
        "name": "Library / Browse",
        "description": "Grid browsing with a wide Browser panel; Adjustments panel hidden.",
        "shortcut": "Ctrl+Alt+2",
        "left": True, "left_width": 300,
        "right": False, "right_width": 400,
        "toolbar": True, "utility": True,
        "histogram": False, "navigator": False,
        "filmstrip": False, "filmstrip_vertical": False,
        "thumb_size": 200, "view_mode": "grid", "right_tab": 0,
    },
    "cull": {
        "name": "Cull / Light Table",
        "description": "Maximum grid area: both docks and filmstrip hidden, larger thumbnails.",
        "shortcut": "Ctrl+Alt+3",
        "left": False, "left_width": 260,
        "right": False, "right_width": 400,
        "toolbar": True, "utility": True,
        "histogram": False, "navigator": False,
        "filmstrip": False, "filmstrip_vertical": False,
        "thumb_size": 240, "view_mode": "grid", "right_tab": 0,
    },
    "edit_focus": {
        "name": "Edit Focus",
        "description": "Single-image editing with the Browser hidden, wide Adjustments panel + Navigator, histogram and filmstrip.",
        "shortcut": "Ctrl+Alt+4",
        "left": False, "left_width": 260,
        "right": True, "right_width": 430,
        "toolbar": True, "utility": True,
        "histogram": True, "navigator": True,
        "filmstrip": True, "filmstrip_vertical": False,
        "thumb_size": 160, "view_mode": "viewer", "right_tab": 0,
    },
    "compare": {
        "name": "Compare",
        "description": "2-image compare view with docks hidden and filmstrip available for picking frames.",
        "shortcut": "Ctrl+Alt+5",
        "left": False, "left_width": 260,
        "right": False, "right_width": 400,
        "toolbar": True, "utility": True,
        "histogram": False, "navigator": False,
        "filmstrip": True, "filmstrip_vertical": False,
        "thumb_size": 160, "view_mode": "compare2", "right_tab": 0,
    },
    "minimal": {
        "name": "Minimal / Presentation",
        "description": "Viewer-only layout: docks, toolbar, utility bar, histogram and filmstrip hidden.",
        "shortcut": "Ctrl+Alt+6",
        "left": False, "left_width": 260,
        "right": False, "right_width": 400,
        "toolbar": False, "utility": False,
        "histogram": False, "navigator": False,
        "filmstrip": False, "filmstrip_vertical": False,
        "thumb_size": 160, "view_mode": "viewer", "right_tab": 0,
    },
}
