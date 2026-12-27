"""The Edit Palette: a scrollable stack of collapsible adjustment sections.

Each section is bound to a path inside the adjustment tree, with live amber
modified indicators, vector category icons, and full Picture Control
(Standard, Monochrome, and 20 Creative Picture Controls).
"""
from __future__ import annotations

import copy
import math
import os

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QStandardItem
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QInputDialog,
                               QLabel, QMessageBox, QPushButton, QScrollArea, QToolButton, QVBoxLayout, QWidget)

from ..model import adjustments as A
from .theme import ACCENT_AMBER, BG_BASE, TEXT_MUTED, current_theme, make_icon
from .widgets import CollapsibleSection, CurveEditor, SliderRow, TickCheckBox

LCH_BANDS = [("all", "All"), ("reds", "Reds"), ("oranges", "Oranges"), ("yellows", "Yellows"),
             ("greens", "Greens"), ("cyans", "Cyans"), ("blues", "Blues"), ("purples", "Purples"),
             ("magentas", "Magentas")]

SECTION_ICONS = {
    "exposure": "sec_exposure",
    "white_balance": "sec_wb",
    "picture_control": "sec_pc",
    "active_dlighting": "sec_adl",
    "color_booster": "sec_booster",
    "lens": "sec_lens",
    "geometry": "sec_geometry",
    "levels_curves": "sec_levels",
    "lch": "sec_lch",
    "light_color": "sec_light",
    "sharpness": "sec_sharpness",
    "noise_reduction": "sec_noise",
    "portrait": "sec_portrait",
    "retouch": "sec_retouch",
}

_FALLBACK_PC_LABELS = {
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
}


class EditPanel(QScrollArea):
    adjustmentsChanged = Signal(dict)
    toolRequested = Signal(str)
    rotateRequested = Signal(int)
    flipRequested = Signal(str)
    dustRefRequested = Signal()
    toolNote = Signal(str)
    cropAspectChanged = Signal(object)
    autoContrastRequested = Signal()
    cpMaskToggled = Signal(bool)
    cpSelectionChanged = Signal(int)
    presetApplied = Signal(dict)
    copyModifiedRequested = Signal()
    revertAllRequested = Signal()
    cropResetRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("editScroll")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._adj = A.default_adjustments()
        self._loading = False
        self._rows: dict[tuple, SliderRow] = {}
        self._combos: dict[tuple, QComboBox] = {}
        self._checks: dict[tuple, QCheckBox] = {}
        self._curves: dict[str, CurveEditor] = {}
        self._sections: dict[str, CollapsibleSection] = {}
        self._sub_sections: list[CollapsibleSection] = []
        self._pc_group_headers: list[QStandardItem] = []
        self._themed_buttons: list[tuple[QToolButton, str, int]] = []
        self._tool_strip_btns: dict[str, QToolButton] = {}
        self._cp_index = -1
        self._lch_type = "master"
        self._lch_band = "all"
        self._blender_band = "red"
        self._grading_tone = "shadow"
        self._usm_channel = "rgb"
        self._levels_channel = "rgb"
        self._last_hist: dict | None = None

        container = QWidget()
        container.setObjectName("sectionBody")
        self._vbox = QVBoxLayout(container)
        self._vbox.setContentsMargins(0, 0, 0, 0)
        self._vbox.setSpacing(1)
        self._build_top_strip()
        self._build_presets_bar()
        self._build()
        self._vbox.addStretch(1)
        self.setWidget(container)
        self._refresh_dependent()
        self._update_modified_indicators()

    # ------------------------------------------------------------------
    # Top utility tool strip & presets bar
    # ------------------------------------------------------------------
    def _build_top_strip(self):
        strip = QWidget()
        strip.setObjectName("editToolStrip")
        strip.setAttribute(Qt.WA_StyledBackground, True)
        lay = QHBoxLayout(strip)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(3)

        for tool_key, icon_name, tip in (
            ("gray_point", "gray_point", "Gray Point White Balance (T)"),
            ("spots", "retouch_brush", "Auto Retouch Brush (J)"),
            ("control_points", "control_point", "Color Control Point (P)"),
            ("crop", "crop", "Crop Tool (C)"),
            ("straighten", "straighten", "Straighten Horizon Tool (R)"),
        ):
            b = QToolButton()
            b.setObjectName("headerBtn")
            b.setIcon(make_icon(icon_name, 16))
            b.setIconSize(QSize(16, 16))
            b.setFixedSize(26, 24)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, t=tool_key: self.toolRequested.emit(t))
            lay.addWidget(b)
            self._tool_strip_btns[tool_key] = b
            self._themed_buttons.append((b, icon_name, 16))

        lay.addStretch(1)

        self._all_expanded = False
        self._btn_toggle_all = QToolButton()
        self._btn_toggle_all.setObjectName("headerBtn")
        self._btn_toggle_all.setIcon(make_icon("chevron_down", 14))
        self._btn_toggle_all.setIconSize(QSize(14, 14))
        self._btn_toggle_all.setFixedSize(26, 24)
        self._btn_toggle_all.setToolTip("Expand / Collapse All Edit Sections")
        self._btn_toggle_all.clicked.connect(self._toggle_expand_all)
        lay.addWidget(self._btn_toggle_all)

        b_copy = QToolButton()
        b_copy.setObjectName("headerBtn")
        b_copy.setIcon(make_icon("copy_adj", 15))
        b_copy.setIconSize(QSize(15, 15))
        b_copy.setFixedSize(26, 24)
        b_copy.setToolTip("Copy Modified Adjustments")
        b_copy.clicked.connect(self.copyModifiedRequested.emit)
        lay.addWidget(b_copy)
        self._themed_buttons.append((b_copy, "copy_adj", 15))

        b_rev = QToolButton()
        b_rev.setObjectName("headerBtn")
        b_rev.setIcon(make_icon("revert_all", 15))
        b_rev.setIconSize(QSize(15, 15))
        b_rev.setFixedSize(26, 24)
        b_rev.setToolTip("Revert All Adjustments to Original")
        b_rev.clicked.connect(self.revertAllRequested.emit)
        lay.addWidget(b_rev)
        self._themed_buttons.append((b_rev, "revert_all", 15))

        self._vbox.addWidget(strip)

    def _toggle_expand_all(self):
        self._all_expanded = not self._all_expanded
        for sec in self._sections.values():
            sec.set_expanded(self._all_expanded)
        self._btn_toggle_all.setIcon(make_icon("chevron_right" if self._all_expanded else "chevron_down", 14))

    def set_active_tool(self, tool: str):
        for k, b in self._tool_strip_btns.items():
            b.blockSignals(True)
            b.setChecked(k == tool)
            b.blockSignals(False)
        for attr, key in (
            ("_crop_btn", "crop"),
            ("_spot_btn", "spots"),
            ("_cp_btn", "control_points"),
            ("_wb_gray_btn", "gray_point"),
            ("_straighten_btn", "straighten"),
            ("_redeye_btn", "redeye"),
            ("_lc_black_btn", "pick_black"),
            ("_lc_gray_btn", "pick_gray"),
            ("_lc_white_btn", "pick_white"),
            ("_lc_sample_btn", "sample_curve"),
            ("_lch_sample_btn", "sample_lch"),
        ):
            btn = getattr(self, attr, None)
            if btn is not None and btn.isCheckable():
                btn.blockSignals(True)
                btn.setChecked(tool == key)
                btn.blockSignals(False)

    def _build_presets_bar(self):
        bar = QWidget()
        bar.setObjectName("editToolStrip")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(6, 4, 6, 5)
        lay.setSpacing(4)
        lbl = QLabel("Presets")
        lbl.setObjectName("sliderName")
        lay.addWidget(lbl)

        self._preset_combo = QComboBox()
        self._preset_combo.setMinimumWidth(140)
        lay.addWidget(self._preset_combo, 1)

        b_apply = QPushButton("Apply")
        b_apply.setToolTip("Apply selected adjustment preset")
        b_apply.setFixedHeight(23)
        b_apply.clicked.connect(self._apply_selected_preset)
        lay.addWidget(b_apply)

        b_rec = QToolButton()
        b_rec.setObjectName("headerBtn")
        b_rec.setIcon(make_icon("plus", 14))
        b_rec.setFixedSize(24, 23)
        b_rec.setToolTip("Record current adjustments as a new preset…")
        b_rec.clicked.connect(self._record_preset)
        lay.addWidget(b_rec)
        self._themed_buttons.append((b_rec, "plus", 14))

        b_del = QToolButton()
        b_del.setObjectName("headerBtn")
        b_del.setIcon(make_icon("trash", 14))
        b_del.setFixedSize(24, 23)
        b_del.setToolTip("Delete selected preset")
        b_del.clicked.connect(self._delete_selected_preset)
        lay.addWidget(b_del)
        self._themed_buttons.append((b_del, "trash", 14))

        self._vbox.addWidget(bar)
        self.refresh_presets()

    def refresh_presets(self):
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        self._preset_combo.addItem("— Recorded Adjustments —", None)
        for p in A.list_presets():
            self._preset_combo.addItem(p["name"], p["path"])
        self._preset_combo.blockSignals(False)

    def _record_preset(self):
        name, ok = QInputDialog.getText(self, "Record Adjustments", "Preset name:")
        if ok and name.strip():
            A.save_preset(name.strip(), self._adj)
            self.refresh_presets()

    def _apply_selected_preset(self):
        path = self._preset_combo.currentData()
        if not path:
            return
        try:
            adj = A.load_preset(path)
        except Exception:
            return
        self.presetApplied.emit(adj)

    def _delete_selected_preset(self):
        path = self._preset_combo.currentData()
        if path:
            ans = QMessageBox.question(self, "Delete Preset",
                                       "Delete the selected adjustment preset? This cannot be undone.",
                                       QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
            A.delete_preset(path)
            self.refresh_presets()

    def set_histogram(self, hist: dict | None):
        """Pass live histogram into Tone Curve editors for backdrop rendering."""
        self._last_hist = hist
        ed_pc = self._curves.get("pc_curve")
        if ed_pc is not None:
            ed_pc.set_histogram(hist, "luma")
        ed_lc = self._curves.get("levels")
        if ed_lc is not None:
            ch_map = {"rgb": "luma", "red": "r", "green": "g", "blue": "b"}
            ed_lc.set_histogram(hist, ch_map.get(self._levels_channel, "luma"))

    # ------------------------------------------------------------------
    # Path helpers & modified indicators
    # ------------------------------------------------------------------
    def _get(self, path, default=None):
        cur = self._adj
        try:
            for k in path:
                cur = cur[k]
            return cur
        except (KeyError, TypeError, IndexError):
            return default

    def _set_path(self, path, value):
        cur = self._adj
        for k in path[:-1]:
            if not isinstance(cur.get(k), dict):
                cur[k] = {}
            cur = cur[k]
        cur[path[-1]] = value

    def _update_modified_indicators(self):
        try:
            mods = set(A.modified_sections(self._adj))
        except Exception:
            mods = set()
        for key, sec in self._sections.items():
            sec.set_modified(key in mods)

    def _emit(self):
        if self._loading:
            return
        self._update_modified_indicators()
        self.adjustmentsChanged.emit(copy.deepcopy(self._adj))

    def _set(self, path, value):
        if self._loading:
            return
        self._set_path(path, value)
        self._emit()

    def adjustments(self) -> dict:
        return copy.deepcopy(self._adj)

    # ------------------------------------------------------------------
    # Builders
    # ------------------------------------------------------------------
    def _section(self, key: str, title: str, enable_key: str | None = None,
                 expanded: bool = False) -> CollapsibleSection:
        sec = CollapsibleSection(
            title,
            checkable=enable_key is not None,
            expanded=expanded,
            icon_name=SECTION_ICONS.get(key),
            nested=False,
        )
        if enable_key is not None:
            sec.check.setToolTip(f"Apply or hide: {title}")
            sec.enabledChanged.connect(lambda on, p=("enabled", enable_key): self._set(p, bool(on)))
            rst = QToolButton()
            rst.setObjectName("headerBtn")
            rst.setIcon(make_icon("reset_sec", 13))
            rst.setIconSize(QSize(13, 13))
            rst.setToolTip(f"Reset {title}")
            rst.setFixedSize(20, 20)
            rst.clicked.connect(lambda _=False, k=enable_key: self._reset_section(k))
            sec.add_tool(rst)
            self._themed_buttons.append((rst, "reset_sec", 13))
        self._vbox.addWidget(sec)
        self._sections[key] = sec
        return sec

    def _reset_section(self, key: str):
        if self._loading:
            return
        dfl = A.default_adjustments()
        if key in dfl:
            self._adj[key] = copy.deepcopy(dfl[key])
            self._adj.setdefault("enabled", {})[key] = True
            self._loading = True
            self._sync_all()
            self._loading = False
            self._refresh_dependent()
            self._emit()

    def _sub(self, parent: CollapsibleSection, title: str, expanded: bool = False) -> CollapsibleSection:
        sec = CollapsibleSection(title, checkable=False, expanded=expanded, nested=True)
        parent.body_layout.addWidget(sec)
        self._sub_sections.append(sec)
        return sec

    def _slider(self, sec, label, path, lo, hi, step=1.0, decimals=0, suffix="", tip="",
                default=None, getter=None, setter=None) -> SliderRow:
        row = SliderRow(label, lo, hi, 0.0 if default is None else default, step=step,
                        decimals=decimals, suffix=suffix, default=default, tip=tip)
        if getter is not None or setter is not None:
            row.valueChanged.connect(lambda v: (setter(v), self._emit()))
        else:
            row.valueChanged.connect(lambda v, p=path: self._set(p, v))
        sec.add_row(row)
        self._rows[path] = row
        return row

    def _combo(self, sec, label, path, items, on_change=None) -> QComboBox:
        row_w = QWidget()
        lay = QHBoxLayout(row_w)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(6)
        lbl = QLabel(label)
        lbl.setObjectName("sliderName")
        lbl.setMinimumWidth(104)
        lay.addWidget(lbl)
        combo = QComboBox()
        for value, text in items:
            combo.addItem(text, value)
        combo.currentIndexChanged.connect(lambda _i, p=path, c=combo, cb=on_change: self._on_combo(p, c, cb))
        lay.addWidget(combo, 1)
        sec.add_row(row_w)
        self._combos[path] = combo
        return combo

    def _grouped_pc_combo(self, sec, label, path) -> QComboBox:
        """Build categorized Picture Control selector (Standard, Monochrome, 20 Creative)."""
        row_w = QWidget()
        lay = QHBoxLayout(row_w)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(6)
        lbl = QLabel(label)
        lbl.setObjectName("sliderName")
        lbl.setMinimumWidth(104)
        lay.addWidget(lbl)

        combo = QComboBox()
        model = combo.model()
        labels = getattr(A, "PICTURE_CONTROL_LABELS", _FALLBACK_PC_LABELS)
        groups = getattr(A, "PICTURE_CONTROL_GROUPS", [("Picture Controls", A.PICTURE_CONTROLS)])
        hdr_font = QFont(self.font())
        hdr_font.setBold(True)
        hdr_font.setPointSize(8)

        for grp_name, keys in groups:
            if len(groups) > 1:
                hdr_item = QStandardItem(f"— {grp_name} —")
                hdr_item.setFlags(Qt.NoItemFlags)
                hdr_item.setForeground(QColor(current_theme()["accent"]))
                hdr_item.setFont(hdr_font)
                hdr_item.setData(None, Qt.UserRole)
                model.appendRow(hdr_item)
                self._pc_group_headers.append(hdr_item)
            for k in keys:
                disp = labels.get(k, k.replace("_", " ").title())
                it = QStandardItem(disp)
                it.setData(k, Qt.UserRole)
                model.appendRow(it)

        first_idx = combo.findData("camera")
        if first_idx >= 0:
            combo.setCurrentIndex(first_idx)
        combo.currentIndexChanged.connect(lambda _i, p=path, c=combo: self._on_combo(p, c, None))
        lay.addWidget(combo, 1)
        sec.add_row(row_w)
        self._combos[path] = combo
        return combo

    def _on_combo(self, path, combo, on_change):
        if self._loading:
            return
        val = combo.currentData()
        if val is None:
            return
        self._set_path(path, val)
        if on_change:
            on_change(val)
        self._refresh_dependent()
        self._emit()

    def _check(self, sec, label, path, on_change=None) -> QCheckBox:
        cb = TickCheckBox(label)
        cb.stateChanged.connect(lambda _s, p=path, c=cb, oc=on_change: self._on_check(p, c, oc))
        sec.add_row(cb)
        self._checks[path] = cb
        return cb

    def _on_check(self, path, cb, on_change):
        if self._loading:
            return
        self._set_path(path, bool(cb.isChecked()))
        if on_change:
            on_change(bool(cb.isChecked()))
        self._refresh_dependent()
        self._emit()

    def _buttons(self, sec, specs) -> list[QPushButton]:
        row_w = QWidget()
        lay = QHBoxLayout(row_w)
        lay.setContentsMargins(2, 3, 2, 3)
        lay.setSpacing(4)
        out = []
        for text, cb, *rest in specs:
            b = QPushButton(text)
            checkable = bool(rest[0]) if rest else False
            b.setCheckable(checkable)
            b.clicked.connect(cb)
            lay.addWidget(b)
            out.append(b)
        sec.add_row(row_w)
        return out

    # ------------------------------------------------------------------
    # Build all 14 manual adjustment sections
    # ------------------------------------------------------------------
    def _build(self):
        self._build_exposure()
        self._build_wb()
        self._build_picture_control()
        self._build_adl()
        self._build_booster()
        self._build_lens()
        self._build_composition()
        self._build_levels()
        self._build_lch()
        self._build_light_color()
        self._build_sharpness()
        self._build_noise()
        self._build_portrait()
        self._build_retouch()

    # 1. Exposure ------------------------------------------------------
    def _build_exposure(self):
        sec = self._section("exposure", "Exposure Comp.", "exposure", expanded=True)
        self._slider(sec, "Exposure Comp.", ("exposure", "ev"), -5.0, 5.0, step=1 / 6,
                     decimals=2, suffix=" EV", tip="Exposure compensation (1/6 EV steps)")

    # 2. White balance -------------------------------------------------
    def _build_wb(self):
        sec = self._section("white_balance", "White Balance", "white_balance")
        self._combo(sec, "White Balance", ("white_balance", "mode"), A.WHITE_BALANCE_MODES)
        self._wb_temp = self._slider(sec, "Color Temperature", ("white_balance", "temp"), 2500, 10000,
                                     step=10, suffix=" K", default=5500.0)
        self._slider(sec, "Fine Temperature", ("white_balance", "fine_temp"), -100, 100,
                     tip="Fine Adjustment: cooler (-) / warmer (+)")
        self._slider(sec, "Fine Tint", ("white_balance", "fine_tint"), -100, 100,
                     tip="Fine Adjustment: green (-) / magenta (+)")
        self._wb_gray_btn = self._buttons(
            sec, [("Gray Point Tool", lambda: self.toolRequested.emit("gray_point"), True)]
        )[0]

    # 3. Picture Control ------------------------------------------------
    def _build_picture_control(self):
        sec = self._section("picture_control", "Picture Control", "picture_control")
        self._grouped_pc_combo(sec, "Picture Control", ("picture_control", "name"))
        self._slider(sec, "Effect level", ("picture_control", "apply"), 0, 100, suffix="%", default=100.0)
        self._slider(sec, "Quick Adjust", ("picture_control", "quick"), -100, 100)

        adv = self._sub(sec, "Quick Adjust / Advanced Settings", expanded=True)
        self._slider(adv, "Contrast", ("picture_control", "contrast"), -100, 100)
        self._slider(adv, "Brightness", ("picture_control", "brightness"), -100, 100)
        self._pc_sat = self._slider(adv, "Saturation", ("picture_control", "saturation"), -100, 100)
        self._pc_hue = self._slider(adv, "Hue", ("picture_control", "hue"), -100, 100)
        self._slider(adv, "Clarity", ("picture_control", "clarity"), -100, 100)
        self._slider(adv, "Sharpening", ("picture_control", "sharpening"), 0, 9, step=0.5, decimals=1)
        self._slider(adv, "Mid-range sharp", ("picture_control", "mid_sharp"), 0, 9, step=0.5, decimals=1)
        self._slider(adv, "Quick sharp", ("picture_control", "quick_sharp"), -100, 100)
        self._slider(adv, "Highlights", ("picture_control", "highlight"), -100, 100)
        self._slider(adv, "Shadows", ("picture_control", "shadow"), -100, 100)
        self._slider(adv, "White Level", ("picture_control", "white_level"), -100, 100)
        self._slider(adv, "Black Level", ("picture_control", "black_level"), -100, 100)

        cc = self._sub(sec, "Custom Curve", expanded=False)
        ed = CurveEditor(range_max=255.0)
        ed.set_points(self._get(("picture_control", "curve")) or [])
        ed.curveChanged.connect(lambda pts: self._on_curve(
            lambda p: self._set_path(("picture_control", "curve"), [[int(round(x)), int(round(y))] for x, y in p]), pts))
        cc.add_row(ed)
        self._curves["pc_curve"] = ed
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(2, 2, 2, 2)
        b = QPushButton("Reset Curve")
        b.clicked.connect(lambda: self._reset_curve("pc_curve", ("picture_control", "curve")))
        rl.addWidget(b)
        rl.addStretch(1)
        cc.add_row(row)

        mono = self._sub(sec, "Monochrome Settings", expanded=False)
        self._mono_filter_combo = self._combo(mono, "Filter Effect", ("picture_control", "filter"), A.MONO_FILTERS)
        self._mono_toning_combo = self._combo(mono, "Toning", ("picture_control", "toning"), A.TONING_MODES)

        mix = self._sub(sec, "Color Blender", expanded=False)
        self._combo(mix, "Color", ("picture_control", "blender_ui", "band"),
                    [(n, A.COLOR_MIXER_LABELS[n]) for n in A.COLOR_MIXER_NAMES],
                    on_change=self._on_blender_band)
        self._blender_sliders = {}
        for key, label in (("hue", "Hue"), ("saturation", "Chroma"), ("brightness", "Brightness")):
            srow = SliderRow(label, -100, 100, 0.0, default=0.0)
            srow.valueChanged.connect(lambda v, k=key: self._on_blender_slider(k, v))
            mix.add_row(srow)
            self._blender_sliders[key] = srow

        cg = self._sub(sec, "Color Grading", expanded=False)
        self._combo(cg, "Tone", ("picture_control", "grading_ui", "tone"),
                    [("shadow", "Shadows"), ("midtone", "Mid-tone"), ("highlight", "Highlights")],
                    on_change=self._on_grading_tone)
        self._grading_sliders = {}
        for key, label in (("hue", "Hue"), ("chroma", "Chroma"), ("brightness", "Brightness")):
            srow = SliderRow(label, -100, 100, 0.0, default=0.0)
            srow.valueChanged.connect(lambda v, k=key: self._on_grading_slider(k, v))
            cg.add_row(srow)
            self._grading_sliders[key] = srow
        self._slider(cg, "Balance", ("picture_control", "grading", "balance"), -100, 100)
        self._slider(cg, "Blending", ("picture_control", "grading", "blending"), 0, 100, default=50.0)
        self._combo(cg, "Color Mode", ("picture_control", "color_mode"),
                    [("mode1", "Mode I"), ("mode2", "Mode II"), ("mode3", "Mode III")])

    def _on_blender_band(self, band: str):
        self._blender_band = band or "red"
        self._sync_special()

    def _on_blender_slider(self, key: str, value: float):
        if self._loading:
            return
        d = self._adj["picture_control"].setdefault("blender", {})
        d.setdefault(self._blender_band, {"hue": 0.0, "saturation": 0.0, "brightness": 0.0})[key] = float(value)
        self._emit()

    def _on_grading_tone(self, tone: str):
        self._grading_tone = tone or "shadow"
        self._sync_special()

    def _on_grading_slider(self, key: str, value: float):
        if self._loading:
            return
        g = self._adj["picture_control"].setdefault("grading", {})
        g.setdefault(self._grading_tone, {"hue": 0.0, "chroma": 0.0, "brightness": 0.0})[key] = float(value)
        self._emit()

    def _on_curve(self, path_setter, pts):
        if self._loading:
            return
        path_setter(pts)
        self._emit()

    # 4. Active D-Lighting ----------------------------------------------
    def _build_adl(self):
        sec = self._section("active_dlighting", "Active D-Lighting", "active_dlighting")
        self._combo(sec, "Active D-Lighting", ("active_dlighting",),
                    [(k, label) for k, label in A.ADL_LEVELS])

    # 5. Color Booster --------------------------------------------------
    def _build_booster(self):
        sec = self._section("color_booster", "Color Booster", "color_booster")
        self._slider(sec, "Color Booster", ("color_booster", "amount"), 0, 100)
        self._combo(sec, "Type", ("color_booster", "type"), [("nature", "Nature"), ("people", "People")])

    # 6. Camera and lens corrections -------------------------------------
    def _build_lens(self):
        sec = self._section("lens", "Camera and Lens Corrections", "lens")
        self._combo(sec, "Auto Distortion", ("lens", "auto_distortion"),
                    [("off", "Off"), ("on", "On"), ("underwater", "Auto (Underwater)")])
        self._slider(sec, "Distortion", ("lens", "distortion"), -100, 100,
                     tip="Manual distortion correction: positive corrects barrel distortion")
        self._slider(sec, "Lateral CA", ("lens", "lateral_ca"), 0, 100)
        self._slider(sec, "Axial CA", ("lens", "axial_ca"), 0, 100)
        self._slider(sec, "Vignette Control", ("lens", "vignette"), 0, 100)
        self._slider(sec, "PF Flare Control", ("lens", "pf_flare"), 0, 100)
        self._slider(sec, "Diffraction Comp.", ("lens", "diffraction"), 0, 100)
        self._check(sec, "Fisheye correction", ("lens", "fisheye"))

    # 7. Adjust composition ---------------------------------------------
    def _build_composition(self):
        sec = self._section("geometry", "Adjust Composition", "geometry")
        row_w = QWidget()
        lay = QHBoxLayout(row_w)
        lay.setContentsMargins(2, 3, 2, 3)
        lay.setSpacing(4)
        self._crop_btn = QPushButton("Crop Tool")
        self._crop_btn.setCheckable(True)
        self._crop_btn.clicked.connect(self._toggle_crop)
        lay.addWidget(self._crop_btn)
        b_reset = QPushButton("Reset Crop")
        b_reset.clicked.connect(self._reset_crop)
        lay.addWidget(b_reset)
        sec.add_row(row_w)

        ar_w = QWidget()
        ar_l = QHBoxLayout(ar_w)
        ar_l.setContentsMargins(2, 2, 2, 2)
        ar_l.setSpacing(6)
        lbl = QLabel("Aspect Ratio")
        lbl.setObjectName("sliderName")
        lbl.setMinimumWidth(104)
        ar_l.addWidget(lbl)
        self._aspect_combo = QComboBox()
        for label, _val in A.CROP_ASPECTS:
            self._aspect_combo.addItem(label, label)
        self._aspect_combo.currentIndexChanged.connect(self._on_aspect_changed)
        ar_l.addWidget(self._aspect_combo, 1)
        b_swap = QToolButton()
        b_swap.setObjectName("headerBtn")
        b_swap.setIcon(make_icon("swap_hv", 14))
        b_swap.setFixedSize(26, 23)
        b_swap.setToolTip("Swap portrait / landscape aspect ratio")
        b_swap.clicked.connect(self._swap_aspect)
        ar_l.addWidget(b_swap)
        self._themed_buttons.append((b_swap, "swap_hv", 14))
        sec.add_row(ar_w)
        self._combos[("geometry", "aspect")] = self._aspect_combo
        self._aspect_swapped = False

        cust_w = QWidget()
        cl = QHBoxLayout(cust_w)
        cl.setContentsMargins(2, 2, 2, 2)
        cl.setSpacing(4)
        cl_lbl = QLabel("Custom Ratio")
        cl_lbl.setObjectName("sliderName")
        cl_lbl.setMinimumWidth(104)
        cl.addWidget(cl_lbl)
        self._custom_aw = QDoubleSpinBox()
        self._custom_aw.setRange(0.1, 100.0)
        self._custom_aw.setValue(3.0)
        self._custom_aw.setDecimals(2)
        self._custom_ah = QDoubleSpinBox()
        self._custom_ah.setRange(0.1, 100.0)
        self._custom_ah.setValue(2.0)
        self._custom_ah.setDecimals(2)
        self._custom_aw.valueChanged.connect(self._on_custom_aspect)
        self._custom_ah.valueChanged.connect(self._on_custom_aspect)
        cl.addWidget(self._custom_aw)
        cl.addWidget(QLabel(":"))
        cl.addWidget(self._custom_ah)
        self._custom_aspect_row = cust_w
        self._custom_aspect_row.setVisible(False)
        sec.add_row(cust_w)

        self._slider(sec, "Straighten", ("geometry", "straighten"), -45.0, 45.0, step=0.05,
                     decimals=2, suffix="°")
        self._straighten_btn = self._buttons(
            sec, [("Straighten Horizon Tool", lambda: self.toolRequested.emit("straighten"), True)]
        )[0]
        self._slider(sec, "Perspective H", ("geometry", "perspective_h"), -100, 100)
        self._slider(sec, "Perspective V", ("geometry", "perspective_v"), -100, 100)
        self._check(sec, "Include Areas with No Image Data", ("geometry", "include_no_data"))
        self._buttons(sec, [
            ("90° CW", lambda: self.rotateRequested.emit(90)),
            ("90° CCW", lambda: self.rotateRequested.emit(-90)),
            ("180°", lambda: self.rotateRequested.emit(180)),
        ])
        flip_btns = self._buttons(sec, [
            ("Flip H", lambda: self.flipRequested.emit("h"), True),
            ("Flip V", lambda: self.flipRequested.emit("v"), True),
        ])
        self._flip_h_btn, self._flip_v_btn = flip_btns
        self._crop_info = QLabel("Crop: full frame")
        self._crop_info.setObjectName("dimLabel")
        sec.add_row(self._crop_info)

    def current_crop_aspect(self):
        name = self._aspect_combo.currentData() or "Free"
        ratio = None
        for label, val in A.CROP_ASPECTS:
            if label == name:
                if val == "original":
                    ratio = "original"
                elif val == "custom":
                    ratio = float(self._custom_aw.value()) / max(0.01, float(self._custom_ah.value()))
                elif isinstance(val, tuple):
                    ratio = float(val[0]) / float(val[1])
                break
        if isinstance(ratio, float) and self._aspect_swapped:
            ratio = 1.0 / max(ratio, 1e-4)
        return ratio

    def _on_aspect_changed(self, _idx: int):
        if self._loading:
            return
        name = self._aspect_combo.currentData() or "Free"
        self._aspect_swapped = False
        self._custom_aspect_row.setVisible(name == "Custom")
        self._set_path(("geometry", "aspect"), name)
        self.cropAspectChanged.emit(self.current_crop_aspect())
        self._emit()

    def _on_custom_aspect(self, _val: float):
        if self._loading:
            return
        self._set_path(("geometry", "custom_aspect"),
                       [round(float(self._custom_aw.value()), 2), round(float(self._custom_ah.value()), 2)])
        self._emit()
        if self._aspect_combo.currentData() == "Custom":
            self.cropAspectChanged.emit(self.current_crop_aspect())

    def _swap_aspect(self):
        self._aspect_swapped = not self._aspect_swapped
        self.cropAspectChanged.emit(self.current_crop_aspect())

    def _toggle_crop(self, checked: bool):
        self.toolRequested.emit("crop" if checked else "")

    def set_crop_button(self, on: bool):
        self._crop_btn.setChecked(on)

    def _reset_crop(self):
        if self._loading:
            return
        self._set_path(("geometry", "crop"), None)
        self._set_path(("geometry", "straighten"), 0.0)
        self._set_path(("geometry", "perspective_h"), 0.0)
        self._set_path(("geometry", "perspective_v"), 0.0)
        self._loading = True
        for key in ("straighten", "perspective_h", "perspective_v"):
            row = self._rows.get(("geometry", key))
            if row is not None:
                row.set_value(0.0)
        self._sync_special()
        self._loading = False
        self.cropResetRequested.emit()
        self._emit()

    # 8. Levels & Tone Curves -------------------------------------------
    def _build_levels(self):
        sec = self._section("levels_curves", "Levels & Tone Curves", "levels_curves")
        self._levels_channel = "rgb"
        self._combo(sec, "Channel", ("levels_curves", "ui_channel"),
                    [("rgb", "RGB"), ("red", "Red"), ("green", "Green"), ("blue", "Blue")],
                    on_change=self._on_levels_channel)
        ed = CurveEditor(range_max=255.0)
        ed.set_points(self._get(("levels_curves", "rgb")))
        ed.curveChanged.connect(self._on_levels_curve)
        sec.add_row(ed)
        self._curves["levels"] = ed
        self._buttons(sec, [
            ("Auto Contrast", lambda: self.autoContrastRequested.emit()),
            ("Reset Channel", self._reset_levels_channel),
        ])
        lc_btns = self._buttons(sec, [
            ("Black Pt", lambda: self.toolRequested.emit("pick_black"), True),
            ("Gray Pt", lambda: self.toolRequested.emit("pick_gray"), True),
            ("White Pt", lambda: self.toolRequested.emit("pick_white"), True),
            ("Sample", lambda: self.toolRequested.emit("sample_curve"), True),
        ])
        self._lc_black_btn, self._lc_gray_btn, self._lc_white_btn, self._lc_sample_btn = lc_btns
        self._lc_sample_btn.setToolTip("Click on the photo to add a tone-curve anchor point at that tone")
        self._slider(sec, "Input Black", ("levels_curves", "in_black"), 0, 255, default=0.0)
        self._slider(sec, "Input White", ("levels_curves", "in_white"), 0, 255, default=255.0)
        self._slider(sec, "Gamma", ("levels_curves", "gamma"), 0.10, 3.0, step=0.01, decimals=2, default=1.0)
        self._slider(sec, "Output Black", ("levels_curves", "out_black"), 0, 255, default=0.0)
        self._slider(sec, "Output White", ("levels_curves", "out_white"), 0, 255, default=255.0)

    def _on_levels_channel(self, ch: str):
        self._levels_channel = ch or "rgb"
        self._sync_special()
        ed = self._curves.get("levels")
        if ed is not None:
            ed.set_channel_color(self._levels_channel)
        if self._last_hist is not None:
            self.set_histogram(self._last_hist)

    def _on_levels_curve(self, pts):
        if self._loading:
            return
        self._set_path(("levels_curves", self._levels_channel),
                       [[int(round(x)), int(round(y))] for x, y in pts])
        self._emit()

    def _reset_levels_channel(self):
        if self._loading:
            return
        ident = [[0, 0], [255, 255]]
        self._set_path(("levels_curves", self._levels_channel), ident)
        self._sync_special()
        self._emit()

    def _reset_curve(self, key: str, path):
        if self._loading:
            return
        self._set_path(path, [])
        self._sync_special()
        self._emit()

    # 9. LCH -------------------------------------------------------------
    def _build_lch(self):
        sec = self._section("lch", "LCH (Lightness, Chroma, Hue)", "lch")
        self._combo(sec, "Type", ("lch", "ui_type"),
                    [("master", "Master Lightness"), ("lightness", "Color Lightness"),
                     ("chroma", "Chroma"), ("hue", "Hue")],
                    on_change=self._on_lch_type)
        self._lch_band_combo = self._combo(sec, "Color Range", ("lch", "ui_band"), LCH_BANDS,
                                           on_change=self._on_lch_band)
        self._lch_hue_range_combo = self._combo(sec, "Hue Range", ("lch", "hue_range"),
                                                A.LCH_HUE_RANGES)
        ed = CurveEditor(range_max=1.0)
        sec.add_row(ed)
        self._curves["lch"] = ed
        ed.curveChanged.connect(self._on_lch_curve)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(2, 2, 2, 2)
        rl.setSpacing(4)
        self._lch_sample_btn = QPushButton("Sample on Image")
        self._lch_sample_btn.setCheckable(True)
        self._lch_sample_btn.setToolTip("Click on the photo to place an anchor point on the active LCH curve")
        self._lch_sample_btn.clicked.connect(lambda _c=False: self.toolRequested.emit("sample_lch"))
        rl.addWidget(self._lch_sample_btn)
        b = QPushButton("Reset Curve")
        b.clicked.connect(self._reset_lch_curve)
        rl.addWidget(b)
        rl.addStretch(1)
        sec.add_row(row)
        self._check(sec, "Exclude Gray", ("lch", "exclude_gray"))

    def _on_lch_type(self, t: str):
        self._lch_type = t or "master"
        self._sync_special()

    def _on_lch_band(self, b: str):
        self._lch_band = b or "all"
        self._sync_special()

    def _lch_points(self):
        if self._lch_type == "master":
            return self._get(("lch", "master")) or []
        return (self._get(("lch", self._lch_type)) or {}).get(self._lch_band) or []

    def _on_lch_curve(self, pts):
        if self._loading:
            return
        clean = [[round(float(x), 4), round(float(y), 4)] for x, y in pts]
        if self._lch_type == "master":
            self._set_path(("lch", "master"), clean)
        else:
            d = self._adj["lch"].setdefault(self._lch_type, {})
            d[self._lch_band] = clean
        self._emit()

    def _reset_lch_curve(self):
        if self._loading:
            return
        if self._lch_type == "master":
            self._set_path(("lch", "master"), [])
        else:
            d = self._adj["lch"].setdefault(self._lch_type, {})
            d.pop(self._lch_band, None)
        self._sync_special()
        self._emit()

    # 10. Light & Color ---------------------------------------------------
    def _build_light_color(self):
        sec = self._section("light_color", "Light & Color", "light_color")
        self._slider(sec, "Brightness", ("light_color", "brightness"), -100, 100)
        self._slider(sec, "Contrast", ("light_color", "contrast"), -100, 100)
        self._slider(sec, "Highlight Prot.", ("light_color", "highlight"), -100, 100)
        self._slider(sec, "Shadow Prot.", ("light_color", "shadow"), 0, 100)
        self._slider(sec, "D-Lighting HS", ("light_color", "dlighting_hs"), -100, 100)
        self._slider(sec, "Saturation", ("light_color", "saturation"), -100, 100)

    # 11. Sharpness -------------------------------------------------------
    def _build_sharpness(self):
        sec = self._section("sharpness", "Sharpness Adjustment", "sharpness")
        self._combo(sec, "Mode", ("sharpness", "mode"),
                    [("sharpening", "Sharpening"), ("unsharp", "Unsharp Mask"), ("off", "Off")])
        self._usm_ch_combo = self._combo(sec, "USM Channel", ("sharpness", "ui_channel"),
                                         A.USM_CHANNELS, on_change=self._on_usm_channel)
        self._slider(sec, "Intensity", ("sharpness", "amount"), 0, 100)
        self._sharp_radius = self._slider(sec, "Radius", ("sharpness", "radius"), 0.1, 10.0,
                                          step=0.1, decimals=1, default=1.0)
        self._sharp_threshold = self._slider(sec, "Threshold", ("sharpness", "threshold"), 0, 100)
        self._usm_ch_weight = SliderRow("Channel Weight", 0, 100, 100.0, suffix="%", default=100.0)
        self._usm_ch_weight.valueChanged.connect(self._on_usm_weight)
        sec.add_row(self._usm_ch_weight)

    def _on_usm_channel(self, ch: str):
        self._usm_channel = ch or "rgb"
        chans = self._adj["sharpness"].setdefault("channels", {"rgb": 100.0})
        if self._usm_channel not in chans:
            chans[self._usm_channel] = 100.0 if self._usm_channel == "rgb" else 0.0
        self._sync_special()

    def _on_usm_weight(self, val: float):
        if self._loading:
            return
        chans = self._adj["sharpness"].setdefault("channels", {"rgb": 100.0})
        chans[self._usm_channel] = float(val)
        self._emit()

    # 12. Noise reduction -----------------------------------------------
    def _build_noise(self):
        sec = self._section("noise_reduction", "Noise Reduction", "noise_reduction")
        self._combo(sec, "Method", ("noise_reduction", "method"), A.NOISE_METHODS)
        self._slider(sec, "Luminance", ("noise_reduction", "luminance"), 0, 100)
        self._slider(sec, "Color", ("noise_reduction", "color"), 0, 100)
        self._slider(sec, "Sharpness", ("noise_reduction", "sharpness"), 0, 100)
        self._slider(sec, "Edge NR", ("noise_reduction", "edge"), 0, 100)
        self._slider(sec, "Astro NR", ("noise_reduction", "astro"), 0, 100)
        self._slider(sec, "Color Moiré", ("noise_reduction", "moire"), 0, 100)
        self._noise_ai_lbl = QLabel("")
        self._noise_ai_lbl.setObjectName("dimLabel")
        self._noise_ai_lbl.setWordWrap(True)
        self._noise_ai_lbl.setVisible(False)
        sec.add_row(self._noise_ai_lbl)

    # 13. Portrait -------------------------------------------------------
    def _build_portrait(self):
        sec = self._section("portrait", "Portrait Enhancements", "portrait")
        self._combo(sec, "Skin Softening", ("portrait", "skin_softening"), A.SOFTENING_LEVELS)
        self._slider(sec, "Impr. Brightness", ("portrait", "balance", "brightness"), -100, 100)
        self._slider(sec, "Impr. Hue", ("portrait", "balance", "hue"), -100, 100)
        self._check(sec, "Auto Red-Eye", ("portrait", "red_eye", "auto"))
        self._slider(sec, "Red-Eye Size", ("portrait", "ui_red_eye_radius"), 0.006, 0.08, step=0.002,
                     decimals=3, default=0.02, tip="Radius for manually picked red-eye circles")
        self._redeye_btn = self._buttons(
            sec, [("Pick Red-Eye Area", lambda: self.toolRequested.emit("redeye"), True)]
        )[0]
        self._redeye_info = QLabel("0 red-eye areas")
        self._redeye_info.setObjectName("dimLabel")
        sec.add_row(self._redeye_info)
        self._buttons(sec, [("Clear Red-Eye", self._clear_red_eye),
                            ("Remove Last", self._remove_last_red_eye)])

    # 14. Retouch --------------------------------------------------------
    def _build_retouch(self):
        sec = self._section("retouch", "Touch-up / Retouch", "retouch")

        brush = self._sub(sec, "Retouch Brush (dust spot removal)", expanded=False)
        self._slider(brush, "Brush Size", ("retouch", "brush_radius"), 0.004, 0.12, step=0.002,
                     decimals=3, default=0.02, tip="Spot radius as a fraction of the long edge")
        row_w = QWidget()
        lay = QHBoxLayout(row_w)
        lay.setContentsMargins(2, 3, 2, 3)
        self._spot_btn = QPushButton("Auto Retouch Brush Tool")
        self._spot_btn.setCheckable(True)
        self._spot_btn.setToolTip("Click for circular dust spots or click-and-drag freehand strokes to heal scratches & wires")
        self._spot_btn.clicked.connect(lambda ch: self.toolRequested.emit("spots" if ch else ""))
        lay.addWidget(self._spot_btn)
        lay.addStretch(1)
        brush.add_row(row_w)
        self._spot_info = QLabel("0 spots")
        self._spot_info.setObjectName("dimLabel")
        brush.add_row(self._spot_info)
        self._buttons(brush, [("Clear Spots", self._clear_spots),
                              ("Remove Last", self._remove_last_spot)])

        cp = self._sub(sec, "Color Control Points", expanded=False)
        row_w = QWidget()
        lay = QHBoxLayout(row_w)
        lay.setContentsMargins(2, 3, 2, 3)
        self._cp_btn = QPushButton("Color Control Point Tool")
        self._cp_btn.setCheckable(True)
        self._cp_btn.clicked.connect(lambda ch: self.toolRequested.emit("control_points" if ch else ""))
        lay.addWidget(self._cp_btn)
        lay.addStretch(1)
        cp.add_row(row_w)
        self._cp_combo = QComboBox()
        self._cp_combo.currentIndexChanged.connect(self._on_cp_selected)
        cp.add_row(self._cp_combo)
        self._cp_sliders = {}
        for key, label, lo, hi in (("brightness", "Brightness", -100, 100), ("contrast", "Contrast", -100, 100),
                                   ("saturation", "Saturation", -100, 100), ("hue", "Hue", -100, 100),
                                   ("warmth", "Warmth", -100, 100)):
            srow = SliderRow(label, lo, hi, 0.0, default=0.0)
            srow.valueChanged.connect(lambda v, k=key: self._on_cp_slider(k, v))
            cp.add_row(srow)
            self._cp_sliders[key] = srow
        rsize = SliderRow("Size", 0.02, 0.8, 0.15, step=0.01, decimals=2, default=0.15)
        rsize.valueChanged.connect(lambda v: self._on_cp_slider("r", v))
        cp.add_row(rsize)
        self._cp_sliders["r"] = rsize
        rsize2 = SliderRow("Color Tolerance", 0.05, 1.0, 0.35, step=0.01, decimals=2, default=0.35)
        rsize2.valueChanged.connect(lambda v: self._on_cp_slider("tolerance", v))
        cp.add_row(rsize2)
        self._cp_sliders["tolerance"] = rsize2
        self._check(cp, "Limit to similar colours", ("retouch", "cp_colour_gate"),
                    on_change=self._on_cp_gate_toggle)
        self._cp_enable_chk = TickCheckBox("Enable selected point")
        self._cp_enable_chk.setChecked(True)
        self._cp_enable_chk.stateChanged.connect(self._on_cp_enable_toggle)
        cp.add_row(self._cp_enable_chk)
        self._cp_show_mask_chk = TickCheckBox("Show Affected Area (selection mask)")
        self._cp_show_mask_chk.stateChanged.connect(lambda _s: self.cpMaskToggled.emit(self._cp_show_mask_chk.isChecked()))
        cp.add_row(self._cp_show_mask_chk)
        self._buttons(cp, [("Reset Point", self._reset_cp), ("Delete Selected Point", self._delete_cp)])

        dust = self._sub(sec, "Image Dust Off", expanded=False)
        self._dust_status = QLabel("No reference image")
        self._dust_status.setObjectName("dimLabel")
        dust.add_row(self._dust_status)
        self._buttons(dust, [("Set Reference…", lambda: self.dustRefRequested.emit()),
                             ("Clear", self._clear_dust)])
        self._dust_slider = self._slider(dust, "Dust sensitivity", ("retouch", "dust_off", "intensity"),
                                         0, 100, default=50.0)

    def refresh_theme(self):
        for btn, icon_name, sz in self._themed_buttons:
            btn.setIcon(make_icon(icon_name, sz))
        self._btn_toggle_all.setIcon(make_icon("chevron_right" if self._all_expanded else "chevron_down", 14))
        accent_col = QColor(current_theme()["accent"])
        for hdr_item in self._pc_group_headers:
            hdr_item.setForeground(accent_col)
        for sec in self._sections.values():
            sec.refresh_theme()
        for sub in self._sub_sections:
            sub.refresh_theme()
        for row in self._rows.values():
            row.slider.update()
        for ed in self._curves.values():
            ed.update()
        self.update()

    # ------------------------------------------------------------------
    # Retouch list handlers (no double _emit!)
    # ------------------------------------------------------------------
    def _clear_spots(self):
        if self._loading:
            return
        self._adj["retouch"]["spots"] = []
        self._after_list_change()

    def _remove_last_spot(self):
        if self._loading:
            return
        if self._adj["retouch"]["spots"]:
            self._adj["retouch"]["spots"].pop()
        self._after_list_change()

    def _on_cp_selected(self, idx: int):
        if self._loading:
            return
        self._cp_index = idx
        self._sync_special()
        self.cpSelectionChanged.emit(idx)

    def _on_cp_enable_toggle(self, _state: int):
        if self._loading:
            return
        pts = self._adj["retouch"].setdefault("control_points", [])
        if 0 <= self._cp_index < len(pts):
            pts[self._cp_index]["enabled"] = bool(self._cp_enable_chk.isChecked())
            self._emit()

    def _reset_cp(self):
        if self._loading:
            return
        pts = self._adj["retouch"].setdefault("control_points", [])
        if 0 <= self._cp_index < len(pts):
            for k in ("brightness", "contrast", "saturation", "hue", "warmth"):
                pts[self._cp_index][k] = 0.0
            self._sync_special()
            self._emit()

    def selected_control_point(self) -> dict | None:
        pts = self._adj["retouch"].get("control_points", [])
        if 0 <= self._cp_index < len(pts):
            return pts[self._cp_index]
        return None

    def selected_control_point_index(self) -> int:
        return self._cp_index

    def _on_cp_slider(self, key: str, value: float):
        if self._loading:
            return
        pts = self._adj["retouch"].setdefault("control_points", [])
        if not (0 <= self._cp_index < len(pts)):
            return
        pts[self._cp_index][key] = float(value)
        self._emit()

    def _on_cp_gate_toggle(self, on: bool):
        pts = self._adj["retouch"].setdefault("control_points", [])
        for p in pts:
            p["colour_gate"] = bool(on)

    def _delete_cp(self):
        if self._loading:
            return
        pts = self._adj["retouch"].get("control_points", [])
        if 0 <= self._cp_index < len(pts):
            pts.pop(self._cp_index)
            self._cp_index = max(0, self._cp_index - 1)
        self._after_list_change()

    def _clear_dust(self):
        if self._loading:
            return
        self._adj["retouch"]["dust_off"] = {"ref": None, "intensity": 50.0}
        self._after_list_change()

    def _after_list_change(self):
        self._sync_lists()
        self._refresh_dependent()
        self._emit()

    def _clear_red_eye(self):
        if self._loading:
            return
        self._adj["portrait"].setdefault("red_eye", {"auto": False, "regions": []})["regions"] = []
        self._after_list_change()

    def _remove_last_red_eye(self):
        if self._loading:
            return
        regs = self._adj["portrait"].setdefault("red_eye", {"auto": False, "regions": []}).setdefault("regions", [])
        if regs:
            regs.pop()
        self._after_list_change()

    def add_spot(self, x: float, y: float):
        r = float(self._adj["retouch"].get("brush_radius", 0.02))
        self._adj["retouch"].setdefault("spots", []).append(
            {"x": round(x, 4), "y": round(y, 4), "r": r, "enabled": True})
        self._after_list_change()

    def add_spot_stroke(self, points: list[list[float]]):
        if not points or len(points) < 2:
            return
        r = float(self._adj["retouch"].get("brush_radius", 0.02))
        clean = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in points]
        self._adj["retouch"].setdefault("spots", []).append(
            {"x": clean[0][0], "y": clean[0][1], "r": r, "points": clean, "enabled": True})
        self._after_list_change()

    def insert_levels_anchor(self, r255: float, g255: float, b255: float) -> int:
        """Insert a sampled anchor point onto the active Levels & Curves channel."""
        ch = self._levels_channel or "rgb"
        if ch == "red":
            v = int(round(r255))
        elif ch == "green":
            v = int(round(g255))
        elif ch == "blue":
            v = int(round(b255))
        else:
            v = int(round(0.2126 * r255 + 0.7152 * g255 + 0.0722 * b255))
        v = max(4, min(251, v))
        pts = [list(p) for p in (self._get(("levels_curves", ch)) or [[0, 0], [255, 255]])]
        if not any(abs(float(p[0]) - v) < 4.0 for p in pts):
            from ..engine import ops
            lut = ops.curve_lut(pts, n=256)
            y_val = int(round(float(lut[v]) * 255.0))
            pts.append([v, max(0, min(255, y_val))])
            pts.sort(key=lambda p: p[0])
            self._set_path(("levels_curves", ch), pts)
            self._sync_special()
            self._emit()
        return v

    def insert_lch_anchor(self, r01: float, g01: float, b01: float) -> float:
        """Insert a sampled anchor point onto the active LCH curve (master/lightness/chroma/hue)."""
        import colorsys
        h, s, _v = colorsys.rgb_to_hsv(max(0.0, min(1.0, r01)), max(0.0, min(1.0, g01)), max(0.0, min(1.0, b01)))
        lum = max(0.0, min(1.0, 0.2126 * r01 + 0.7152 * g01 + 0.0722 * b01))
        is_hue = (self._lch_type == "hue")
        if self._lch_type in ("master", "lightness"):
            x_val = lum
        elif self._lch_type == "chroma":
            x_val = s
        else:
            x_val = h
        x_val = round(max(0.02, min(0.98, float(x_val))), 4)
        pts = [list(p) for p in self._lch_points()]
        if len(pts) < 2:
            pts = [[0.0, 0.5], [1.0, 0.5]] if is_hue else [[0.0, 0.0], [1.0, 1.0]]
        if not any(abs(float(p[0]) - x_val) < 0.02 for p in pts):
            from ..engine import ops
            lut = ops.curve_lut(pts, n=1024)
            y_val = round(float(lut[int(round(x_val * 1023))]), 4)
            pts.append([x_val, y_val])
            pts.sort(key=lambda p: p[0])
            if self._lch_type == "master":
                self._set_path(("lch", "master"), pts)
            else:
                self._adj["lch"].setdefault(self._lch_type, {})[self._lch_band] = pts
            self._sync_special()
            self._emit()
        return x_val

    def add_control_point(self, x: float, y: float, sample=None):
        pts = self._adj["retouch"].setdefault("control_points", [])
        gate = bool(self._get(("retouch", "cp_colour_gate"), True))
        pt = {"x": round(x, 4), "y": round(y, 4), "r": 0.15, "brightness": 0.0, "contrast": 0.0,
              "saturation": 0.0, "hue": 0.0, "warmth": 0.0, "enabled": True,
              "colour_gate": gate, "tolerance": 0.35}
        if sample is not None:
            pt["sample"] = [round(float(c), 4) for c in sample]
        pts.append(pt)
        self._cp_index = len(pts) - 1
        self._after_list_change()
        self.cpSelectionChanged.emit(self._cp_index)

    def add_red_eye_region(self, x: float, y: float):
        r = float(self._adj["portrait"].get("ui_red_eye_radius", 0.02))
        self._adj["portrait"].setdefault("red_eye", {"auto": False, "regions": []}).setdefault("regions", []).append(
            {"x": round(x, 4), "y": round(y, 4), "r": r})
        self._after_list_change()

    def move_tool_point(self, index: int, x: float, y: float):
        key = getattr(self, "_active_tool_list", None)
        if not key:
            return
        lst = self._list_for_key(key)
        if lst is not None and 0 <= index < len(lst):
            lst[index]["x"] = round(x, 4)
            lst[index]["y"] = round(y, 4)
            if key == "control_points":
                # Drop stale sampled RGB so the control-point colour gate locks onto the new position
                lst[index].pop("sample", None)
                if self._cp_index != index:
                    self._cp_index = index
                    self._cp_combo.blockSignals(True)
                    if 0 <= index < self._cp_combo.count():
                        self._cp_combo.setCurrentIndex(index)
                    self._cp_combo.blockSignals(False)
                    self.cpSelectionChanged.emit(index)
                self._sync_special()
            self._emit()

    def remove_tool_point(self, index: int):
        key = getattr(self, "_active_tool_list", None)
        if not key:
            return
        lst = self._list_for_key(key)
        if lst is not None and 0 <= index < len(lst):
            lst.pop(index)
            self._after_list_change()
            if key == "control_points":
                self.cpSelectionChanged.emit(self._cp_index)

    def set_tool_list(self, key: str | None):
        self._active_tool_list = key

    def _list_for_key(self, key: str):
        if key == "control_points":
            return self._adj["retouch"].setdefault("control_points", [])
        if key == "spots":
            return self._adj["retouch"].setdefault("spots", [])
        if key == "regions":
            return self._adj["portrait"].setdefault("red_eye", {"auto": False, "regions": []}).setdefault("regions", [])
        return None

    def tool_points(self) -> list[dict]:
        key = getattr(self, "_active_tool_list", None)
        lst = self._list_for_key(key) if key else None
        return list(lst or [])

    # ------------------------------------------------------------------
    # Sync
    # ------------------------------------------------------------------
    def set_adjustments(self, adj: dict):
        self._loading = True
        self._adj = A.normalize(adj)
        self._aspect_swapped = False
        self._cp_index = 0 if self._adj["retouch"].get("control_points") else -1
        self._sync_all()
        self._loading = False
        self._refresh_dependent()
        self._update_modified_indicators()

    @staticmethod
    def _safe_num(val, default: float = 0.0) -> float:
        if isinstance(val, bool):
            return default
        try:
            f = float(val)
        except (TypeError, ValueError, OverflowError):
            return default
        return f if math.isfinite(f) else default

    def _sync_all(self):
        for path, row in self._rows.items():
            v = self._get(path)
            fv = self._safe_num(v, float("nan"))
            if math.isfinite(fv):
                row.set_value(fv)
        for path, combo in self._combos.items():
            v = self._get(path)
            # UI-only selectors (ui_channel/ui_type/ui_band/blender_ui/grading_ui)
            # are absent from fresh adjustment trees; reset them to the same
            # fallback used by _sync_special so the visible label matches the
            # channel/curve actually edited.
            target_v = v if v is not None else (combo.itemData(0) if combo.count() else None)
            i = combo.findData(target_v) if target_v is not None else 0
            if i < 0:
                i = 0
            if combo.count():
                combo.blockSignals(True)
                combo.setCurrentIndex(i)
                combo.blockSignals(False)
        for path, cb in self._checks.items():
            v = self._get(path)
            if v is None:
                continue
            cb.blockSignals(True)
            cb.setChecked(bool(v))
            cb.blockSignals(False)
        for key, sec in self._sections.items():
            en = self._adj.get("enabled", {}).get(key)
            if en is not None:
                sec.set_checked(bool(en))
        self._sync_special()
        self._sync_lists()

    def _sync_lists(self):
        pts = self._adj["retouch"].get("control_points", [])
        self._cp_combo.blockSignals(True)
        self._cp_combo.clear()
        for i, _p in enumerate(pts):
            self._cp_combo.addItem(f"Color Control Point {i + 1}", i)
        if pts:
            self._cp_index = max(0, min(self._cp_index, len(pts) - 1))
            self._cp_combo.setCurrentIndex(self._cp_index)
        else:
            self._cp_index = -1
        self._cp_combo.blockSignals(False)
        spots = self._adj["retouch"].get("spots", [])
        n_strokes = sum(1 for s in spots if isinstance(s.get("points"), list) and len(s["points"]) >= 2)
        n_dots = len(spots) - n_strokes
        if n_strokes and n_dots:
            self._spot_info.setText(f"{n_dots} spot{'s' if n_dots != 1 else ''}, {n_strokes} stroke{'s' if n_strokes != 1 else ''}")
        elif n_strokes:
            self._spot_info.setText(f"{n_strokes} stroke{'s' if n_strokes != 1 else ''}")
        else:
            self._spot_info.setText(f"{n_dots} spot{'s' if n_dots != 1 else ''}")
        regs = (self._adj["portrait"].get("red_eye") or {}).get("regions", [])
        if hasattr(self, "_redeye_info"):
            self._redeye_info.setText(f"{len(regs)} red-eye area{'s' if len(regs) != 1 else ''}")
        dust = self._adj["retouch"].get("dust_off") or {}
        ref = dust.get("ref")
        self._dust_status.setText(os.path.basename(ref) if ref else "No reference image")

    def _sync_special(self):
        # AI denoise status (controlled from the Auto-Edit tab; classical rows
        # stay as fallback values so a missing model/runtime still denoises).
        _ai_lbl = getattr(self, "_noise_ai_lbl", None)
        if _ai_lbl is not None:
            _ai = str(self._get(("noise_reduction", "ai_model")) or "")
            if _ai in ("nafnet", "nind"):
                _blend = self._safe_num(self._get(("noise_reduction", "ai_blend")), 50.0)
                _name = "NAFNet width-32" if _ai == "nafnet" else "NIND UNet"
                _ai_lbl.setText(
                    f"AI Denoise active: {_name} ({_blend:.0f}% blend, set in Auto-Edit). "
                    "The neural output replaces the classical NR sliders above; their values "
                    "remain as an automatic fallback."
                )
                _ai_lbl.setVisible(True)
            else:
                _ai_lbl.setText("")
                _ai_lbl.setVisible(False)
        # white balance temp slider
        self._wb_temp.setEnabled(self._get(("white_balance", "mode")) == "color_temperature")
        # picture control monochrome profiles (standard + deep_tone + flat monochrome)
        mono_set = set(getattr(A, "MONOCHROME_CONTROLS", ("monochrome",)))
        mono = self._get(("picture_control", "name")) in mono_set
        self._pc_sat.setEnabled(not mono)
        self._pc_hue.setEnabled(not mono)
        self._mono_filter_combo.setEnabled(mono)
        self._mono_toning_combo.setEnabled(mono)
        # sharpness rows
        mode = self._get(("sharpness", "mode"))
        is_usm = (mode == "unsharp")
        self._sharp_radius.setEnabled(is_usm)
        self._sharp_threshold.setEnabled(is_usm)
        self._usm_ch_combo.setEnabled(is_usm)
        self._usm_ch_weight.setEnabled(is_usm)
        self._usm_channel = self._get(("sharpness", "ui_channel")) or "rgb"
        if not isinstance(self._usm_channel, str):
            self._usm_channel = "rgb"
        chans = self._adj["sharpness"].get("channels") or {"rgb": 100.0}
        if not isinstance(chans, dict):
            chans = {"rgb": 100.0}
        default_w = 100.0 if self._usm_channel == "rgb" else 0.0
        self._usm_ch_weight.set_value(self._safe_num(chans.get(self._usm_channel, default_w), default_w))
        # custom aspect row visibility
        ca = self._get(("geometry", "custom_aspect")) or [3.0, 2.0]
        if isinstance(ca, (list, tuple)) and len(ca) == 2:
            aw = max(0.1, min(100.0, self._safe_num(ca[0], 3.0)))
            ah = max(0.1, min(100.0, self._safe_num(ca[1], 2.0)))
            self._custom_aw.blockSignals(True)
            self._custom_ah.blockSignals(True)
            self._custom_aw.setValue(aw)
            self._custom_ah.setValue(ah)
            self._custom_aw.blockSignals(False)
            self._custom_ah.blockSignals(False)
        self._custom_aspect_row.setVisible(self._get(("geometry", "aspect")) == "Custom")
        # blender
        band = self._get(("picture_control", "blender_ui", "band")) or "red"
        if not isinstance(band, str):
            band = "red"
        self._blender_band = band
        pc_node = self._adj["picture_control"]
        mix_node = pc_node.get("blender") if isinstance(pc_node, dict) else None
        if not isinstance(mix_node, dict):
            mix_node = {}
        b = mix_node.get(band, {})
        if not isinstance(b, dict):
            b = {}
        for k, row in self._blender_sliders.items():
            row.set_value(self._safe_num(b.get(k, 0.0), 0.0))
        # grading
        tone = self._get(("picture_control", "grading_ui", "tone")) or "shadow"
        if not isinstance(tone, str):
            tone = "shadow"
        self._grading_tone = tone
        grade_node = pc_node.get("grading") if isinstance(pc_node, dict) else None
        if not isinstance(grade_node, dict):
            grade_node = {}
        g = grade_node.get(tone, {})
        if not isinstance(g, dict):
            g = {}
        for k, row in self._grading_sliders.items():
            row.set_value(self._safe_num(g.get(k, 0.0), 0.0))
        # levels curve editor
        ch = self._get(("levels_curves", "ui_channel")) or "rgb"
        if not isinstance(ch, str):
            ch = "rgb"
        self._levels_channel = ch
        ed = self._curves.get("levels")
        if ed is not None:
            ed.set_channel_color(ch)
            ed.blockSignals(True)
            ed.set_points(self._get(("levels_curves", ch)) or [[0, 0], [255, 255]])
            ed.blockSignals(False)
        # pc curve
        ed = self._curves.get("pc_curve")
        if ed is not None:
            ed.blockSignals(True)
            ed.set_points(self._get(("picture_control", "curve")) or [[0, 0], [255, 255]])
            ed.blockSignals(False)
        # lch
        self._lch_type = self._get(("lch", "ui_type")) or "master"
        self._lch_band = self._get(("lch", "ui_band")) or "all"
        self._lch_band_combo.setEnabled(self._lch_type != "master")
        self._lch_hue_range_combo.setEnabled(self._lch_type == "hue")
        ed = self._curves.get("lch")
        if ed is not None:
            pts = self._lch_points()
            is_hue = (self._lch_type == "hue")
            ed.set_midline_mode(is_hue)
            default_pts = [[0.0, 0.5], [1.0, 0.5]] if is_hue else [[0.0, 0.0], [1.0, 1.0]]
            ed.blockSignals(True)
            ed.set_points(pts if len(pts) >= 2 else default_pts)
            ed.blockSignals(False)
        # control point sliders
        pts = self._adj["retouch"].get("control_points", [])
        if 0 <= self._cp_index < len(pts) and isinstance(pts[self._cp_index], dict):
            p = pts[self._cp_index]
            for k, row in self._cp_sliders.items():
                dflt = 0.35 if k == "tolerance" else (0.15 if k == "r" else 0.0)
                row.set_value(self._safe_num(p.get(k, dflt), dflt))
                row.setEnabled(True)
            gate = bool(p.get("colour_gate", True))
            cb = self._checks.get(("retouch", "cp_colour_gate"))
            if cb is not None:
                cb.blockSignals(True)
                cb.setChecked(gate)
                cb.blockSignals(False)
            self._cp_enable_chk.setEnabled(True)
            self._cp_enable_chk.blockSignals(True)
            self._cp_enable_chk.setChecked(bool(p.get("enabled", True)))
            self._cp_enable_chk.blockSignals(False)
        else:
            for _k, row in self._cp_sliders.items():
                row.setEnabled(False)
            self._cp_enable_chk.setEnabled(False)
        # flip buttons
        if hasattr(self, "_flip_h_btn"):
            self._flip_h_btn.blockSignals(True)
            self._flip_h_btn.setChecked(bool(self._get(("geometry", "flip_h"), False)))
            self._flip_h_btn.blockSignals(False)
            self._flip_v_btn.blockSignals(True)
            self._flip_v_btn.setChecked(bool(self._get(("geometry", "flip_v"), False)))
            self._flip_v_btn.blockSignals(False)
        # crop info
        crop = self._get(("geometry", "crop"))
        if isinstance(crop, (list, tuple)) and len(crop) == 4:
            cx, cy = self._safe_num(crop[0], 0.0), self._safe_num(crop[1], 0.0)
            cw, ch = self._safe_num(crop[2], 1.0), self._safe_num(crop[3], 1.0)
            self._crop_info.setText(f"Crop: {int(round(cw * 100))}% × {int(round(ch * 100))}% at "
                                    f"({int(round(cx * 100))}%, {int(round(cy * 100))}%)")
        else:
            self._crop_info.setText("Crop: full frame")

    def _refresh_dependent(self):
        self._loading = True
        self._sync_special()
        self._loading = False

    def set_dust_ref(self, path: str | None):
        self._adj["retouch"].setdefault("dust_off", {})["ref"] = path
        self._sync_lists()
        self._update_modified_indicators()

    def set_ui_state(self, key: str, value):
        self._set_path(key, value)
