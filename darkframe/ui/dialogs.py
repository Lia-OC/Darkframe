"""Dialogs: export / save as, print options with live preview, selective paste,
batch rename, multi-frame merge, offline GPX geotagging, slideshow options,
delete confirmation, preferences, keyboard shortcuts, and about.
"""
from __future__ import annotations

import math
import os
import re

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QInputDialog, QKeySequenceEdit, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPlainTextEdit, QPushButton, QRadioButton, QSlider,
                               QSpinBox, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout,
                               QWidget)

from .. import APP_NAME, __version__
from ..engine import icc, thumbs
from ..engine.export import (CONFLICT_POLICIES, EXPORT_FORMATS, OUTPUT_SHARPEN_MODES,
                             SUBFOLDER_MODES, delete_export_preset, list_export_presets,
                             render_filename_template, save_export_preset, subfolder_for)
from ..engine.rawio import RAW_DEMOSAIC_CHOICES
from ..model import adjustments as A
from .theme import (ACCENT_AMBER, BG_CANVAS, TEXT_MUTED, app_icon, app_logo_pixmap, current_theme, make_icon)
from .widgets import TickCheckBox


def _safe_int(value, default: int, lo: int | None = None, hi: int | None = None) -> int:
    try:
        if isinstance(value, bool):
            out = int(value)
        elif isinstance(value, int):
            out = value
        else:
            out = int(float(value))
    except (TypeError, ValueError, OverflowError):
        out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _safe_float(value, default: float, lo: float | None = None, hi: float | None = None) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        out = default
    if not math.isfinite(out):
        out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


class _DarkframeDialog(QDialog):
    """Base dialog that frees itself when closed so modal dialogs don't leak.

    Dialogs whose callers read values/state after ``exec()`` returns set
    ``_auto_delete_on_close = False`` and call ``deleteLater()`` themselves;
    Qt otherwise deletes the C++ object before ``exec()`` returns.
    """

    _auto_delete_on_close = True

    def __init__(self, parent=None, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        if self._auto_delete_on_close:
            self.setAttribute(Qt.WA_DeleteOnClose, True)


class ExportDialog(_DarkframeDialog):
    _auto_delete_on_close = False

    def __init__(self, parent, paths: list[str], settings: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("Export / Save As")
        self.setMinimumWidth(600)
        self._paths = list(paths)
        s = settings if isinstance(settings, dict) else {}
        src_dir = os.path.dirname(self._paths[0]) if self._paths else os.path.expanduser("~")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        # Header + Presets bar
        top_row = QHBoxLayout()
        head_txt = f"<b>{len(self._paths)} image{'s' if len(self._paths) != 1 else ''}</b>"
        if len(self._paths) == 1:
            head_txt += f"  <span style='color:{current_theme()['text_muted']};'>·  {os.path.basename(self._paths[0])}</span>"
        head = QLabel(head_txt)
        top_row.addWidget(head)
        top_row.addStretch(1)
        top_row.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(180)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        top_row.addWidget(self.preset_combo)
        b_save_pr = QPushButton("Save…")
        b_save_pr.setAutoDefault(False)
        b_save_pr.clicked.connect(self._save_preset)
        b_del_pr = QToolButton()
        b_del_pr.setObjectName("headerBtn")
        b_del_pr.setIcon(make_icon("trash", 14))
        b_del_pr.setFixedSize(24, 24)
        b_del_pr.setToolTip("Delete selected export preset")
        b_del_pr.clicked.connect(self._delete_preset)
        top_row.addWidget(b_save_pr)
        top_row.addWidget(b_del_pr)
        lay.addLayout(top_row)

        # Group 1: Destination & Naming
        g_dest = QGroupBox("Destination && Naming")
        f_dest = QFormLayout(g_dest)
        f_dest.setSpacing(6)
        dest_w = QWidget()
        dest_l = QHBoxLayout(dest_w)
        dest_l.setContentsMargins(0, 0, 0, 0)
        dest_l.setSpacing(4)
        self.dest_edit = QLineEdit(str(s.get("dest_dir") or src_dir))
        browse = QPushButton("Browse…")
        browse.setAutoDefault(False)
        browse.clicked.connect(self._browse_dest)
        dest_l.addWidget(self.dest_edit, 1)
        dest_l.addWidget(browse)
        f_dest.addRow("Folder:", dest_w)

        sub_row = QWidget()
        sl = QHBoxLayout(sub_row)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        self.subfolder_combo = QComboBox()
        for key, label in SUBFOLDER_MODES:
            self.subfolder_combo.addItem(label, key)
        self.subfolder_combo.setCurrentIndex(max(0, self.subfolder_combo.findData(s.get("subfolder", "none"))))
        self.subfolder_combo.currentIndexChanged.connect(self._update_preview)
        self.conflict_combo = QComboBox()
        for key, label in CONFLICT_POLICIES:
            self.conflict_combo.addItem(label, key)
        self.conflict_combo.setCurrentIndex(max(0, self.conflict_combo.findData(s.get("conflict", "rename"))))
        sl.addWidget(self.subfolder_combo, 1)
        sl.addWidget(QLabel("If exists:"))
        sl.addWidget(self.conflict_combo, 1)
        f_dest.addRow("Subfolder:", sub_row)

        name_row = QWidget()
        nl = QHBoxLayout(name_row)
        nl.setContentsMargins(0, 0, 0, 0)
        nl.setSpacing(8)
        self.suffix_edit = QLineEdit(str(s.get("suffix", "_edited")))
        self.suffix_edit.setMaximumWidth(130)
        self.suffix_edit.textChanged.connect(self._update_preview)
        self.template_edit = QLineEdit(str(s.get("template", "")))
        self.template_edit.setPlaceholderText("Optional template: {name}_{date}_{seq:3}")
        self.template_edit.setToolTip(
            "Optional. Overrides suffix when set. Tokens: {name}, {date}, {year}, {month}, "
            "{day}, {camera}, {lens}, {iso}, {rating}, {seq}, {seq:3}")
        self.template_edit.textChanged.connect(self._update_preview)
        nl.addWidget(self.suffix_edit)
        nl.addWidget(QLabel("Template:"))
        nl.addWidget(self.template_edit, 1)
        f_dest.addRow("Suffix:", name_row)

        self.preview_label = QLabel("")
        self.preview_label.setObjectName("previewPath")
        self.preview_label.setWordWrap(True)
        f_dest.addRow("Output preview:", self.preview_label)
        lay.addWidget(g_dest)

        # Group 2: File Format & Color
        g_fmt = QGroupBox("File Format && Color")
        f_fmt = QFormLayout(g_fmt)
        f_fmt.setSpacing(6)

        fmt_row = QWidget()
        fl = QHBoxLayout(fmt_row)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(8)
        self.format_combo = QComboBox()
        for key, info in EXPORT_FORMATS.items():
            self.format_combo.addItem(info["label"], key)
        idx = self.format_combo.findData(s.get("format", "jpeg"))
        self.format_combo.setCurrentIndex(max(0, idx))
        self.format_combo.currentIndexChanged.connect(self._update_fields)
        self.depth_combo = QComboBox()
        self.depth_combo.addItem("8 bit", 8)
        self.depth_combo.addItem("16 bit", 16)
        self.depth_combo.setCurrentIndex(max(0, self.depth_combo.findData(_safe_int(s.get("bit_depth", 8), 8))))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 1200)
        self.dpi_spin.setValue(_safe_int(s.get("dpi", 300), 300, 72, 1200))
        self.dpi_spin.setSuffix(" ppi")
        fl.addWidget(self.format_combo, 1)
        fl.addWidget(QLabel("Depth:"))
        fl.addWidget(self.depth_combo)
        fl.addWidget(QLabel("DPI:"))
        fl.addWidget(self.dpi_spin)
        f_fmt.addRow("Format:", fmt_row)

        q_w = QWidget()
        q_l = QHBoxLayout(q_w)
        q_l.setContentsMargins(0, 0, 0, 0)
        q_l.setSpacing(6)
        self.quality_slider = QSlider(Qt.Horizontal)
        self.quality_slider.setRange(1, 100)
        self.quality_slider.setValue(_safe_int(s.get("quality", 92), 92, 1, 100))
        self.quality_label = QLabel(str(self.quality_slider.value()))
        self.quality_label.setFixedWidth(28)
        self.quality_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.quality_slider.valueChanged.connect(lambda v: self.quality_label.setText(str(v)))
        q_l.addWidget(self.quality_slider, 1)
        q_l.addWidget(self.quality_label)
        self._quality_row = q_w
        f_fmt.addRow("Quality:", q_w)

        codec_row = QWidget()
        cl = QHBoxLayout(codec_row)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(8)
        self.subsample_combo = QComboBox()
        self.subsample_combo.addItem("4:4:4 (Best)", 0)
        self.subsample_combo.addItem("4:2:2 (High)", 1)
        self.subsample_combo.addItem("4:2:0 (Compact)", 2)
        self.subsample_combo.setCurrentIndex(max(0, self.subsample_combo.findData(_safe_int(s.get("jpeg_subsampling", 1), 1, 0, 2))))
        self.tiff_comp_combo = QComboBox()
        self.tiff_comp_combo.addItem("LZW (lossless)", "lzw")
        self.tiff_comp_combo.addItem("ZIP / Deflate", "zlib")
        self.tiff_comp_combo.addItem("Uncompressed", "none")
        self.tiff_comp_combo.setCurrentIndex(max(0, self.tiff_comp_combo.findData(s.get("tiff_compression", "lzw"))))
        cl.addWidget(self.subsample_combo, 1)
        cl.addWidget(QLabel("TIFF:"))
        cl.addWidget(self.tiff_comp_combo, 1)
        f_fmt.addRow("JPEG chroma:", codec_row)

        self.space_combo = QComboBox()
        for key, info in icc.COLOR_SPACES.items():
            self.space_combo.addItem(info["label"], key)
        self.space_combo.setCurrentIndex(max(0, self.space_combo.findData(s.get("color_space", icc.DEFAULT_COLOR_SPACE))))
        f_fmt.addRow("Colour space:", self.space_combo)

        # RAW decode quality option: user picks the quality/speed tradeoff per export.
        self.demosaic_combo = QComboBox()
        for key, label in RAW_DEMOSAIC_CHOICES:
            self.demosaic_combo.addItem(label, key)
        self.demosaic_combo.setCurrentIndex(max(0, self.demosaic_combo.findData(s.get("demosaic", "default"))))
        self.demosaic_combo.setToolTip(
            "Demosaic algorithm used when decoding RAW files (ignored for JPEG/TIFF/PNG).\n"
            "Default keeps the fast LibRaw half-size path for resized exports and uses AHD\n"
            "at full resolution. Choosing an explicit algorithm runs it at full resolution\n"
            "before any resize: DCB gives the cleanest fine detail at roughly 2.5x decode time.")
        f_fmt.addRow("RAW demosaic:", self.demosaic_combo)
        lay.addWidget(g_fmt)

        # Group 3: Resize & Sharpening
        g_size = QGroupBox("Resize && Output Sharpening")
        f_size = QFormLayout(g_size)
        f_size.setSpacing(6)
        self.resize_combo = QComboBox()
        self.resize_combo.addItem("No resize", "none")
        self.resize_combo.addItem("Long edge (px)", "long_edge")
        self.resize_combo.addItem("Short edge (px)", "short_edge")
        self.resize_combo.addItem("Percent (%)", "percent")
        self.resize_combo.addItem("Fit within W × H (px)", "pixels")
        self._last_resize_mode = self.resize_combo.currentData()
        self.resize_combo.currentIndexChanged.connect(self._on_resize_mode_changed)
        self.resize_value = QSpinBox()
        self.resize_value.setRange(16, 20000)
        self.resize_value.setValue(2048)
        self.resize_w = QSpinBox()
        self.resize_w.setRange(16, 20000)
        self.resize_w.setValue(1920)
        self.resize_w.setPrefix("W ")
        self.resize_h = QSpinBox()
        self.resize_h.setRange(16, 20000)
        self.resize_h.setValue(1080)
        self.resize_h.setPrefix("H ")
        self.keep_aspect_check = TickCheckBox("Keep aspect")
        self.keep_aspect_check.setChecked(True)
        rw = QWidget()
        rl = QHBoxLayout(rw)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        rl.addWidget(self.resize_combo, 1)
        rl.addWidget(self.resize_value)
        rl.addWidget(self.resize_w)
        rl.addWidget(self.resize_h)
        rl.addWidget(self.keep_aspect_check)
        f_size.addRow("Image size:", rw)

        self.sharpen_combo = QComboBox()
        for key, label in OUTPUT_SHARPEN_MODES:
            self.sharpen_combo.addItem(label, key)
        self.sharpen_combo.setCurrentIndex(max(0, self.sharpen_combo.findData(s.get("output_sharpen", "none"))))
        f_size.addRow("Sharpening:", self.sharpen_combo)
        lay.addWidget(g_size)

        # Group 4: Metadata & Adjustments
        g_meta = QGroupBox("Metadata && Adjustments")
        m_lay = QVBoxLayout(g_meta)
        m_lay.setSpacing(6)
        meta_row = QHBoxLayout()
        meta_row.setSpacing(14)
        self.icc_check = TickCheckBox("Embed ICC")
        self.icc_check.setChecked(bool(s.get("embed_icc", True)))
        self.exif_check = TickCheckBox("Copy EXIF")
        self.exif_check.setChecked(bool(s.get("copy_exif", True)))
        self.gps_check = TickCheckBox("Copy GPS")
        self.gps_check.setChecked(bool(s.get("copy_gps", True)))
        self.iptc_check = TickCheckBox("Embed IPTC/XMP")
        self.iptc_check.setChecked(bool(s.get("copy_iptc", True)))
        for cb in (self.icc_check, self.exif_check, self.gps_check, self.iptc_check):
            meta_row.addWidget(cb)
        meta_row.addStretch(1)
        m_lay.addLayout(meta_row)

        self.apply_check = TickCheckBox("Apply non-destructive adjustments")
        self.apply_check.setChecked(bool(s.get("apply", True)))
        m_lay.addWidget(self.apply_check)
        lay.addWidget(g_meta)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_btn = self.buttons.button(QDialogButtonBox.Ok)
        ok_btn.setText("Export")
        ok_btn.setDefault(True)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self._reload_presets()
        self._update_fields()
        self._update_preview()

    def _reload_presets(self):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("— Custom / Last Used —", None)
        for p in list_export_presets():
            self.preset_combo.addItem(p["name"], p)
        self.preset_combo.blockSignals(False)

    def _on_resize_mode_changed(self, _idx: int = 0):
        mode = self.resize_combo.currentData()
        prev = getattr(self, "_last_resize_mode", "none")
        if mode == "percent":
            self.resize_value.setRange(1, 400)
            if prev != "percent":
                self.resize_value.setValue(50)
        elif mode in ("long_edge", "short_edge"):
            self.resize_value.setRange(16, 20000)
            if prev not in ("long_edge", "short_edge"):
                self.resize_value.setValue(2048)
        self._last_resize_mode = mode
        self._update_fields()

    def _on_preset_selected(self, _idx: int):
        data = self.preset_combo.currentData()
        if not isinstance(data, dict):
            return
        st = data.get("settings")
        if not isinstance(st, dict):
            st = {}
        if "dest_dir" in st and isinstance(st["dest_dir"], str) and st["dest_dir"].strip():
            self.dest_edit.setText(st["dest_dir"].strip())
        if "format" in st:
            self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(st["format"])))
        if "quality" in st:
            self.quality_slider.setValue(_safe_int(st["quality"], 92, 1, 100))
        if "bit_depth" in st:
            self.depth_combo.setCurrentIndex(max(0, self.depth_combo.findData(_safe_int(st["bit_depth"], 8))))
        if "color_space" in st:
            self.space_combo.setCurrentIndex(max(0, self.space_combo.findData(st["color_space"])))
        if "suffix" in st:
            self.suffix_edit.setText(str(st["suffix"]))
        if "template" in st:
            self.template_edit.setText(str(st["template"]))
        if "subfolder" in st:
            self.subfolder_combo.setCurrentIndex(max(0, self.subfolder_combo.findData(st["subfolder"])))
        if "conflict" in st:
            self.conflict_combo.setCurrentIndex(max(0, self.conflict_combo.findData(st["conflict"])))
        if "output_sharpen" in st:
            self.sharpen_combo.setCurrentIndex(max(0, self.sharpen_combo.findData(st["output_sharpen"])))
        if "demosaic" in st:
            self.demosaic_combo.setCurrentIndex(max(0, self.demosaic_combo.findData(st["demosaic"])))
        if "dpi" in st:
            self.dpi_spin.setValue(_safe_int(st["dpi"], 300, 72, 1200))
        if "jpeg_subsampling" in st:
            self.subsample_combo.setCurrentIndex(max(0, self.subsample_combo.findData(_safe_int(st["jpeg_subsampling"], 1, 0, 2))))
        if "tiff_compression" in st:
            self.tiff_comp_combo.setCurrentIndex(max(0, self.tiff_comp_combo.findData(st["tiff_compression"])))
        for k, cb in (("embed_icc", self.icc_check), ("copy_exif", self.exif_check),
                      ("copy_gps", self.gps_check), ("copy_iptc", self.iptc_check),
                      ("apply", self.apply_check)):
            if k in st:
                cb.setChecked(bool(st[k]))
        rz = st.get("resize")
        if isinstance(rz, dict) and rz.get("mode"):
            mode_idx = self.resize_combo.findData(rz.get("mode"))
            if mode_idx >= 0:
                self.resize_combo.setCurrentIndex(mode_idx)
                if rz["mode"] in ("long_edge", "short_edge") and rz.get("value") is not None:
                    self.resize_value.setValue(_safe_int(rz["value"], 2048, 16, 20000))
                elif rz["mode"] == "percent" and rz.get("percent") is not None:
                    self.resize_value.setValue(_safe_int(round(_safe_float(rz["percent"], 50.0)), 50, 1, 400))
                elif rz["mode"] == "pixels":
                    if rz.get("w") is not None:
                        self.resize_w.setValue(_safe_int(rz["w"], 1920, 16, 20000))
                    if rz.get("h") is not None:
                        self.resize_h.setValue(_safe_int(rz["h"], 1080, 16, 20000))
                    self.keep_aspect_check.setChecked(bool(rz.get("keep_aspect", True)))
        else:
            self.resize_combo.setCurrentIndex(0)
        self._update_fields()
        self._update_preview()

    def _save_preset(self):
        name, ok = QInputDialog.getText(self, "Save Export Preset", "Preset name:")
        if ok and name.strip():
            try:
                save_export_preset(name.strip(), self.values())
            except OSError as e:
                QMessageBox.warning(self, "Save Export Preset", f"Could not save preset:\n{e}")
                return
            self._reload_presets()

    def _delete_preset(self):
        data = self.preset_combo.currentData()
        if isinstance(data, dict) and data.get("path"):
            ans = QMessageBox.question(self, "Delete Export Preset",
                                       "Delete the selected export preset? This cannot be undone.",
                                       QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
            delete_export_preset(data["path"])
            self._reload_presets()

    def _browse_dest(self):
        d = QFileDialog.getExistingDirectory(self, "Destination folder", self.dest_edit.text())
        if d:
            self.dest_edit.setText(d)
            self._update_preview()

    def _update_fields(self):
        fmt = self.format_combo.currentData()
        self._quality_row.setEnabled(fmt in ("jpeg", "webp"))
        self.subsample_combo.setEnabled(fmt == "jpeg")
        self.depth_combo.setEnabled(fmt in ("tiff", "png"))
        self.tiff_comp_combo.setEnabled(fmt == "tiff")
        mode = self.resize_combo.currentData()
        is_px = (mode == "pixels")
        self.resize_value.setVisible(not is_px)
        self.resize_w.setVisible(is_px)
        self.resize_h.setVisible(is_px)
        self.keep_aspect_check.setVisible(is_px)
        self.resize_value.setEnabled(mode in ("long_edge", "short_edge", "percent"))
        self._update_preview()

    def _update_preview(self):
        if not self._paths:
            self.preview_label.setText("")
            return
        vals = self.values()
        sample_dest = self.dest_for(self._paths[0], vals, 0)
        rel = os.path.relpath(sample_dest, vals["dest_dir"]) if vals["dest_dir"] else os.path.basename(sample_dest)
        self.preview_label.setText(rel)

    def _accept(self):
        if not os.path.isdir(self.dest_edit.text()):
            QMessageBox.warning(self, "Export", "Please choose an existing destination folder.")
            return
        self.accept()

    def values(self) -> dict:
        fmt = self.format_combo.currentData()
        mode = self.resize_combo.currentData()
        resize = {"mode": mode}
        if mode in ("long_edge", "short_edge"):
            resize["value"] = int(self.resize_value.value())
        elif mode == "percent":
            resize["percent"] = float(self.resize_value.value())
        elif mode == "pixels":
            resize["w"] = int(self.resize_w.value())
            resize["h"] = int(self.resize_h.value())
            resize["keep_aspect"] = bool(self.keep_aspect_check.isChecked())
        return {
            "dest_dir": self.dest_edit.text(),
            "subfolder": self.subfolder_combo.currentData(),
            "suffix": self.suffix_edit.text(),
            "conflict": self.conflict_combo.currentData(),
            "format": fmt,
            "quality": int(self.quality_slider.value()),
            "jpeg_subsampling": int(self.subsample_combo.currentData()),
            "bit_depth": int(self.depth_combo.currentData()),
            "tiff_compression": self.tiff_comp_combo.currentData(),
            "color_space": self.space_combo.currentData(),
            "dpi": int(self.dpi_spin.value()),
            "output_sharpen": self.sharpen_combo.currentData(),
            "demosaic": self.demosaic_combo.currentData(),
            "embed_icc": bool(self.icc_check.isChecked()),
            "copy_exif": bool(self.exif_check.isChecked()),
            "copy_gps": bool(self.gps_check.isChecked()),
            "copy_iptc": bool(self.iptc_check.isChecked()),
            "template": self.template_edit.text().strip(),
            "resize": resize if mode != "none" else None,
            "apply": bool(self.apply_check.isChecked()),
        }

    def dest_for(self, src_path: str, values: dict, index: int = 0) -> str:
        ext = EXPORT_FORMATS[values["format"]]["ext"]
        template_raw = values.get("template") or ""
        template = str(template_raw).strip()
        suffix = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(values.get("suffix") or "")).strip()
        if template:
            base = render_filename_template(template, src_path, index)
        else:
            base = os.path.splitext(os.path.basename(src_path))[0]
            if suffix:
                # Avoid double extensions when a user types ".jpg" in the suffix box.
                suf = suffix
                for known in (".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"):
                    if suf.lower().endswith(known):
                        suf = suf[:-len(known)]
                        break
                base += suf
        # A template may already contain the target extension; don't double it.
        allowed_exts = {ext.lower()}
        if values.get("format") == "jpeg":
            allowed_exts.add(".jpeg")
        elif values.get("format") == "tiff":
            allowed_exts.add(".tiff")
        for known in sorted(allowed_exts, key=len, reverse=True):
            if base.lower().endswith(known):
                base = base[:-len(known)]
                break
        sub = subfolder_for(src_path, values.get("subfolder", "none"))
        dest_dir = os.path.join(values["dest_dir"], sub) if sub else values["dest_dir"]
        return os.path.join(dest_dir, base + ext)


class _PrintPreviewCanvas(QWidget):
    """Live QPainter page schematic for PrintOptionsDialog."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(148, 196)
        self._mode = "fit"
        self._cols = 3
        self._rows = 4
        self._margin_mm = 8
        self._caption = False

    def set_state(self, mode: str, cols: int, rows: int, margin_mm: int, caption: bool):
        self._mode = mode
        self._cols = max(1, int(cols))
        self._rows = max(1, int(rows))
        self._margin_mm = int(margin_mm)
        self._caption = bool(caption)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = current_theme()
        p.fillRect(self.rect(), QColor(t["bg_canvas"]))
        p.setPen(QPen(QColor(t["border_subtle"]), 1))
        p.drawRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1))

        # White paper sheet (A4 ratio)
        pw, ph = 114.0, 160.0
        px = (self.width() - pw) / 2.0
        py = (self.height() - ph) / 2.0
        sheet = QRectF(px, py, pw, ph)
        p.setBrush(QColor("#eceef2"))
        p.setPen(QPen(QColor("#111214"), 1.0))
        p.drawRect(sheet)

        m = max(4.0, min(22.0, self._margin_mm * 0.55))
        inner = sheet.adjusted(m, m, -m, -m)
        p.setPen(QPen(QColor("#b8c0cc"), 0.8, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawRect(inner)

        if self._mode == "contact":
            gap = 3.0
            cw = (inner.width() - gap * (self._cols - 1)) / self._cols
            ch = (inner.height() - gap * (self._rows - 1)) / self._rows
            for r in range(self._rows):
                for c in range(self._cols):
                    cell = QRectF(inner.left() + c * (cw + gap), inner.top() + r * (ch + gap), cw, ch)
                    cap_h = 3.5 if self._caption else 0.0
                    img_b = QRectF(cell.left(), cell.top(), cell.width(), max(3.0, cell.height() - cap_h))
                    p.setBrush(QColor("#3d5a80"))
                    p.setPen(QPen(QColor("#263850"), 0.7))
                    p.drawRect(img_b)
                    if self._caption:
                        p.fillRect(QRectF(cell.left() + 2, img_b.bottom() + 1.0, max(2, cell.width() - 4), 1.5),
                                   QColor("#757c86"))
        else:
            frac = 0.62 if self._mode == "actual" else 0.96
            tw = inner.width() * frac
            th = min(inner.height() * (0.88 if self._caption else 0.96), tw * 0.68)
            rx = inner.left() + (inner.width() - tw) / 2.0
            ry = inner.top() + (inner.height() - th - (8.0 if self._caption else 0.0)) / 2.0
            p.setBrush(QColor("#3d5a80"))
            p.setPen(QPen(QColor("#263850"), 1.0))
            p.drawRect(QRectF(rx, ry, tw, th))
            if self._caption:
                p.fillRect(QRectF(rx + tw * 0.2, ry + th + 4.0, tw * 0.6, 2.5), QColor("#757c86"))
        p.end()


class PrintOptionsDialog(_DarkframeDialog):
    _auto_delete_on_close = False

    def __init__(self, parent, count: int = 1):
        super().__init__(parent)
        count = _safe_int(count, 1, 1)
        self.setWindowTitle("Print Options")
        self.setMinimumWidth(520)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        body = QHBoxLayout()
        body.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(8)

        g_lay = QGroupBox("Print Layout")
        form1 = QFormLayout(g_lay)
        form1.setSpacing(6)

        self.layout_combo = QComboBox()
        self.layout_combo.addItem("Single Image — Fit to Page", "fit")
        self.layout_combo.addItem("Single Image — Actual Size (PPI)", "actual")
        self.layout_combo.addItem(f"Contact Sheet ({count} selected)", "contact")
        self.layout_combo.currentIndexChanged.connect(self._sync)
        form1.addRow("Layout:", self.layout_combo)

        grid_w = QWidget()
        gl = QHBoxLayout(grid_w)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setSpacing(6)
        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(1, 8)
        self.cols_spin.setValue(3)
        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(1, 10)
        self.rows_spin.setValue(4)
        self.cols_spin.valueChanged.connect(self._sync)
        self.rows_spin.valueChanged.connect(self._sync)
        gl.addWidget(QLabel("Cols:"))
        gl.addWidget(self.cols_spin)
        gl.addWidget(QLabel("Rows:"))
        gl.addWidget(self.rows_spin)
        self._grid_row = grid_w
        form1.addRow("Contact grid:", grid_w)

        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 50)
        self.margin_spin.setValue(8)
        self.margin_spin.setSuffix(" mm")
        self.margin_spin.valueChanged.connect(self._sync)
        form1.addRow("Page margin:", self.margin_spin)
        left.addWidget(g_lay)

        g_opt = QGroupBox("Resolution && Options")
        form2 = QFormLayout(g_opt)
        form2.setSpacing(6)
        self.ppi_spin = QSpinBox()
        self.ppi_spin.setRange(72, 1200)
        self.ppi_spin.setValue(300)
        self.ppi_spin.setSuffix(" ppi")
        form2.addRow("Print resolution:", self.ppi_spin)

        self.caption_check = TickCheckBox("Print file name caption below image")
        self.caption_check.setChecked(count > 1)
        self.caption_check.stateChanged.connect(self._sync)
        form2.addRow("", self.caption_check)

        self.fullres_check = TickCheckBox("Render at full export quality (slower)")
        self.fullres_check.setChecked(True)
        form2.addRow("", self.fullres_check)
        left.addWidget(g_opt)
        body.addLayout(left, 1)

        prev_col = QVBoxLayout()
        prev_lbl = QLabel("Page Preview")
        prev_lbl.setObjectName("dimLabel")
        prev_lbl.setAlignment(Qt.AlignCenter)
        prev_col.addWidget(prev_lbl)
        self._preview = _PrintPreviewCanvas()
        prev_col.addWidget(self._preview)
        prev_col.addStretch(1)
        body.addLayout(prev_col)
        root.addLayout(body)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_b = buttons.button(QDialogButtonBox.Ok)
        ok_b.setText("Continue to Printer…")
        ok_b.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._sync()

    def _sync(self):
        m = self.layout_combo.currentData()
        self.ppi_spin.setEnabled(m == "actual")
        self._grid_row.setEnabled(m == "contact")
        self._preview.set_state(m, self.cols_spin.value(), self.rows_spin.value(),
                                self.margin_spin.value(), self.caption_check.isChecked())

    def values(self) -> dict:
        return {
            "mode": self.layout_combo.currentData(),
            "ppi": float(self.ppi_spin.value()),
            "cols": int(self.cols_spin.value()),
            "rows": int(self.rows_spin.value()),
            "margin_mm": float(self.margin_spin.value()),
            "caption": bool(self.caption_check.isChecked()),
            "full_res": bool(self.fullres_check.isChecked()),
        }


class SelectivePasteDialog(_DarkframeDialog):
    """Choose which adjustment sections to paste from the clipboard (2-column grid)."""
    _auto_delete_on_close = False


    def __init__(self, parent, clipboard_adj: dict):
        super().__init__(parent)
        self.setWindowTitle("Paste Selected Adjustments")
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        modified = set(A.modified_sections(clipboard_adj))
        lbl = QLabel("Select the adjustment groups to paste onto the selected image(s):")
        lay.addWidget(lbl)

        grp = QGroupBox("Adjustment Groups")
        grid = QGridLayout(grp)
        grid.setSpacing(6)
        self._checks: dict[str, TickCheckBox] = {}
        half = (len(A.ADJUSTMENT_SECTIONS) + 1) // 2
        for idx, (key, title) in enumerate(A.ADJUSTMENT_SECTIONS):
            is_mod = key in modified
            row_w = QWidget()
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(4)
            cb = TickCheckBox(title)
            cb.setChecked(is_mod or not modified)
            rl.addWidget(cb)
            if is_mod:
                badge = QLabel("●")
                badge.setStyleSheet(f"color: {ACCENT_AMBER}; font-size: 10px;")
                badge.setToolTip("Modified in clipboard")
                rl.addWidget(badge)
            rl.addStretch(1)
            grid.addWidget(row_w, idx % half, idx // half)
            self._checks[key] = cb
        lay.addWidget(grp)

        btn_row = QHBoxLayout()
        b_all = QPushButton("Select All")
        b_all.setAutoDefault(False)
        b_mod = QPushButton("Modified Only")
        b_mod.setAutoDefault(False)
        b_none = QPushButton("Clear All")
        b_none.setAutoDefault(False)
        b_all.clicked.connect(lambda: [c.setChecked(True) for c in self._checks.values()])
        b_mod.clicked.connect(lambda: [c.setChecked(k in modified) for k, c in self._checks.items()])
        b_none.clicked.connect(lambda: [c.setChecked(False) for c in self._checks.values()])
        btn_row.addWidget(b_all)
        btn_row.addWidget(b_mod)
        btn_row.addWidget(b_none)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Paste Selected")
        buttons.button(QDialogButtonBox.Ok).setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def selected_sections(self) -> list[str]:
        return [k for k, cb in self._checks.items() if cb.isChecked()]


class BatchRenameDialog(_DarkframeDialog):
    """Batch-rename selected images (+ paired .xmp sidecars) with live preview table."""
    _auto_delete_on_close = False


    def __init__(self, parent, paths: list[str]):
        super().__init__(parent)
        self.setWindowTitle("Batch Rename")
        self.setMinimumWidth(520)
        self._paths = list(paths)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        lay.addWidget(QLabel(f"<b>Rename {len(self._paths)} image(s)</b> (paired .xmp sidecars are updated automatically):"))

        g_pat = QGroupBox("Naming Pattern")
        pl = QVBoxLayout(g_pat)
        pl.setSpacing(6)
        chips = QHBoxLayout()
        chips.setSpacing(4)
        chips.addWidget(QLabel("Insert token:"))
        for tok in ("{name}", "{date}", "{camera}", "{iso}", "{rating}", "{seq:3}"):
            b = QPushButton(tok)
            b.setAutoDefault(False)
            b.setFixedHeight(25)
            b.setStyleSheet("padding: 2px 7px;")
            b.clicked.connect(lambda _=False, t=tok: self._insert_token(t))
            chips.addWidget(b)
        chips.addStretch(1)
        pl.addLayout(chips)

        form = QFormLayout()
        form.setSpacing(6)
        self.template_edit = QLineEdit("{name}_{seq:3}")
        self.template_edit.textChanged.connect(self._update_preview)
        form.addRow("Template:", self.template_edit)
        self.start_seq_spin = QSpinBox()
        self.start_seq_spin.setRange(1, 99999)
        self.start_seq_spin.setValue(1)
        self.start_seq_spin.valueChanged.connect(self._update_preview)
        form.addRow("Start sequence:", self.start_seq_spin)
        pl.addLayout(form)
        lay.addWidget(g_pat)

        g_prev = QGroupBox("Live Preview (first 8 files)")
        pr_l = QVBoxLayout(g_prev)
        self.preview_table = QTableWidget(0, 2)
        self.preview_table.setHorizontalHeaderLabels(["Original Name", "New Name"])
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.preview_table.verticalHeader().setVisible(False)
        self.preview_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.preview_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.preview_table.setMaximumHeight(200)
        pr_l.addWidget(self.preview_table)
        lay.addWidget(g_prev)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_b = buttons.button(QDialogButtonBox.Ok)
        ok_b.setText("Rename Files")
        ok_b.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._update_preview()

    def _insert_token(self, tok: str):
        self.template_edit.insert(tok)
        self.template_edit.setFocus()

    def _update_preview(self):
        sample = self._paths[:8]
        pairs: list[tuple[str, str]] = []
        try:
            from ..model import fileops
            pairs = fileops.preview_batch_rename(sample, self.template_edit.text().strip() or "{name}",
                                                 start_seq=int(self.start_seq_spin.value()))
        except Exception:
            for i, p in enumerate(sample):
                old = os.path.basename(p)
                ext = os.path.splitext(old)[1]
                new = render_filename_template(self.template_edit.text().strip() or "{name}", p,
                                               index=int(self.start_seq_spin.value()) - 1 + i) + ext
                pairs.append((old, new))
        self.preview_table.setRowCount(len(pairs))
        for r, (old_n, new_n) in enumerate(pairs):
            self.preview_table.setItem(r, 0, QTableWidgetItem(old_n))
            it_new = QTableWidgetItem(new_n)
            it_new.setForeground(QColor(ACCENT_AMBER))
            self.preview_table.setItem(r, 1, it_new)

    def values(self) -> dict:
        return {
            "template": self.template_edit.text().strip() or "{name}",
            "start_seq": int(self.start_seq_spin.value()),
        }


class MergeDialog(_DarkframeDialog):
    """Multi-Frame Merge dialog (Noise Reduction Stack, 2x Super-Resolution, HDR Fusion)."""
    _auto_delete_on_close = False


    def __init__(self, parent, paths: list[str]):
        super().__init__(parent)
        self.setWindowTitle("Merge Selected Images")
        self.setMinimumWidth(500)
        self._paths = list(paths)
        src_dir = os.path.dirname(self._paths[0]) if self._paths else os.path.expanduser("~")
        stem = os.path.splitext(os.path.basename(self._paths[0]))[0] if self._paths else "merged"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        lay.addWidget(QLabel(f"<b>{len(self._paths)} source frames</b> selected for 16-bit TIFF merge:"))

        flist = QListWidget()
        flist.setMaximumHeight(90)
        for p in self._paths:
            flist.addItem(os.path.basename(p))
        lay.addWidget(flist)

        g_mode = QGroupBox("Merge Mode")
        ml = QVBoxLayout(g_mode)
        ml.setSpacing(6)
        self._rb_nr = QRadioButton("Noise Reduction Stack — align && fuse burst frames to suppress sensor noise")
        self._rb_sr = QRadioButton("2× Super-Resolution — sub-pixel aligned stack at 2× output dimensions")
        self._rb_hdr = QRadioButton("HDR Exposure Fusion — Mertens tone-mapped HDR from exposure brackets")
        self._rb_nr.setChecked(True)
        for rb in (self._rb_nr, self._rb_sr, self._rb_hdr):
            ml.addWidget(rb)
        lay.addWidget(g_mode)

        g_out = QGroupBox("Output (16-bit LZW TIFF)")
        form = QFormLayout(g_out)
        form.setSpacing(6)
        out_row = QWidget()
        ol = QHBoxLayout(out_row)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(4)
        self.dest_edit = QLineEdit(os.path.join(src_dir, f"{stem}_merged.tif"))
        b_br = QPushButton("Browse…")
        b_br.setAutoDefault(False)
        b_br.clicked.connect(self._browse)
        ol.addWidget(self.dest_edit, 1)
        ol.addWidget(b_br)
        form.addRow("Output file:", out_row)

        self.space_combo = QComboBox()
        for key, info in icc.COLOR_SPACES.items():
            self.space_combo.addItem(info["label"], key)
        form.addRow("Colour space:", self.space_combo)

        self.align_check = TickCheckBox("Auto-align frames (recommended for handheld shots)")
        self.align_check.setChecked(True)
        form.addRow("", self.align_check)
        lay.addWidget(g_out)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_b = buttons.button(QDialogButtonBox.Ok)
        ok_b.setText("Merge Frames")
        ok_b.setDefault(True)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _browse(self):
        f, _ = QFileDialog.getSaveFileName(self, "Save Merged 16-bit TIFF", self.dest_edit.text(),
                                           "TIFF Image (*.tif *.tiff)")
        if f:
            if not os.path.splitext(f)[1]:
                f += ".tif"
            self.dest_edit.setText(f)

    def _accept(self):
        dest = self.dest_edit.text().strip()
        if not dest:
            QMessageBox.warning(self, "Merge Images", "Specify an output TIFF path.")
            return
        ext = os.path.splitext(dest)[1].lower()
        if not ext:
            self.dest_edit.setText(dest + ".tif")
        elif ext not in (".tif", ".tiff"):
            QMessageBox.warning(self, "Merge Images",
                                "The merged output must use a .tif or .tiff extension.")
            return
        self.accept()

    def values(self) -> dict:
        mode = "noise_reduction"
        if self._rb_sr.isChecked():
            mode = "super_res"
        elif self._rb_hdr.isChecked():
            mode = "hdr"
        return {
            "mode": mode,
            "dest_path": self.dest_edit.text().strip(),
            "align": bool(self.align_check.isChecked()),
            "color_space": self.space_combo.currentData(),
        }


class GpxGeotagDialog(_DarkframeDialog):
    """Offline GPX track log picker and EXIF timestamp auto-geotagger."""
    _auto_delete_on_close = False


    def __init__(self, parent, selected_count: int, folder_count: int, start_dir: str = ""):
        super().__init__(parent)
        selected_count = _safe_int(selected_count, 0, 0)
        folder_count = _safe_int(folder_count, 0, 0)
        self.setWindowTitle("Import GPX Track Log & Geotag")
        self.setMinimumWidth(490)
        self._start_dir = start_dir or os.path.expanduser("~")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        g_file = QGroupBox("Offline GPX Track Log")
        fl = QVBoxLayout(g_file)
        fl.setSpacing(6)
        row = QHBoxLayout()
        self.gpx_edit = QLineEdit()
        self.gpx_edit.setPlaceholderText("Select a local .gpx file…")
        self.gpx_edit.textChanged.connect(self._inspect_gpx)
        b_br = QPushButton("Browse…")
        b_br.setAutoDefault(False)
        b_br.clicked.connect(self._browse)
        row.addWidget(self.gpx_edit, 1)
        row.addWidget(b_br)
        fl.addLayout(row)

        self.summary_label = QLabel("No GPX track loaded (100% offline parser)")
        self.summary_label.setObjectName("previewPath")
        fl.addWidget(self.summary_label)
        lay.addWidget(g_file)

        g_opt = QGroupBox("Geotagging Options")
        form = QFormLayout(g_opt)
        form.setSpacing(6)
        scope_w = QWidget()
        sl = QHBoxLayout(scope_w)
        sl.setContentsMargins(0, 0, 0, 0)
        self.rb_selected = QRadioButton(f"Selected images ({selected_count})")
        self.rb_folder = QRadioButton(f"All images in folder ({folder_count})")
        (self.rb_selected if selected_count > 0 else self.rb_folder).setChecked(True)
        self.rb_selected.setEnabled(selected_count > 0)
        sl.addWidget(self.rb_selected)
        sl.addWidget(self.rb_folder)
        form.addRow("Apply to:", scope_w)

        self.tz_spin = QDoubleSpinBox()
        self.tz_spin.setRange(-12.0, 14.0)
        self.tz_spin.setSingleStep(0.5)
        self.tz_spin.setDecimals(1)
        self.tz_spin.setValue(0.0)
        self.tz_spin.setSuffix(" h")
        self.tz_spin.setToolTip("Camera clock UTC offset (e.g. +9.0 for JST, -5.0 for EST)")
        form.addRow("Camera UTC offset:", self.tz_spin)

        self.gap_spin = QSpinBox()
        self.gap_spin.setRange(60, 7200)
        self.gap_spin.setSingleStep(60)
        self.gap_spin.setValue(1800)
        self.gap_spin.setSuffix(" s")
        form.addRow("Max time gap:", self.gap_spin)
        lay.addWidget(g_opt)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_b = buttons.button(QDialogButtonBox.Ok)
        ok_b.setText("Geotag Images")
        ok_b.setDefault(True)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _browse(self):
        f, _ = QFileDialog.getOpenFileName(self, "Select GPX Track Log", self._start_dir,
                                           "GPX Track Files (*.gpx);;All Files (*)")
        if f:
            self.gpx_edit.setText(f)

    def _inspect_gpx(self):
        p = self.gpx_edit.text().strip()
        if not p or not os.path.isfile(p):
            self.summary_label.setText("No GPX track loaded (100% offline parser)")
            return
        try:
            from ..engine import gpx as gpx_mod
            pts = gpx_mod.parse_gpx(p)
            if not pts:
                self.summary_label.setText("No timestamped trackpoints found in GPX file")
            else:
                t0 = pts[0].get("time", "")
                t1 = pts[-1].get("time", "")
                self.summary_label.setText(f"{len(pts)} trackpoints  ·  {t0} → {t1}")
        except Exception as e:  # noqa: BLE001
            self.summary_label.setText(f"Could not parse GPX: {e}")

    def _accept(self):
        p = self.gpx_edit.text().strip()
        if not p or not os.path.isfile(p):
            QMessageBox.warning(self, "GPX Geotag", "Please choose an existing .gpx file.")
            return
        self.accept()

    def values(self) -> dict:
        return {
            "gpx_path": self.gpx_edit.text().strip(),
            "scope": "selected" if self.rb_selected.isChecked() else "folder",
            "tz_offset_hours": float(self.tz_spin.value()),
            "max_gap_s": float(self.gap_spin.value()),
        }


class SlideshowOptionsDialog(_DarkframeDialog):
    """Slideshow timing, loop, EXIF HUD overlay, and offline voice memo options."""
    _auto_delete_on_close = False


    def __init__(self, parent, opts: dict):
        super().__init__(parent)
        opts = opts if isinstance(opts, dict) else {}
        self.setWindowTitle("Slideshow Options")
        self.setMinimumWidth(390)
        self.start_immediately = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        g_t = QGroupBox("Slide Timing")
        tl = QVBoxLayout(g_t)
        tl.setSpacing(6)
        pre_row = QHBoxLayout()
        pre_row.addWidget(QLabel("Quick preset:"))
        for lbl, sec in (("Short (3s)", 3.0), ("Standard (5s)", 5.0), ("Long (10s)", 10.0)):
            b = QPushButton(lbl)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, s=sec: self.interval_spin.setValue(s))
            pre_row.addWidget(b)
        tl.addLayout(pre_row)
        f = QFormLayout()
        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setRange(1.0, 60.0)
        self.interval_spin.setSingleStep(0.5)
        self.interval_spin.setDecimals(1)
        self.interval_spin.setSuffix(" s")
        self.interval_spin.setValue(_safe_float(opts.get("interval_s", 3.0), 3.0, 1.0, 60.0))
        f.addRow("Interval:", self.interval_spin)
        tl.addLayout(f)
        lay.addWidget(g_t)

        g_o = QGroupBox("Display && Playback")
        ol = QVBoxLayout(g_o)
        ol.setSpacing(6)
        self.loop_check = TickCheckBox("Loop slideshow continuously")
        self.loop_check.setChecked(bool(opts.get("loop", True)))
        self.overlay_check = TickCheckBox("Show filename & EXIF info overlay")
        self.overlay_check.setChecked(bool(opts.get("overlay", True)))
        self.voice_check = TickCheckBox("Auto-play paired WAV voice memo")
        self.voice_check.setChecked(bool(opts.get("play_voice", True)))
        self.fullscreen_check = TickCheckBox("Start slideshow in full screen")
        self.fullscreen_check.setChecked(bool(opts.get("fullscreen", False)))
        for cb in (self.loop_check, self.overlay_check, self.voice_check, self.fullscreen_check):
            ol.addWidget(cb)
        lay.addWidget(g_o)

        btn_row = QHBoxLayout()
        b_start = QPushButton("Start Slideshow")
        b_start.setDefault(True)
        b_start.clicked.connect(self._on_start)
        b_ok = QPushButton("Save Options")
        b_ok.clicked.connect(self.accept)
        b_cancel = QPushButton("Cancel")
        b_cancel.clicked.connect(self.reject)
        btn_row.addStretch(1)
        btn_row.addWidget(b_start)
        btn_row.addWidget(b_ok)
        btn_row.addWidget(b_cancel)
        lay.addLayout(btn_row)

    def _on_start(self):
        self.start_immediately = True
        self.accept()

    def values(self) -> dict:
        return {
            "interval_s": float(self.interval_spin.value()),
            "loop": bool(self.loop_check.isChecked()),
            "overlay": bool(self.overlay_check.isChecked()),
            "play_voice": bool(self.voice_check.isChecked()),
            "fullscreen": bool(self.fullscreen_check.isChecked()),
        }


class DeleteConfirmDialog(_DarkframeDialog):
    """Styled Recycle Bin delete confirmation with protected-file warning banner."""

    def __init__(self, parent, total_count: int, protected_count: int):
        super().__init__(parent)
        self.setWindowTitle("Delete to Recycle Bin")
        self.setMinimumWidth(400)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        deletable = max(0, total_count - protected_count)
        msg = QLabel(
            f"<b>Move {deletable} image{'s' if deletable != 1 else ''} to the Recycle Bin?</b><br>"
            f"<span style='color:{TEXT_MUTED};'>Paired .xmp sidecars will also be moved to the Recycle Bin.</span>"
        )
        msg.setWordWrap(True)
        lay.addWidget(msg)

        if protected_count > 0:
            from .theme import current_theme
            t = current_theme()
            warn = QLabel(
                f"⚠  {protected_count} protected image{'s' if protected_count != 1 else ''} "
                f"will be skipped automatically."
            )
            bg_w = "#fff7e0" if t.get("is_light") else "#2f2814"
            bd_w = "#d49b1a" if t.get("is_light") else "#6e5a1d"
            fg_w = "#7a5200" if t.get("is_light") else t["accent"]
            warn.setStyleSheet(
                f"background: {bg_w}; border: 1px solid {bd_w}; border-radius: 4px; "
                f"padding: 6px 8px; color: {fg_w}; font-weight: 600;"
            )
            warn.setWordWrap(True)
            lay.addWidget(warn)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_b = buttons.button(QDialogButtonBox.Ok)
        ok_b.setText("Move to Recycle Bin")
        ok_b.setEnabled(deletable > 0)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)


class PreferencesDialog(_DarkframeDialog):
    _auto_delete_on_close = False

    def __init__(self, parent, settings: dict):
        super().__init__(parent)
        settings = settings if isinstance(settings, dict) else {}
        self.setWindowTitle("Options")
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        g_exp = QGroupBox("Export Defaults")
        form1 = QFormLayout(g_exp)
        form1.setSpacing(6)

        self.format_combo = QComboBox()
        for key, info in EXPORT_FORMATS.items():
            self.format_combo.addItem(info["label"], key)
        self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(settings.get("export_format", "jpeg"))))
        form1.addRow("Default format:", self.format_combo)

        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(_safe_int(settings.get("export_quality", 92), 92, 1, 100))
        form1.addRow("Default quality:", self.quality_spin)

        self.space_combo = QComboBox()
        for key, info in icc.COLOR_SPACES.items():
            self.space_combo.addItem(info["label"], key)
        self.space_combo.setCurrentIndex(max(0, self.space_combo.findData(settings.get("export_color_space", icc.DEFAULT_COLOR_SPACE))))
        form1.addRow("Default colour space:", self.space_combo)

        self.exif_check = TickCheckBox("Copy EXIF metadata into exported files")
        self.exif_check.setChecked(bool(settings.get("export_copy_exif", True)))
        form1.addRow("", self.exif_check)
        lay.addWidget(g_exp)

        g_ws = QGroupBox("Workspace && Cache")
        form2 = QFormLayout(g_ws)
        form2.setSpacing(6)

        self.preview_spin = QSpinBox()
        self.preview_spin.setRange(800, 4000)
        self.preview_spin.setSingleStep(100)
        self.preview_spin.setSuffix(" px")
        self.preview_spin.setValue(_safe_int(settings.get("preview_max_side", 1600), 1600, 800, 4000))
        form2.addRow("Preview resolution:", self.preview_spin)

        self.thumbsize_spin = QSpinBox()
        self.thumbsize_spin.setRange(96, 320)
        self.thumbsize_spin.setSingleStep(32)
        self.thumbsize_spin.setSuffix(" px")
        self.thumbsize_spin.setValue(_safe_int(settings.get("thumb_size", 160), 160, 96, 320))
        form2.addRow("Thumbnail size:", self.thumbsize_spin)

        self.burst_spin = QDoubleSpinBox()
        self.burst_spin.setRange(1.0, 30.0)
        self.burst_spin.setSingleStep(1.0)
        self.burst_spin.setDecimals(1)
        self.burst_spin.setSuffix(" s")
        self.burst_spin.setValue(_safe_float(settings.get("burst_interval_s", 5.0), 5.0, 1.0, 30.0))
        form2.addRow("Burst group interval:", self.burst_spin)

        self.autosave_check = TickCheckBox("Automatically save adjustments to XMP sidecar")
        self.autosave_check.setChecked(bool(settings.get("autosave_sidecar", True)))
        form2.addRow("", self.autosave_check)

        self.cache_mb_spin = QSpinBox()
        self.cache_mb_spin.setRange(64, 4096)
        self.cache_mb_spin.setSingleStep(64)
        self.cache_mb_spin.setSuffix(" MB")
        self.cache_mb_spin.setValue(_safe_int(settings.get("thumb_cache_max_mb", thumbs.get_max_cache_mb()),
                                              int(thumbs.get_max_cache_mb()), 64, 4096))
        form2.addRow("Thumbnail cache limit:", self.cache_mb_spin)

        self.filmstrip_wheel_combo = QComboBox()
        self.filmstrip_wheel_combo.addItem("Advance image (wheel = previous/next; Alt scrolls strip)", "advance")
        self.filmstrip_wheel_combo.addItem("Scroll strip (wheel = scroll; Alt advances image)", "scroll")
        fw_idx = self.filmstrip_wheel_combo.findData(str(settings.get("filmstrip_wheel_mode", "advance") or "advance"))
        self.filmstrip_wheel_combo.setCurrentIndex(max(0, fw_idx))
        form2.addRow("Filmstrip mouse wheel:", self.filmstrip_wheel_combo)

        cache_row = QWidget()
        crl = QHBoxLayout(cache_row)
        crl.setContentsMargins(0, 0, 0, 0)
        crl.setSpacing(6)
        clear_btn = QPushButton("Clear Thumbnail Cache")
        clear_btn.setAutoDefault(False)
        clear_btn.clicked.connect(self._clear_thumbs)
        cur_mb = thumbs.cache_size_bytes() / (1024.0 * 1024.0)
        self._cache_size_lbl = QLabel(f"({cur_mb:.1f} MB on disk)")
        self._cache_size_lbl.setObjectName("dimLabel")
        crl.addWidget(clear_btn)
        crl.addWidget(self._cache_size_lbl)
        crl.addStretch(1)
        form2.addRow("", cache_row)
        lay.addWidget(g_ws)

        from ..engine import gpu as engine_gpu
        st = engine_gpu.status()
        g_gpu = QGroupBox("Graphics Acceleration")
        form3 = QFormLayout(g_gpu)
        form3.setSpacing(6)
        self.gpu_on_radio = QRadioButton("GPU acceleration — use GPU when available, CPU fallback")
        self.gpu_off_radio = QRadioButton("CPU only — maximum compatibility")
        self.gpu_on_radio.setToolTip("Render RAW develop on the GPU (NVIDIA CUDA/CuPy; AMD/Intel/Apple via PyTorch when installed)")
        self.gpu_off_radio.setToolTip("Disable GPU rendering entirely and always use the CPU engine")
        self.gpu_check = self.gpu_on_radio  # backwards-compatible alias
        if bool(settings.get("use_gpu", True)):
            self.gpu_on_radio.setChecked(True)
        else:
            self.gpu_off_radio.setChecked(True)
        gpu_mode_row = QHBoxLayout()
        gpu_mode_row.setContentsMargins(0, 0, 0, 0)
        gpu_mode_row.setSpacing(12)
        gpu_mode_row.addWidget(self.gpu_on_radio)
        gpu_mode_row.addWidget(self.gpu_off_radio)
        gpu_mode_row.addStretch(1)
        form3.addRow("Mode:", gpu_mode_row)
        if st.available:
            free_mb = st.free_bytes // (1024 * 1024)
            total_mb = st.total_bytes // (1024 * 1024)
            prefix = f"{st.backend} — " if st.backend else ""
            if total_mb > 0:
                gpu_base_txt = f"{prefix}{st.device} — {free_mb:,} MB free of {total_mb:,} MB"
            else:
                gpu_base_txt = f"{prefix}{st.device}"
        else:
            gpu_base_txt = (f"Unavailable: {engine_gpu.error_detail() or st.reason or 'unknown reason'} "
                            "— CPU will be used")
        self.gpu_status_lbl = QLabel(gpu_base_txt)
        self.gpu_status_lbl.setObjectName("dimLabel")
        self.gpu_status_lbl.setWordWrap(True)

        def _update_gpu_status_label(*_args):
            # The label must describe the radio selection in this dialog, not
            # the engine state captured at construction time.
            if st.available and not self.gpu_on_radio.isChecked():
                self.gpu_status_lbl.setText(gpu_base_txt + " (CPU-only mode selected)")
            else:
                self.gpu_status_lbl.setText(gpu_base_txt)

        self.gpu_on_radio.toggled.connect(_update_gpu_status_label)
        self.gpu_off_radio.toggled.connect(_update_gpu_status_label)
        _update_gpu_status_label()
        form3.addRow("Status:", self.gpu_status_lbl)
        gpu_note = QLabel("NVIDIA uses CuPy/CUDA; AMD (ROCm on Linux, DirectML on Windows), "
                          "Intel (XPU or DirectML) and Apple Silicon (MPS) use the optional PyTorch "
                          "backend. GPU renders are automatically verified against the CPU engine; "
                          "if the GPU runs out of memory or a kernel fails, the frame falls back "
                          "to CPU without interrupting your edit. Nothing is sent off this PC.")
        gpu_note.setObjectName("dimLabel")
        gpu_note.setWordWrap(True)
        form3.addRow("", gpu_note)
        lay.addWidget(g_gpu)

        note = QLabel("100% Local & Offline · Zero Network · No Account · No Telemetry")
        note.setObjectName("offlineBadge")
        note.setAlignment(Qt.AlignCenter)
        lay.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _clear_thumbs(self):
        n = thumbs.clear_cache()
        if hasattr(self, "_cache_size_lbl"):
            self._cache_size_lbl.setText("(0.0 MB on disk)")
        QMessageBox.information(self, "Thumbnail cache", f"Removed {n} cached thumbnails.")

    def values(self) -> dict:
        return {
            "export_format": self.format_combo.currentData(),
            "export_quality": int(self.quality_spin.value()),
            "export_color_space": self.space_combo.currentData(),
            "export_copy_exif": bool(self.exif_check.isChecked()),
            "preview_max_side": int(self.preview_spin.value()),
            "autosave_sidecar": bool(self.autosave_check.isChecked()),
            "thumb_size": int(self.thumbsize_spin.value()),
            "burst_interval_s": float(self.burst_spin.value()),
            "thumb_cache_max_mb": int(self.cache_mb_spin.value()),
            "filmstrip_wheel_mode": str(self.filmstrip_wheel_combo.currentData() or "advance"),
            "use_gpu": bool(self.gpu_on_radio.isChecked()),
        }


class ShortcutsDialog(_DarkframeDialog):
    """Editable keyboard shortcut / controls reference (remaps QActions)."""

    _auto_delete_on_close = False

    _FIXED_NOTE = (
        "Fixed gestures: Space + drag pans while a tool is active · [ / ] adjust brush size · "
        "Esc cancels a tool or stops the slideshow · + / - zoom the viewer · double-click the viewer fits to screen."
    )

    def __init__(self, parent=None, bindings=None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        self.setMinimumSize(720, 560)
        self._bindings = list(bindings or [])
        self._rows = []
        self._result_overrides: dict = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        intro = QLabel(
            "Click a shortcut cell and press the new key combination. Use Clear Selected to remove a "
            "shortcut. Changes take effect when you click OK."
        )
        intro.setObjectName("dimLabel")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.addWidget(QLabel("Filter:"))
        self._filter = QLineEdit()
        self._filter.setPlaceholderText("Search actions…")
        self._filter.textChanged.connect(self._apply_filter)
        filter_row.addWidget(self._filter, 1)
        lay.addLayout(filter_row)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Action", "Shortcut", "Default"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)

        from .theme import current_theme
        ac_col = QColor(current_theme()["accent"])
        for b in sorted(self._bindings, key=lambda x: str(x.get("label", "")).lower()):
            row = self.table.rowCount()
            self.table.insertRow(row)
            a_item = QTableWidgetItem(str(b.get("label", "")))
            a_item.setForeground(ac_col)
            a_item.setFlags(a_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, a_item)
            edit = QKeySequenceEdit()
            try:
                edit.setMaximumSequenceLength(1)
            except Exception:
                pass
            cur = b.get("current") or []
            edit.setKeySequence(QKeySequence(cur[0]) if cur else QKeySequence())
            self.table.setCellWidget(row, 1, edit)
            dflt = " / ".join(str(x) for x in (b.get("defaults") or [])) or "—"
            d_item = QTableWidgetItem(dflt)
            d_item.setFlags(d_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 2, d_item)
            self._rows.append((b, edit, a_item))
        lay.addWidget(self.table, 1)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        b_clear = QPushButton("Clear Selected")
        b_clear.setAutoDefault(False)
        b_clear.clicked.connect(self._clear_selected)
        b_reset = QPushButton("Reset Selected")
        b_reset.setAutoDefault(False)
        b_reset.clicked.connect(self._reset_selected)
        b_all = QPushButton("Reset All to Defaults")
        b_all.setAutoDefault(False)
        b_all.clicked.connect(self._reset_all)
        for b in (b_clear, b_reset, b_all):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        btn_row.addWidget(box)
        lay.addLayout(btn_row)

        note = QLabel(self._FIXED_NOTE)
        note.setObjectName("dimLabel")
        note.setWordWrap(True)
        lay.addWidget(note)

    @staticmethod
    def _row_seq(edit: QKeySequenceEdit) -> str:
        return edit.keySequence().toString(QKeySequence.PortableText).strip()

    @staticmethod
    def _base_seq(b: dict) -> str:
        cur = b.get("current") or []
        return str(cur[0]) if cur else ""

    def _selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def _clear_selected(self):
        for r in self._selected_rows():
            if 0 <= r < len(self._rows):
                self._rows[r][1].clear()

    def _reset_selected(self):
        for r in self._selected_rows():
            if 0 <= r < len(self._rows):
                b, edit, _ = self._rows[r]
                d = b.get("defaults") or []
                edit.setKeySequence(QKeySequence(str(d[0])) if d else QKeySequence())

    def _reset_all(self):
        for b, edit, _ in self._rows:
            d = b.get("defaults") or []
            edit.setKeySequence(QKeySequence(str(d[0])) if d else QKeySequence())

    def _apply_filter(self, text: str):
        t = text.strip().lower()
        for r, (b, _e, _it) in enumerate(self._rows):
            self.table.setRowHidden(r, bool(t and t not in str(b.get("label", "")).lower()))

    def overrides(self) -> dict:
        out: dict = {}
        for b, edit, _ in self._rows:
            key = str(b.get("key", ""))
            cur = self._row_seq(edit)
            base = self._base_seq(b)
            dflt = [str(x) for x in (b.get("defaults") or [])]
            had = bool(b.get("overridden"))
            if cur == base:
                if had:
                    out[key] = [cur] if cur else []
                continue
            if not cur:
                out[key] = []
            elif len(dflt) == 1 and cur == dflt[0]:
                continue
            elif had and cur == (dflt[0] if dflt else ""):
                continue
            else:
                out[key] = [cur]
        return out

    def _accept(self):
        edits = self.overrides()
        seen: dict[str, tuple[str, str]] = {}
        conflicts: list[str] = []
        for b, _edit, _ in self._rows:
            key = str(b.get("key", ""))
            label = str(b.get("label", ""))
            seqs = edits.get(key, list(b.get("defaults") or []))
            for seq in seqs:
                s = str(seq).strip()
                if not s:
                    continue
                norm = QKeySequence(s).toString(QKeySequence.PortableText)
                if not norm:
                    continue
                prev = seen.get(norm)
                if prev is not None and prev[0] != key:
                    conflicts.append(f"{norm}: {prev[1]} ↔ {label}")
                else:
                    seen[norm] = (key, label)
        if conflicts:
            QMessageBox.warning(
                self, "Shortcut Conflict",
                "These key combinations are assigned to more than one action:\n\n" + "\n".join(conflicts[:12])
            )
            return
        self._result_overrides = edits
        self.accept()

    def result_overrides(self) -> dict:
        return dict(self._result_overrides)


class AboutDialog(QMessageBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setWindowTitle(f"About {APP_NAME}")
        ic = app_icon()
        if not ic.isNull():
            self.setWindowIcon(ic)
        logo_pm = app_logo_pixmap(96)
        if not logo_pm.isNull():
            self.setIconPixmap(logo_pm)
        else:
            self.setIcon(QMessageBox.Information)
        self.setText(f"<h3>{APP_NAME} {__version__}</h3>"
                     "<p>An open-source photo browser and RAW editor for local, "
                     "offline photography workflows.</p>"
                     "<p>No account, no login and no telemetry. "
                     "RAW decoding via LibRaw (rawpy).</p>"
                     "<p><b>AI Denoise models:</b> NAFNet width-32 — Megvii Research "
                     "(MIT License); NIND UNet — Benoit Brummer / UCLouvain "
                     "(GPL-3.0). Local inference via ONNX Runtime (MIT) with "
                     "DirectML/CPU fallback.</p>"
                     "<p>Licensed under the GNU GPL v3 or later. See "
                     "THIRD_PARTY_NOTICES.md for full credits and licenses.</p>")
        self.setStandardButtons(QMessageBox.Ok)


class CustomThemeDialog(_DarkframeDialog):
    """Interactive offline theme customizer with live preview and local JSON persistence."""
    _auto_delete_on_close = False

    def __init__(self, parent, current_theme_id: str, preview_cb=None):
        super().__init__(parent)
        from . import theme as T
        self._T = T
        if not isinstance(current_theme_id, str) or not current_theme_id:
            current_theme_id = T.DEFAULT_THEME_ID
        self._orig_theme_id = current_theme_id
        self._preview_cb = preview_cb
        self.saved_theme_id: str | None = None
        self.deleted_theme_ids: list[str] = []

        self.setWindowTitle("Customize Theme")
        self.setMinimumWidth(440)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        g_base = QGroupBox("Base & Name")
        bf = QFormLayout(g_base)
        bf.setSpacing(6)
        base_row = QHBoxLayout()
        self.base_combo = QComboBox()
        self._populate_base_combo(current_theme_id)
        self.base_combo.currentIndexChanged.connect(self._on_base_changed)
        base_row.addWidget(self.base_combo, 1)
        self.del_btn = QPushButton("Delete")
        self.del_btn.setToolTip("Delete selected saved custom theme")
        self.del_btn.clicked.connect(self._delete_selected)
        base_row.addWidget(self.del_btn)
        bf.addRow("Start from:", base_row)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. My OLED Cyan")
        bf.addRow("Theme name:", self.name_edit)
        lay.addWidget(g_base)

        g_col = QGroupBox("Theme Colors (click any swatch to pick & live-preview)")
        cf = QFormLayout(g_col)
        cf.setSpacing(6)
        self._color_keys = [
            ("accent", "Accent / Active Highlight:"),
            ("accent_blue", "Primary Button / Selection:"),
            ("bg_canvas", "Image Canvas Background:"),
            ("bg_base", "Panel / Grid Backdrop:"),
            ("bg_surface", "Window / Dialog Surface:"),
            ("text_primary", "Primary Text:"),
        ]
        self._colors: dict[str, str] = {}
        self._swatches: dict[str, QPushButton] = {}
        for key, label in self._color_keys:
            btn = QPushButton()
            btn.setMinimumHeight(26)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self._pick_color(k))
            self._swatches[key] = btn
            cf.addRow(label, btn)
        lay.addWidget(g_col)

        tip = QLabel("All derived borders, hover fills, scrollbars, and light/dark icons adapt automatically.")
        tip.setObjectName("dimLabel")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        save_b = btns.button(QDialogButtonBox.Save)
        save_b.setText("Save && Apply")
        save_b.setDefault(True)
        btns.accepted.connect(self._save_and_accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

        self._load_seed(current_theme_id)

    def _populate_base_combo(self, select_id: str | None = None):
        self.base_combo.blockSignals(True)
        self.base_combo.clear()
        for tid, name, is_custom in self._T.list_themes():
            lbl = f"{name} (Custom)" if is_custom else name
            self.base_combo.addItem(lbl, tid)
        if select_id:
            idx = self.base_combo.findData(select_id)
            if idx >= 0:
                self.base_combo.setCurrentIndex(idx)
        self.base_combo.blockSignals(False)

    def _load_seed(self, theme_id: str):
        seed = self._T.get_theme_seed(theme_id)
        is_custom = theme_id.startswith("custom:")
        self.del_btn.setEnabled(is_custom)
        if is_custom:
            self.name_edit.setText(seed.get("name", "Custom Theme"))
        else:
            self.name_edit.setText(f"{seed.get('name', 'Studio')} Custom")
        for key, _lbl in self._color_keys:
            self._colors[key] = str(seed.get(key, "#232426"))
            self._update_swatch(key)

    def _on_base_changed(self, _idx: int):
        tid = self.base_combo.currentData()
        if tid:
            self._load_seed(str(tid))
            self._emit_preview()

    def _update_swatch(self, key: str):
        hx = self._colors[key]
        btn = self._swatches[key]
        q = QColor(hx)
        fg = "#111214" if (0.299 * q.red() + 0.587 * q.green() + 0.114 * q.blue()) > 145 else "#f4f6f9"
        btn.setText(hx.upper())
        btn.setStyleSheet(
            f"QPushButton {{ background: {hx}; color: {fg}; font-family: Consolas, monospace; "
            f"font-weight: 600; border: 1px solid #666c78; border-radius: 3px; }}"
        )

    def _pick_color(self, key: str):
        from PySide6.QtWidgets import QColorDialog
        cur = QColor(self._colors[key])
        picked = QColorDialog.getColor(cur, self, f"Choose {key.replace('_', ' ').title()}")
        if picked.isValid():
            self._colors[key] = picked.name()
            self._update_swatch(key)
            self._emit_preview()

    def current_seed(self) -> dict:
        base_id = str(self.base_combo.currentData() or self._T.DEFAULT_THEME_ID)
        if base_id.startswith("custom:"):
            base_id = self._T.DEFAULT_THEME_ID
        seed = {
            "name": self.name_edit.text().strip() or "My Custom Theme",
            "base": base_id,
        }
        seed.update(self._colors)
        return seed

    def _emit_preview(self):
        if self._preview_cb is not None:
            self._preview_cb(self.current_seed())

    def _delete_selected(self):
        tid = str(self.base_combo.currentData() or "")
        if not tid.startswith("custom:"):
            return
        ans = QMessageBox.question(self, "Delete Custom Theme",
                                   "Delete the selected custom theme? This cannot be undone.",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        if self._T.delete_custom_theme(tid):
            self.deleted_theme_ids.append(tid)
            if self._orig_theme_id == tid:
                self._orig_theme_id = self._T.DEFAULT_THEME_ID
            self._populate_base_combo(self._T.DEFAULT_THEME_ID)
            self._load_seed(self._T.DEFAULT_THEME_ID)
            self._emit_preview()

    def _save_and_accept(self):
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Customize Theme", "Please enter a name for your custom theme.")
            return
        seed = self.current_seed()
        self.saved_theme_id = self._T.save_custom_theme(name, seed)
        self.accept()

    def reject(self):
        # Revert live preview cleanly on Cancel
        if self._preview_cb is not None:
            self._preview_cb(self._orig_theme_id)
        super().reject()


class LogViewerDialog(_DarkframeDialog):
    """Read-only local diagnostic log inspector (Help -> View Diagnostic Log...)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from .. import logging_setup
        self._logging_setup = logging_setup
        self.setWindowTitle("Diagnostic Log (Local / Offline)")
        self.setMinimumSize(680, 440)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        path_lbl = QLabel(f"Log file: <code>{logging_setup.log_file_path()}</code>")
        path_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(path_lbl)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setReadOnly(True)
        font = QFont("Consolas", 9)
        font.setStyleHint(QFont.Monospace)
        self.text_edit.setFont(font)
        lay.addWidget(self.text_edit, 1)

        btn_row = QHBoxLayout()
        b_refresh = QPushButton("Refresh")
        b_refresh.clicked.connect(self._reload)
        b_copy = QPushButton("Copy All")
        b_copy.clicked.connect(self._copy_all)
        b_clear = QPushButton("Clear Log")
        b_clear.clicked.connect(self._clear)
        b_close = QPushButton("Close")
        b_close.setDefault(True)
        b_close.clicked.connect(self.accept)
        btn_row.addWidget(b_refresh)
        btn_row.addWidget(b_copy)
        btn_row.addWidget(b_clear)
        btn_row.addStretch(1)
        btn_row.addWidget(b_close)
        lay.addLayout(btn_row)

        self._reload()

    def _reload(self):
        txt = self._logging_setup.read_recent_log()
        self.text_edit.setPlainText(txt or "(No diagnostic log entries recorded yet.)")
        sb = self.text_edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _copy_all(self):
        from PySide6.QtWidgets import QApplication
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.text_edit.toPlainText())

    def _clear(self):
        self._logging_setup.clear_log()
        self._reload()
