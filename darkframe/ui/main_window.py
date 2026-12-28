"""Main application window — studio workflow and layout."""
from __future__ import annotations

import base64
import copy
import datetime as _dt
import json
import math
import os
import subprocess
import tempfile
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import (QByteArray, QDir, QEvent, QItemSelectionModel, QModelIndex, QObject,
                            QSettings, QSize, Qt, QThread, QTimer, Signal)
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QKeySequence
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QComboBox, QDockWidget, QFileDialog,
                               QFileSystemModel, QFormLayout, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QPlainTextEdit, QProgressBar, QProgressDialog, QPushButton,
                               QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QTabWidget,
                               QTextEdit, QToolBar, QToolButton, QTreeView, QVBoxLayout, QWidget)

from .. import APP_NAME
from ..engine import auto_edit as AE
from ..engine import export as exporter
from ..engine import gpu as engine_gpu
from ..engine import icc, ops, pipeline, thumbs
from ..engine.photoinfo import write_photo_info
from ..engine.rawio import IMAGE_EXTS, RAW_EXTS, load_embedded_preview, load_image, read_metadata
from ..engine.service import PreviewService
from ..logging_setup import get_logger, setup_logging
from ..model import adjustments as A
from ..model import sidecar as SC
from ..model.catalog import Catalog, FileRecord
from .browser_panel import BrowserPanel, _extract_dropped_paths, _make_header_bar
from .compare_view import CompareView
from .dialogs import (AboutDialog, BatchRenameDialog, CustomThemeDialog, DeleteConfirmDialog,
                      ExportDialog, GpxGeotagDialog, LogViewerDialog, MergeDialog,
                      PreferencesDialog, PrintOptionsDialog, SelectivePasteDialog, ShortcutsDialog,
                      SlideshowOptionsDialog)
from .edit_panel import EditPanel
from .auto_edit_panel import AutoEditPanel
from .image_view import ImageViewer
from .layouts import BUILTIN_LAYOUTS
from .printing import print_contact_sheet, print_image
from .qa_runner import run_screenshot_sequence as _run_screenshot_sequence
from .theme import (ACCENT_AMBER, APP_STYLE, DEFAULT_THEME_ID, PALETTE_STYLESHEET, TEXT_MUTED,
                    app_icon, apply_studio_theme, current_theme, current_theme_id, list_themes,
                    make_icon, theme_swatch_icon)
from .thumb_view import (MIME_DARKFRAME_PATHS, ROLE_LABEL, ROLE_PROTECTED, ROLE_RECORD, SORT_KEYS,
                         ThumbListModel, ThumbListView, _transform_pixmap)
from .widgets import (CollapsibleSection, ColorLabelBar, HistogramWidget, NavigatorWidget,
                      ProSlider, StarRatingBar)
from .workers import (BatchAutoEditWorker, BatchExportWorker, FolderScanWorker, MergeStackWorker,
                         SingleAutoEditWorker,
                      PrintRenderWorker, build_file_record)

_LOG = get_logger("ui.main_window")


def _cfg_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value or "").strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    return bool(default)


def _cfg_int(value, default: int, lo: int | None = None, hi: int | None = None) -> int:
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


def _cfg_float(value, default: float, lo: float | None = None, hi: float | None = None) -> float:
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


def _shooting_summary(meta: dict) -> str:
    parts = []
    if meta.get("shutter"):
        parts.append(str(meta["shutter"]))
    if meta.get("aperture"):
        parts.append(f"f/{meta['aperture']}")
    if meta.get("iso"):
        parts.append(f"ISO {meta['iso']}")
    if meta.get("focal_mm"):
        parts.append(f"{meta['focal_mm']} mm")
    if meta.get("exposure_bias") is not None:
        try:
            eb = float(meta["exposure_bias"])
            if abs(eb) > 1e-4:
                parts.append(f"{eb:+.1f} EV")
        except (TypeError, ValueError):
            pass
    return "  ·  ".join(parts)


def fmt_meta(meta: dict) -> str:
    rows = []
    t = current_theme()
    c_key = t["text_muted"]
    c_val = t["text_primary"]

    def add(k, v):
        if v not in (None, "", 0):
            import html as _html
            rows.append(
                f"<tr><td style='color:{c_key};padding:2px 10px 2px 2px;white-space:nowrap;'>{_html.escape(str(k))}</td>"
                f"<td style='color:{c_val};padding:2px 2px;'>{_html.escape(str(v))}</td></tr>"
            )

    add("File", meta.get("file", ""))
    add("Camera", meta.get("camera", ""))
    add("Lens", meta.get("lens", ""))
    add("Shutter speed", meta.get("shutter", ""))
    add("Aperture", f"f/{meta['aperture']}" if meta.get("aperture") else "")
    add("ISO", meta.get("iso", ""))
    fl = f"{meta['focal_mm']} mm" if meta.get("focal_mm") else ""
    if fl and meta.get("focal_35mm"):
        fl += f" ({meta['focal_35mm']} mm eq.)"
    add("Focal length", fl)
    add("Exposure mode", meta.get("exposure_program", ""))
    add("Metering", meta.get("metering_mode", ""))
    if meta.get("exposure_bias") is not None:
        add("Exposure bias", f"{float(meta['exposure_bias']):+.2f} EV")
    add("Picture Control", meta.get("pc_camera", ""))
    add("Active D-Lighting", meta.get("adl_camera", ""))
    add("Focus mode", meta.get("focus_mode", ""))
    if meta.get("shutter_count"):
        add("Shutter count", f"{int(meta['shutter_count']):,}")
    if meta.get("gps_lat") is not None and meta.get("gps_lon") is not None:
        gps_s = f"{float(meta['gps_lat']):.5f}, {float(meta['gps_lon']):.5f}"
        if meta.get("gps_alt") is not None:
            gps_s += f" ({float(meta['gps_alt']):.0f} m)"
        add("GPS", gps_s)
    add("Date shot", meta.get("datetime", ""))
    add("Software", meta.get("software", ""))
    add("Image size", meta.get("image_size", ""))
    if meta.get("bytes"):
        add("File size", f"{meta['bytes'] / 1e6:.1f} MB")
    add("Format", (meta.get("ext") or "").upper() + (" (RAW)" if meta.get("is_raw") else ""))
    return "<table cellspacing='0' cellpadding='1' width='100%'>" + "".join(rows) + "</table>"


class _FilmstripListWidget(QListWidget):
    """Filmstrip with configurable mouse-wheel behaviour.

    ``wheel_mode`` is ``"advance"`` (wheel selects previous/next image, Alt
    scrolls the strip) or ``"scroll"`` (wheel scrolls the strip, Alt advances).
    """

    wheelAdvanceRequested = Signal(int)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wheel_mode = "advance"

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.angleDelta().x()
        if not delta:
            super().wheelEvent(event)
            return
        step = -1 if delta > 0 else 1   # wheel down -> +1 (next item), up -> -1
        alt = bool(event.modifiers() & Qt.AltModifier)
        mode = self.wheel_mode if self.wheel_mode in ("advance", "scroll") else "advance"
        advance = (mode == "advance") != alt
        if advance:
            self.wheelAdvanceRequested.emit(step)
            event.accept()
            return
        bar = (self.verticalScrollBar() if self.flow() == QListWidget.TopToBottom
               else self.horizontalScrollBar())
        if bar is not None and bar.maximum() > bar.minimum():
            pages = max(1, abs(delta) // 120)
            bar.setValue(int(bar.value() + step * max(1, bar.singleStep()) * pages * 3))
            event.accept()
            return
        super().wheelEvent(event)


class _InputShortcutGuard(QObject):
    """Prevent single-key/arrow/editing window shortcuts from stealing keystrokes in text inputs."""

    def __init__(self, window: QMainWindow):
        super().__init__(window)
        self._win = window

    def eventFilter(self, obj, event):
        if event.type() == QEvent.ShortcutOverride and isinstance(
            obj, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox)
        ):
            try:
                if obj.window() is not self._win:
                    return False
            except RuntimeError:
                return False
            key = event.key()
            mods = event.modifiers()
            # Keep Escape and F-keys routed to MainWindow
            if key == Qt.Key_Escape or (Qt.Key_F1 <= key <= Qt.Key_F12):
                return False
            # Standard text-editing Ctrl shortcuts stay inside the focused input
            if mods == Qt.ControlModifier and key in (
                Qt.Key_A, Qt.Key_C, Qt.Key_V, Qt.Key_X, Qt.Key_Z, Qt.Key_Y,
                Qt.Key_Left, Qt.Key_Right, Qt.Key_Backspace, Qt.Key_Delete,
            ):
                event.accept()
                return True
            # Any unmodified or Shift-modified typing/navigation key stays in the text input
            if not (mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)):
                event.accept()
                return True
        return False


def _app_settings() -> QSettings:
    """Create the application QSettings.

    PySide6's ``QSettings(org, app)`` constructor uses NativeFormat on Windows
    regardless of ``QSettings.setDefaultFormat()``.  Honour an explicit
    IniFormat default so tests and portable/test runs can isolate their
    settings instead of touching the user's registry.
    """
    if QSettings.defaultFormat() == QSettings.IniFormat:
        return QSettings(QSettings.IniFormat, QSettings.UserScope, "Darkframe", "Darkframe")
    return QSettings("Darkframe", "Darkframe")


class MainWindow(QMainWindow):
    compareRendered = Signal(str, object, str)

    def __init__(self, open_last: bool = True, restore_workspace: bool = True):
        super().__init__()
        self.settings = _app_settings()
        self._shortcut_overrides: dict[str, list[str]] = self._load_shortcut_overrides()
        self._shortcut_specs: dict[str, dict] = {}
        self._restore_workspace_enabled = bool(restore_workspace)
        engine_gpu.set_enabled(bool(self.settings.value("use_gpu", True, type=bool)))
        saved_theme = str(self.settings.value("ui_theme", DEFAULT_THEME_ID) or DEFAULT_THEME_ID)
        apply_studio_theme(QApplication.instance(), force=False, theme_id=saved_theme)
        thumbs.set_max_cache_mb(_cfg_int(self.settings.value("thumb_cache_max_mb", thumbs.get_max_cache_mb()),
                                         int(thumbs.get_max_cache_mb()), 16, 16384))
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        ic = app_icon()
        if not ic.isNull():
            self.setWindowIcon(ic)
        self.resize(1500, 950)

        try:
            self.catalog = Catalog()
        except Exception as _cat_exc:  # noqa: BLE001
            _LOG.warning("Primary catalog unavailable (%s); using temporary catalog", _cat_exc)
            self._catalog_error = str(_cat_exc)
            _fallback = os.path.join(tempfile.gettempdir(), "Darkframe",
                                     f"catalog-recovery-{os.getpid()}.db")
            try:
                self.catalog = Catalog(_fallback)
            except Exception:
                _fallback = os.path.join(tempfile.gettempdir(), "Darkframe",
                                         f"catalog-recovery-{os.getpid()}-{id(self)}.db")
                self.catalog = Catalog(_fallback)
        self.service = PreviewService(max_side=_cfg_int(self.settings.value("preview_max_side", 1600), 1600, 512, 8192))

        self.current_path: str | None = None
        self.current_record: FileRecord | None = None
        self.current_adj: dict = A.default_adjustments()
        self.current_meta: dict = {}
        self._before_rgb: np.ndarray | None = None
        self._after_rgb: np.ndarray | None = None
        self._dirty = False
        self._history: list[dict] = []
        self._history_labels: list[str] = []
        self._hist_index = -1
        self._tool = ""
        self._crop_edit: list[float] | None = None
        self._clipboard_adj: dict | None = None
        self._clipboard_sections: list[str] | None = None
        self._clipboard_gps: dict | None = None
        self._file_clip_mode: str | None = None   # "copy" | "cut"
        self._file_clip_paths: list[str] = []
        self._snapshots: list[dict] = []
        self._current_iptc: dict = SC.empty_iptc()
        self._current_gps: dict | None = None
        self._current_album_id: int | None = None
        self._current_album_name: str = ""
        self._cp_show_mask = False
        self._export_worker: BatchExportWorker | None = None
        self._merge_worker: MergeStackWorker | None = None
        self._scan_worker: FolderScanWorker | None = None
        self._scan_serial = 0
        self._batch_auto_worker: BatchAutoEditWorker | None = None
        self._auto_edit_worker: SingleAutoEditWorker | None = None
        self._auto_edit_gen: int = 0
        # Full Auto-Edit undo records keyed by image path (persisted in QSettings).
        self._auto_edit_undo: dict[str, dict] = {}
        self._print_worker: PrintRenderWorker | None = None
        self._active_cancel_cb = None
        self._full_res_active = False
        self._pending_native_100 = False
        self._loading = False
        self._opening_folder = False
        self._preview_count = 0
        self._film_vertical = False
        self._voice_playing = False
        self._compare_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="compare")
        self._compare_serial = 0
        self._compare_paths: list[str] = []
        self._compare_active_path: str | None = None
        self._compare_meta: dict[str, dict] = {}
        self._pending_open_file: str | None = None
        self._film_records: list[FileRecord] = []
        self._custom_layouts: dict[str, dict] = self._read_custom_layouts()
        self._active_layout_id: str = str(self.settings.value("workspace/active_layout", "") or "")
        self._applying_layout = False
        self._workspace_ready = False

        self._full_res_timer = QTimer(self)
        self._full_res_timer.setSingleShot(True)
        self._full_res_timer.setInterval(220)
        self._full_res_timer.timeout.connect(self._request_full_res_preview)

        self._slideshow_opts = {
            "interval_s": _cfg_float(self.settings.value("slideshow_interval_s", 3.0), 3.0, 1.0, 60.0),
            "loop": bool(self.settings.value("slideshow_loop", True, type=bool)),
            "overlay": bool(self.settings.value("slideshow_overlay", True, type=bool)),
            "play_voice": bool(self.settings.value("slideshow_play_voice", True, type=bool)),
            "fullscreen": bool(self.settings.value("slideshow_fullscreen", False, type=bool)),
        }

        self._undo_timer = QTimer(self)
        self._undo_timer.setSingleShot(True)
        self._undo_timer.setInterval(450)
        self._undo_timer.timeout.connect(self._commit_history)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(1000)
        self._autosave_timer.timeout.connect(self._autosave_now)
        self._slideshow_timer = QTimer(self)
        self._slideshow_timer.setInterval(int(round(self._slideshow_opts["interval_s"] * 1000)))
        self._slideshow_timer.timeout.connect(self._slideshow_next)
        self._slideshow_active = False

        self._sort_key = str(self.settings.value("sort_key", "Name"))
        if self._sort_key not in SORT_KEYS:
            self._sort_key = "Name"
        self._sort_desc = self.settings.value("sort_desc", False, type=bool)
        self._filter = {"type": "all", "rating": None, "label": None, "protect": None, "text": ""}

        self._build_actions()
        self._build_ui()
        self._build_menus()
        self._build_toolbar()
        self._shortcut_specs = self._build_shortcut_registry()
        self._apply_shortcut_overrides()
        self._connect_ui()

        self.service.developed.connect(self._on_preview_developed)
        self.service.failed.connect(self._on_preview_failed)

        self._shortcut_guard = _InputShortcutGuard(self)
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.installEventFilter(self._shortcut_guard)

        self._set_filmstrip_wheel_mode(self.settings.value("filmstrip_wheel_mode", "advance"), persist=False)
        self.thumb_size = _cfg_int(self.settings.value("thumb_size", 160), 160, 96, 320)
        self._apply_thumb_size(self.thumb_size)
        self.model.set_sort(self._sort_key, self._sort_desc)
        self._sync_sort_ui()
        self.model.burst_interval_s = _cfg_float(self.settings.value("burst_interval_s", 5.0), 5.0, 0.5, 120.0)
        self._filter_from_ui()
        if self.settings.value("stack_pairs", False, type=bool):
            self.act_stack_pairs.setChecked(True)
            self.model.set_stack("raw_jpeg")
            self._sync_filmstrip()

        if open_last:
            last = self.settings.value("last_folder", "")
            if not last or not os.path.isdir(str(last)):
                for cand in (os.path.join(os.path.expanduser("~"), "Pictures"),
                             os.path.join(os.path.expanduser("~"), "Pictures", "DSLR")):
                    if os.path.isdir(cand):
                        last = cand
                        break
            if last and os.path.isdir(str(last)):
                self.open_folder(str(last))
        if self._restore_workspace_enabled:
            self._restore_workspace()
        else:
            self._workspace_ready = True
        self._update_actions()

    # ------------------------------------------------------------------
    # Actions (built first so toolbar, menus, and bottom utility strip share them)
    # ------------------------------------------------------------------
    def _act(self, text, slot=None, shortcut=None, checkable=False, checked=False,
             tip="", icon_name: str | None = None) -> QAction:
        a = QAction(text, self)
        if icon_name:
            a.setProperty("_icon_name", icon_name)
            a.setIcon(make_icon(icon_name, 18))
        if slot is not None:
            a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
        if tip:
            a.setStatusTip(tip)
            a.setToolTip(tip)
        else:
            clean = text.replace("&", "")
            a.setToolTip(f"{clean} ({shortcut})" if shortcut else clean)
        return a

    def _build_actions(self):
        # File & IO
        self.act_open_folder = self._act("Open &Folder…", self._choose_folder, "Ctrl+O",
                                         tip="Open Folder (Ctrl+O)", icon_name="folder_open")
        self.act_refresh = self._act("&Refresh", self._refresh_folder, "F5")
        self.act_save = self._act("&Save", self.save_sidecar_now, "Ctrl+S",
                                  tip="Save adjustments and metadata to XMP sidecar (Ctrl+S)", icon_name="save")
        self.act_save_as = self._act("Save &As…", self._save_as, "Ctrl+Shift+S")
        self.act_export = self._act("&Export…", self._export, "Ctrl+E",
                                    tip="Export selected images to JPEG / TIFF / PNG / WebP (Ctrl+E)",
                                    icon_name="export")
        self.act_print = self._act("&Print…", self._print, "Ctrl+P",
                                   tip="Print single image or contact sheet (Ctrl+P)", icon_name="print")
        self.act_export_info = self._act("Export Photo &Info…", self._export_photo_info,
                                         tip="Write a CSV/text list of selected photos' metadata")
        self.act_save_adjustments = self._act("Sa&ve All Adjustments…", self._save_adjustments_file)
        self.act_load_adjustments = self._act("L&oad Adjustments…", self._load_adjustments_file)
        self.act_move_to = self._act("&Move to Folder…", self._move_files_dialog, icon_name="folder_move")
        self.act_copy_to = self._act("Cop&y to Folder…", self._copy_files_dialog, icon_name="folder_copy")
        self.act_rename = self._act("Re&name…", self._rename_file_dialog, icon_name="rename_edit",
                                    tip="Rename selected image (F2)")
        self.act_batch_rename = self._act("&Batch Rename…", self._batch_rename_dialog, icon_name="rename_edit")
        self.act_delete_files = self._act("&Delete to Recycle Bin", self._delete_selected_files,
                                          icon_name="trash_bin", tip="Move unprotected files to Recycle Bin (Del)")
        self.act_reveal_explorer = self._act("Reveal in &Explorer", self._reveal_in_explorer,
                                             icon_name="explorer_open")
        self.act_exit = self._act("E&xit", self.close, "Ctrl+Q")

        # Edit & File clipboard & Selection
        self.act_undo = self._act("&Undo", self.undo, "Ctrl+Z")
        self.act_redo = self._act("&Redo", self.redo)
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        self.act_cut_files = self._act("Cu&t Files", lambda: self._clip_files("cut"),
                                       tip="Cut selected files (Ctrl+X)")
        self.act_copy_files = self._act("&Copy Files", lambda: self._clip_files("copy"),
                                        tip="Copy selected files (Ctrl+C)")
        self.act_paste_files = self._act("&Paste Files", self._paste_files,
                                         tip="Paste files into current folder (Ctrl+V)")
        self.act_copy_adj = self._act("Copy All Ad&justments", self._copy_adjustments, "Ctrl+Shift+C",
                                      icon_name="copy_adj")
        self.act_copy_mod_adj = self._act("Copy &Modified Adjustments", self._copy_modified_adjustments,
                                          icon_name="copy_adj")
        self.act_paste_adj = self._act("&Paste Adjustments", self._paste_adjustments, "Ctrl+Shift+V")
        self.act_paste_sel_adj = self._act("Paste Se&lected Adjustments…", self._paste_selected_adjustments)
        self.act_select_all = self._act("&Select All", self._select_all, "Ctrl+A")
        self.act_sel_raw = self._act("Select &RAW Only", lambda: self._select_where(lambda r: r.is_raw))
        self.act_sel_jpeg = self._act("Select &JPEG Only",
                                      lambda: self._select_where(lambda r: r.ext in ("jpg", "jpeg", "jpe")))
        self.act_sel_rated = self._act("Select Ra&ted (≥1★)", lambda: self._select_where(lambda r: (r.rating or 0) >= 1))
        self.act_sel_unrated = self._act("Select &Unrated", lambda: self._select_where(lambda r: (r.rating or 0) == 0))
        self.act_sel_protected = self._act("Select &Protected", lambda: self._select_where(lambda r: bool(r.protected)))
        self.act_sel_invert = self._act("&Invert Selection", self._invert_selection)
        self.act_prefs = self._act("&Options…", self._open_preferences)
        # Explicit GPU / CPU choice, also available from the Options menu.
        self._gpu_action_group = QActionGroup(self)
        self._gpu_action_group.setExclusive(True)
        self.act_gpu_on = self._act(
            "Use &GPU Acceleration (Auto)", lambda _=False: self._set_gpu_enabled(True),
            checkable=True, checked=bool(self.settings.value("use_gpu", True, type=bool)),
            tip="Render RAW develop on the GPU when available (NVIDIA CUDA/CuPy; AMD/Intel/Apple via PyTorch); falls back to CPU automatically")
        self.act_gpu_off = self._act(
            "Use &CPU Only", lambda _=False: self._set_gpu_enabled(False),
            checkable=True, checked=not bool(self.settings.value("use_gpu", True, type=bool)),
            tip="Always render with the CPU engine (no GPU acceleration)")
        self._gpu_action_group.addAction(self.act_gpu_on)
        self._gpu_action_group.addAction(self.act_gpu_off)

        # Image actions
        self.act_rot_cw = self._act("Rotate 90° &CW", lambda: self._rotate(90), "Ctrl+R",
                                    tip="Rotate 90° Clockwise (Ctrl+R)", icon_name="rotate_cw")
        self.act_rot_ccw = self._act("Rotate 90° CC&W", lambda: self._rotate(-90), "Ctrl+Shift+R",
                                     tip="Rotate 90° Counter-Clockwise (Ctrl+Shift+R)", icon_name="rotate_ccw")
        self.act_rot_180 = self._act("R&otate 180°", lambda: self._rotate(180))
        self.act_flip_h = self._act("Flip &Horizontal", lambda: self._toggle_flip("h"), checkable=True,
                                    tip="Mirror image horizontally")
        self.act_flip_v = self._act("Flip &Vertical", lambda: self._toggle_flip("v"), checkable=True,
                                    tip="Mirror image vertically")
        self.act_revert_orig = self._act("Revert to &Original State", self._revert_to_original, "Ctrl+U",
                                         icon_name="revert_all")
        self.act_revert_saved = self._act("&Revert to Last Saved State", self._revert_to_saved)
        self.act_protect = self._act("Protect&ion", self._toggle_protect, checkable=True,
                                     tip="Protect / unprotect selected image(s)", icon_name="protect_key")
        self.act_merge_stack = self._act("&Merge Selected (NR / Super-Res / HDR)…", self._merge_selected_dialog,
                                         icon_name="merge_frames",
                                         tip="Align and merge 2+ frames into a 16-bit TIFF")
        self.act_gpx_geotag = self._act("Import &GPX Track Log && Geotag…", self._gpx_geotag_dialog,
                                        icon_name="gpx_pin",
                                        tip="Auto-geotag photos offline using a local .gpx track log")
        self.act_voice_memo = self._act("Play / Stop &Voice Memo", self._toggle_voice_memo,
                                        checkable=True, icon_name="voice_memo",
                                        tip="Play or stop paired WAV voice memo")

        # Tools (checkable so the toolbar highlights the active tool in amber)
        self.act_before_after = self._act("&Before and After", self._toggle_before_after,
                                          "Ctrl+B", checkable=True,
                                          tip="Before / After Split Comparison (Ctrl+B)", icon_name="before_after")
        self.act_before_after_sbs = self._act("Before and After: &Side-by-Side",
                                              self._toggle_before_after_sbs, "Shift+B", checkable=True,
                                              tip="Before / After Side-by-Side Comparison (Shift+B)")
        self.act_show_original = self._act("Show &Original (Before)", self._toggle_show_original,
                                           "\\", checkable=True,
                                           tip="Toggle unedited original preview (\\)")
        self.act_tool_crop = self._act("&Crop Tool", lambda: self._on_tool_requested("crop"), "C",
                                       checkable=True, tip="Crop Tool (C)", icon_name="crop")
        self.act_tool_straighten = self._act("St&raighten Horizon Tool",
                                             lambda: self._on_tool_requested("straighten"), "R",
                                             checkable=True, tip="Straighten Horizon Tool (R)", icon_name="straighten")
        self.act_tool_retouch = self._act("Auto Retouch &Brush Tool",
                                          lambda: self._on_tool_requested("spots"), "J",
                                          checkable=True, tip="Auto Retouch Brush (J)", icon_name="retouch_brush")
        self.act_tool_cp = self._act("Color Control &Point Tool",
                                     lambda: self._on_tool_requested("control_points"), "P",
                                     checkable=True, tip="Color Control Point (P)", icon_name="control_point")
        self.act_tool_gray = self._act("&Gray Point Sample Tool",
                                       lambda: self._on_tool_requested("gray_point"), "T",
                                       checkable=True, tip="Gray Point White Balance (T)", icon_name="gray_point")

        # View modes (Alt+9 for Image Viewer frees Ctrl+V for Paste Files / text editing)
        self.act_view_grid = self._act("Thumbnail &Grid", lambda: self._set_view_mode("grid"),
                                       "Ctrl+G", checkable=True, checked=True,
                                       tip="Thumbnail Grid (Ctrl+G)", icon_name="view_grid")
        self.act_view_list = self._act("Thumbnail &List", lambda: self._set_view_mode("list"),
                                       "Ctrl+L", checkable=True,
                                       tip="Thumbnail List (Ctrl+L)", icon_name="view_list")
        self.act_view_viewer = self._act("&Image Viewer", lambda: self._set_view_mode("viewer"),
                                         "Alt+9", checkable=True,
                                         tip="Single Image Viewer (Alt+9)", icon_name="view_single")
        self.act_compare2 = self._act("&2-Image Compare", lambda: self._set_view_mode("compare2"),
                                      checkable=True, tip="2-Image Side-by-Side Compare", icon_name="view_compare2")
        self.act_compare4 = self._act("&4-Image Compare", lambda: self._set_view_mode("compare4"),
                                      checkable=True, tip="4-Image Quad Compare", icon_name="view_compare4")
        grp = QActionGroup(self)
        for _a in (self.act_view_grid, self.act_view_list, self.act_view_viewer,
                   self.act_compare2, self.act_compare4):
            grp.addAction(_a)

        self.act_filmstrip = self._act("Film&strip", self._toggle_filmstrip, "F", checkable=True, checked=True,
                                       tip="Show / Hide Filmstrip (F)", icon_name="filmstrip")
        self.act_film_h = self._act("Filmstrip: &Horizontal (bottom)",
                                    lambda: self._set_filmstrip_vertical(False), checkable=True, checked=True,
                                    tip="Horizontal Filmstrip (Bottom)", icon_name="filmstrip_h")
        self.act_film_v = self._act("Filmstrip: &Vertical (right)",
                                    lambda: self._set_filmstrip_vertical(True), checkable=True,
                                    tip="Vertical Filmstrip (Right)", icon_name="filmstrip_v")
        fgrp = QActionGroup(self)
        fgrp.setExclusive(True)
        fgrp.addAction(self.act_film_h)
        fgrp.addAction(self.act_film_v)

        self.act_stack_pairs = self._act("Stack RAW + JPEG &Pairs", self._toggle_stack_pairs, checkable=True,
                                         tip="Stack RAW + JPEG pairs", icon_name="stack_pairs")
        self.act_group_bursts = self._act("Group &Burst Sequences", self._toggle_group_bursts, checkable=True,
                                          tip="Group consecutive burst shots", icon_name="burst_stack")
        self.act_show_grid = self._act("Show &Grid", self._toggle_overlay_grid, "G", checkable=True,
                                       tip="Rule-of-Thirds Grid Overlay (G)", icon_name="overlay_grid")
        self.act_show_focus = self._act("Show &Focus Point", self._toggle_focus_box, "K", checkable=True,
                                        tip="Show AF focus point (K)", icon_name="focus_point")
        self.act_lost_highlights = self._act("Show &Highlights", self._toggle_lost_highlights,
                                             "H", checkable=True,
                                             tip="Show Lost Highlights Overlay (H)", icon_name="clip_highlights")
        self.act_lost_shadows = self._act("Show &Shadows", self._toggle_lost_shadows,
                                          "S", checkable=True,
                                          tip="Show Lost Shadows Overlay (S)", icon_name="clip_shadows")

        self.act_fit = self._act("&Fit to Screen", lambda: self.viewer.fit_to_screen(), "Ctrl+0",
                                 tip="Fit to Screen (Ctrl+0)", icon_name="zoom_fit")
        self.act_fit_short = self._act("Fit &Short Edge (Fill)", lambda: self.viewer.fit_short_edge(), "Ctrl+2",
                                       tip="Fit Short Edge / Fill (Ctrl+2)", icon_name="zoom_fill")
        self.act_zoom_100 = self._act("&100%", self._zoom_to_100, "Ctrl+1",
                                      tip="Actual Pixels 100% / 1:1 Native (Ctrl+1)", icon_name="zoom_100")
        self.act_zoom_in = self._act("Zoom &In", lambda: self.viewer.zoom_in(), "Ctrl+=",
                                     tip="Zoom In (Ctrl+=)", icon_name="zoom_in")
        self.act_zoom_out = self._act("Zoom &Out", lambda: self.viewer.zoom_out(), "Ctrl+-",
                                      tip="Zoom Out (Ctrl+-)", icon_name="zoom_out")
        self.act_prev = self._act("&Previous Item", lambda: self._step_selection(-1), "Left")
        self.act_next = self._act("&Next Item", lambda: self._step_selection(1), "Right")
        self.act_slideshow = self._act("S&lideshow", self._toggle_slideshow, icon_name="slideshow")
        self.act_slideshow_opts = self._act("Slideshow &Options…", self._open_slideshow_options)
        self.act_fullscreen = self._act("&Full Screen", self._toggle_fullscreen, "F11", checkable=True)
        self.act_thumbs_larger = self._act("Thumbnail Size: Larger", lambda: self._change_thumb_size(32))
        self.act_thumbs_smaller = self._act("Thumbnail Size: Smaller", lambda: self._change_thumb_size(-32))

        self.act_about = self._act(f"&About {APP_NAME}", lambda: AboutDialog(self).exec())
        self.act_shortcuts = self._act("&Controls / Shortcuts…", self._show_shortcuts,
                                        tip="Remap keyboard shortcuts and review controls")
        self.act_view_log = self._act("View &Diagnostic Log…", self._show_diagnostic_log,
                                      tip="Inspect local offline diagnostic log")
        self.act_gamut_warning = self._act("Out-of-&Gamut Warning", self._toggle_gamut_warning,
                                           "Shift+G", checkable=True,
                                           tip="Highlight out-of-gamut pixels for soft-proof target (Shift+G)")

        self.rating_actions = []
        for n in range(6):
            a = self._act(f"{n} ★" if n else "0 (no rating)", lambda _=False, n=n: self._set_rating(n), str(n))
            self.rating_actions.append(a)
        self.label_actions = []
        for i, name in enumerate(SC.LABEL_DISPLAY):
            sc = f"Shift+{i}" if 0 <= i <= 9 else None
            a = self._act(name if i else "No Label", lambda _=False, i=i: self._set_label(i), sc)
            self.label_actions.append(a)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        self.model = ThumbListModel(self)
        self.thumb_view = ThumbListView(self)
        self.thumb_view.setModel(self.model)

        # Attach file-management keyboard shortcuts scoped to thumb_view so QLineEdits keep Ctrl+C/V/X/Del
        for act, seq in (
            (self.act_cut_files, "Ctrl+X"),
            (self.act_copy_files, "Ctrl+C"),
            (self.act_paste_files, "Ctrl+V"),
            (self.act_rename, "F2"),
            (self.act_delete_files, "Delete"),
        ):
            act.setShortcut(QKeySequence(seq))
            act.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            self.thumb_view.addAction(act)

        self.viewer = ImageViewer(self)
        self.filmstrip = _FilmstripListWidget()
        self.filmstrip.setObjectName("filmstrip")
        self.filmstrip.setViewMode(QListWidget.IconMode)
        self.filmstrip.setFlow(QListWidget.LeftToRight)
        self.filmstrip.setWrapping(False)
        self.filmstrip.setFixedHeight(96)
        self.filmstrip.setIconSize(QSize(82, 56))
        self.filmstrip.setResizeMode(QListWidget.Adjust)
        self.filmstrip.setMovement(QListWidget.Static)
        self.filmstrip.setSpacing(4)
        self._style_filmstrip(vertical=False)

        # Sleek Darkframe crop toolbar with aspect ratio selector right on the bar
        self.crop_bar = QWidget()
        self.crop_bar.setObjectName("cropBar")
        self.crop_bar.setAttribute(Qt.WA_StyledBackground, True)
        cl = QHBoxLayout(self.crop_bar)
        cl.setContentsMargins(10, 5, 10, 5)
        cl.setSpacing(6)
        c_ic = QLabel()
        c_ic.setPixmap(make_icon("crop", 16, current_theme()["accent"]).pixmap(16, 16))
        self._crop_bar_icon = c_ic
        cl.addWidget(c_ic)
        c_lbl = QLabel("Crop:")
        c_lbl.setObjectName("sectionTitle")
        cl.addWidget(c_lbl)

        self.crop_bar_aspect = QComboBox()
        self.crop_bar_aspect.setMinimumWidth(128)
        for label, _val in A.CROP_ASPECTS:
            self.crop_bar_aspect.addItem(label, label)
        self.crop_bar_aspect.currentIndexChanged.connect(self._on_crop_bar_aspect)
        cl.addWidget(self.crop_bar_aspect)

        b_cswap = QToolButton()
        b_cswap.setObjectName("headerBtn")
        b_cswap.setProperty("_icon_name", "swap_hv")
        b_cswap.setProperty("_icon_size", 14)
        b_cswap.setIcon(make_icon("swap_hv", 14))
        b_cswap.setFixedSize(24, 24)
        b_cswap.setToolTip("Swap portrait / landscape aspect")
        b_cswap.clicked.connect(lambda: self.panel._swap_aspect())
        cl.addWidget(b_cswap)

        self.crop_hint = QLabel("Drag corners or edges to crop · Double-click or Enter to apply")
        self.crop_hint.setObjectName("dimLabel")
        cl.addWidget(self.crop_hint, 1)

        b_creset = QPushButton("Reset")
        b_creset.clicked.connect(lambda: self.panel._reset_crop())
        cl.addWidget(b_creset)
        b_proceed = QPushButton("Proceed")
        b_proceed.setDefault(True)
        b_proceed.clicked.connect(self._on_crop_committed)
        b_cancel = QPushButton("Cancel")
        b_cancel.clicked.connect(self._on_crop_cancelled)
        cl.addWidget(b_proceed)
        cl.addWidget(b_cancel)
        self.crop_bar.setVisible(False)

        viewer_page = QWidget()
        self._viewer_row = QHBoxLayout(viewer_page)
        self._viewer_row.setContentsMargins(0, 0, 0, 0)
        self._viewer_row.setSpacing(0)
        self._viewer_col_w = QWidget()
        self._viewer_col = QVBoxLayout(self._viewer_col_w)
        self._viewer_col.setContentsMargins(0, 0, 0, 0)
        self._viewer_col.setSpacing(0)
        self._viewer_col.addWidget(self.viewer, 1)
        self._viewer_col.addWidget(self.crop_bar)
        self._viewer_col.addWidget(self.filmstrip)
        self._viewer_row.addWidget(self._viewer_col_w, 1)

        # ---- grid/list page: interactive filter bar + thumbnail view
        self.filter_bar = self._build_filter_bar()
        grid_page = QWidget()
        gl = QVBoxLayout(grid_page)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setSpacing(0)
        gl.addWidget(self.filter_bar)
        gl.addWidget(self.thumb_view, 1)

        self.stack = QStackedWidget()
        self.stack.addWidget(grid_page)
        self.stack.addWidget(viewer_page)
        self.compare = CompareView(self)
        self.stack.addWidget(self.compare)

        # ---- Central container: stack + slim Darkframe bottom utility / rating-label strip
        central = QWidget()
        cen_l = QVBoxLayout(central)
        cen_l.setContentsMargins(0, 0, 0, 0)
        cen_l.setSpacing(0)
        cen_l.addWidget(self.stack, 1)
        self.utility_bar = self._build_utility_bar()
        cen_l.addWidget(self.utility_bar)
        self.setCentralWidget(central)

        # ---- Right dock: Navigator + Histogram + Tabs (Edit / Auto-Edit / Info / Versions)
        self.panel = EditPanel(self)
        self.navigator = NavigatorWidget()
        self.nav_holder = QWidget()
        nl = QVBoxLayout(self.nav_holder)
        nl.setContentsMargins(6, 5, 6, 3)
        nl.setSpacing(3)
        nav_hdr = QHBoxLayout()
        nav_hdr.setContentsMargins(0, 0, 0, 0)
        nav_lbl = QLabel("Navigator")
        nav_lbl.setObjectName("sectionTitle")
        nav_hdr.addWidget(nav_lbl)
        nav_hdr.addStretch(1)
        nl.addLayout(nav_hdr)
        nl.addWidget(self.navigator)
        self.nav_holder.setVisible(False)

        self.histogram = HistogramWidget()
        hist_holder = QWidget()
        self.hist_holder = hist_holder
        hl = QVBoxLayout(hist_holder)
        hl.setContentsMargins(6, 5, 6, 4)
        hl.setSpacing(4)
        self.hist_mode = QComboBox()
        self.hist_mode.setFixedWidth(92)
        self.hist_mode.addItem("RGB", "rgb")
        self.hist_mode.addItem("R/G/B", "split")
        self.hist_mode.addItem("Brightness", "luma")
        self.hist_mode.currentIndexChanged.connect(lambda _i: self.histogram.set_mode(self.hist_mode.currentData()))

        top_row = QWidget()
        tr = QHBoxLayout(top_row)
        tr.setContentsMargins(0, 0, 0, 0)
        tr.setSpacing(5)
        self.hist_title = QLabel("Histogram")
        self.hist_title.setObjectName("sectionTitle")
        tr.addWidget(self.hist_title)
        tr.addStretch(1)
        self._nav_toggle_btn = QToolButton()
        self._nav_toggle_btn.setObjectName("headerBtn")
        self._nav_toggle_btn.setProperty("_icon_name", "navigator")
        self._nav_toggle_btn.setProperty("_icon_size", 14)
        self._nav_toggle_btn.setIcon(make_icon("navigator", 14))
        self._nav_toggle_btn.setFixedSize(22, 22)
        self._nav_toggle_btn.setCheckable(True)
        self._nav_toggle_btn.setToolTip("Show / Hide Navigator mini-map")
        tr.addWidget(self._nav_toggle_btn)
        tr.addWidget(self.hist_mode)
        hl.addWidget(top_row)
        hl.addWidget(self.histogram)

        self.auto_panel = AutoEditPanel(self)
        self.auto_panel.aiDenoiseChanged.connect(self._on_auto_ai_changed)
        try:
            _ai_en = _cfg_bool(self.settings.value("auto_edit_ai_denoise", False), False)
            _ai_mid = str(self.settings.value("auto_edit_ai_model", "nafnet") or "nafnet")
            self.auto_panel.set_ai_denoise(_ai_en, _ai_mid)
        except Exception:
            self.auto_panel.set_ai_denoise(False, "nafnet")
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.panel, "Edit")
        self.tabs.addTab(self.auto_panel, "Auto-Edit")
        self.tabs.addTab(self._build_info_tab(), "Info")
        self.tabs.addTab(self._build_versions_tab(), "Versions")

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self.nav_holder)
        rl.addWidget(hist_holder)
        rl.addWidget(self.tabs, 1)

        right_dock = QDockWidget("Adjustments / Info", self)
        right_dock.setObjectName("rightDock")
        right_dock.setWidget(right)
        right_dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        right_dock.setMinimumWidth(390)
        self.addDockWidget(Qt.RightDockWidgetArea, right_dock)
        self.right_dock = right_dock

        self.browser = BrowserPanel(self.catalog, self)
        left_dock = QDockWidget("Browser", self)
        left_dock.setObjectName("leftDock")
        left_dock.setWidget(self.browser)
        left_dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        left_dock.setMinimumWidth(210)
        self.addDockWidget(Qt.LeftDockWidgetArea, left_dock)
        self.left_dock = left_dock

        # ---- Status bar (clean, zero empty border pipes)
        sb = self.statusBar()
        self.status_msg = QLabel("Ready")
        self.status_msg.setStyleSheet(f"padding-left: 4px; color: {current_theme()['text_muted']};")
        sb.addWidget(self.status_msg, 1)
        self.status_gpu = QLabel("")
        self.status_gpu.setObjectName("statusPill")
        self.status_gpu.setVisible(False)
        self.status_gpu.setToolTip("Develop engine backend (NVIDIA CUDA via CuPy / AMD-Intel-Apple via PyTorch / CPU fallback)")
        sb.addPermanentWidget(self.status_gpu)
        self.status_progress = QProgressBar()
        self.status_progress.setFixedSize(130, 14)
        self.status_progress.setTextVisible(True)
        self.status_progress.setVisible(False)
        sb.addPermanentWidget(self.status_progress)
        self.status_cancel_btn = QToolButton()
        self.status_cancel_btn.setObjectName("headerBtn")
        self.status_cancel_btn.setText("✕")
        self.status_cancel_btn.setFixedSize(18, 16)
        self.status_cancel_btn.setToolTip("Cancel background task")
        self.status_cancel_btn.setVisible(False)
        self.status_cancel_btn.clicked.connect(self._cancel_status_task)
        sb.addPermanentWidget(self.status_cancel_btn)
        self.status_pixel = QLabel("")
        self.status_pixel.setObjectName("statusMono")
        self.status_pixel.setVisible(False)
        sb.addPermanentWidget(self.status_pixel)
        self.status_size = QLabel("")
        self.status_size.setObjectName("statusPill")
        self.status_size.setVisible(False)
        sb.addPermanentWidget(self.status_size)
        self.status_zoom = QLabel("")
        self.status_zoom.setObjectName("statusPill")
        self.status_zoom.setVisible(False)
        sb.addPermanentWidget(self.status_zoom)
        self.status_saved = QLabel("")
        self.status_saved.setObjectName("statusPill")
        self.status_saved.setVisible(False)
        sb.addPermanentWidget(self.status_saved)

    def _build_utility_bar(self) -> QWidget:
        """Slim 30px Darkframe bottom utility strip: quick overlays, stars, labels, voice memo, thumb slider."""
        bar = QWidget()
        bar.setObjectName("utilityBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setFixedHeight(30)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 2, 8, 2)
        lay.setSpacing(4)

        def icon_btn(act: QAction, sz: int = 15) -> QToolButton:
            b = QToolButton()
            b.setObjectName("headerBtn")
            b.setDefaultAction(act)
            b.setIconSize(QSize(sz, sz))
            b.setFixedSize(24, 22)
            return b

        lay.addWidget(icon_btn(self.act_stack_pairs))
        lay.addWidget(icon_btn(self.act_group_bursts))
        lay.addSpacing(4)
        lay.addWidget(icon_btn(self.act_show_focus))
        lay.addWidget(icon_btn(self.act_show_grid))
        lay.addWidget(icon_btn(self.act_lost_highlights))
        lay.addWidget(icon_btn(self.act_lost_shadows))
        lay.addSpacing(4)

        self.btn_voice_memo = icon_btn(self.act_voice_memo)
        lay.addWidget(self.btn_voice_memo)

        lay.addStretch(1)

        # Quick-Apply Rating Stars + Color Label Swatches + Protect Key
        self.quick_star_bar = StarRatingBar(mode="apply")
        self.quick_star_bar.ratingChanged.connect(lambda v: self._set_rating(int(v or 0)))
        lay.addWidget(self.quick_star_bar)

        sep1 = QLabel("|")
        sep1.setObjectName("dimLabel")
        lay.addWidget(sep1)

        self.quick_label_bar = ColorLabelBar(mode="apply")
        self.quick_label_bar.labelChanged.connect(lambda v: self._set_label(int(v or 0)))
        lay.addWidget(self.quick_label_bar)

        sep2 = QLabel("|")
        sep2.setObjectName("dimLabel")
        lay.addWidget(sep2)

        lay.addWidget(icon_btn(self.act_protect))

        lay.addStretch(1)

        # Right contextual zone: Grid thumbnail size slider OR Viewer quick zoom pills
        self._util_thumb_box = QWidget()
        ut = QHBoxLayout(self._util_thumb_box)
        ut.setContentsMargins(0, 0, 0, 0)
        ut.setSpacing(5)
        sm_ic = QLabel()
        sm_ic.setProperty("_glyph_name", "view_grid")
        sm_ic.setProperty("_glyph_size", 12)
        sm_ic.setPixmap(make_icon("view_grid", 12).pixmap(12, 12))
        ut.addWidget(sm_ic)
        self.thumb_slider = ProSlider(Qt.Horizontal)
        self.thumb_slider.setRange(96, 320)
        self.thumb_slider.setSingleStep(16)
        self.thumb_slider.setValue(160)
        self.thumb_slider.setFixedWidth(94)
        self.thumb_slider.setToolTip("Adjust thumbnail size (96–320 px)")
        self.thumb_slider.valueChanged.connect(self._on_thumb_slider)
        ut.addWidget(self.thumb_slider)
        lg_ic = QLabel()
        lg_ic.setProperty("_glyph_name", "view_single")
        lg_ic.setProperty("_glyph_size", 14)
        lg_ic.setPixmap(make_icon("view_single", 14).pixmap(14, 14))
        ut.addWidget(lg_ic)
        lay.addWidget(self._util_thumb_box)

        self._util_zoom_box = QWidget()
        uz = QHBoxLayout(self._util_zoom_box)
        uz.setContentsMargins(0, 0, 0, 0)
        uz.setSpacing(3)
        b_fit = QToolButton()
        b_fit.setObjectName("headerBtn")
        b_fit.setText("Fit")
        b_fit.setFixedHeight(22)
        b_fit.clicked.connect(lambda: self.viewer.fit_to_screen())
        b_100 = QToolButton()
        b_100.setObjectName("headerBtn")
        b_100.setText("100%")
        b_100.setFixedHeight(22)
        b_100.clicked.connect(lambda: self.viewer.set_zoom(1.0))
        uz.addWidget(b_fit)
        uz.addWidget(b_100)
        self._util_zoom_box.setVisible(False)
        lay.addWidget(self._util_zoom_box)

        return bar

    def _on_thumb_slider(self, val: int):
        # Snap to 16px steps to avoid rebuilding thumb cache every single pixel
        snapped = int(round(val / 16.0) * 16)
        if snapped != self.thumb_size:
            self._apply_thumb_size(snapped)

    def _build_info_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        info_w = QWidget()
        il = QVBoxLayout(info_w)
        il.setContentsMargins(6, 6, 6, 8)
        il.setSpacing(6)

        # Shooting Summary Strip
        self.shooting_strip = QLabel("No image selected")
        self.shooting_strip.setObjectName("shootingStrip")
        self.shooting_strip.setAlignment(Qt.AlignCenter)
        il.addWidget(self.shooting_strip)

        # Card 1: Camera & File Information
        sec_cam = CollapsibleSection("Camera & File Information", checkable=False, expanded=True,
                                     icon_name="sec_pc")
        self.info_label = QLabel("No image selected")
        self.info_label.setWordWrap(True)
        self.info_label.setTextFormat(Qt.RichText)
        self.info_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.info_label.setStyleSheet("padding: 2px;")
        sec_cam.add_row(self.info_label)
        il.addWidget(sec_cam)
        self._info_sections = [sec_cam]

        # Card 2: XMP / IPTC Metadata
        sec_iptc = CollapsibleSection("XMP / IPTC Metadata", checkable=False, expanded=True,
                                      icon_name="pencil")
        self._info_sections.append(sec_iptc)
        ip_pr_w = QWidget()
        ip_pr = QHBoxLayout(ip_pr_w)
        ip_pr.setContentsMargins(0, 0, 0, 2)
        ip_pr.setSpacing(4)
        self.iptc_preset_combo = QComboBox()
        ip_pr.addWidget(self.iptc_preset_combo, 1)
        b_ip_apply = QPushButton("Apply")
        b_ip_apply.clicked.connect(self._apply_iptc_preset)
        b_ip_save = QToolButton()
        b_ip_save.setObjectName("headerBtn")
        b_ip_save.setProperty("_icon_name", "plus")
        b_ip_save.setProperty("_icon_size", 13)
        b_ip_save.setIcon(make_icon("plus", 13))
        b_ip_save.setFixedSize(24, 23)
        b_ip_save.setToolTip("Save current IPTC fields as preset…")
        b_ip_save.clicked.connect(self._save_iptc_preset)
        b_ip_del = QToolButton()
        b_ip_del.setObjectName("headerBtn")
        b_ip_del.setProperty("_icon_name", "trash")
        b_ip_del.setProperty("_icon_size", 13)
        b_ip_del.setIcon(make_icon("trash", 13))
        b_ip_del.setFixedSize(24, 23)
        b_ip_del.setToolTip("Delete selected IPTC preset")
        b_ip_del.clicked.connect(self._delete_iptc_preset)
        ip_pr.addWidget(b_ip_apply)
        ip_pr.addWidget(b_ip_save)
        ip_pr.addWidget(b_ip_del)
        sec_iptc.add_row(ip_pr_w)

        form_w = QWidget()
        form = QFormLayout(form_w)
        form.setContentsMargins(0, 2, 0, 2)
        form.setSpacing(4)
        self.iptc_edits: dict[str, QLineEdit | QPlainTextEdit] = {}
        for key, label in (("title", "Title"), ("headline", "Headline"), ("keywords", "Keywords"),
                           ("creator", "Creator"), ("copyright", "Copyright"), ("credit", "Credit"),
                           ("city", "City"), ("state", "State"), ("country", "Country")):
            ed = QLineEdit()
            if key == "keywords":
                ed.setPlaceholderText("comma-separated tags")
            form.addRow(label + ":", ed)
            self.iptc_edits[key] = ed
        desc = QPlainTextEdit()
        desc.setMaximumHeight(60)
        form.addRow("Caption:", desc)
        self.iptc_edits["description"] = desc
        sec_iptc.add_row(form_w)

        ip_btn_w = QWidget()
        ip_btns = QHBoxLayout(ip_btn_w)
        ip_btns.setContentsMargins(0, 2, 0, 0)
        ip_btns.setSpacing(4)
        b_save_iptc = QPushButton("Save Metadata")
        b_save_iptc.clicked.connect(lambda: self._save_iptc(apply_all=False))
        b_batch_iptc = QPushButton("Apply to Selected")
        b_batch_iptc.clicked.connect(lambda: self._save_iptc(apply_all=True))
        ip_btns.addWidget(b_save_iptc)
        ip_btns.addWidget(b_batch_iptc)
        sec_iptc.add_row(ip_btn_w)
        il.addWidget(sec_iptc)

        # Card 3: GPS Location + Offline GPX Track Log button
        sec_gps = CollapsibleSection("GPS Location", checkable=False, expanded=True,
                                     icon_name="gpx_pin")
        self._info_sections.append(sec_gps)
        gf_w = QWidget()
        gf = QFormLayout(gf_w)
        gf.setContentsMargins(0, 2, 0, 2)
        gf.setSpacing(4)
        self.gps_lat_edit = QLineEdit()
        self.gps_lat_edit.setPlaceholderText("e.g. 35.6762")
        self.gps_lon_edit = QLineEdit()
        self.gps_lon_edit.setPlaceholderText("e.g. 139.6503")
        self.gps_alt_edit = QLineEdit()
        self.gps_alt_edit.setPlaceholderText("metres (optional)")
        gf.addRow("Latitude:", self.gps_lat_edit)
        gf.addRow("Longitude:", self.gps_lon_edit)
        gf.addRow("Altitude:", self.gps_alt_edit)
        sec_gps.add_row(gf_w)

        gb_w = QWidget()
        gb = QHBoxLayout(gb_w)
        gb.setContentsMargins(0, 2, 0, 0)
        gb.setSpacing(4)
        b_gsave = QPushButton("Set GPS")
        b_gsave.clicked.connect(self._save_gps)
        b_gcopy = QPushButton("Copy")
        b_gcopy.clicked.connect(self._copy_gps)
        b_gpaste = QPushButton("Paste")
        b_gpaste.clicked.connect(self._paste_gps)
        b_gclr = QPushButton("Clear")
        b_gclr.clicked.connect(self._clear_gps)
        for b in (b_gsave, b_gcopy, b_gpaste, b_gclr):
            gb.addWidget(b)
        sec_gps.add_row(gb_w)

        b_gpx = QPushButton("Import GPX Track Log…")
        b_gpx.setIcon(make_icon("gpx_pin", 14))
        b_gpx.clicked.connect(self._gpx_geotag_dialog)
        sec_gps.add_row(b_gpx)
        il.addWidget(sec_gps)

        il.addStretch(1)
        scroll.setWidget(info_w)
        self._refresh_iptc_presets()
        return scroll

    def _build_filter_bar(self) -> QWidget:
        """Interactive Darkframe Filter Strip: format, clickable stars, clickable color dots, protect, search."""
        bar = QWidget()
        bar.setObjectName("filterBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setFixedHeight(34)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(6)

        f_ic = QLabel()
        f_ic.setProperty("_glyph_name", "filter_funnel")
        f_ic.setProperty("_glyph_size", 14)
        f_ic.setPixmap(make_icon("filter_funnel", 14).pixmap(14, 14))
        lay.addWidget(f_ic)

        self.f_type = QComboBox()
        self.f_type.setFixedWidth(126)
        for val, text in (("all", "All Formats"), ("image", "Still Pictures"), ("raw", "NEF/NRW & RAW"),
                          ("jpeg", "JPEG"), ("heif", "HEIF / HIF"), ("webp", "WebP"),
                          ("avif", "AVIF"), ("tiff", "TIFF"), ("png", "PNG")):
            self.f_type.addItem(text, val)
        lay.addWidget(self.f_type)

        # Keep f_rating / f_label / f_protect combos intact for test_ui.py compatibility,
        # synced bidirectionally with the interactive Darkframe visual widgets!
        self.f_rating = QComboBox(bar)
        self.f_rating.addItem("Any Rating", None)
        for n in range(1, 6):
            self.f_rating.addItem("★" * n + " and up", n)
        self.f_rating.addItem("Unrated", 0)
        self.f_rating.setVisible(False)

        self.f_label = QComboBox(bar)
        self.f_label.addItem("Any Label", None)
        for i in range(1, 10):
            self.f_label.addItem(SC.LABEL_DISPLAY[i], i)
        self.f_label.setVisible(False)

        self.f_protect = QComboBox(bar)
        self.f_protect.addItem("Any Protection", None)
        self.f_protect.addItem("Protected", True)
        self.f_protect.addItem("Unprotected", False)
        self.f_protect.setVisible(False)

        self.f_star_bar = StarRatingBar(mode="filter")
        self.f_star_bar.ratingChanged.connect(self._on_filter_star_clicked)
        lay.addWidget(self.f_star_bar)

        self.f_label_bar = ColorLabelBar(mode="filter")
        self.f_label_bar.labelChanged.connect(self._on_filter_label_clicked)
        lay.addWidget(self.f_label_bar)

        self.f_protect_btn = QToolButton()
        self.f_protect_btn.setObjectName("headerBtn")
        self.f_protect_btn.setProperty("_icon_name", "protect_key")
        self.f_protect_btn.setProperty("_icon_size", 15)
        self.f_protect_btn.setIcon(make_icon("protect_key", 15))
        self.f_protect_btn.setCheckable(True)
        self.f_protect_btn.setFixedSize(24, 24)
        self.f_protect_btn.setToolTip("Filter: Protected images only")
        self.f_protect_btn.toggled.connect(self._on_filter_protect_toggled)
        lay.addWidget(self.f_protect_btn)

        self.f_text = QLineEdit()
        self.f_text.setPlaceholderText("Search filename, camera, lens, IPTC…")
        self.f_text.setClearButtonEnabled(True)
        self.f_text.setMinimumWidth(140)
        lay.addWidget(self.f_text, 1)

        self.f_save_smart = QToolButton()
        self.f_save_smart.setObjectName("headerBtn")
        self.f_save_smart.setProperty("_icon_name", "smartlist_filter")
        self.f_save_smart.setProperty("_icon_size", 15)
        self.f_save_smart.setIcon(make_icon("smartlist_filter", 15))
        self.f_save_smart.setFixedSize(24, 24)
        self.f_save_smart.setToolTip("Save current filter as a Smart List…")
        self.f_save_smart.clicked.connect(self._save_smartlist)
        lay.addWidget(self.f_save_smart)

        self.f_clear = QPushButton("Clear")
        self.f_clear.setFixedHeight(24)
        self.f_clear.setToolTip("Clear all active filters")
        lay.addWidget(self.f_clear)

        # Quick Sort selector right on the thumbnail bar (synced with View -> Sort Thumbnails By)
        self.f_sort_combo = QComboBox()
        self.f_sort_combo.setFixedWidth(116)
        self.f_sort_combo.setToolTip("Sort thumbnails by")
        for key in SORT_KEYS:
            self.f_sort_combo.addItem(key, key)
        self.f_sort_combo.currentIndexChanged.connect(self._on_filter_sort_changed)
        lay.addWidget(self.f_sort_combo)

        self.f_sort_dir_btn = QToolButton()
        self.f_sort_dir_btn.setObjectName("headerBtn")
        self.f_sort_dir_btn.setFixedSize(22, 24)
        self.f_sort_dir_btn.setText("↑")
        self.f_sort_dir_btn.setToolTip("Toggle ascending / descending sort order")
        self.f_sort_dir_btn.clicked.connect(lambda: self._set_sort(self._sort_key, not self._sort_desc))
        lay.addWidget(self.f_sort_dir_btn)

        self.f_count = QLabel("")
        self.f_count.setObjectName("dimLabel")
        lay.addWidget(self.f_count)

        self.f_type.currentIndexChanged.connect(lambda _i: self._filter_from_ui())
        self.f_rating.currentIndexChanged.connect(lambda _i: self._filter_from_ui())
        self.f_label.currentIndexChanged.connect(lambda _i: self._filter_from_ui())
        self.f_protect.currentIndexChanged.connect(lambda _i: self._filter_from_ui())
        self.f_text.textChanged.connect(lambda _t: self._filter_from_ui())
        self.f_clear.clicked.connect(self._clear_filter_ui)
        return bar

    def _on_filter_star_clicked(self, val):
        idx = self.f_rating.findData(val)
        if idx >= 0:
            self.f_rating.setCurrentIndex(idx)

    def _on_filter_label_clicked(self, val):
        idx = self.f_label.findData(val)
        if idx >= 0:
            self.f_label.setCurrentIndex(idx)

    def _on_filter_protect_toggled(self, checked: bool):
        idx = self.f_protect.findData(True if checked else None)
        if idx >= 0:
            self.f_protect.setCurrentIndex(idx)

    def _on_filter_sort_changed(self, _idx: int):
        key = self.f_sort_combo.currentData()
        if key and key != self._sort_key:
            self._set_sort(key, self._sort_desc)

    def _sync_sort_ui(self):
        if hasattr(self, "f_sort_combo"):
            idx = self.f_sort_combo.findData(self._sort_key)
            if idx >= 0 and self.f_sort_combo.currentIndex() != idx:
                self.f_sort_combo.blockSignals(True)
                self.f_sort_combo.setCurrentIndex(idx)
                self.f_sort_combo.blockSignals(False)
        if hasattr(self, "f_sort_dir_btn"):
            self.f_sort_dir_btn.setText("↓" if self._sort_desc else "↑")
            self.f_sort_dir_btn.setToolTip(
                f"Sort order: {'Descending' if self._sort_desc else 'Ascending'} (click to toggle)"
            )

    def _read_filter_dict(self) -> dict:
        return {
            "type": self.f_type.currentData(),
            "rating": self.f_rating.currentData(),
            "label": self.f_label.currentData(),
            "protect": self.f_protect.currentData(),
            "text": self.f_text.text().strip() or "",
        }

    def _update_filter_widgets(self, f: dict):
        self._filter = f
        self.f_star_bar.set_rating(f["rating"])
        self.f_label_bar.set_label(f["label"])
        self.f_protect_btn.blockSignals(True)
        self.f_protect_btn.setChecked(f["protect"] is True)
        self.f_protect_btn.blockSignals(False)
        active = (f["type"] != "all" or f["rating"] is not None or f["label"] is not None
                  or f["protect"] is not None or bool(f["text"]))
        ac = current_theme()["accent"]
        self.f_clear.setStyleSheet(
            f"border-color: {ac}; color: {ac};" if active else ""
        )
        total = len(self.model._all)
        shown = self.model.rowCount()
        self.f_count.setText(f"{shown} / {total}" if active else f"{total} images")

    def _update_filter_count(self):
        self._update_filter_widgets(getattr(self, "_filter", self._read_filter_dict()))

    def _filter_from_ui(self):
        f = self._read_filter_dict()
        self.model.set_filter(**f)
        self._update_filter_widgets(f)
        self.model.prefetch(36)
        self.thumb_view.refresh_layout()
        self._sync_filmstrip()

    def _clear_filter_ui(self):
        for combo in (self.f_type, self.f_rating, self.f_label, self.f_protect):
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self.f_text.blockSignals(True)
        self.f_text.clear()
        self.f_text.blockSignals(False)
        self._filter_from_ui()

    def _save_smartlist(self):
        if not hasattr(self.catalog, "save_smartlist"):
            return
        name, ok = QInputDialog.getText(self, "Save Smart List", "Smart List name:")
        if not ok or not name.strip():
            return
        try:
            self.catalog.save_smartlist(name.strip(), dict(self._filter))
            self.browser.refresh_smartlists()
            self.status_msg.setText(f"Saved Smart List '{name.strip()}'")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Save Smart List", str(e))

    def _apply_smartlist(self, flt: dict, name: str):
        for combo, key in ((self.f_type, "type"), (self.f_rating, "rating"),
                           (self.f_label, "label"), (self.f_protect, "protect")):
            combo.blockSignals(True)
            idx = combo.findData(flt.get(key))
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)
        self.f_text.blockSignals(True)
        self.f_text.setText(str(flt.get("text") or ""))
        self.f_text.blockSignals(False)
        self._filter_from_ui()
        self._set_view_mode("grid")
        self.status_msg.setText(f"Smart List '{name}' applied")

    def _build_versions_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 8)
        lay.setSpacing(6)

        hdr1 = _make_header_bar("Session Undo History", "revert_all", [])
        lay.addWidget(hdr1)
        self.versions_list = QListWidget()
        self.versions_list.itemDoubleClicked.connect(lambda _it: self._restore_version())
        lay.addWidget(self.versions_list, 1)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 4)
        rl.setSpacing(4)
        b_go = QPushButton("Restore Selected")
        b_go.clicked.connect(self._restore_version)
        rl.addWidget(b_go)
        b_clear = QPushButton("Clear History")
        b_clear.clicked.connect(self._clear_versions)
        rl.addWidget(b_clear)
        lay.addWidget(row)

        hdr2 = _make_header_bar("Saved Named Snapshots (XMP)", "save", [])
        lay.addWidget(hdr2)
        self.snapshots_list = QListWidget()
        self.snapshots_list.itemDoubleClicked.connect(lambda _it: self._restore_snapshot())
        lay.addWidget(self.snapshots_list, 1)
        srow = QWidget()
        sl = QHBoxLayout(srow)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(4)
        b_snap = QPushButton("Save Snapshot…")
        b_snap.clicked.connect(self._save_snapshot)
        b_srest = QPushButton("Restore")
        b_srest.clicked.connect(self._restore_snapshot)
        b_sdel = QPushButton("Delete")
        b_sdel.clicked.connect(self._delete_snapshot)
        sl.addWidget(b_snap)
        sl.addWidget(b_srest)
        sl.addWidget(b_sdel)
        lay.addWidget(srow)
        self._versions: list[dict] = []
        return w

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction(self.act_open_folder)
        m.addSeparator()
        m.addAction(self.act_save)
        m.addAction(self.act_save_as)
        m.addAction(self.act_export)
        m.addAction(self.act_print)
        m.addAction(self.act_export_info)
        m.addSeparator()
        m.addAction(self.act_move_to)
        m.addAction(self.act_copy_to)
        m.addAction(self.act_rename)
        m.addAction(self.act_batch_rename)
        m.addAction(self.act_delete_files)
        m.addAction(self.act_reveal_explorer)
        m.addSeparator()
        m.addAction(self.act_save_adjustments)
        m.addAction(self.act_load_adjustments)
        m.addSeparator()
        m.addAction(self.act_refresh)
        m.addSeparator()
        m.addAction(self.act_exit)

        m = mb.addMenu("&Edit")
        m.addAction(self.act_undo)
        m.addAction(self.act_redo)
        m.addSeparator()
        m.addAction(self.act_cut_files)
        m.addAction(self.act_copy_files)
        m.addAction(self.act_paste_files)
        m.addSeparator()
        m.addAction(self.act_copy_adj)
        m.addAction(self.act_copy_mod_adj)
        m.addAction(self.act_paste_adj)
        m.addAction(self.act_paste_sel_adj)
        m.addSeparator()
        sel_m = m.addMenu("&Select")
        sel_m.addAction(self.act_select_all)
        sel_m.addSeparator()
        sel_m.addAction(self.act_sel_raw)
        sel_m.addAction(self.act_sel_jpeg)
        sel_m.addSeparator()
        sel_m.addAction(self.act_sel_rated)
        sel_m.addAction(self.act_sel_unrated)
        sel_m.addAction(self.act_sel_protected)
        sel_m.addSeparator()
        sel_m.addAction(self.act_sel_invert)
        m.addSeparator()
        m.addAction(self.act_prefs)

        m = mb.addMenu("&Image")
        m.addAction(self.act_rot_cw)
        m.addAction(self.act_rot_ccw)
        m.addAction(self.act_rot_180)
        m.addAction(self.act_flip_h)
        m.addAction(self.act_flip_v)
        m.addSeparator()
        rm = m.addMenu("&Rate")
        for a in self.rating_actions:
            rm.addAction(a)
        lm = m.addMenu("Choose &Label")
        for a in self.label_actions:
            lm.addAction(a)
        m.addSeparator()
        m.addAction(self.act_protect)
        m.addAction(self.act_voice_memo)
        m.addSeparator()
        m.addAction(self.act_merge_stack)
        m.addAction(self.act_gpx_geotag)
        m.addSeparator()
        m.addAction(self.act_revert_orig)
        m.addAction(self.act_revert_saved)

        m = mb.addMenu("&Adjust")
        for a in (self.act_tool_crop, self.act_tool_straighten, self.act_tool_retouch,
                  self.act_tool_cp, self.act_tool_gray):
            m.addAction(a)

        m = mb.addMenu("&View")
        m.addAction(self.act_view_grid)
        m.addAction(self.act_view_list)
        m.addAction(self.act_view_viewer)
        m.addSeparator()
        m.addAction(self.act_compare2)
        m.addAction(self.act_compare4)
        m.addSeparator()
        sm = m.addMenu("Sort Thumbnails &By")
        self.sort_actions = {}
        sgrp = QActionGroup(self)
        sgrp.setExclusive(True)
        for key in SORT_KEYS:
            a = self._act(key, lambda _=False, k=key: self._set_sort(k, self._sort_desc), checkable=True)
            sgrp.addAction(a)
            sm.addAction(a)
            self.sort_actions[key] = a
        sm.addSeparator()
        self.sort_asc_act = self._act("&Ascending", lambda: self._set_sort(self._sort_key, False), checkable=True)
        self.sort_desc_act = self._act("&Descending", lambda: self._set_sort(self._sort_key, True), checkable=True)
        agrp = QActionGroup(self)
        agrp.setExclusive(True)
        agrp.addAction(self.sort_asc_act)
        agrp.addAction(self.sort_desc_act)
        sm.addAction(self.sort_asc_act)
        sm.addAction(self.sort_desc_act)
        if self._sort_key in self.sort_actions:
            self.sort_actions[self._sort_key].setChecked(True)
        (self.sort_desc_act if self._sort_desc else self.sort_asc_act).setChecked(True)

        m.addAction(self.act_filmstrip)
        m.addAction(self.act_film_h)
        m.addAction(self.act_film_v)
        m.addAction(self.act_stack_pairs)
        m.addAction(self.act_group_bursts)
        m.addSeparator()
        m.addAction(self.act_before_after)
        m.addAction(self.act_before_after_sbs)
        m.addAction(self.act_show_original)
        m.addAction(self.act_show_grid)
        m.addAction(self.act_show_focus)
        m.addAction(self.act_lost_highlights)
        m.addAction(self.act_lost_shadows)
        sp_menu = m.addMenu("Soft &Proofing")
        self._soft_proof_group = QActionGroup(self)
        self._soft_proof_group.setExclusive(True)
        self._soft_proof_actions: dict[str, QAction] = {}
        for sp_key, sp_lbl in icc.SOFT_PROOF_SPACES:
            a = self._act(sp_lbl, lambda _=False, k=sp_key: self._set_soft_proof(k),
                          checkable=True, checked=(sp_key == "off"))
            self._soft_proof_group.addAction(a)
            sp_menu.addAction(a)
            self._soft_proof_actions[sp_key] = a
        sp_menu.addSeparator()
        sp_menu.addAction(self.act_gamut_warning)
        m.addAction(self.act_gamut_warning)
        m.addSeparator()
        m.addAction(self.act_fit)
        m.addAction(self.act_fit_short)
        m.addAction(self.act_zoom_100)
        m.addAction(self.act_zoom_in)
        m.addAction(self.act_zoom_out)
        m.addAction(self.act_prev)
        m.addAction(self.act_next)
        m.addSeparator()
        m.addAction(self.act_thumbs_larger)
        m.addAction(self.act_thumbs_smaller)
        m.addSeparator()
        m.addAction(self.act_slideshow)
        m.addAction(self.act_slideshow_opts)
        m.addAction(self.act_fullscreen)

        m = mb.addMenu("&Options")
        m.addAction(self.act_gpu_on)
        m.addAction(self.act_gpu_off)
        m.addSeparator()
        m.addAction(self.act_prefs)
        m.addAction(self.act_shortcuts)

        m = mb.addMenu("&Window")
        self.act_show_browser = self._act("Show &Browser Palette", lambda c: self._toggle_dock(self.left_dock, c),
                                          checkable=True, checked=True)
        self.act_show_right = self._act("Show &Adjustments/Info Palette", lambda c: self._toggle_dock(self.right_dock, c),
                                        checkable=True, checked=True)
        m.addAction(self.act_show_browser)
        m.addAction(self.act_show_right)
        self.left_dock.visibilityChanged.connect(lambda _v: self._sync_dock_actions())
        self.right_dock.visibilityChanged.connect(lambda _v: self._sync_dock_actions())
        self.left_dock.visibilityChanged.connect(lambda _v: self._mark_layout_dirty())
        self.right_dock.visibilityChanged.connect(lambda _v: self._mark_layout_dirty())
        self.act_show_nav = self._act("Show &Navigator", self._set_navigator_visible,
                                      checkable=True, checked=False)
        m.addAction(self.act_show_nav)
        self.act_show_hist = self._act("Show &Histogram", lambda c: self._set_hist_visible(bool(c)),
                                       checkable=True, checked=True)
        m.addAction(self.act_show_hist)
        self.act_show_toolbar = self._act("Show &Toolbar", lambda c: self._set_toolbar_visible(bool(c)),
                                          checkable=True, checked=True)
        m.addAction(self.act_show_toolbar)
        self.act_show_utility = self._act("Show &Utility Bar", lambda c: self._set_utility_visible(bool(c)),
                                          checkable=True, checked=True)
        m.addAction(self.act_show_utility)
        m.addSeparator()

        self.layouts_menu = m.addMenu("Workspace &Layouts")
        self._layout_actions: dict[str, QAction] = {}
        self._rebuild_layout_menu()

        self.themes_menu = mb.addMenu("&Themes")
        self._theme_action_group = QActionGroup(self)
        self._theme_action_group.setExclusive(True)
        self._theme_actions: dict[str, QAction] = {}
        self._rebuild_themes_menu()

        m = mb.addMenu("&Help")
        m.addAction(self.act_shortcuts)
        m.addAction(self.act_view_log)
        m.addSeparator()
        m.addAction(self.act_about)

    # ------------------------------------------------------------------
    # Multi-Theme & Custom Theme Management
    # ------------------------------------------------------------------
    def _rebuild_themes_menu(self):
        self.themes_menu.clear()
        for a in list(self._theme_action_group.actions()):
            self._theme_action_group.removeAction(a)
        self._theme_actions.clear()
        active_id = current_theme_id()
        added_custom_sep = False
        for tid, name, is_custom in list_themes():
            if is_custom and not added_custom_sep:
                self.themes_menu.addSeparator()
                added_custom_sep = True
            act = QAction(name, self)
            sw = theme_swatch_icon(tid, 14)
            if not sw.isNull():
                act.setIcon(sw)
            act.setCheckable(True)
            act.setChecked(tid == active_id)
            act.triggered.connect(lambda _=False, t_id=tid: self._apply_theme(t_id, persist=True))
            self._theme_action_group.addAction(act)
            self.themes_menu.addAction(act)
            self._theme_actions[tid] = act
        self.themes_menu.addSeparator()
        self.act_next_theme = self._act("Ne&xt Theme", self._cycle_theme, "Ctrl+Alt+T",
                                        icon_name="theme_palette",
                                        tip="Switch to the next theme (Ctrl+Alt+T)")
        ov_theme = self._shortcut_overrides.get("act_next_theme")
        if ov_theme is not None:
            self.act_next_theme.setShortcuts([QKeySequence(s) for s in ov_theme if str(s).strip()])
        self.themes_menu.addAction(self.act_next_theme)
        self.themes_menu.addAction(self._act("&Customize / Create Theme…", self._open_custom_theme_dialog,
                                             icon_name="theme_palette",
                                             tip="Create or edit custom color themes with live preview"))

    def _style_filmstrip(self, vertical: bool = False):
        t = current_theme()
        border_side = "border-left" if vertical else "border-top"
        item_w = 92 if vertical else 94
        self.filmstrip.setStyleSheet(
            f"QListWidget {{ background: {t['filmstrip_bg']}; {border_side}: 1px solid {t['border_hairline']}; padding: 3px; }}"
            f"QListWidget::item {{ width: {item_w}px; height: 78px; border-radius: 3px; "
            f"border: 1px solid {t['border_subtle']}; background: {t['bg_card']}; "
            f"color: {t['text_secondary']}; font-size: 10px; padding: 2px; }}"
            f"QListWidget::item:selected {{ background: {t['bg_selected']}; "
            f"border: 1.5px solid {t['accent']}; color: {t['sel_text']}; }}"
        )

    def _refresh_all_theme_widgets(self):
        # Re-tint every QAction, QToolButton, and glyph QLabel cleanly for light/dark themes
        for act in self.findChildren(QAction):
            iname = act.property("_icon_name")
            if iname:
                act.setIcon(make_icon(str(iname), 18))
        for btn in self.findChildren(QToolButton):
            iname = btn.property("_icon_name")
            if iname:
                sz = int(btn.property("_icon_size") or 16)
                btn.setIcon(make_icon(str(iname), sz))
        for lbl in self.findChildren(QLabel):
            gname = lbl.property("_glyph_name")
            if gname:
                sz = int(lbl.property("_glyph_size") or 14)
                lbl.setPixmap(make_icon(str(gname), sz).pixmap(sz, sz))
        self._style_filmstrip(vertical=self._film_vertical)
        t = current_theme()
        self.status_msg.setStyleSheet(f"padding-left: 4px; color: {t['text_muted']};")
        if hasattr(self, "_crop_bar_icon"):
            self._crop_bar_icon.setPixmap(make_icon("crop", 16, t["accent"]).pixmap(16, 16))
        if hasattr(self, "f_clear") and hasattr(self, "_filter"):
            self._update_filter_widgets(self._filter)
        self._update_versions_list()
        self.panel.refresh_theme()
        self.auto_panel.refresh_theme()
        self.model.refresh_theme()
        self.thumb_view.refresh_theme()
        self.compare.refresh_theme()
        for _refresh in ("refresh_favorites", "refresh_albums", "refresh_smartlists"):
            try:
                getattr(self.browser, _refresh)()
            except Exception:
                pass
        for sec in getattr(self, "_info_sections", []):
            sec.refresh_theme()
        if self.current_meta:
            self.info_label.setText(fmt_meta(self.current_meta))
        elif self.current_record is not None:
            self.info_label.setText(fmt_meta(rec_meta(self.current_record)))
        for w in (self.viewer, self.histogram, self.navigator,
                  self.f_star_bar, self.f_label_bar,
                  self.quick_star_bar, self.quick_label_bar,
                  self.thumb_slider):
            w.update()
        self.update()

    def _apply_theme(self, theme_id: str, persist: bool = True):
        t = apply_studio_theme(QApplication.instance(), force=True, theme_id=theme_id)
        if persist:
            self.settings.setValue("ui_theme", theme_id)
        if theme_id in self._theme_actions:
            self._theme_actions[theme_id].setChecked(True)
        self._refresh_all_theme_widgets()
        self.status_msg.setText(f"Theme: {t.get('name', theme_id)}")

    def _preview_theme_live(self, seed_or_id):
        if isinstance(seed_or_id, dict):
            apply_studio_theme(QApplication.instance(), force=True, custom_seed=seed_or_id)
        else:
            apply_studio_theme(QApplication.instance(), force=True, theme_id=str(seed_or_id))
        self._refresh_all_theme_widgets()

    def _cycle_theme(self):
        ids = [tid for tid, _name, _is_custom in list_themes()]
        if not ids:
            return
        cur = current_theme_id()
        idx = ids.index(cur) if cur in ids else -1
        self._apply_theme(ids[(idx + 1) % len(ids)], persist=True)

    def _open_custom_theme_dialog(self):
        dlg = CustomThemeDialog(self, current_theme_id(), preview_cb=self._preview_theme_live)
        try:
            res = dlg.exec()
            saved_theme_id = dlg.saved_theme_id
            deleted_theme_ids = list(dlg.deleted_theme_ids)
            orig_theme_id = dlg._orig_theme_id
        finally:
            dlg.deleteLater()
        if res == CustomThemeDialog.Accepted and saved_theme_id:
            self._rebuild_themes_menu()
            self._apply_theme(saved_theme_id, persist=True)
        else:
            if deleted_theme_ids:
                self._rebuild_themes_menu()
            self._apply_theme(orig_theme_id, persist=False)

    def _set_navigator_visible(self, visible: bool, mark_dirty: bool = True):
        on = bool(visible)
        self.nav_holder.setVisible(on)
        self.act_show_nav.blockSignals(True)
        self.act_show_nav.setChecked(on)
        self.act_show_nav.blockSignals(False)
        self._nav_toggle_btn.blockSignals(True)
        self._nav_toggle_btn.setChecked(on)
        self._nav_toggle_btn.blockSignals(False)
        if mark_dirty:
            self._mark_layout_dirty()

    def _set_hist_visible(self, visible: bool, mark_dirty: bool = True):
        on = bool(visible)
        self.hist_holder.setVisible(on)
        act = getattr(self, "act_show_hist", None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(on)
            act.blockSignals(False)
        if mark_dirty:
            self._mark_layout_dirty()

    def _set_toolbar_visible(self, visible: bool, mark_dirty: bool = True):
        on = bool(visible)
        self.toolbar.setVisible(on)
        act = getattr(self, "act_show_toolbar", None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(on)
            act.blockSignals(False)
        if mark_dirty:
            self._mark_layout_dirty()

    def _set_utility_visible(self, visible: bool, mark_dirty: bool = True):
        on = bool(visible)
        self.utility_bar.setVisible(on)
        act = getattr(self, "act_show_utility", None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(on)
            act.blockSignals(False)
        if mark_dirty:
            self._mark_layout_dirty()

    def _toggle_dock(self, dock, checked):
        dock.setVisible(bool(checked))
        self._sync_dock_actions()
        self._mark_layout_dirty()

    def _sync_dock_actions(self):
        for dock, name in ((getattr(self, "left_dock", None), "act_show_browser"),
                           (getattr(self, "right_dock", None), "act_show_right")):
            act = getattr(self, name, None)
            if dock is None or act is None:
                continue
            act.blockSignals(True)
            act.setChecked(not dock.isHidden())
            act.blockSignals(False)

    # ------------------------------------------------------------------
    # Workspace layouts: built-in presets + persistent custom presets
    # ------------------------------------------------------------------
    def _read_custom_layouts(self) -> dict[str, dict]:
        raw = self.settings.value("workspace/layouts", "")
        if not raw:
            return {}
        try:
            data = json.loads(str(raw))
            if isinstance(data, dict):
                return {str(k): v for k, v in data.items()
                        if isinstance(k, str) and k.strip() and isinstance(v, dict)}
        except Exception:
            pass
        return {}

    def _persist_custom_layouts(self) -> None:
        self.settings.setValue("workspace/layouts",
                               json.dumps(self._custom_layouts, separators=(",", ":"), sort_keys=True))

    def _rebuild_layout_menu(self):
        if not hasattr(self, "layouts_menu"):
            return
        self.layouts_menu.clear()
        self._layout_actions = {}
        active = self._active_layout_id
        for lid, spec in BUILTIN_LAYOUTS.items():
            key = f"builtin:{lid}"
            act = self._act(spec["name"], lambda _=False, l=lid: self._apply_builtin_layout(l),
                            spec.get("shortcut"), checkable=True, checked=(active == key))
            act.setToolTip(spec.get("description", spec["name"]))
            ov_layout = self._shortcut_overrides.get(f"layout:{key}")
            if ov_layout is not None:
                act.setShortcuts([QKeySequence(s) for s in ov_layout if str(s).strip()])
            self.layouts_menu.addAction(act)
            self._layout_actions[key] = act
        if self._custom_layouts:
            self.layouts_menu.addSeparator()
            for name in sorted(self._custom_layouts.keys()):
                key = f"custom:{name}"
                act = self._act(f"{name}", lambda _=False, n=name: self._apply_custom_layout(n),
                                checkable=True, checked=(active == key))
                act.setToolTip(f"Custom workspace layout: {name}")
                self.layouts_menu.addAction(act)
                self._layout_actions[key] = act
        self.layouts_menu.addSeparator()
        self.act_save_layout = self._act("&Save Current Layout as Preset…", self._save_layout_prompt,
                                         icon_name="save")
        self.layouts_menu.addAction(self.act_save_layout)
        self.act_delete_layout = self._act("&Delete Current Layout Preset", self._delete_current_layout_prompt)
        self.layouts_menu.addAction(self.act_delete_layout)
        self.act_default_layout = self._act("&Reset Layout to Default",
                                            lambda: self._apply_builtin_layout("develop"))
        self.layouts_menu.addAction(self.act_default_layout)
        self._sync_layout_checks()

    def _sync_layout_checks(self):
        for key, act in getattr(self, "_layout_actions", {}).items():
            act.blockSignals(True)
            act.setChecked(key == getattr(self, "_active_layout_id", ""))
            act.blockSignals(False)
        act_del = getattr(self, "act_delete_layout", None)
        if act_del is not None:
            active = getattr(self, "_active_layout_id", "")
            act_del.setEnabled(active.startswith("custom:") and active.split(":", 1)[1] in self._custom_layouts)

    def _mark_layout_dirty(self):
        if getattr(self, "_applying_layout", False) or not getattr(self, "_workspace_ready", False):
            return
        if self._active_layout_id not in ("", "custom"):
            self._active_layout_id = "custom"
            try:
                self.settings.setValue("workspace/active_layout", "custom")
            except Exception:
                pass
            self._sync_layout_checks()

    def _current_view_mode(self) -> str:
        if self.stack.currentIndex() == 2:
            return "compare4" if self.act_compare4.isChecked() else "compare2"
        if self.stack.currentIndex() == 1:
            return "viewer"
        return "list" if self.act_view_list.isChecked() else "grid"

    def _capture_layout_state(self) -> dict:
        return {
            "version": 1,
            "window": bytes(self.saveGeometry().toBase64().data()).decode("ascii"),
            "state": bytes(self.saveState(1).toBase64().data()).decode("ascii"),
            "view_mode": self._current_view_mode(),
            "left": not self.left_dock.isHidden(),
            "right": not self.right_dock.isHidden(),
            "toolbar": not self.toolbar.isHidden(),
            "utility": not self.utility_bar.isHidden(),
            "histogram": not self.hist_holder.isHidden(),
            "navigator": not self.nav_holder.isHidden(),
            "filmstrip": bool(self.act_filmstrip.isChecked()),
            "filmstrip_vertical": bool(self._film_vertical),
            "thumb_size": int(self.thumb_size),
            "right_tab": int(self.tabs.currentIndex()),
        }

    def _apply_layout_spec(self, spec: dict) -> None:
        prev_guard = self._applying_layout
        self._applying_layout = True
        try:
            for dock, area in ((self.left_dock, Qt.LeftDockWidgetArea),
                               (self.right_dock, Qt.RightDockWidgetArea)):
                try:
                    if dock.isFloating():
                        dock.setFloating(False)
                    if self.dockWidgetArea(dock) != area:
                        self.addDockWidget(area, dock)
                except Exception:
                    pass
            left_on = bool(spec.get("left", True))
            right_on = bool(spec.get("right", True))
            self._toggle_dock(self.left_dock, left_on)
            self._toggle_dock(self.right_dock, right_on)
            self._sync_dock_actions()
            docks, widths = [], []
            if left_on:
                docks.append(self.left_dock)
                widths.append(_cfg_int(spec.get("left_width", 260), 260, 100, 2000))
            if right_on:
                docks.append(self.right_dock)
                widths.append(_cfg_int(spec.get("right_width", 400), 400, 100, 2000))
            if docks:
                try:
                    self.resizeDocks(docks, widths, Qt.Horizontal)
                except Exception:
                    pass
            self._set_toolbar_visible(bool(spec.get("toolbar", True)), mark_dirty=False)
            self._set_utility_visible(bool(spec.get("utility", True)), mark_dirty=False)
            self._set_hist_visible(bool(spec.get("histogram", True)), mark_dirty=False)
            self._set_navigator_visible(bool(spec.get("navigator", False)), mark_dirty=False)
            vm = spec.get("view_mode")
            if vm:
                self._set_view_mode(str(vm))
            self._apply_filmstrip_orientation(bool(spec.get("filmstrip_vertical", False)))
            fs = bool(spec.get("filmstrip", True))
            self.act_filmstrip.blockSignals(True)
            self.act_filmstrip.setChecked(fs)
            self.act_filmstrip.blockSignals(False)
            self.filmstrip.setVisible(fs)
            tab = _cfg_int(spec.get("right_tab", 0), 0)
            if 0 <= tab < self.tabs.count():
                self.tabs.setCurrentIndex(tab)
            if spec.get("thumb_size"):
                self._apply_thumb_size(_cfg_int(spec["thumb_size"], self.thumb_size, 96, 320))
        finally:
            self._applying_layout = prev_guard

    def _apply_saved_layout_state(self, state: dict) -> bool:
        if not isinstance(state, dict):
            return False
        prev_guard = self._applying_layout
        self._applying_layout = True
        try:
            win_b64 = state.get("window")
            if win_b64:
                try:
                    self.restoreGeometry(QByteArray.fromBase64(str(win_b64).encode("ascii")))
                except Exception:
                    pass
            st_b64 = state.get("state")
            if st_b64:
                try:
                    self.restoreState(QByteArray.fromBase64(str(st_b64).encode("ascii")), 1)
                except Exception:
                    pass
            self._sync_dock_actions()
        finally:
            self._applying_layout = prev_guard
        self._apply_layout_spec(state)
        return True

    def _apply_builtin_layout(self, layout_id: str, persist: bool = True, status: bool = True) -> bool:
        spec = BUILTIN_LAYOUTS.get(str(layout_id))
        if not spec:
            return False
        self._apply_layout_spec(spec)
        self._active_layout_id = f"builtin:{layout_id}"
        if persist:
            try:
                self.settings.setValue("workspace/active_layout", self._active_layout_id)
            except Exception:
                pass
        self._sync_layout_checks()
        if status:
            self.status_msg.setText(f"Layout: {spec['name']}")
        return True

    def _apply_custom_layout(self, name: str, persist: bool = True, status: bool = True) -> bool:
        nm = str(name or "").strip()
        state = self._custom_layouts.get(nm)
        if not state:
            return False
        self._apply_saved_layout_state(state)
        self._active_layout_id = f"custom:{nm}"
        if persist:
            try:
                self.settings.setValue("workspace/active_layout", self._active_layout_id)
            except Exception:
                pass
        self._sync_layout_checks()
        if status:
            self.status_msg.setText(f"Layout: {nm} (custom)")
        return True

    def _save_custom_layout(self, name: str) -> str:
        nm = str(name or "").strip()
        if not nm:
            return ""
        self._custom_layouts[nm] = self._capture_layout_state()
        self._persist_custom_layouts()
        self._active_layout_id = f"custom:{nm}"
        try:
            self.settings.setValue("workspace/active_layout", self._active_layout_id)
        except Exception:
            pass
        self._rebuild_layout_menu()
        self.status_msg.setText(f"Saved workspace layout preset: {nm}")
        return nm

    def _delete_custom_layout(self, name: str) -> bool:
        nm = str(name or "").strip()
        if nm not in self._custom_layouts:
            return False
        self._custom_layouts.pop(nm, None)
        self._persist_custom_layouts()
        if self._active_layout_id == f"custom:{nm}":
            self._apply_builtin_layout("develop")
        self._rebuild_layout_menu()
        return True

    def _save_layout_prompt(self):
        name, ok = QInputDialog.getText(self, "Save Workspace Layout", "Layout preset name:")
        if not ok or not name.strip():
            return
        nm = name.strip()
        if nm in self._custom_layouts:
            ans = QMessageBox.question(self, "Save Workspace Layout",
                                       f"Replace existing layout preset '{nm}'?")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._save_custom_layout(nm)

    def _delete_current_layout_prompt(self):
        active = self._active_layout_id
        if not active.startswith("custom:") or active.split(":", 1)[1] not in self._custom_layouts:
            return
        nm = active.split(":", 1)[1]
        ans = QMessageBox.question(self, "Delete Workspace Layout",
                                   f"Delete custom layout preset '{nm}'?")
        if ans == QMessageBox.StandardButton.Yes:
            self._delete_custom_layout(nm)

    def _restore_workspace(self):
        prev_guard = self._applying_layout
        self._applying_layout = True
        try:
            geom = self.settings.value("workspace/window_geometry", "")
            if geom:
                try:
                    self.restoreGeometry(QByteArray.fromBase64(str(geom).encode("ascii")))
                except Exception:
                    pass
        finally:
            self._applying_layout = prev_guard
        applied = False
        active = self._active_layout_id
        if active.startswith("builtin:"):
            applied = self._apply_builtin_layout(active.split(":", 1)[1], persist=False, status=False)
        elif active.startswith("custom:"):
            applied = self._apply_custom_layout(active.split(":", 1)[1], persist=False, status=False)
        if not applied:
            last = self.settings.value("workspace/last_state", "")
            if last:
                try:
                    st = json.loads(str(last))
                    if isinstance(st, dict):
                        self._apply_saved_layout_state(st)
                except Exception:
                    pass
        self._workspace_ready = True
        self._sync_layout_checks()

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setObjectName("mainToolbar")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonIconOnly)
        tb.setIconSize(QSize(18, 18))
        self.addToolBar(tb)
        self.toolbar = tb

        # 1. Open Folder
        tb.addAction(self.act_open_folder)
        tb.addSeparator()

        # 2. View Modes (Darkframe segmented row)
        tb.addAction(self.act_view_grid)
        tb.addAction(self.act_view_list)
        tb.addAction(self.act_view_viewer)
        tb.addAction(self.act_compare2)
        tb.addAction(self.act_compare4)
        tb.addSeparator()
        tb.addAction(self.act_filmstrip)
        tb.addAction(self.act_film_h)
        tb.addAction(self.act_film_v)
        tb.addSeparator()

        # 3. Zoom
        tb.addAction(self.act_fit)
        tb.addAction(self.act_fit_short)
        tb.addAction(self.act_zoom_100)
        self.zoom_combo = QComboBox()
        self.zoom_combo.setFixedWidth(72)
        for label, val in (("Fit", "fit"), ("Fill", "short"), ("13%", 0.13), ("25%", 0.25),
                           ("50%", 0.5), ("100%", 1.0), ("200%", 2.0), ("300%", 3.0), ("400%", 4.0)):
            self.zoom_combo.addItem(label, val)
        self.zoom_combo.activated.connect(self._on_zoom_preset)
        tb.addWidget(self.zoom_combo)
        tb.addAction(self.act_zoom_out)
        tb.addAction(self.act_zoom_in)
        tb.addSeparator()

        # 4. Viewer Overlays
        tb.addAction(self.act_before_after)
        tb.addAction(self.act_show_grid)
        tb.addAction(self.act_show_focus)
        tb.addAction(self.act_lost_highlights)
        tb.addAction(self.act_lost_shadows)
        tb.addSeparator()

        # 5. Transform
        tb.addAction(self.act_rot_ccw)
        tb.addAction(self.act_rot_cw)
        tb.addSeparator()

        # 6. Quick Edit Tools
        tb.addAction(self.act_tool_crop)
        tb.addAction(self.act_tool_straighten)
        tb.addAction(self.act_tool_retouch)
        tb.addAction(self.act_tool_cp)
        tb.addAction(self.act_tool_gray)

        # Right-aligned spacer + Print + Export CTA pill
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        tb.addAction(self.act_print)

        export_btn = QToolButton()
        export_btn.setObjectName("exportCta")
        export_btn.setDefaultAction(self.act_export)
        export_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        export_btn.setIconSize(QSize(16, 16))
        export_btn.setText("Export")
        tb.addWidget(export_btn)

    def _on_zoom_preset(self, _idx: int):
        v = self.zoom_combo.currentData()
        if v == "fit":
            self.viewer.fit_to_screen()
        elif v == "short":
            self.viewer.fit_short_edge()
        elif isinstance(v, (int, float)):
            self.viewer.set_zoom(float(v))

    def _connect_ui(self):
        self.thumb_view.selectionModel().selectionChanged.connect(self._on_selection_changed)
        self.thumb_view.doubleClicked.connect(lambda _i: self._set_view_mode("viewer"))
        self.thumb_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.thumb_view.customContextMenuRequested.connect(self._show_thumb_context_menu)
        self.model.modelReset.connect(self._sync_filmstrip)
        self.model.dataChanged.connect(self._on_model_data_changed)
        self.browser.folderSelected.connect(self.open_folder)
        self.browser.albumSelected.connect(self.open_album)
        self.browser.albumDeleted.connect(self._on_album_deleted)
        self.browser.smartlistSelected.connect(self._apply_smartlist)
        self.browser.saveSmartlistRequested.connect(self._save_smartlist)
        self.browser.filesDroppedOnAlbum.connect(self._on_files_dropped_on_album)
        self.browser.filesDroppedOnFolder.connect(self._on_files_dropped_on_folder)
        self.panel.adjustmentsChanged.connect(self._on_adjustments_changed)
        self.panel.toolRequested.connect(self._on_tool_requested)
        self.panel.rotateRequested.connect(self._rotate)
        self.panel.flipRequested.connect(self._toggle_flip)
        self.panel.dustRefRequested.connect(self._choose_dust_ref)
        self.panel.cropAspectChanged.connect(self._on_crop_aspect_changed)
        self.panel.autoContrastRequested.connect(self._on_auto_contrast)
        self.panel.cpMaskToggled.connect(self._on_cp_mask_toggled)
        self.panel.cpSelectionChanged.connect(self._on_cp_selection_changed)
        self.panel.presetApplied.connect(self._apply_new_adjustments)
        self.panel.copyModifiedRequested.connect(self._copy_modified_adjustments)
        self.panel.revertAllRequested.connect(self._revert_to_original)
        self.panel.cropResetRequested.connect(self._on_crop_reset)
        self.auto_panel.autoEditAnalyzeRequested.connect(
            lambda mode, st, straight: self._run_auto_edit(mode, st, straight, apply_changes=False)
        )
        self.auto_panel.autoEditApplyRequested.connect(
            lambda mode, st, straight: self._run_auto_edit(mode, st, straight, apply_changes=True)
        )
        self.auto_panel.autoEditBatchRequested.connect(self._run_batch_auto_edit)
        self.auto_panel.autoEditUndoRequested.connect(self._undo_auto_edit)
        self._load_auto_edit_undo()

        self._nav_toggle_btn.toggled.connect(self._set_navigator_visible)
        self.histogram.shadowClipClicked.connect(lambda: self.act_lost_shadows.trigger())
        self.histogram.highlightClipClicked.connect(lambda: self.act_lost_highlights.trigger())

        v = self.viewer
        v.imageClicked.connect(self._on_viewer_clicked)
        v.strokeAdded.connect(self._on_viewer_stroke_added)
        v.pointMoved.connect(self._on_point_moved)
        v.pointRemoved.connect(self._on_point_removed)
        v.cropChanged.connect(self._on_crop_changed)
        v.cropCommitted.connect(self._on_crop_committed)
        v.cropCancelled.connect(self._on_crop_cancelled)
        v.zoomChanged.connect(self._on_zoom_changed)
        v.viewportChanged.connect(self.navigator.set_viewport)
        v.straightenAngleComputed.connect(self._on_straighten_angle)
        v.pixelHovered.connect(self._on_pixel_hovered)
        v.brushScaleRequested.connect(self._on_brush_scale_requested)
        self.navigator.panRequested.connect(self.viewer.center_on)
        self.filmstrip.currentRowChanged.connect(self._on_filmstrip_selected)
        self.filmstrip.wheelAdvanceRequested.connect(self._on_filmstrip_wheel_advance)
        self.filmstrip.horizontalScrollBar().valueChanged.connect(self._prefetch_visible_filmstrip)
        self.filmstrip.verticalScrollBar().valueChanged.connect(self._prefetch_visible_filmstrip)
        self.compare.activated.connect(self._on_compare_activated)
        self.compare.modeRequested.connect(lambda n: self._set_view_mode("compare4" if n == 4 else "compare2"))
        self.compare.activePathChanged.connect(self._on_compare_active_changed)
        self.compare.paneFileDropped.connect(self._on_compare_pane_dropped)
        self.compareRendered.connect(self._on_compare_rendered)

    def _on_cp_selection_changed(self, idx: int):
        self.viewer.set_active_point_index(idx)
        self._update_cp_mask()

    def _on_crop_bar_aspect(self, idx: int):
        if self._loading:
            return
        label = self.crop_bar_aspect.itemData(idx)
        pidx = self.panel._aspect_combo.findData(label)
        if pidx >= 0 and self.panel._aspect_combo.currentIndex() != pidx:
            self.panel._aspect_combo.setCurrentIndex(pidx)

    # ------------------------------------------------------------------
    # Folder / library
    # ------------------------------------------------------------------
    def _choose_folder(self):
        start = self.current_record.folder if self.current_record else os.path.expanduser("~")
        d = QFileDialog.getExistingDirectory(self, "Open Folder", start)
        if d:
            self.open_folder(d)

    def _build_record(self, p: str, cached: FileRecord | None = None) -> FileRecord | None:
        if cached is None:
            cached = self.catalog.get(p)
        rec, changed = build_file_record(p, cached)
        if rec is not None and changed:
            self.catalog.upsert_file(rec)
        return rec

    # -- Non-blocking status-bar progress helpers -------------------------
    def _begin_status_task(self, label: str, maximum: int, cancel_cb=None):
        self._status_task_seq = getattr(self, "_status_task_seq", 0) + 1
        token = self._status_task_seq
        self._active_status_task = token
        self._active_cancel_cb = cancel_cb
        self.status_progress.setRange(0, max(1, int(maximum)))
        self.status_progress.setValue(0)
        self.status_progress.setFormat("%v / %m")
        self.status_progress.setVisible(True)
        self.status_cancel_btn.setVisible(cancel_cb is not None)
        if label:
            self.status_msg.setText(label)
        return token

    def _update_status_task(self, value: int, maximum: int | None = None, label: str | None = None,
                            token: int | None = None):
        active = getattr(self, "_active_status_task", None)
        if active is None:
            return
        if token is not None and token != active:
            return
        if maximum is not None:
            self.status_progress.setMaximum(max(1, int(maximum)))
        self.status_progress.setValue(int(value))
        if label:
            self.status_msg.setText(label)

    def _end_status_task(self, token: int | None = None):
        if token is not None and getattr(self, "_active_status_task", None) != token:
            return
        self._active_status_task = None
        self._active_cancel_cb = None
        self.status_progress.setVisible(False)
        self.status_cancel_btn.setVisible(False)

    def _cancel_status_task(self):
        cb = self._active_cancel_cb
        if cb is not None:
            try:
                cb()
            except Exception:
                pass
            self.status_msg.setText("Cancelling…")

    # -- Native Drag & Drop (Window, Browser Albums, Browser Folders) -----
    def dragEnterEvent(self, event):
        paths = _extract_dropped_paths(event.mimeData())
        valid = [p for p in paths if os.path.isdir(p) or (os.path.isfile(p) and os.path.splitext(p)[1].lower() in IMAGE_EXTS)]
        if valid:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = _extract_dropped_paths(event.mimeData())
        dirs = [p for p in paths if os.path.isdir(p)]
        imgs = [p for p in paths if os.path.isfile(p) and os.path.splitext(p)[1].lower() in IMAGE_EXTS]
        if dirs:
            event.acceptProposedAction()
            self.open_folder(dirs[0])
            return
        if imgs:
            event.acceptProposedAction()
            folder = os.path.dirname(os.path.abspath(imgs[0]))
            cur = getattr(self, "current_folder", None)
            if not cur or os.path.normcase(os.path.abspath(cur)) != os.path.normcase(folder):
                self._pending_open_file = imgs[0]
                self.open_folder(folder)
            else:
                self._select_path(imgs[0])
            return
        event.ignore()

    def _on_files_dropped_on_album(self, album_id: int, paths: list[str]):
        clean = [p for p in paths if os.path.isfile(p) and os.path.splitext(p)[1].lower() in IMAGE_EXTS]
        if not clean:
            return
        n = self.catalog.add_to_album(int(album_id), clean)
        self.browser.refresh_albums()
        self.status_msg.setText(f"Added {n} image(s) to album")

    def _on_files_dropped_on_folder(self, dest_dir: str, paths: list[str], is_copy: bool):
        clean = [p for p in paths if os.path.isfile(p) and os.path.splitext(p)[1].lower() in IMAGE_EXTS]
        if not clean or not os.path.isdir(dest_dir):
            return
        dest_abs = os.path.normcase(os.path.abspath(dest_dir))
        if not is_copy:
            clean = [p for p in clean if os.path.normcase(os.path.dirname(os.path.abspath(p))) != dest_abs]
            if not clean:
                return
        from ..model import fileops
        try:
            if is_copy:
                res = fileops.copy_files(clean, dest_dir)
                verb = "Copied"
            else:
                res = fileops.move_files(clean, dest_dir)
                self.catalog.rename_paths(dict(res))
                self.browser.refresh_albums()
                verb = "Moved"
            self._refresh_folder()
            self.status_msg.setText(f"{verb} {len(res)} file(s) to {os.path.basename(dest_dir)}")
        except Exception as e:  # noqa: BLE001
            _LOG.warning("Drag-drop file op failed: %s", e)
            QMessageBox.warning(self, "Drop Files", str(e))

    def _cancel_folder_scan(self):
        self._scan_serial += 1
        if self._scan_worker is not None:
            self._scan_worker.cancel()
            self._scan_worker.wait(2000)
            _sw = self._scan_worker
            if _sw.isRunning():
                # Still blocked (e.g. sidecar lock): keep the reference so
                # closeEvent can defer instead of destroying a live QThread.
                self._scan_worker = _sw
            else:
                self._scan_worker = None
                try:
                    _sw.deleteLater()
                except Exception:
                    pass
            self._end_status_task(getattr(self, "_scan_task_token", None))
            self._scan_task_token = None

    def open_folder(self, path: str, *, async_threshold: int = 48):
        if not path or not os.path.isdir(path) or self._opening_folder:
            return
        self._opening_folder = True
        try:
            self._cancel_folder_scan()
            self._stop_voice_memo()
            self._flush_history()
            self._save_if_dirty()
            self._current_album_id = None
            self._current_album_name = ""
            self.current_folder = path
            self.catalog.add_folder(path)
            self.browser.set_current_folder(path)
            self.settings.setValue("last_folder", path)
            self.browser.set_root(path)
            self.status_msg.setText(f"Scanning {path}…")
            try:
                entries = [
                    e.path for e in sorted(os.scandir(path), key=lambda e: e.name.lower())
                    if e.is_file() and os.path.splitext(e.name)[1].lower() in IMAGE_EXTS
                ]
            except OSError as e:
                _LOG.warning("Cannot scan folder %s: %s", path, e)
                self._load_record_list([], f"Cannot read folder {path}: {e}")
                return

            if len(entries) <= int(async_threshold):
                cached_map = self.catalog.get_folder_map(path)
                records: list[FileRecord] = []
                dirty_recs: list[FileRecord] = []
                existing = set(entries)
                for p in entries:
                    rec, changed = build_file_record(p, cached_map.get(p))
                    if rec is not None:
                        records.append(rec)
                        if changed:
                            dirty_recs.append(rec)
                if dirty_recs:
                    self.catalog.upsert_files_batch(dirty_recs)
                self.catalog.remove_missing(path, existing)
                self._load_record_list(records, f"{len(records)} images in {path}")
            else:
                # Stream large folders incrementally off the UI thread so the workspace stays fluid
                self._load_record_list([], f"Scanning {len(entries)} images in {path}…")
                self._scan_serial += 1
                sid = self._scan_serial
                worker = FolderScanWorker(sid, path, self.catalog.path, batch_size=32, parent=self)
                self._scan_worker = worker
                worker.batchReady.connect(self._on_scan_batch)
                worker.progress.connect(self._on_scan_progress)
                worker.finishedScan.connect(self._on_scan_finished)
                self._scan_task_token = self._begin_status_task(f"Scanning {os.path.basename(path)}…", len(entries), worker.cancel)
                worker.start()
        finally:
            self._opening_folder = False

    def _on_scan_batch(self, scan_id: int, batch: list):
        if scan_id != self._scan_serial or not batch:
            return
        was_empty = (self.model.rowCount() == 0)
        sb = self.thumb_view.verticalScrollBar()
        prev_scroll = sb.value() if (sb is not None and not was_empty) else 0
        sel_paths: list[str] = []
        if not was_empty:
            for idx in self.thumb_view.selectionModel().selectedIndexes():
                rec = self.model.record(idx.row())
                if rec is not None and rec.path not in sel_paths:
                    sel_paths.append(rec.path)
        did_reset = self.model.append_records(batch)
        if did_reset and not was_empty:
            sel_m = self.thumb_view.selectionModel()
            first_idx = None
            for sp in sel_paths:
                r = self.model.row_for_path(sp)
                if r >= 0:
                    idx = self.model.index(r)
                    sel_m.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
                    if first_idx is None:
                        first_idx = idx
            if first_idx is not None:
                sel_m.setCurrentIndex(first_idx, QItemSelectionModel.Current)
            if sb is not None:
                sb.setValue(min(prev_scroll, sb.maximum()))
        if self._pending_open_file and self.model.row_for_path(self._pending_open_file) >= 0:
            target = self._pending_open_file
            self._pending_open_file = None
            self._select_path(target)
            self._set_view_mode("viewer")
        if was_empty:
            self.model.prefetch(36)
            self.thumb_view.refresh_layout()
            if self.stack.currentIndex() == 1 and self.model.rowCount() > 0 and self.current_path is None:
                first = self.model.record(0)
                if first is not None:
                    self._select_path(first.path)
            elif self.stack.currentIndex() == 2:
                self._refresh_compare()

    def _on_scan_progress(self, scan_id: int, done: int, total: int):
        if scan_id != self._scan_serial:
            return
        self._update_status_task(done, total, f"Scanning… ({done}/{total})",
                                 token=getattr(self, "_scan_task_token", None))
        self._update_filter_count()

    def _on_scan_finished(self, scan_id: int, folder: str, total: int):
        if scan_id != self._scan_serial:
            return
        self._scan_worker = None
        self._end_status_task(getattr(self, "_scan_task_token", None))
        self._scan_task_token = None
        if self._pending_open_file:
            target = self._pending_open_file
            self._pending_open_file = None
            if self.model.row_for_path(target) >= 0:
                self._select_path(target)
                self._set_view_mode("viewer")
        self.model.prefetch(36)
        self.thumb_view.refresh_layout()
        self._sync_filmstrip()
        self._update_filter_count()
        self._update_actions()
        self.status_msg.setText(f"{total} images in {folder}")

    def open_album(self, album_id: int, name: str = ""):
        if self._opening_folder:
            return
        self._opening_folder = True
        try:
            self._cancel_folder_scan()
            self._stop_voice_memo()
            self._flush_history()
            self._save_if_dirty()
            if name:
                self._current_album_name = str(name)
            elif self._current_album_id != int(album_id):
                self._current_album_name = ""
            self._current_album_id = int(album_id)
            self.current_folder = None
            records: list[FileRecord] = []
            for p in self.catalog.album_paths(album_id):
                rec = self._build_record(p)
                if rec is not None:
                    records.append(rec)
            self._load_record_list(records, f"Album '{self._current_album_name}': {len(records)} image(s)")
        finally:
            self._opening_folder = False

    def _on_album_deleted(self, album_id: int):
        if self._current_album_id != int(album_id):
            return
        self._current_album_id = None
        self._current_album_name = ""
        folder = getattr(self, "current_folder", None)
        if folder and os.path.isdir(folder):
            self.open_folder(folder)
        else:
            self._load_record_list([], "Album deleted")

    def _load_record_list(self, records: list[FileRecord], status_text: str):
        self.current_path = None
        self.current_record = None
        self.current_meta = {}
        self.current_adj = A.default_adjustments()
        self._dirty = False
        self._before_rgb = None
        self._after_rgb = None
        self._before_geom_sig = None
        self._full_res_timer.stop()
        self._full_res_active = False
        self._pending_native_100 = False
        self.service.evict_full_res()
        self._snapshots = []
        self._current_iptc = SC.empty_iptc()
        self._current_gps = None
        self._tool = ""
        self.viewer.set_tool(None)
        self.viewer.set_image(None)
        self.viewer.set_before_image(None)
        self.viewer.set_focus_rect(None)
        self.viewer.set_cp_mask(None)
        self.crop_bar.setVisible(False)
        self.panel.set_crop_button(False)
        self.panel.set_active_tool("")
        self.panel.set_tool_list(None)
        self.panel.set_adjustments(self.current_adj)
        self.auto_panel.clear_auto_edit_proposal()
        self.panel.set_histogram(None)
        self.histogram.set_histogram(None)
        self.navigator.set_image(None)
        self.info_label.setText("No image selected")
        self.shooting_strip.setText("No image selected")
        self._load_iptc_gps_ui()
        self._refresh_snapshots_list()
        self._reset_history(self.current_adj)
        self.status_size.setVisible(False)
        self.status_pixel.setVisible(False)
        self.status_zoom.setVisible(False)
        self.status_saved.setVisible(False)

        # Single atomic model reset (avoids double reset + Qt6 IconMode blank-grid race)
        f = self._read_filter_dict()
        self.model.set_records_and_filter(records, f)
        self._update_filter_widgets(f)
        self.model.prefetch(36)
        self.thumb_view.refresh_layout()
        self._sync_filmstrip()
        self.status_msg.setText(status_text)

        # Keep Viewer / Compare active and populated when browsing folders inside those modes
        pending = getattr(self, "_pending_open_file", None)
        if pending and self.model.row_for_path(pending) >= 0:
            self._pending_open_file = None
            self._select_path(pending)
        elif self.stack.currentIndex() == 1 and self.model.rowCount() > 0:
            first = self.model.record(0)
            if first is not None:
                self._select_path(first.path)
        elif self.stack.currentIndex() == 2:
            self._refresh_compare()
        self._update_actions()

    def _refresh_folder(self):
        if self._current_album_id is not None:
            keep = self.current_path
            self._pending_open_file = keep
            self.open_album(self._current_album_id, self._current_album_name)
            if keep:
                self._select_path(keep)
        elif getattr(self, "current_folder", None):
            keep = self.current_path
            self._pending_open_file = keep
            self.open_folder(self.current_folder)
            if keep and self.model.row_for_path(keep) >= 0:
                self._select_path(keep)

    def _apply_filter(self):
        self._filter_from_ui()

    def _set_sort(self, key: str, desc: bool):
        self._sort_key, self._sort_desc = key, bool(desc)
        self.settings.setValue("sort_key", key)
        self.settings.setValue("sort_desc", bool(desc))
        self.model.set_sort(key, self._sort_desc)
        for k, a in self.sort_actions.items():
            a.setChecked(k == key)
        self.sort_asc_act.setChecked(not desc)
        self.sort_desc_act.setChecked(bool(desc))
        self._sync_sort_ui()
        self.model.prefetch(36)
        self.thumb_view.refresh_layout()
        self._sync_filmstrip()
        self.status_msg.setText(f"Sorted by {key} ({'descending' if desc else 'ascending'})")

    def _apply_sort(self, key: str, desc: bool):
        self._set_sort(key, desc)

    def _apply_thumb_size(self, px: int):
        self.thumb_size = int(max(96, min(320, px)))
        self.thumb_view.set_thumb_size(self.thumb_size)
        self.model.set_thumb_size(self.thumb_size)
        self.model.prefetch(36)
        self.thumb_view.refresh_layout()
        self.settings.setValue("thumb_size", self.thumb_size)
        if hasattr(self, "thumb_slider"):
            self.thumb_slider.blockSignals(True)
            self.thumb_slider.setValue(self.thumb_size)
            self.thumb_slider.blockSignals(False)
        self._mark_layout_dirty()

    def _change_thumb_size(self, delta: int):
        self._apply_thumb_size(self.thumb_size + delta)

    # ------------------------------------------------------------------
    # Selection helpers
    # ------------------------------------------------------------------
    def _select_all(self):
        self.thumb_view.selectAll()

    def _select_where(self, pred):
        sel_m = self.thumb_view.selectionModel()
        sel_m.clearSelection()
        first = None
        for i in range(self.model.rowCount()):
            rec = self.model.record(i)
            if rec is not None and pred(rec):
                idx = self.model.index(i)
                sel_m.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
                if first is None:
                    first = idx
        if first is not None:
            sel_m.setCurrentIndex(first, QItemSelectionModel.Current)
        self._update_actions()

    def _invert_selection(self):
        sel_m = self.thumb_view.selectionModel()
        selected_rows = {i.row() for i in sel_m.selectedIndexes()}
        sel_m.clearSelection()
        first = None
        for i in range(self.model.rowCount()):
            if i not in selected_rows:
                idx = self.model.index(i)
                sel_m.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
                if first is None:
                    first = idx
        if first is not None:
            sel_m.setCurrentIndex(first, QItemSelectionModel.Current)
        self._update_actions()

    def _on_selection_changed(self, *_):
        idxs = self.thumb_view.selectionModel().selectedIndexes()
        if not idxs:
            self._update_actions()
            return
        idx = self.thumb_view.currentIndex() if self.thumb_view.currentIndex().isValid() else idxs[0]
        if not idx.isValid():
            idx = idxs[0]
        rec = self.model.record(idx.row())
        if rec is None:
            return
        if rec.path != self.current_path:
            self._select_path(rec.path)
        self._update_actions()
        if self.stack.currentIndex() == 2:
            self._refresh_compare()

    def _select_path(self, path: str | None):
        if not path:
            return
        row = self.model.row_for_path(path)
        if row < 0:
            return
        idx = self.model.index(row)
        self.thumb_view.selectionModel().setCurrentIndex(
            idx, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        self.thumb_view.scrollTo(idx)
        if path == self.current_path:
            return
        self._stop_voice_memo()
        self._flush_history()
        self._save_if_dirty()
        rec = self.model.record(row)
        if rec is None:
            return
        self.current_path = path
        self.current_record = rec
        self._after_rgb = None
        self.current_meta = {}
        self._before_geom_sig = None
        self.viewer.set_image(None)
        self.navigator.set_image(None)
        self.viewer.set_before_image(None)
        self._tool = ""
        self.viewer.set_tool(None)
        self.crop_bar.setVisible(False)
        self.panel.set_crop_button(False)
        self.panel.set_active_tool("")
        self.panel.set_tool_list(None)

        side = SC.read_sidecar(path)
        adj = None
        self._snapshots = []
        self._current_iptc = SC.empty_iptc()
        self._current_gps = None
        # Reflect sidecar truth immediately even if the model was loaded from an
        # older catalog cache (missing fields mean original defaults).
        rec.rating = 0
        rec.label = 0
        rec.protected = False
        rec.adjustments = None
        rec.iptc = None
        rec.gps_lat = rec.gps_lon = rec.gps_alt = None
        if side:
            adj = side.get("adjustments")
            if side.get("adjustments") is not None:
                rec.adjustments = A.adjustments_to_json(side["adjustments"])
            if side.get("rating") is not None:
                rec.rating = side["rating"]
            if side.get("label") is not None:
                rec.label = side["label"]
            if side.get("protected") is not None:
                rec.protected = bool(side["protected"])
            if side.get("snapshots"):
                self._snapshots = list(side["snapshots"])
            if side.get("iptc"):
                self._current_iptc = SC.normalize_iptc(side["iptc"])
                rec.iptc = dict(self._current_iptc)
            if side.get("gps"):
                self._current_gps = dict(side["gps"])
                if self._current_gps.get("lat") is not None and self._current_gps.get("lon") is not None:
                    rec.gps_lat = self._current_gps.get("lat")
                    rec.gps_lon = self._current_gps.get("lon")
                    rec.gps_alt = self._current_gps.get("alt")
        if self._current_gps is None and rec.gps_lat is not None and rec.gps_lon is not None:
            self._current_gps = {"lat": rec.gps_lat, "lon": rec.gps_lon, "alt": rec.gps_alt}
        if hasattr(self.model, "refresh_meta"):
            self.model.refresh_meta(path)
        if adj is None:
            adj = A.default_adjustments()
        self.current_adj = A.normalize(adj)
        self._dirty = False
        self._reset_history(self.current_adj)
        self._refresh_snapshots_list()
        self._load_iptc_gps_ui()
        self.panel.set_adjustments(self.current_adj)
        self.auto_panel.clear_auto_edit_proposal()
        self.viewer.set_cp_mask(None)
        self._full_res_timer.stop()
        if self._full_res_active:
            self.service.evict_full_res()
        self._full_res_active = False
        self._pending_native_100 = False
        self._before_rgb = None
        self._before_geom_sig = None
        self.viewer.set_before_image(None)
        self._request_preview(want_before=self._want_before())
        rm = rec_meta(rec)
        self.info_label.setText(fmt_meta(rm))
        self.shooting_strip.setText(_shooting_summary(rm) or rec.name)
        self._update_actions()
        self._sync_filmstrip_selection(path)
        self.setWindowTitle(f"{rec.name} — {APP_NAME}")

        if self._slideshow_active:
            self._update_slideshow_hud(rm)
            if self._slideshow_opts.get("play_voice") and self.model.voice_memo_for(path):
                self._play_voice_memo(self.model.voice_memo_for(path))

    def _step_selection(self, delta: int):
        if self.current_path is None:
            return
        row = self.model.row_for_path(self.current_path)
        if row < 0:
            return
        nrow = row + delta
        if 0 <= nrow < self.model.rowCount():
            self._select_path(self.model.record(nrow).path)

    def _on_filmstrip_selected(self, row: int):
        if self._loading:
            return
        if 0 <= row < len(self._film_records):
            p = self._film_records[row].path
            if p != self.current_path:
                self._select_path(p)

    def _on_filmstrip_wheel_advance(self, direction: int):
        if direction:
            self._step_selection(1 if direction > 0 else -1)

    def _set_filmstrip_wheel_mode(self, mode, persist: bool = True):
        mode = str(mode or "advance")
        if mode not in ("advance", "scroll"):
            mode = "advance"
        self.filmstrip.wheel_mode = mode
        self.filmstrip.setToolTip(
            "Mouse wheel over filmstrip: advance image (Alt: scroll strip)" if mode == "advance"
            else "Mouse wheel over filmstrip: scroll strip (Alt: advance image)"
        )
        if persist:
            self.settings.setValue("filmstrip_wheel_mode", mode)

    # ------------------------------------------------------------------
    # Filmstrip (live thumbnail updates + proactive prefetch + rotation)
    # ------------------------------------------------------------------
    def _filmstrip_icon(self, pm, path: str) -> QIcon:
        rot = self.model.rotation_for(path)
        fh, fv = self.model.flip_for(path)
        src = _transform_pixmap(pm, rot, fh, fv) if (rot or fh or fv) else pm
        return QIcon(src.scaled(82, 56, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _sync_thumb_geom(self, path: str, adj: dict):
        en_g = bool((adj.get("enabled") or {}).get("geometry", True))
        g = adj.get("geometry") or {}
        rot = int(g.get("rotation", 0)) % 360 if en_g else 0
        fh = bool(g.get("flip_h", False)) if en_g else False
        fv = bool(g.get("flip_v", False)) if en_g else False
        self.model.set_rotation(path, rot)
        self.model.set_flip(path, fh, fv)

    def _sync_filmstrip(self):
        self._loading = True
        self._film_records = [self.model.record(i) for i in range(self.model.rowCount())]
        self.filmstrip.clear()
        for i, rec in enumerate(self._film_records):
            if rec is None:
                continue
            it = QListWidgetItem(rec.name)
            it.setToolTip(rec.name)
            it.setTextAlignment(Qt.AlignHCenter)
            pm = self.model.request_thumbnail(rec) if i < 48 else self.model._pixmaps.get(rec.path)
            if pm is not None:
                it.setIcon(self._filmstrip_icon(pm, rec.path))
            else:
                it.setIcon(QIcon(self.model._placeholder.scaled(82, 56, Qt.KeepAspectRatio)))
            self.filmstrip.addItem(it)
        self._loading = False
        self._sync_filmstrip_selection(self.current_path)

    def _prefetch_visible_filmstrip(self, *_):
        """Ensure scrolled filmstrip thumbnails in large folders are queued for loading."""
        if not self.filmstrip.isVisible() or not self._film_records:
            return
        vp = self.filmstrip.viewport().rect()
        top_it = self.filmstrip.itemAt(vp.topLeft())
        start = self.filmstrip.row(top_it) if top_it is not None else 0
        if start < 0:
            start = 0
        # Estimate how many items fit the viewport and prefetch a small margin
        # around them instead of a fixed 24-row window.
        size_hint = 72
        it0 = self.filmstrip.item(0)
        if it0 is not None:
            r = self.filmstrip.visualItemRect(it0)
            if r.height() > 0:
                size_hint = r.height()
        visible = max(1, vp.height() // max(1, size_hint)) + 1
        self.model.prefetch(min(24, visible + 6), start=max(0, start - 4))

    def _on_model_data_changed(self, top_left: QModelIndex, bottom_right: QModelIndex, _roles=None):
        if not top_left.isValid() or not bottom_right.isValid():
            return
        for row in range(top_left.row(), bottom_right.row() + 1):
            if 0 <= row < self.filmstrip.count():
                rec = self.model.record(row)
                if rec is not None:
                    pm = self.model._pixmaps.get(rec.path)
                    if pm is not None:
                        it = self.filmstrip.item(row)
                        if it is not None:
                            it.setIcon(self._filmstrip_icon(pm, rec.path))

    def _sync_filmstrip_selection(self, path: str | None):
        if path is None:
            return
        row = self.model.row_for_path(path)
        if row < 0:
            return
        # Prefetch nearby filmstrip thumbnails around the selected image
        self.model.prefetch(16, start=max(0, row - 6))
        self._loading = True
        self.filmstrip.setCurrentRow(row)
        if 0 <= row < self.filmstrip.count():
            self.filmstrip.scrollToItem(self.filmstrip.item(row))
        self._loading = False

    # ------------------------------------------------------------------
    # Preview pipeline (with on-demand 1:1 native full-res zoom)
    # ------------------------------------------------------------------
    def _request_preview(self, want_before: bool = False, crop_edit_mode: bool = False,
                         full_res: bool | None = None):
        if not self.current_path:
            return
        use_full = bool(self._full_res_active if full_res is None else full_res)
        adj = self.current_adj
        if crop_edit_mode or self._tool == "crop":
            adj = copy.deepcopy(adj)
            adj["geometry"]["crop"] = None
            use_full = False
        self.service.request(self.current_path, adj, want_before=want_before, full_res=use_full)
        self.status_saved.setObjectName("statusAmber")
        self.status_saved.style().unpolish(self.status_saved)
        self.status_saved.style().polish(self.status_saved)
        self.status_saved.setText("Rendering 1:1…" if use_full else "Rendering…")
        self.status_saved.setVisible(True)

    def _request_full_res_preview(self):
        if not self.current_path or self._tool == "crop":
            return
        if self._full_res_active and self.current_meta.get("is_full_res"):
            return
        self._full_res_active = True
        self._request_preview(want_before=self._want_before(), full_res=True)

    def _zoom_to_100(self):
        if not self.viewer.has_image():
            return
        self.viewer.set_zoom(1.0)
        if self.current_path and self.current_meta.get("is_scaled_preview") and not self._full_res_active:
            self._pending_native_100 = True
            self._full_res_timer.stop()
            self._request_full_res_preview()

    def _on_preview_developed(self, path: str, gen: int, rgb, before, meta):
        if path != self.current_path or gen != self.service.current_generation():
            return
        self._after_rgb = rgb
        if before is not None:
            self._before_rgb = before
            self._before_geom_sig = self._geom_signature(self.current_adj)
        self._preview_count += 1
        h, w = rgb.shape[:2]
        sw, sh = meta.get("full_size") or (w, h)
        self.viewer.set_full_size((int(sw), int(sh)))
        is_full = bool(meta.get("is_full_res"))
        preserve = bool(not self.viewer._fit and self.viewer.has_image())
        target_z = 1.0 if (is_full and self._pending_native_100) else None
        if is_full:
            self._pending_native_100 = False
        self.viewer.set_image(rgb, preserve_view=preserve, target_zoom=target_z)
        self.navigator.set_image(rgb)
        if self._before_rgb is not None:
            self.viewer.set_before_image(self._before_rgb)
        hist = pipeline.histogram(rgb)
        self.histogram.set_histogram(hist)
        self.panel.set_histogram(hist)
        self.current_meta = meta
        self.info_label.setText(fmt_meta(meta))
        self.shooting_strip.setText(_shooting_summary(meta) or os.path.basename(path))
        if self._slideshow_active:
            self._update_slideshow_hud(meta)
        self._update_focus_box()
        self._update_cp_mask()

        self.status_size.setText(f"{int(sw)}×{int(sh)}")
        self.status_size.setVisible(True)
        self.status_saved.setObjectName("statusPill")
        self.status_saved.style().unpolish(self.status_saved)
        self.status_saved.style().polish(self.status_saved)
        if meta.get("original_preview"):
            self.status_saved.setText(f"Original {w}×{h}" + (" • 1:1" if is_full else " • embedded file preview"))
        elif is_full and self._full_res_active:
            self.status_saved.setText(f"1:1 Native {w}×{h} • {meta.get('develop_ms', 0)} ms")
        elif self._full_res_active and self._full_res_timer.isActive():
            self.status_saved.setText(f"Preview {w}×{h} • {meta.get('develop_ms', 0)} ms (refining 1:1…)")
        else:
            self.status_saved.setText(f"Preview {w}×{h} • {meta.get('develop_ms', 0)} ms")
        self.status_saved.setVisible(True)
        backend = str(meta.get("backend", "CPU"))
        original_preview = bool(meta.get("original_preview"))
        dev = meta.get("gpu_device") or ""
        gpu_b = meta.get("gpu_backend") or ""
        eng_ms = meta.get("engine_ms")
        gpu_st = engine_gpu.status() if engine_gpu.is_enabled() else None
        gpu_ready = bool(gpu_st is not None and gpu_st.available and gpu_st.enabled)
        if backend == "GPU":
            self.status_gpu.setText("GPU")
            tip = "GPU engine"
            if gpu_b:
                tip += f" · {gpu_b}"
            if dev:
                tip += f" · {dev}"
            if eng_ms is not None:
                tip += f" · {eng_ms} ms develop"
        elif original_preview and gpu_ready:
            # The default original file preview is decoded without the develop
            # pipeline, so meta reports CPU; show the configured GPU backend.
            self.status_gpu.setText("GPU")
            tip = "GPU ready"
            if gpu_st.backend or engine_gpu.backend_label():
                tip += f" · {gpu_st.backend or engine_gpu.backend_label()}"
            if gpu_st.device:
                tip += f" · {gpu_st.device}"
            tip += " · original file preview (no develop needed)"
        else:
            self.status_gpu.setText("CPU")
            tip = f"{backend} engine"
            if eng_ms is not None:
                tip += f" · {eng_ms} ms develop"
            if original_preview:
                tip += " · original file preview"
            elif gpu_ready:
                tip += " (GPU auto-fallback for this frame)"
            elif gpu_st is not None and not gpu_st.available and gpu_st.reason:
                tip += f" · GPU unavailable: {gpu_st.reason}"
        self.status_gpu.setToolTip(tip)
        self.status_gpu.setVisible(True)
        if self._dirty:
            self.status_msg.setText("Edited (unsaved changes)")
        else:
            self.status_msg.setText(path)
        if self.stack.currentIndex() == 2:
            self._refresh_compare()

    def _on_preview_failed(self, path: str, gen: int, msg: str):
        if path != self.current_path or gen != self.service.current_generation():
            return
        # Don't leave the previous photo displayed under the failed file's name.
        self._after_rgb = None
        self._before_rgb = None
        self._before_geom_sig = None
        self.current_meta = {}
        self.viewer.set_image(None)
        self.viewer.set_before_image(None)
        self.navigator.set_image(None)
        self.status_size.setVisible(False)
        self.status_pixel.setVisible(False)
        self.status_zoom.setVisible(False)
        self.status_msg.setText(f"Cannot display {os.path.basename(path)}: {msg}")
        self.status_saved.setText("")
        self.status_saved.setVisible(False)

    # ------------------------------------------------------------------
    # Adjustment changes, history, autosave
    # ------------------------------------------------------------------
    def _on_adjustments_changed(self, adj: dict):
        if self._loading:
            return
        self.current_adj = adj
        self._dirty = True
        self.auto_panel.clear_auto_edit_proposal()
        if self._before_rgb is not None and self._before_geom_sig != self._geom_signature(adj):
            self._before_rgb = None
            self._before_geom_sig = None
        if self.current_path:
            self.model.set_edited(self.current_path, bool(A.modified_sections(adj)))
            self._sync_thumb_geom(self.current_path, adj)
        self._undo_timer.start()
        self._autosave_timer.start()
        if self._full_res_active:
            # Render fast StageCache preview during live slider drags, then refine to 1:1 on idle
            self._request_preview(want_before=self._want_before(), full_res=False)
            self._full_res_timer.start(350)
        else:
            self._request_preview(want_before=self._want_before())
        if self._tool in ("control_points", "spots", "redeye"):
            self.viewer.set_tool_points(self.panel.tool_points())
        self.viewer.set_brush_radius(float(adj.get("retouch", {}).get("brush_radius", 0.02)))
        self.viewer.set_redeye_radius(float(adj.get("portrait", {}).get("ui_red_eye_radius", 0.02)))
        self._update_actions()

    def _reset_history(self, adj: dict):
        self._history = [copy.deepcopy(adj)]
        self._history_labels = ["Original"]
        self._hist_index = 0
        self._undo_timer.stop()
        self._update_versions_list()
        self._update_actions()

    def _commit_history(self):
        self._undo_timer.stop()
        cur = copy.deepcopy(self.current_adj)
        if not self._history:
            self._history = [cur]
            self._history_labels = ["Original"]
            self._hist_index = 0
        elif json.dumps(self._history[self._hist_index], sort_keys=True) != json.dumps(cur, sort_keys=True):
            prev = self._history[self._hist_index]
            lbl = A.describe_diff(prev, cur)
            self._history = self._history[: self._hist_index + 1]
            self._history_labels = self._history_labels[: self._hist_index + 1]
            self._history.append(cur)
            self._history_labels.append(lbl)
            if len(self._history) > 60:
                self._history.pop(0)
                self._history_labels.pop(0)
            self._hist_index = len(self._history) - 1
        self._update_versions_list()
        self._update_actions()

    def _flush_history(self):
        if self._undo_timer.isActive():
            self._commit_history()

    def _apply_history_state(self, state: dict):
        self.current_adj = copy.deepcopy(state)
        self._loading = True
        self.panel.set_adjustments(self.current_adj)
        self._loading = False
        self.auto_panel.clear_auto_edit_proposal()
        self.viewer.set_tool_points(self.panel.tool_points() if self._tool in ("control_points", "spots", "redeye") else [])
        if self._before_rgb is not None and self._before_geom_sig != self._geom_signature(self.current_adj):
            self._before_rgb = None
            self._before_geom_sig = None
        if self.current_path:
            self.model.set_edited(self.current_path, bool(A.modified_sections(self.current_adj)))
            self._sync_thumb_geom(self.current_path, self.current_adj)
        self._dirty = True
        self._request_preview(want_before=self._want_before())
        self._autosave_timer.start()
        self._update_versions_list()
        self._update_actions()

    def undo(self):
        self._flush_history()
        if self._hist_index > 0:
            self._hist_index -= 1
            self._apply_history_state(self._history[self._hist_index])
            lbl = self._history_labels[self._hist_index] if self._hist_index < len(self._history_labels) else ""
            self.status_msg.setText(f"Undo → {lbl} ({self._hist_index + 1}/{len(self._history)})")

    def redo(self):
        self._flush_history()
        if self._hist_index < len(self._history) - 1:
            self._hist_index += 1
            self._apply_history_state(self._history[self._hist_index])
            lbl = self._history_labels[self._hist_index] if self._hist_index < len(self._history_labels) else ""
            self.status_msg.setText(f"Redo → {lbl} ({self._hist_index + 1}/{len(self._history)})")

    def _update_versions_list(self):
        if not hasattr(self, "versions_list"):
            return
        self.versions_list.clear()
        for i, _snap in enumerate(self._history):
            is_cur = (i == self._hist_index)
            lbl = self._history_labels[i] if i < len(self._history_labels) else (f"Version {i}" if i else "Original")
            text = lbl if i == 0 else f"{i}. {lbl}"
            if is_cur:
                text = f"●  {text}  (current)"
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, i)
            if is_cur:
                it.setForeground(QColor(current_theme()["accent"]))
            self.versions_list.addItem(it)

    def _restore_version(self):
        it = self.versions_list.currentItem()
        if it is None:
            return
        i = it.data(Qt.UserRole)
        if 0 <= i < len(self._history):
            self._hist_index = i
            self._apply_history_state(self._history[i])

    def _clear_versions(self):
        self._reset_history(self.current_adj)

    # -- Named snapshots (persisted in XMP sidecar) ----------------------
    def _refresh_snapshots_list(self):
        if not hasattr(self, "snapshots_list"):
            return
        self.snapshots_list.clear()
        for i, snap in enumerate(self._snapshots):
            if not isinstance(snap, dict):
                continue
            ts = snap.get("timestamp", "")
            label = f"{snap.get('name', f'Snapshot {i + 1}')}" + (f"  ({ts})" if ts else "")
            it = QListWidgetItem(label)
            it.setData(Qt.UserRole, i)
            self.snapshots_list.addItem(it)

    def _save_snapshot(self):
        if not self.current_path:
            return
        name, ok = QInputDialog.getText(self, "Save Named Snapshot", "Snapshot name:")
        if not ok or not name.strip():
            return
        snap = {
            "name": name.strip(),
            "timestamp": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "adjustments": copy.deepcopy(self.current_adj),
        }
        self._snapshots.append(snap)
        self._refresh_snapshots_list()
        self._write_sidecar(silent=False)
        self.status_msg.setText(f"Saved snapshot '{snap['name']}'")

    def _restore_snapshot(self):
        it = self.snapshots_list.currentItem()
        if it is None:
            return
        i = it.data(Qt.UserRole)
        if 0 <= i < len(self._snapshots):
            snap = self._snapshots[i]
            if not isinstance(snap, dict) or not isinstance(snap.get("adjustments"), dict):
                return
            self._apply_new_adjustments(copy.deepcopy(snap["adjustments"]))
            self.status_msg.setText(f"Restored snapshot '{snap.get('name', '')}'")

    def _delete_snapshot(self):
        it = self.snapshots_list.currentItem()
        if it is None:
            return
        i = it.data(Qt.UserRole)
        if 0 <= i < len(self._snapshots):
            self._snapshots.pop(i)
            self._refresh_snapshots_list()
            self._write_sidecar(silent=True)

    # -- IPTC / XMP & GPS metadata editor --------------------------------
    def _refresh_iptc_presets(self):
        if not hasattr(self, "iptc_preset_combo"):
            return
        self.iptc_preset_combo.blockSignals(True)
        self.iptc_preset_combo.clear()
        self.iptc_preset_combo.addItem("— IPTC Presets —", None)
        for p in SC.list_iptc_presets():
            self.iptc_preset_combo.addItem(p["name"], p["path"])
        self.iptc_preset_combo.blockSignals(False)

    def _load_iptc_gps_ui(self):
        if not hasattr(self, "iptc_edits"):
            return
        ip = SC.normalize_iptc(self._current_iptc)
        for k, ed in self.iptc_edits.items():
            val = ", ".join(ip["keywords"]) if k == "keywords" else ip.get(k, "")
            if isinstance(ed, QPlainTextEdit):
                ed.setPlainText(val)
            else:
                ed.setText(val)
        g = self._current_gps if isinstance(self._current_gps, dict) else {}
        def _fmt_gps(key, spec):
            val = g.get(key)
            try:
                return "" if val is None else format(float(val), spec)
            except (TypeError, ValueError):
                return ""
        self.gps_lat_edit.setText(_fmt_gps("lat", ".6f"))
        self.gps_lon_edit.setText(_fmt_gps("lon", ".6f"))
        self.gps_alt_edit.setText(_fmt_gps("alt", ".1f"))

    def _read_iptc_from_ui(self) -> dict:
        raw = {}
        for k, ed in self.iptc_edits.items():
            raw[k] = ed.toPlainText().strip() if isinstance(ed, QPlainTextEdit) else ed.text().strip()
        return SC.normalize_iptc(raw)

    def _save_iptc(self, apply_all: bool = False):
        ip = self._read_iptc_from_ui()
        targets = self._selected_records() if apply_all else ([self.current_record] if self.current_record else [])
        if not targets:
            return
        ip_json = json.dumps(ip)
        errors: list[str] = []
        for rec in targets:
            try:
                adj = self.current_adj if rec.path == self.current_path else ((SC.read_sidecar(rec.path) or {}).get("adjustments"))
                SC.write_sidecar(rec.path, adj, rating=rec.rating, label=rec.label,
                                 protected=rec.protected, iptc=ip)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{os.path.basename(rec.path)}: {e}")
                continue
            rec.iptc = ip_json
            self.catalog.update_meta(rec.path, iptc=ip_json)
            if rec.path == self.current_path:
                self._current_iptc = ip
        if errors:
            QMessageBox.warning(self, "Save IPTC",
                                "Some IPTC metadata could not be saved:\n" + "\n".join(errors[:6]))
        self.status_msg.setText(f"Saved IPTC metadata to {len(targets) - len(errors)} image(s)")

    def _save_iptc_preset(self):
        name, ok = QInputDialog.getText(self, "Save IPTC Preset", "Preset name:")
        if ok and name.strip():
            try:
                SC.save_iptc_preset(name.strip(), self._read_iptc_from_ui())
            except OSError as e:
                QMessageBox.warning(self, "Save IPTC Preset", f"Could not save preset:\n{e}")
                return
            self._refresh_iptc_presets()

    def _apply_iptc_preset(self):
        path = self.iptc_preset_combo.currentData()
        if not path:
            return
        try:
            self._current_iptc = SC.load_iptc_preset(path)
            self._load_iptc_gps_ui()
            self._save_iptc(apply_all=False)
        except Exception:  # noqa: BLE001
            pass

    def _delete_iptc_preset(self):
        path = self.iptc_preset_combo.currentData()
        if path:
            try:
                SC.delete_iptc_preset(path)
            except OSError as e:
                QMessageBox.warning(self, "Delete IPTC Preset", f"Could not delete preset:\n{e}")
                return
            self._refresh_iptc_presets()

    def _save_gps(self):
        targets = self._selected_records()
        if not targets:
            return
        try:
            lat = float(self.gps_lat_edit.text().strip())
            lon = float(self.gps_lon_edit.text().strip())
            alt_s = self.gps_alt_edit.text().strip()
            alt = float(alt_s) if alt_s else None
        except ValueError:
            QMessageBox.warning(self, "GPS Location", "Enter valid decimal Latitude and Longitude.")
            return
        if (not math.isfinite(lat) or not (-90.0 <= lat <= 90.0)
                or not math.isfinite(lon) or not (-180.0 <= lon <= 180.0)
                or (alt is not None and not math.isfinite(alt))):
            QMessageBox.warning(
                self,
                "GPS Location",
                "Latitude must be between -90 and 90, Longitude between -180 and 180, and Altitude must be finite.",
            )
            return
        gps = {"lat": round(lat, 6), "lon": round(lon, 6), "alt": round(alt, 1) if alt is not None else None}
        errors: list[str] = []
        current_saved = False
        for rec in targets:
            try:
                adj = self.current_adj if rec.path == self.current_path else ((SC.read_sidecar(rec.path) or {}).get("adjustments"))
                SC.write_sidecar(rec.path, adj, rating=rec.rating, label=rec.label,
                                 protected=rec.protected, gps=gps)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{os.path.basename(rec.path)}: {e}")
                continue
            rec.gps_lat, rec.gps_lon, rec.gps_alt = gps["lat"], gps["lon"], gps["alt"]
            self.catalog.update_meta(rec.path, gps_lat=gps["lat"], gps_lon=gps["lon"], gps_alt=gps["alt"])
            if rec.path == self.current_path:
                current_saved = True
        if current_saved:
            self._current_gps = gps
            if self.current_meta:
                self.current_meta.update(gps_lat=gps["lat"], gps_lon=gps["lon"], gps_alt=gps["alt"])
                self.info_label.setText(fmt_meta(self.current_meta))
        if errors:
            QMessageBox.warning(self, "GPS Location",
                                "Some GPS values could not be saved:\n" + "\n".join(errors[:6]))
        self.status_msg.setText(f"Saved GPS location to {len(targets) - len(errors)} image(s)")

    def _copy_gps(self):
        if self._current_gps and self._current_gps.get("lat") is not None:
            self._clipboard_gps = dict(self._current_gps)
            self.status_msg.setText("Copied GPS location")

    def _paste_gps(self):
        if not self._clipboard_gps:
            return
        self._current_gps = dict(self._clipboard_gps)
        self._load_iptc_gps_ui()
        self._save_gps()

    def _clear_gps(self):
        targets = self._selected_records()
        if not targets:
            return
        errors: list[str] = []
        current_cleared = False
        for rec in targets:
            try:
                adj = self.current_adj if rec.path == self.current_path else ((SC.read_sidecar(rec.path) or {}).get("adjustments"))
                SC.write_sidecar(rec.path, adj, rating=rec.rating, label=rec.label,
                                 protected=rec.protected, gps={})
            except Exception as e:  # noqa: BLE001
                errors.append(f"{os.path.basename(rec.path)}: {e}")
                continue
            rec.gps_lat = rec.gps_lon = rec.gps_alt = None
            self.catalog.update_meta(rec.path, gps_lat=None, gps_lon=None, gps_alt=None)
            if rec.path == self.current_path:
                current_cleared = True
        if current_cleared:
            self._current_gps = None
            self._load_iptc_gps_ui()
            if self.current_meta:
                self.current_meta.update(gps_lat=None, gps_lon=None, gps_alt=None)
                self.info_label.setText(fmt_meta(self.current_meta))
        if errors:
            QMessageBox.warning(self, "GPS Location",
                                "Some GPS values could not be cleared:\n" + "\n".join(errors[:6]))
        self.status_msg.setText(f"Cleared GPS location on {len(targets) - len(errors)} image(s)")

    def _schedule_autosave(self):
        self._autosave_timer.start()

    def _autosave_now(self):
        self._autosave_timer.stop()
        if self.settings.value("autosave_sidecar", True, type=bool):
            self._write_sidecar(silent=True)

    def _save_if_dirty(self):
        self._autosave_timer.stop()
        if self._dirty and self.current_path:
            self._write_sidecar(silent=True)

    def save_sidecar_now(self):
        if not self.current_path:
            return
        self._flush_history()
        self._write_sidecar(silent=False)

    def _persist_current_sidecar(self, adj: dict | None) -> str | None:
        """Write a candidate adjustment tree for the current image before mutating UI state.

        Returns an error string on failure and leaves the current adjustments untouched so
        a read-only sidecar cannot make the visible state diverge from what is persisted.
        """
        rec = self.current_record
        if rec is None or not self.current_path:
            return "no current image"
        if not isinstance(adj, dict):
            return "invalid adjustments"
        try:
            SC.write_sidecar(self.current_path, adj,
                             rating=rec.rating, label=rec.label,
                             protected=rec.protected,
                             iptc=self._current_iptc,
                             gps=self._current_gps if self._current_gps is not None else {},
                             snapshots=self._snapshots)
        except Exception as e:  # noqa: BLE001
            return str(e)
        return None

    def _write_sidecar(self, silent: bool = False):
        rec = self.current_record
        if rec is None or not self.current_path:
            return
        try:
            SC.write_sidecar(self.current_path, self.current_adj,
                             rating=rec.rating, label=rec.label,
                             protected=rec.protected,
                             iptc=self._current_iptc,
                             gps=self._current_gps if self._current_gps is not None else {},
                             snapshots=self._snapshots)
        except Exception as e:  # noqa: BLE001
            self.status_msg.setText(f"Could not write sidecar: {e}")
            return
        adj_js = A.adjustments_to_json(self.current_adj)
        self.catalog.update_meta(rec.path, adjustments=adj_js,
                                 rating=int(rec.rating or 0), label=int(rec.label or 0),
                                 protected=int(bool(rec.protected)))
        rec.adjustments = adj_js
        self.model.set_edited(rec.path, bool(A.modified_sections(self.current_adj)))
        self._dirty = False
        if not silent:
            self.status_msg.setText(f"Saved adjustments to {os.path.basename(SC.sidecar_path(self.current_path))}")
        self.status_saved.setText("Saved")
        self.status_saved.setVisible(True)

    def _selected_records(self) -> list[FileRecord]:
        if self.stack.currentIndex() == 2 and self._compare_active_path:
            row = self.model.row_for_path(self._compare_active_path)
            if row >= 0:
                rec = self.model.record(row)
                if rec is not None:
                    return [rec]
        out: list[FileRecord] = []
        seen: set[str] = set()
        for idx in self.thumb_view.selectionModel().selectedIndexes():
            rec = self.model.record(idx.row())
            if rec and rec.path not in seen:
                seen.add(rec.path)
                out.append(rec)
        if not out and self.current_record is not None:
            out.append(self.current_record)
        return out

    # ------------------------------------------------------------------
    # File Management (safe local fileops + Recycle Bin + Explorer)
    # ------------------------------------------------------------------
    def _clip_files(self, mode: str):
        targets = self._selected_records()
        if not targets:
            return
        self._file_clip_mode = mode
        self._file_clip_paths = [r.path for r in targets]
        self._update_actions()
        verb = "Cut" if mode == "cut" else "Copied"
        self.status_msg.setText(f"{verb} {len(targets)} file(s) to clipboard")

    def _paste_files(self):
        dest_dir = getattr(self, "current_folder", None)
        if not dest_dir or not os.path.isdir(dest_dir) or not self._file_clip_paths:
            return
        from ..model import fileops
        try:
            if self._file_clip_mode == "cut":
                moved = fileops.move_files(self._file_clip_paths, dest_dir)
                self.catalog.rename_paths(dict(moved))
                self.browser.refresh_albums()
                self._file_clip_paths = []
                self._file_clip_mode = None
                self._refresh_folder()
                self.status_msg.setText(f"Moved {len(moved)} file(s) into {os.path.basename(dest_dir)}")
            else:
                copied = fileops.copy_files(self._file_clip_paths, dest_dir)
                self._refresh_folder()
                self.status_msg.setText(f"Copied {len(copied)} file(s) into {os.path.basename(dest_dir)}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Paste Files", str(e))
        self._update_actions()

    def _move_files_dialog(self):
        targets = self._selected_records()
        if not targets:
            return
        start = getattr(self, "current_folder", os.path.expanduser("~"))
        dest = QFileDialog.getExistingDirectory(self, "Move Selected Files To", start)
        if not dest:
            return
        from ..model import fileops
        try:
            res = fileops.move_files([r.path for r in targets], dest)
            self.catalog.rename_paths(dict(res))
            self.browser.refresh_albums()
            self._refresh_folder()
            self.status_msg.setText(f"Moved {len(res)} file(s) to {dest}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Move Files", str(e))

    def _copy_files_dialog(self):
        targets = self._selected_records()
        if not targets:
            return
        start = getattr(self, "current_folder", os.path.expanduser("~"))
        dest = QFileDialog.getExistingDirectory(self, "Copy Selected Files To", start)
        if not dest:
            return
        from ..model import fileops
        try:
            res = fileops.copy_files([r.path for r in targets], dest)
            if os.path.normcase(os.path.abspath(dest)) == os.path.normcase(os.path.abspath(start)):
                self._refresh_folder()
            self.status_msg.setText(f"Copied {len(res)} file(s) to {dest}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Copy Files", str(e))

    def _rename_file_dialog(self):
        targets = self._selected_records()
        if not targets:
            return
        if len(targets) > 1:
            self._batch_rename_dialog()
            return
        rec = targets[0]
        stem, _ext = os.path.splitext(rec.name)
        new_name, ok = QInputDialog.getText(self, "Rename File", "New file name:", text=stem)
        if not ok or not new_name.strip():
            return
        from ..model import fileops
        try:
            new_path = fileops.rename_file(rec.path, new_name.strip())
            self.catalog.rename_paths({rec.path: new_path})
            self.browser.refresh_albums()
            self._refresh_folder()
            self._select_path(new_path)
            self.status_msg.setText(f"Renamed to {os.path.basename(new_path)}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Rename File", str(e))

    def _batch_rename_dialog(self):
        targets = self._selected_records()
        if not targets:
            return
        dlg = BatchRenameDialog(self, [r.path for r in targets])
        try:
            if dlg.exec() != BatchRenameDialog.Accepted:
                return
            vals = dlg.values()
        finally:
            dlg.deleteLater()
        from ..model import fileops
        try:
            res = fileops.batch_rename_files([r.path for r in targets], vals["template"],
                                             start_seq=vals["start_seq"])
            self.catalog.rename_paths(dict(res))
            self.browser.refresh_albums()
            self._refresh_folder()
            if res:
                self._select_path(res[0][1])
            self.status_msg.setText(f"Batch-renamed {len(res)} file(s)")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Batch Rename", str(e))

    def _delete_selected_files(self):
        targets = self._selected_records()
        if not targets:
            return
        prot_paths = [r.path for r in targets if r.protected]
        dlg = DeleteConfirmDialog(self, len(targets), len(prot_paths))
        if dlg.exec() != DeleteConfirmDialog.Accepted:
            return
        from ..model import fileops
        res = fileops.trash_files([r.path for r in targets], protected_paths=prot_paths)
        deleted = res.get("deleted", [])
        if deleted:
            self.catalog.remove_paths(deleted)
            self.browser.refresh_albums()
        self._refresh_folder()
        n_del = len(deleted)
        n_skip = len(res.get("skipped_protected", []))
        errs = res.get("errors", [])
        msg = f"Moved {n_del} file(s) to Recycle Bin"
        if n_skip:
            msg += f" ({n_skip} protected skipped)"
        self.status_msg.setText(msg)
        if errs:
            QMessageBox.warning(self, "Delete Files", "\n".join(errs[:8]))

    def _reveal_in_explorer(self):
        targets = self._selected_records()
        if not targets:
            return
        p = os.path.normpath(os.path.abspath(targets[0].path))
        try:
            if sys.platform == "win32":
                explorer = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "explorer.exe")
                subprocess.Popen([explorer, "/select,", p])
            elif sys.platform == "darwin":
                subprocess.Popen(["/usr/bin/open", "-R", p])
            else:
                exe = "/usr/bin/xdg-open" if os.path.exists("/usr/bin/xdg-open") else "/bin/xdg-open"
                subprocess.Popen([exe, os.path.dirname(p)])
        except OSError as e:
            QMessageBox.warning(self, "Reveal in File Manager", str(e))

    # ------------------------------------------------------------------
    # Multi-Frame Merge & Offline GPX Geotagging & Offline Voice Memo
    # ------------------------------------------------------------------
    def _merge_selected_dialog(self):
        targets = self._selected_records()
        if len(targets) < 2:
            QMessageBox.information(self, "Merge Selected", "Select at least 2 images to merge.")
            return
        dlg = MergeDialog(self, [r.path for r in targets])
        try:
            if dlg.exec() != MergeDialog.Accepted:
                return
            vals = dlg.values()
        finally:
            dlg.deleteLater()
        progress = QProgressDialog("Aligning & merging frames into 16-bit TIFF…", None, 0,
                                   len(targets) * 2 + 1, self)
        progress.setWindowTitle("Multi-Frame Merge")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        worker = MergeStackWorker([r.path for r in targets], vals["dest_path"], vals["mode"],
                                  vals["align"], vals["color_space"], self)
        self._merge_worker = worker
        worker.progress.connect(lambda c, t: (progress.setMaximum(t), progress.setValue(c)))

        def finished(out_path: str, err: str):
            progress.close()
            self._merge_worker = None
            try:
                worker.deleteLater()
            except Exception:
                pass
            if err:
                QMessageBox.warning(self, "Merge Failed", err)
                self.status_msg.setText(f"Merge failed: {err}")
                return
            self._refresh_folder()
            if out_path and os.path.isfile(out_path):
                self._select_path(out_path)
            self.status_msg.setText(f"Merged {len(targets)} frames → {os.path.basename(out_path)}")
            QMessageBox.information(self, "Merge Complete", f"Saved 16-bit merged TIFF:\n{out_path}")

        worker.doneOk.connect(finished)
        worker.start()

    def _gpx_geotag_dialog(self):
        sel = self._selected_records()
        all_recs = [self.model.record(i) for i in range(self.model.rowCount())]
        all_recs = [r for r in all_recs if r is not None]
        start_dir = getattr(self, "current_folder", os.path.expanduser("~"))
        dlg = GpxGeotagDialog(self, len(sel), len(all_recs), start_dir=start_dir)
        try:
            if dlg.exec() != GpxGeotagDialog.Accepted:
                return
            vals = dlg.values()
        finally:
            dlg.deleteLater()
        targets = sel if vals["scope"] == "selected" else all_recs
        if not targets:
            return
        try:
            from ..engine import gpx as gpx_mod
            res = gpx_mod.geotag_images(
                [r.path for r in targets], vals["gpx_path"],
                tz_offset_hours=vals["tz_offset_hours"],
                max_gap_s=vals["max_gap_s"],
                catalog=self.catalog,
                write_sidecars=True,
            )
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "GPX Geotag", str(e))
            return

        matched = res.get("matched") or {}
        for rec in targets:
            if rec.path in matched:
                pos = matched[rec.path]
                rec.gps_lat = pos["lat"]
                rec.gps_lon = pos["lon"]
                rec.gps_alt = pos.get("alt")
                if rec.path == self.current_path:
                    self._current_gps = dict(pos)
                    self._load_iptc_gps_ui()
                    if self.current_meta:
                        self.current_meta.update(gps_lat=pos["lat"], gps_lon=pos["lon"], gps_alt=pos.get("alt"))
                        self.info_label.setText(fmt_meta(self.current_meta))
        errors = list(res.get("errors") or [])
        unmatched = list(res.get("unmatched") or [])
        msg = f"Geotagged {len(matched)} of {len(targets)} image(s) from {res.get('trackpoint_count', 0)} trackpoints"
        if unmatched:
            msg += f" · {len(unmatched)} unmatched"
        if errors:
            msg += f" · {len(errors)} error(s)"
        self.status_msg.setText(msg)
        if errors:
            detail = "\n".join(str(e) for e in errors[:8])
            if len(errors) > 8:
                detail += f"\n… and {len(errors) - 8} more"
            QMessageBox.warning(self, "GPX Geotag Completed with Errors",
                                msg + "\n\n" + detail)
        else:
            QMessageBox.information(self, "GPX Geotag Complete", msg)

    def _play_voice_memo(self, wav_path: str | None):
        if not wav_path or not os.path.isfile(wav_path):
            return
        try:
            import winsound
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self._voice_playing = True
            self.act_voice_memo.blockSignals(True)
            self.act_voice_memo.setChecked(True)
            self.act_voice_memo.blockSignals(False)
            self.status_msg.setText(f"Playing voice memo: {os.path.basename(wav_path)}")
        except Exception as e:  # noqa: BLE001
            self.status_msg.setText(f"Could not play voice memo: {e}")

    def _stop_voice_memo(self):
        if not self._voice_playing:
            return
        try:
            import winsound
            winsound.PlaySound(None, 0)
        except Exception:
            pass
        self._voice_playing = False
        self.act_voice_memo.blockSignals(True)
        self.act_voice_memo.setChecked(False)
        self.act_voice_memo.blockSignals(False)

    def _active_context_path(self) -> str | None:
        if self.stack.currentIndex() == 2 and self._compare_active_path:
            return self._compare_active_path
        return self.current_path

    def _toggle_voice_memo(self, checked=False):
        if self._voice_playing or not checked:
            self._stop_voice_memo()
            return
        ctx_path = self._active_context_path()
        wav = self.model.voice_memo_for(ctx_path) if ctx_path else None
        if wav:
            self._play_voice_memo(wav)
        else:
            self.act_voice_memo.blockSignals(True)
            self.act_voice_memo.setChecked(False)
            self.act_voice_memo.blockSignals(False)

    # ------------------------------------------------------------------
    # Rating / label / protect (batch-aware across selection)
    # ------------------------------------------------------------------
    def _set_rating(self, n: int):
        targets = self._selected_records()
        if not targets:
            return
        val = max(0, min(5, int(n)))
        saved = 0
        errors: list[str] = []
        for rec in targets:
            adj = self.current_adj if rec.path == self.current_path else ((SC.read_sidecar(rec.path) or {}).get("adjustments"))
            try:
                SC.write_sidecar(rec.path, adj, rating=val, label=rec.label, protected=rec.protected)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{os.path.basename(rec.path)}: {exc}")
                continue
            rec.rating = val
            self.catalog.update_meta(rec.path, rating=val)
            self.model.refresh_meta(rec.path)
            self.compare.update_pane_meta(rec.path, rec.rating, rec.label)
            saved += 1
        self._update_actions()
        if errors:
            self.status_msg.setText(
                f"Rating {val} ★ applied to {saved}/{len(targets)} image(s) ({len(errors)} failed: {errors[0]})"
            )
        else:
            self.status_msg.setText(f"Rating {val} ★ applied to {saved} image(s)")

    def _set_label(self, n: int):
        targets = self._selected_records()
        if not targets:
            return
        val = max(0, min(9, int(n)))
        saved = 0
        errors: list[str] = []
        for rec in targets:
            adj = self.current_adj if rec.path == self.current_path else ((SC.read_sidecar(rec.path) or {}).get("adjustments"))
            try:
                SC.write_sidecar(rec.path, adj, rating=rec.rating, label=val, protected=rec.protected)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{os.path.basename(rec.path)}: {exc}")
                continue
            rec.label = val
            self.catalog.update_meta(rec.path, label=val)
            self.model.refresh_meta(rec.path)
            self.compare.update_pane_meta(rec.path, rec.rating, rec.label)
            saved += 1
        self._update_actions()
        lbl = SC.LABEL_DISPLAY[val] if val < len(SC.LABEL_DISPLAY) else str(val)
        if errors:
            self.status_msg.setText(
                f"Label '{lbl}' applied to {saved}/{len(targets)} image(s) ({len(errors)} failed: {errors[0]})"
            )
        else:
            self.status_msg.setText(f"Label '{lbl}' applied to {saved} image(s)")

    def _toggle_protect(self, checked=False):
        targets = self._selected_records()
        if not targets:
            return
        val = bool(checked)
        saved = 0
        errors: list[str] = []
        for rec in targets:
            adj = self.current_adj if rec.path == self.current_path else ((SC.read_sidecar(rec.path) or {}).get("adjustments"))
            try:
                SC.write_sidecar(rec.path, adj, rating=rec.rating, label=rec.label, protected=val)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{os.path.basename(rec.path)}: {exc}")
                continue
            rec.protected = val
            self.catalog.update_meta(rec.path, protected=int(val))
            self.model.refresh_meta(rec.path)
            saved += 1
        self._update_actions()
        if errors:
            verb = "Protected" if val else "Unprotected"
            self.status_msg.setText(
                f"{verb} {saved}/{len(targets)} image(s) ({len(errors)} failed: {errors[0]})"
            )

    # ------------------------------------------------------------------
    # Adjustments: copy/paste (all, modified, selective, batch), revert
    # ------------------------------------------------------------------
    def _copy_adjustments(self):
        self._clipboard_adj = copy.deepcopy(self.current_adj)
        self._clipboard_sections = None
        self._update_actions()
        self.status_msg.setText("Copied all adjustments")

    def _copy_modified_adjustments(self):
        mods = A.modified_sections(self.current_adj)
        self._clipboard_adj = copy.deepcopy(self.current_adj)
        self._clipboard_sections = mods
        self._update_actions()
        self.status_msg.setText(f"Copied {len(mods)} modified adjustment group(s)")

    def _paste_adjustments(self):
        if self._clipboard_adj is None or not self.current_path:
            return
        sections = getattr(self, "_clipboard_sections", None)
        self._paste_sections_to_selection(sections)

    def _paste_selected_adjustments(self):
        if self._clipboard_adj is None or not self.current_path:
            return
        dlg = SelectivePasteDialog(self, self._clipboard_adj)
        try:
            if dlg.exec() != SelectivePasteDialog.Accepted:
                return
            secs = dlg.selected_sections()
        finally:
            dlg.deleteLater()
        if secs:
            self._paste_sections_to_selection(secs)

    def _paste_sections_to_selection(self, sections: list[str] | None):
        targets = self._selected_records()
        if not targets:
            return
        applied = 0
        errors: list[str] = []
        for rec in targets:
            if rec.path == self.current_path:
                if sections is None:
                    new_adj = copy.deepcopy(self._clipboard_adj)
                else:
                    new_adj = A.merge_selected_adjustments(self.current_adj, self._clipboard_adj, sections)
                err = self._persist_current_sidecar(new_adj)
                if err:
                    errors.append(f"{os.path.basename(rec.path)}: {err}")
                    continue
                self._apply_new_adjustments(new_adj)
                applied += 1
            else:
                side = SC.read_sidecar(rec.path) or {}
                base = side.get("adjustments") or A.default_adjustments()
                new_adj = copy.deepcopy(self._clipboard_adj) if sections is None else A.merge_selected_adjustments(base, self._clipboard_adj, sections)
                try:
                    SC.write_sidecar(rec.path, new_adj, rating=rec.rating, label=rec.label, protected=rec.protected)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{os.path.basename(rec.path)}: {exc}")
                    continue
                adj_js = A.adjustments_to_json(new_adj)
                rec.adjustments = adj_js
                self.catalog.update_meta(rec.path, adjustments=adj_js)
                self.model.set_edited(rec.path, bool(A.modified_sections(new_adj)))
                self._sync_thumb_geom(rec.path, new_adj)
                applied += 1
        if errors:
            self.status_msg.setText(
                f"Pasted adjustments to {applied}/{len(targets)} image(s) ({len(errors)} failed: {errors[0]})"
            )
        else:
            self.status_msg.setText(f"Pasted adjustments to {applied} image(s)")

    def _apply_new_adjustments(self, adj: dict):
        self._flush_history()
        self.current_adj = A.normalize(adj)
        self._loading = True
        self.panel.set_adjustments(self.current_adj)
        self._loading = False
        self.auto_panel.clear_auto_edit_proposal()
        self.viewer.set_tool_points(self.panel.tool_points() if self._tool in ("control_points", "spots", "redeye") else [])
        if self._before_rgb is not None and self._before_geom_sig != self._geom_signature(self.current_adj):
            self._before_rgb = None
            self._before_geom_sig = None
        if self.current_path:
            self.model.set_edited(self.current_path, bool(A.modified_sections(self.current_adj)))
            self._sync_thumb_geom(self.current_path, self.current_adj)
        self._dirty = True
        self._undo_timer.start()
        self._autosave_timer.start()
        if self._full_res_active:
            # Render fast StageCache preview during live slider drags, then refine to 1:1 on idle
            self._request_preview(want_before=self._want_before(), full_res=False)
            self._full_res_timer.start(350)
        else:
            self._request_preview(want_before=self._want_before())
        self._update_actions()

    def _revert_to_original(self):
        targets = self._selected_records()
        if not targets:
            return
        reverted = 0
        errors: list[str] = []
        for rec in targets:
            if rec.path == self.current_path:
                dfl = A.default_adjustments()
                err = self._persist_current_sidecar(dfl)
                if err:
                    errors.append(f"{os.path.basename(rec.path)}: {err}")
                    continue
                self._forget_auto_undo(rec.path)
                self._apply_new_adjustments(dfl)
                reverted += 1
            else:
                dfl = A.default_adjustments()
                try:
                    SC.write_sidecar(rec.path, dfl, rating=rec.rating, label=rec.label, protected=rec.protected)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{os.path.basename(rec.path)}: {exc}")
                    continue
                adj_js = A.adjustments_to_json(dfl)
                rec.adjustments = adj_js
                self.catalog.update_meta(rec.path, adjustments=adj_js)
                self.model.set_edited(rec.path, False)
                self.model.set_rotation(rec.path, 0)
                self.model.set_flip(rec.path, False, False)
                self._forget_auto_undo(rec.path)
                reverted += 1
        if errors:
            self.status_msg.setText(
                f"Reverted {reverted}/{len(targets)} image(s) to original state ({len(errors)} failed: {errors[0]})"
            )
        else:
            self.status_msg.setText(f"Reverted {reverted} image(s) to original state")

    def _revert_to_saved(self):
        if not self.current_path:
            return
        side = SC.read_sidecar(self.current_path)
        adj = (side or {}).get("adjustments")
        if adj is None:
            return
        self._apply_new_adjustments(adj)
        self.status_msg.setText("Reverted to last saved state")

    def _save_adjustments_file(self):
        if not self.current_path:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Save Adjustments", "adjustments.dfadj.json",
                                           "Darkframe adjustments (*.dfadj.json *.json)")
        if f:
            try:
                SC.save_adjustment_file(f, self.current_adj)
            except OSError as exc:
                QMessageBox.warning(self, "Save Adjustments", f"Cannot save adjustments:\n{exc}")
                return
            self.status_msg.setText(f"Saved adjustments to {f}")

    def _load_adjustments_file(self):
        if not self.current_path:
            return
        f, _ = QFileDialog.getOpenFileName(self, "Load Adjustments", "",
                                           "Darkframe adjustments (*.dfadj.json *.json *.nka);;All files (*)")
        if not f:
            return
        try:
            adj = SC.load_adjustment_file(f)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Load Adjustments", f"Cannot load adjustments:\n{e}")
            return
        self._apply_new_adjustments(adj)
        self.status_msg.setText(f"Loaded adjustments from {os.path.basename(f)}")

    # ------------------------------------------------------------------
    # Rotate / tools / context menu
    # ------------------------------------------------------------------
    def _rotate(self, deg: int):
        targets = self._selected_records()
        if not targets:
            return
        rotated = 0
        errors: list[str] = []
        for rec in targets:
            if rec.path == self.current_path:
                new_adj = copy.deepcopy(self.current_adj)
                g = new_adj["geometry"]
                g["rotation"] = (int(g.get("rotation", 0)) + int(deg)) % 360
                err = self._persist_current_sidecar(new_adj)
                if err:
                    errors.append(f"{os.path.basename(rec.path)}: {err}")
                    continue
                self.current_adj = new_adj
                self._loading = True
                self.panel.set_adjustments(self.current_adj)
                self._loading = False
                self.model.set_edited(rec.path, bool(A.modified_sections(self.current_adj)))
                self.model.set_rotation(rec.path, g["rotation"])
                self._dirty = True
                self._undo_timer.start()
                self._autosave_timer.start()
                self._request_preview(want_before=self._want_before())
                rotated += 1
            else:
                side = SC.read_sidecar(rec.path) or {}
                adj = A.normalize(side.get("adjustments"))
                adj["geometry"]["rotation"] = (int(adj["geometry"].get("rotation", 0)) + int(deg)) % 360
                try:
                    SC.write_sidecar(rec.path, adj, rating=rec.rating, label=rec.label, protected=rec.protected)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{os.path.basename(rec.path)}: {exc}")
                    continue
                adj_js = A.adjustments_to_json(adj)
                rec.adjustments = adj_js
                self.catalog.update_meta(rec.path, adjustments=adj_js)
                self.model.set_edited(rec.path, bool(A.modified_sections(adj)))
                self.model.set_rotation(rec.path, adj["geometry"]["rotation"])
                rotated += 1
        if errors:
            self.status_msg.setText(
                f"Rotated {rotated}/{len(targets)} image(s) ({len(errors)} failed: {errors[0]})"
            )
        if self.stack.currentIndex() == 2:
            self._refresh_compare()
        self._update_actions()

    def _toggle_flip(self, axis: str):
        key = "flip_h" if axis == "h" else "flip_v"
        targets = self._selected_records()
        if not targets:
            return
        flipped = 0
        errors: list[str] = []
        for rec in targets:
            if rec.path == self.current_path:
                new_adj = copy.deepcopy(self.current_adj)
                g = new_adj["geometry"]
                g[key] = not bool(g.get(key, False))
                err = self._persist_current_sidecar(new_adj)
                if err:
                    errors.append(f"{os.path.basename(rec.path)}: {err}")
                    continue
                self.current_adj = new_adj
                self._loading = True
                self.panel.set_adjustments(self.current_adj)
                self._loading = False
                self.model.set_edited(rec.path, bool(A.modified_sections(self.current_adj)))
                self._sync_thumb_geom(rec.path, self.current_adj)
                self._dirty = True
                self._undo_timer.start()
                self._autosave_timer.start()
                self._request_preview(want_before=self._want_before())
                flipped += 1
            else:
                side = SC.read_sidecar(rec.path) or {}
                adj = A.normalize(side.get("adjustments"))
                adj["geometry"][key] = not bool(adj["geometry"].get(key, False))
                try:
                    SC.write_sidecar(rec.path, adj, rating=rec.rating, label=rec.label, protected=rec.protected)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{os.path.basename(rec.path)}: {exc}")
                    continue
                adj_js = A.adjustments_to_json(adj)
                rec.adjustments = adj_js
                self.catalog.update_meta(rec.path, adjustments=adj_js)
                self.model.set_edited(rec.path, bool(A.modified_sections(adj)))
                self._sync_thumb_geom(rec.path, adj)
                flipped += 1
        if errors:
            self.status_msg.setText(
                f"Flipped {flipped}/{len(targets)} image(s) ({len(errors)} failed: {errors[0]})"
            )
        if self.stack.currentIndex() == 2:
            self._refresh_compare()
        self._update_actions()

    def _show_thumb_context_menu(self, pos):
        targets = self._selected_records()
        if not targets:
            return
        menu = QMenu(self)
        menu.addAction("Open in Image Viewer", lambda: self._set_view_mode("viewer"))
        menu.addAction("2-Image Compare", lambda: self._set_view_mode("compare2"))
        menu.addAction("4-Image Compare", lambda: self._set_view_mode("compare4"))
        menu.addSeparator()
        rm = menu.addMenu("Rate")
        for a in self.rating_actions:
            rm.addAction(a)
        lm = menu.addMenu("Choose Label")
        for a in self.label_actions:
            lm.addAction(a)
        menu.addAction(self.act_protect)
        if self.current_path and self.model.voice_memo_for(self.current_path):
            menu.addAction(self.act_voice_memo)
        menu.addSeparator()
        menu.addAction(self.act_rot_cw)
        menu.addAction(self.act_rot_ccw)
        menu.addAction(self.act_rot_180)
        menu.addSeparator()
        menu.addAction(self.act_copy_adj)
        menu.addAction(self.act_copy_mod_adj)
        menu.addAction(self.act_paste_adj)
        menu.addAction(self.act_paste_sel_adj)
        menu.addAction(self.act_revert_orig)
        menu.addSeparator()
        if len(targets) >= 2:
            menu.addAction(self.act_merge_stack)
        menu.addAction(self.act_gpx_geotag)
        menu.addSeparator()
        am = menu.addMenu("Add to Album")
        albums = self.catalog.list_albums()
        paths = [r.path for r in targets]
        for alb in albums:
            am.addAction(alb["name"], lambda _=False, aid=alb["id"], ps=paths: (
                self.catalog.add_to_album(aid, ps), self.browser.refresh_albums(),
                self.status_msg.setText(f"Added {len(ps)} image(s) to album")))
        am.addSeparator()
        am.addAction("New Album…", lambda ps=paths: self._add_to_new_album(ps))
        if self._current_album_id is not None:
            menu.addAction("Remove from Current Album", lambda ps=paths: self._remove_from_current_album(ps))
        menu.addSeparator()
        menu.addAction(self.act_cut_files)
        menu.addAction(self.act_copy_files)
        menu.addAction(self.act_paste_files)
        menu.addAction(self.act_move_to)
        menu.addAction(self.act_copy_to)
        menu.addAction(self.act_rename)
        menu.addAction(self.act_batch_rename)
        menu.addAction(self.act_delete_files)
        menu.addAction(self.act_reveal_explorer)
        menu.addSeparator()
        menu.addAction(self.act_export)
        menu.addAction(self.act_export_info)
        menu.exec(self.thumb_view.viewport().mapToGlobal(pos))

    def _add_to_new_album(self, paths: list[str]):
        name, ok = QInputDialog.getText(self, "New Album", "Album name:")
        if ok and name.strip():
            aid = self.catalog.create_album(name.strip())
            self.catalog.add_to_album(aid, paths)
            self.browser.refresh_albums()
            self.status_msg.setText(f"Added {len(paths)} image(s) to album '{name.strip()}'")

    def _remove_from_current_album(self, paths: list[str]):
        if self._current_album_id is None:
            return
        self.catalog.remove_from_album(self._current_album_id, paths)
        self.browser.refresh_albums()
        self.open_album(self._current_album_id, self._current_album_name)

    def _panel_focus(self, section_key: str):
        sec = self.panel._sections.get(section_key)
        if sec:
            sec.set_expanded(True)
        self.tabs.setCurrentIndex(0)

    def _on_tool_requested(self, tool: str):
        if not self.current_path:
            self._update_actions()
            return
        tool = tool or ""
        if tool == self._tool and tool not in ("gray_point", "pick_black", "pick_gray", "pick_white"):
            tool = ""
        if self._tool == "crop" and tool != "crop":
            self.panel.set_crop_button(False)
            self.crop_bar.setVisible(False)
            self._crop_edit = None
            if tool:
                # Restore the cropped preview before entering another tool so
                # CP/spots/straighten sample what is actually saved.
                self._request_preview(want_before=self._want_before())
        if self._tool == "control_points" and tool != "control_points":
            self.viewer.set_cp_mask(None)
        self._tool = tool
        if tool == "crop":
            crop = self.current_adj["geometry"].get("crop") or [0.0, 0.0, 1.0, 1.0]
            self._crop_edit = list(crop)
            self._on_crop_aspect_changed(self.panel.current_crop_aspect())
            self.viewer.set_tool("crop", points=[], crop=self._crop_edit)
            self.crop_bar.setVisible(True)
            self.panel.set_crop_button(True)
            self._panel_focus("geometry")
            self._request_preview(want_before=False, crop_edit_mode=True)
        elif tool == "straighten":
            self.panel.set_tool_list(None)
            self.viewer.set_tool("straighten")
            self._panel_focus("geometry")
            self.status_msg.setText("Drag a line along a tilted horizon or vertical edge to straighten.")
        elif tool == "control_points":
            self.panel.set_tool_list("control_points")
            self.viewer.set_active_point_index(self.panel.selected_control_point_index())
            self.viewer.set_tool("control_points", points=self.panel.tool_points(), point_key="r")
            self._update_cp_mask()
            self.status_msg.setText("Click the image to place a Color Control Point; drag to move, right-click to delete.")
        elif tool == "spots":
            self.panel.set_tool_list("spots")
            self.viewer.set_brush_radius(float(self.current_adj.get("retouch", {}).get("brush_radius", 0.02)))
            self.viewer.set_tool("spots", points=self.panel.tool_points(), point_key="r")
            self.status_msg.setText("Click dust spots or drag freehand strokes to heal; drag pins to move, right-click to delete.")
        elif tool == "redeye":
            self.panel.set_tool_list("regions")
            self.viewer.set_redeye_radius(float(self.current_adj.get("portrait", {}).get("ui_red_eye_radius", 0.02)))
            self.viewer.set_tool("redeye", points=self.panel.tool_points(), point_key="r")
            self.status_msg.setText("Click red pupils to mark them for red-eye correction; right-click a pin to remove.")
        elif tool == "sample_curve":
            self.panel.set_tool_list(None)
            self.viewer.set_tool("sample_curve")
            self._panel_focus("levels_curves")
            self.status_msg.setText("Click on the photo to place an anchor point on the active Levels & Tone Curve.")
        elif tool == "sample_lch":
            self.panel.set_tool_list(None)
            self.viewer.set_tool("sample_lch")
            self._panel_focus("lch")
            self.status_msg.setText("Click on the photo to place an anchor point on the active LCH curve.")
        elif tool == "gray_point":
            self.panel.set_tool_list(None)
            self.viewer.set_tool("gray_point")
            self.status_msg.setText("Click a neutral gray area in the image to set the white balance.")
        elif tool in ("pick_black", "pick_gray", "pick_white"):
            self.panel.set_tool_list(None)
            self.viewer.set_tool(tool)
            lbl = {"pick_black": "black point", "pick_gray": "neutral midtone", "pick_white": "white point"}[tool]
            self.status_msg.setText(f"Click the image to sample the Levels & Curves {lbl}.")
        else:
            self.panel.set_tool_list(None)
            self.viewer.set_tool(None)
            self.viewer.set_cp_mask(None)
            if self._tool != "crop":
                self.status_msg.setText("")
            if self.current_path:
                self._request_preview(want_before=self._want_before())
        self.panel.set_active_tool(self._tool)
        self._update_actions()

    def _on_crop_aspect_changed(self, ratio):
        name = self.panel._aspect_combo.currentData()
        bidx = self.crop_bar_aspect.findData(name)
        if bidx >= 0 and self.crop_bar_aspect.currentIndex() != bidx:
            self.crop_bar_aspect.blockSignals(True)
            self.crop_bar_aspect.setCurrentIndex(bidx)
            self.crop_bar_aspect.blockSignals(False)
        if ratio == "original":
            iw, ih = self.viewer.image_size()
            r = (iw / ih) if (iw > 0 and ih > 0) else None
        elif isinstance(ratio, (int, float)) and ratio > 0:
            r = float(ratio)
        else:
            r = None
        self.viewer.set_crop_aspect(r)

    def _on_straighten_angle(self, deg: float):
        if not self.current_path:
            return
        cur = float(self.current_adj["geometry"].get("straighten", 0.0))
        new_ang = max(-45.0, min(45.0, round(cur + float(deg), 2)))
        self.current_adj["geometry"]["straighten"] = new_ang
        self._tool = ""
        self.viewer.set_tool(None)
        self.panel.set_active_tool("")
        self._apply_new_adjustments(self.current_adj)
        self.status_msg.setText(f"Straightened to {new_ang:+.2f}°")

    def _on_auto_contrast(self):
        if self._after_rgb is None or not self.current_path:
            return
        in_b, in_w = ops.auto_contrast_levels(self._after_rgb)
        adj = copy.deepcopy(self.current_adj)
        adj["levels_curves"]["in_black"] = in_b
        adj["levels_curves"]["in_white"] = in_w
        self._apply_new_adjustments(adj)
        self.status_msg.setText(f"Auto Contrast: black {int(in_b)}, white {int(in_w)}")

    def _geom_signature(self, adj: dict) -> tuple:
        g = (adj or {}).get("geometry") or {}
        return (
            int(g.get("rotation", 0)) % 360,
            bool(g.get("flip_h", False)),
            bool(g.get("flip_v", False)),
            bool(g.get("include_no_data", False)),
            tuple(round(float(v), 4) for v in (g.get("crop") or ())) if isinstance(g.get("crop"), (list, tuple)) else None,
            round(float(g.get("straighten", 0.0) or 0.0), 2),
            round(float(g.get("perspective_h", 0.0) or 0.0), 2),
            round(float(g.get("perspective_v", 0.0) or 0.0), 2),
        )

    def _get_baseline_rgb_for_auto_edit(self):
        """Return unedited baseline sRGB (respecting current rotation/crop) for Smart Auto-Edit."""
        if not self.current_path:
            return None
        gsig = self._geom_signature(self.current_adj)
        if self._before_rgb is not None and self._before_geom_sig == gsig:
            return self._before_rgb
        # Unedited/default viewing already has the original file preview in _after_rgb;
        # use it directly instead of decoding the RAW on the GUI thread.
        if self._after_rgb is not None and A.is_default(self.current_adj):
            return self._after_rgb
        try:
            img = self.service._get_image(
                self.current_path, self.service._cache_epoch, min(self.service.max_side, 1400)
            )
            geom_adj = A.default_adjustments()
            geom = (self.current_adj or {}).get("geometry") or {}
            geom_adj["geometry"]["rotation"] = int(geom.get("rotation", 0)) % 360
            geom_adj["geometry"]["flip_h"] = bool(geom.get("flip_h", False))
            geom_adj["geometry"]["flip_v"] = bool(geom.get("flip_v", False))
            geom_adj["geometry"]["include_no_data"] = bool(geom.get("include_no_data", False))
            geom_adj["geometry"]["crop"] = copy.deepcopy(geom.get("crop"))
            return pipeline.develop(img, geom_adj)
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Auto-edit baseline develop fallback: %s", exc)
            return self._after_rgb

    def _on_auto_ai_changed(self, enabled: bool, model: str) -> None:
        try:
            self.settings.setValue("auto_edit_ai_denoise", bool(enabled))
            self.settings.setValue("auto_edit_ai_model", "nind" if str(model) == "nind" else "nafnet")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Full Auto-Edit undo (Auto-Edit panel button)
    # ------------------------------------------------------------------
    _AUTO_UNDO_MAX = 40

    @staticmethod
    def _auto_undo_sidecar_candidates(path: str) -> list[str]:
        base, _ = os.path.splitext(path)
        out: list[str] = []
        seen: set[str] = set()
        for cand in (SC.sidecar_path(path), path + ".xmp", path + ".XMP",
                     base + ".xmp", base + ".XMP"):
            key = os.path.normcase(os.path.abspath(cand))
            if key in seen:
                continue
            seen.add(key)
            out.append(cand)
        return out

    def _capture_auto_undo_sidecars(self, path: str) -> dict:
        """Snapshot the raw XMP sidecar byte state so undo can restore/remove it exactly."""
        cands = self._auto_undo_sidecar_candidates(path)
        backups: dict[str, bytes] = {}
        for cand in cands:
            try:
                if os.path.isfile(cand):
                    with open(cand, "rb") as fh:
                        backups[cand] = fh.read()
            except OSError:
                pass
        return {"sidecar_candidates": cands, "sidecar_backups": backups}

    @staticmethod
    def _auto_undo_settings_key(path: str) -> str:
        import hashlib
        key = os.path.normcase(os.path.abspath(path)).encode("utf-8", "surrogatepass")
        return "auto_edit_undo/" + hashlib.sha1(key).hexdigest()

    @staticmethod
    def _encode_auto_undo_entry(entry: dict) -> str:
        backups = {str(p): base64.b64encode(bytes(b)).decode("ascii")
                   for p, b in (entry.get("sidecar_backups") or {}).items()}
        payload = {
            "path": entry.get("path", ""),
            "baseline_adj": entry.get("baseline_adj", {}),
            "applied_sig": entry.get("applied_sig", ""),
            "sidecar_candidates": list(entry.get("sidecar_candidates") or []),
            "sidecar_backups": backups,
            "saved_at": float(entry.get("saved_at", 0.0) or 0.0),
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def _decode_auto_undo_entry(raw) -> dict | None:
        if not isinstance(raw, str) or not raw:
            return None
        try:
            d = json.loads(raw)
            if not isinstance(d, dict):
                return None
            path = str(d.get("path") or "")
            base = d.get("baseline_adj")
            if not path or not isinstance(base, dict):
                return None
            backups: dict[str, bytes] = {}
            raw_backups = d.get("sidecar_backups")
            if isinstance(raw_backups, dict):
                for p, b in raw_backups.items():
                    if not isinstance(p, str) or not isinstance(b, str):
                        continue
                    try:
                        backups[p] = base64.b64decode(b.encode("ascii"))
                    except Exception:  # noqa: BLE001
                        continue
            cands = [str(c) for c in (d.get("sidecar_candidates") or []) if isinstance(c, str)]
            return {
                "path": path,
                "baseline_adj": A.normalize(base),
                "applied_sig": str(d.get("applied_sig") or ""),
                "sidecar_candidates": cands,
                "sidecar_backups": backups,
                "saved_at": float(d.get("saved_at", 0.0) or 0.0),
            }
        except Exception:  # noqa: BLE001
            return None

    def _load_auto_edit_undo(self) -> None:
        entries: dict[str, dict] = {}
        try:
            for key in self.settings.allKeys():
                if not str(key).startswith("auto_edit_undo/"):
                    continue
                entry = self._decode_auto_undo_entry(self.settings.value(key))
                if entry is not None:
                    entries[entry["path"]] = entry
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Could not load Auto-Edit undo records: %s", exc)
        self._auto_edit_undo = entries

    def _persist_auto_undo_entry(self, path: str) -> None:
        try:
            entry = self._auto_edit_undo.get(path)
            key = self._auto_undo_settings_key(path)
            if entry is None:
                self.settings.remove(key)
            else:
                self.settings.setValue(key, self._encode_auto_undo_entry(entry))
            self.settings.sync()
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Could not persist Auto-Edit undo record: %s", exc)

    def _prune_auto_edit_undo(self) -> None:
        entries = getattr(self, "_auto_edit_undo", None)
        if not entries or len(entries) <= self._AUTO_UNDO_MAX:
            return
        ordered = sorted(entries.items(),
                         key=lambda kv: float(kv[1].get("saved_at", 0.0) or 0.0),
                         reverse=True)
        keep = {p for p, _ in ordered[:self._AUTO_UNDO_MAX]}
        for p in list(entries.keys()):
            if p in keep:
                continue
            entries.pop(p, None)
            try:
                self.settings.remove(self._auto_undo_settings_key(p))
            except Exception:  # noqa: BLE001
                pass
        try:
            self.settings.sync()
        except Exception:  # noqa: BLE001
            pass

    def _forget_auto_undo(self, path: str) -> None:
        entries = getattr(self, "_auto_edit_undo", None)
        if not entries:
            return
        entries.pop(path, None)
        try:
            self.settings.remove(self._auto_undo_settings_key(path))
            self.settings.sync()
        except Exception:  # noqa: BLE001
            pass

    def _remember_auto_edit_baseline(self, path: str, new_adj: dict,
                                     baseline_adj: dict | None = None,
                                     sidecar_snapshot: dict | None = None) -> None:
        if not path:
            return
        try:
            new_sig = A.adjustments_to_json(A.normalize(new_adj))
            if baseline_adj is None:
                base_src = self.current_adj if path == self.current_path else A.default_adjustments()
            else:
                base_src = baseline_adj
            base_adj = A.normalize(copy.deepcopy(base_src))
        except Exception:  # noqa: BLE001
            return
        pre_sig = A.adjustments_to_json(base_adj)
        entries = getattr(self, "_auto_edit_undo", None)
        if entries is None:
            self._auto_edit_undo = entries = {}
        entry = entries.get(path)
        if entry is not None and entry.get("applied_sig") == pre_sig:
            # Another Auto-Edit over the same still-active Auto-Edit result:
            # keep the earliest pre-Auto-Edit baseline and sidecar snapshot.
            entry["applied_sig"] = new_sig
            entry["saved_at"] = time.time()
        else:
            snap = sidecar_snapshot if isinstance(sidecar_snapshot, dict) else None
            if snap is None:
                snap = self._capture_auto_undo_sidecars(path)
            entry = {
                "path": path,
                "baseline_adj": base_adj,
                "applied_sig": new_sig,
                "sidecar_candidates": list(snap.get("sidecar_candidates") or
                                           self._auto_undo_sidecar_candidates(path)),
                "sidecar_backups": dict(snap.get("sidecar_backups") or {}),
                "saved_at": time.time(),
            }
            entries[path] = entry
        self._persist_auto_undo_entry(path)
        self._prune_auto_edit_undo()

    def _auto_undo_available(self) -> bool:
        path = self.current_path
        if not path:
            return False
        if self._auto_edit_worker is not None and self._auto_edit_worker.isRunning():
            return False
        if self._batch_auto_worker is not None and self._batch_auto_worker.isRunning():
            return False
        entry = getattr(self, "_auto_edit_undo", {}).get(path)
        if entry is None:
            return False
        try:
            return A.adjustments_to_json(self.current_adj) == entry.get("applied_sig")
        except Exception:  # noqa: BLE001
            return False

    def _sync_auto_undo_button(self) -> None:
        if not hasattr(self, "auto_panel"):
            return
        try:
            self.auto_panel.set_auto_undo_enabled(self._auto_undo_available())
        except Exception:  # noqa: BLE001
            pass

    def _restore_auto_edit_sidecars(self, entry: dict,
                                    remove_created: bool = True) -> tuple[bool, bool, list[str]]:
        """Restore pre-Auto-Edit sidecar bytes and remove Auto-Edit-created sidecars."""
        backups = dict(entry.get("sidecar_backups") or {})
        candidates = list(entry.get("sidecar_candidates") or [])
        if not candidates:
            candidates = self._auto_undo_sidecar_candidates(str(entry.get("path") or ""))
        back_norm = {os.path.normcase(os.path.abspath(p)): (p, bytes(b))
                     for p, b in backups.items()}
        removed_created = False
        restored_existing = False
        errors: list[str] = []
        for cand in candidates:
            if not os.path.exists(cand):
                continue
            key = os.path.normcase(os.path.abspath(cand))
            if key in back_norm:
                continue
            if not remove_created:
                break
            try:
                os.remove(cand)
                removed_created = True
            except OSError as exc:
                errors.append(f"{os.path.basename(cand)}: {exc}")
        for key, (bp, data) in back_norm.items():
            cur = None
            try:
                if os.path.isfile(bp):
                    with open(bp, "rb") as fh:
                        cur = fh.read()
                if cur == data:
                    restored_existing = True
                    continue
                tmp = bp + f".{os.getpid()}.undo.tmp"
                try:
                    with open(tmp, "wb") as fh:
                        fh.write(data)
                    os.replace(tmp, bp)
                finally:
                    try:
                        if os.path.exists(tmp):
                            os.remove(tmp)
                    except OSError:
                        pass
                restored_existing = True
            except OSError as exc:
                errors.append(f"{os.path.basename(bp)}: {exc}")
        return removed_created, restored_existing, errors

    def _undo_auto_edit(self) -> None:
        path = self.current_path
        if not path:
            return
        entry = getattr(self, "_auto_edit_undo", {}).get(path)
        if entry is None:
            self.status_msg.setText("Nothing to undo — no Auto-Edit is active for this image.")
            self._sync_auto_undo_button()
            return
        if ((self._auto_edit_worker is not None and self._auto_edit_worker.isRunning())
                or (self._batch_auto_worker is not None and self._batch_auto_worker.isRunning())):
            self.status_msg.setText("Wait for Auto-Edit to finish before undoing.")
            return
        try:
            cur_sig = A.adjustments_to_json(self.current_adj)
        except Exception:  # noqa: BLE001
            cur_sig = ""
        if cur_sig != entry.get("applied_sig"):
            self.status_msg.setText("Manual edits changed this image — use Undo (Ctrl+Z) instead.")
            self._sync_auto_undo_button()
            return
        baseline = A.normalize(copy.deepcopy(entry.get("baseline_adj") or A.default_adjustments()))
        self._flush_history()
        target_sig = A.adjustments_to_json(baseline)
        idx = None
        for i in range(len(self._history) - 1, -1, -1):
            try:
                if A.adjustments_to_json(self._history[i]) == target_sig:
                    idx = i
                    break
            except Exception:  # noqa: BLE001
                continue
        if idx is not None:
            self._hist_index = idx
        else:
            # Switched away and back (history reset): make the baseline the undo point.
            self._history = [copy.deepcopy(baseline)]
            self._history_labels = ["Original"]
            self._hist_index = 0
        self._apply_history_state(baseline)
        self._autosave_timer.stop()
        rec_cur = self.current_record
        has_meta = bool(rec_cur is not None and (
            int(rec_cur.rating or 0) > 0 or int(rec_cur.label or 0) > 0
            or bool(rec_cur.protected) or SC.has_iptc(self._current_iptc)
            or bool(self._current_gps) or bool(self._snapshots)))
        removed, restored, errors = self._restore_auto_edit_sidecars(
            entry, remove_created=not has_meta)
        if (not restored) and ((not A.is_default(baseline)) or has_meta):
            if rec_cur is not None:
                try:
                    SC.write_sidecar(path, baseline,
                                     rating=rec_cur.rating, label=rec_cur.label,
                                     protected=rec_cur.protected,
                                     iptc=self._current_iptc,
                                     gps=self._current_gps if self._current_gps is not None else {},
                                     snapshots=self._snapshots)
                    restored = True
                    removed = False
                except Exception as exc:  # noqa: BLE001
                    errors.append(str(exc))
        rec = self.current_record
        adj_js = A.adjustments_to_json(baseline)
        if rec is not None:
            try:
                self.catalog.update_meta(rec.path, adjustments=adj_js)
            except Exception:  # noqa: BLE001
                pass
            rec.adjustments = adj_js
            self.model.set_edited(rec.path, bool(A.modified_sections(baseline)))
            self._sync_thumb_geom(rec.path, baseline)
        self._dirty = False
        self._forget_auto_undo(path)
        self.auto_panel.set_auto_edit_undone_message(removed_sidecar=removed,
                                                     restored_previous=restored)
        if removed:
            self.status_saved.setVisible(False)
        if errors:
            self.status_msg.setText(f"Auto-Edit undone with sidecar warning: {errors[0]}")
        else:
            self.status_msg.setText(
                "Auto-Edit undone — previous adjustments restored"
                + (" and the XMP sidecar it created was removed." if removed else ".")
            )
        self._update_actions()
        self._sync_auto_undo_button()

    def _run_auto_edit(self, mode: str, strength: float, include_straighten: bool,
                       apply_changes: bool = True,
                       ai_denoise: bool | None = None,
                       ai_model: str | None = None):
        if not self.current_path:
            self.status_msg.setText("Select an image first to run Auto-Edit.")
            return
        if self._auto_edit_worker is not None and self._auto_edit_worker.isRunning():
            self.status_msg.setText("Auto-Edit is already analyzing…")
            return
        if ai_denoise is None:
            ai_denoise = self.auto_panel.ai_denoise_enabled()
        if ai_model is None:
            ai_model = self.auto_panel.ai_model()
        self._auto_edit_gen += 1
        gen = self._auto_edit_gen
        path = self.current_path
        meta = self.current_meta or (rec_meta(self.current_record) if self.current_record else {})
        worker = SingleAutoEditWorker(
            gen, path, copy.deepcopy(self.current_adj), meta,
            mode=mode, strength=strength,
            include_straighten=include_straighten,
            include_card_crop=self.auto_panel.auto_crop_card_enabled(),
            max_side=min(int(getattr(self.service, "max_side", 1600) or 1600), 1400),
            parent=self,
            ai_denoise=bool(ai_denoise),
            ai_model=str(ai_model or "nafnet"),
        )
        self._auto_edit_worker = worker
        if ai_denoise:
            self.status_msg.setText(f"Analyzing image (AI Denoise: {'NIND UNet' if ai_model == 'nind' else 'NAFNet width-32'})…")
        else:
            self.status_msg.setText("Analyzing image…")

        def on_ready(rgen, rpath, proposal, err):
            if worker is self._auto_edit_worker:
                self._auto_edit_worker = None
            try:
                worker.deleteLater()
            except Exception:
                pass
            if rgen != self._auto_edit_gen or rpath != self.current_path:
                self._update_actions()
                return
            if err or proposal is None:
                self.status_msg.setText(f"Auto-Edit failed: {err or 'no proposal'}")
                self._update_actions()
                return
            self._finish_auto_edit_proposal(proposal, strength, apply_changes)

        worker.ready.connect(on_ready)
        worker.start()
        self._update_actions()

    def _finish_auto_edit_proposal(self, proposal, strength: float, apply_changes: bool):
        scene_lbl = AE.MODE_LABELS.get(proposal.used_mode, proposal.used_mode)
        if apply_changes:
            # Persist any pending manual pre-Auto-Edit edits first so the undo
            # baseline and its sidecar snapshot agree with the pre-Auto state.
            if self._dirty:
                self._flush_history()
                self._autosave_timer.stop()
                self._write_sidecar(silent=True)
            self._remember_auto_edit_baseline(self.current_path, proposal.adjustments)
            self._apply_new_adjustments(proposal.adjustments)
            self.auto_panel.set_auto_edit_proposal(proposal, applied=True)
            self.status_msg.setText(
                f"Auto-Edit applied ({scene_lbl}, {int(round(strength))}%) — "
                f"Undo Auto-Edit or Ctrl+Z to undo"
            )
        else:
            self.auto_panel.set_auto_edit_proposal(proposal, applied=False)
            self.status_msg.setText(
                f"Analyzed: {scene_lbl} · Focus {proposal.analysis.focus_label} · "
                f"{len(proposal.changes_summary)} proposed adjustment(s)"
            )
        self._update_actions()

    def _run_batch_auto_edit(self, mode: str, strength: float, include_straighten: bool,
                             include_card_crop: bool,
                             ai_denoise: bool | None = None,
                             ai_model: str | None = None):
        if ai_denoise is None:
            ai_denoise = self.auto_panel.ai_denoise_enabled()
        if ai_model is None:
            ai_model = self.auto_panel.ai_model()
        targets = self._selected_records()
        if not targets:
            self.status_msg.setText("Select one or more images to run Batch Auto-Edit.")
            return
        if self._batch_auto_worker is not None and self._batch_auto_worker.isRunning():
            self.status_msg.setText("Batch Auto-Edit is already running…")
            return
        if self.current_path and self._dirty:
            self._flush_history()
            self._save_if_dirty()
        # Snapshot each target's pre-Auto-Edit adjustments + raw sidecar state
        # before the background worker starts overwriting sidecars.
        batch_baselines: dict[str, dict] = {}
        for _rec in targets:
            try:
                _side = SC.read_sidecar(_rec.path)
                _base = (_side.get("adjustments") if isinstance(_side, dict) else None) or A.default_adjustments()
                _base = A.normalize(copy.deepcopy(_base))
            except Exception:  # noqa: BLE001
                _base = A.default_adjustments()
            batch_baselines[_rec.path] = {
                "baseline_adj": _base,
                "sidecar_snapshot": self._capture_auto_undo_sidecars(_rec.path),
            }
        paths = [r.path for r in targets]
        worker = BatchAutoEditWorker(
            paths, self.catalog.path, mode=mode, strength=strength,
            include_straighten=include_straighten, include_card_crop=include_card_crop,
            parent=self, ai_denoise=bool(ai_denoise), ai_model=str(ai_model or "nafnet"),
        )
        self._batch_auto_worker = worker
        _btoken = self._begin_status_task(f"Batch Auto-Edit ({len(paths)} photo(s))…", len(paths), worker.cancel)
        worker.progress.connect(lambda d, t: self._update_status_task(d, t, f"Batch Auto-Edit… ({d}/{t})", token=_btoken))

        def on_item(p: str, new_adj: dict, _summary: str):
            _base = batch_baselines.get(p)
            if _base is not None:
                self._remember_auto_edit_baseline(
                    p, new_adj, baseline_adj=_base.get("baseline_adj"),
                    sidecar_snapshot=_base.get("sidecar_snapshot"))
            row = self.model.row_for_path(p)
            if row >= 0:
                rec = self.model.record(row)
                if rec is not None:
                    rec.adjustments = A.adjustments_to_json(new_adj)
            self.model.set_edited(p, bool(A.modified_sections(new_adj)))
            self._sync_thumb_geom(p, new_adj)
            if p == self.current_path:
                self._apply_new_adjustments(new_adj)
            else:
                self._update_actions()

        def on_done(ok: int, errors: list):
            self._end_status_task(_btoken)
            self._batch_auto_worker = None
            self.auto_panel.clear_auto_edit_proposal()
            self._update_actions()
            try:
                worker.deleteLater()
            except Exception:
                pass
            if self.stack.currentIndex() == 2:
                self._refresh_compare()
            if errors:
                QMessageBox.warning(self, "Batch Auto-Edit",
                                    f"Completed {ok}/{len(paths)} images.\n\nErrors:\n" + "\n".join(errors[:8]))
            self.status_msg.setText(f"Batch Auto-Edit completed: {ok} of {len(paths)} image(s)")

        worker.itemUpdated.connect(on_item)
        worker.doneOk.connect(on_done)
        worker.start()
        self._update_actions()

    def _on_brush_scale_requested(self, factor: float):
        if self._tool == "spots":
            row = self.panel._rows.get(("retouch", "brush_radius"))
            if row is not None:
                cur = float(self.current_adj.get("retouch", {}).get("brush_radius", 0.02))
                nv = round(max(0.004, min(0.12, cur * float(factor))), 3)
                row.set_value(nv, emit=True)
                self.viewer.set_brush_radius(nv)
                self.status_msg.setText(f"Retouch Brush Size: {nv:.3f}")
        elif self._tool == "redeye":
            row = self.panel._rows.get(("portrait", "ui_red_eye_radius"))
            if row is not None:
                cur = float(self.current_adj.get("portrait", {}).get("ui_red_eye_radius", 0.02))
                nv = round(max(0.006, min(0.08, cur * float(factor))), 3)
                row.set_value(nv, emit=True)
                self.viewer.set_redeye_radius(nv)
                self.status_msg.setText(f"Red-Eye Radius: {nv:.3f}")
        elif self._tool == "control_points":
            pt = self.panel.selected_control_point()
            srow = self.panel._cp_sliders.get("r")
            if pt is not None and srow is not None:
                nv = round(max(0.02, min(0.80, float(pt.get("r", 0.15)) * float(factor))), 2)
                srow.set_value(nv, emit=True)
                self.status_msg.setText(f"Control Point Size: {nv:.2f}")

    def _on_cp_mask_toggled(self, on: bool):
        self._cp_show_mask = bool(on)
        self._update_cp_mask()

    def _update_cp_mask(self):
        if not self._cp_show_mask or self._tool != "control_points" or self._after_rgb is None:
            self.viewer.set_cp_mask(None)
            return
        pt = self.panel.selected_control_point()
        if pt is None:
            self.viewer.set_cp_mask(None)
            return
        self.viewer.set_cp_mask(ops.control_point_full_mask(self._after_rgb, pt))

    def _update_focus_box(self):
        box = (self.current_meta or {}).get("focus_box")
        if not box:
            self.viewer.set_focus_rect(None)
            return
        fx, fy, fw, fh = [float(v) for v in box]
        cx, cy = fx + fw / 2.0, fy + fh / 2.0
        g = self.current_adj.get("geometry", {})
        if not (self.current_adj.get("enabled") or {}).get("geometry", True):
            g = {}
        rot = int(g.get("rotation", 0)) % 360
        if rot == 90:
            cx, cy, fw, fh = 1.0 - cy, cx, fh, fw
        elif rot == 180:
            cx, cy = 1.0 - cx, 1.0 - cy
        elif rot == 270:
            cx, cy, fw, fh = cy, 1.0 - cx, fh, fw
        if g.get("flip_h"):
            cx = 1.0 - cx
        if g.get("flip_v"):
            cy = 1.0 - cy
        x0, y0 = cx - fw / 2.0, cy - fh / 2.0
        crop = g.get("crop")
        if crop and self._tool != "crop":
            cx0, cy0, cw, ch = [float(v) for v in crop]
            x0 = (x0 - cx0) / max(cw, 1e-4)
            y0 = (y0 - cy0) / max(ch, 1e-4)
            fw = fw / max(cw, 1e-4)
            fh = fh / max(ch, 1e-4)
        self.viewer.set_focus_rect((x0, y0, fw, fh))

    def _toggle_focus_box(self, checked=False):
        self.viewer.show_focus_box = bool(checked)
        self._update_focus_box()
        self.viewer.update()

    def _on_pixel_hovered(self, ix: int, iy: int, r: float, g: float, b: float):
        self.status_pixel.setText(f"({ix}, {iy})  R:{int(round(r)):3d} G:{int(round(g)):3d} B:{int(round(b)):3d}")
        self.status_pixel.setVisible(True)

    def _on_viewer_clicked(self, x: float, y: float):
        tool = self._tool
        if tool == "spots":
            self.panel.add_spot(x, y)
            self.viewer.set_tool_points(self.panel.tool_points())
        elif tool == "control_points":
            sample = None
            if self._after_rgb is not None:
                rgb = self._after_rgb
                h, w = rgb.shape[:2]
                ix, iy = int(np.clip(x * w, 0, w - 1)), int(np.clip(y * h, 0, h - 1))
                patch = rgb[max(0, iy - 2):iy + 3, max(0, ix - 2):ix + 3].reshape(-1, 3).mean(axis=0)
                sample = [float(c) for c in patch]
            self.panel.add_control_point(x, y, sample)
            self.viewer.set_active_point_index(self.panel.selected_control_point_index())
            self.viewer.set_tool_points(self.panel.tool_points())
            self._update_cp_mask()
        elif tool == "redeye":
            self.panel.add_red_eye_region(x, y)
            self.viewer.set_tool_points(self.panel.tool_points())
        elif tool == "gray_point":
            self.current_adj["white_balance"]["mode"] = "gray_point"
            self.current_adj["white_balance"]["gray_point"] = [round(x, 4), round(y, 4)]
            self._tool = ""
            self.viewer.set_tool(None)
            self.panel.set_active_tool("")
            self._loading = True
            self.panel.set_adjustments(self.current_adj)
            self._loading = False
            if self.current_path:
                self.model.set_edited(self.current_path, bool(A.modified_sections(self.current_adj)))
            self._dirty = True
            self._undo_timer.start()
            self._request_preview(want_before=self._want_before())
            self._autosave_timer.start()
            self._update_actions()
            self.status_msg.setText("White balance set from gray point")
        elif tool in ("pick_black", "pick_gray", "pick_white") and self._after_rgb is not None:
            r, g, b = ops.sample_rgb_patch(self._after_rgb, x, y)
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            adj = copy.deepcopy(self.current_adj)
            lc = adj["levels_curves"]
            if tool == "pick_black":
                lc["in_black"] = float(min(max(0, round(lum)), max(0, lc.get("in_white", 255) - 5)))
                msg = f"Levels black point set to {int(lc['in_black'])}"
            elif tool == "pick_white":
                lc["in_white"] = float(max(min(255, round(lum)), min(255, lc.get("in_black", 0) + 5)))
                msg = f"Levels white point set to {int(lc['in_white'])}"
            else:
                target = int(round((r + g + b) / 3.0))
                for ch, val in (("red", r), ("green", g), ("blue", b)):
                    vx = int(max(5, min(250, round(val))))
                    lc[ch] = [[0, 0], [vx, int(max(0, min(255, target)))], [255, 255]]
                msg = f"Levels neutral point balanced to {target}"
            self._tool = ""
            self.viewer.set_tool(None)
            self.panel.set_active_tool("")
            self._apply_new_adjustments(adj)
            self.status_msg.setText(msg)
        elif tool == "sample_curve" and self._after_rgb is not None:
            r, g, b = ops.sample_rgb_patch(self._after_rgb, x, y)
            v = self.panel.insert_levels_anchor(r, g, b)
            self.status_msg.setText(f"Added Levels & Curves anchor at level {v}")
        elif tool == "sample_lch" and self._after_rgb is not None:
            r, g, b = ops.sample_rgb_patch(self._after_rgb, x, y)
            xv = self.panel.insert_lch_anchor(r / 255.0, g / 255.0, b / 255.0)
            self.status_msg.setText(f"Added LCH anchor at position {int(round(xv * 100))}%")

    def _on_viewer_stroke_added(self, points: list):
        if self._tool != "spots":
            return
        self.panel.add_spot_stroke(points)
        self.viewer.set_tool_points(self.panel.tool_points())

    def _on_point_moved(self, index: int, x: float, y: float):
        self.panel.move_tool_point(index, x, y)
        self.viewer.set_active_point_index(self.panel.selected_control_point_index())
        self.viewer.set_tool_points(self.panel.tool_points())
        self._update_cp_mask()

    def _on_point_removed(self, index: int):
        self.panel.remove_tool_point(index)
        self.viewer.set_active_point_index(self.panel.selected_control_point_index())
        self.viewer.set_tool_points(self.panel.tool_points())
        self._update_cp_mask()

    def _on_crop_reset(self):
        if self._tool == "crop":
            self._crop_edit = [0.0, 0.0, 1.0, 1.0]
            self.viewer.set_crop(self._crop_edit)
            self.crop_hint.setText("Crop reset to full frame · Enter to apply, Esc to cancel")

    def _on_crop_changed(self, crop: list):
        if self._tool != "crop":
            return
        self._crop_edit = [float(c) for c in crop]
        txt = (f"Crop: {int(round(crop[2] * 100))}% × {int(round(crop[3] * 100))}% at "
               f"({int(round(crop[0] * 100))}%, {int(round(crop[1] * 100))}%)")
        self._loading = True
        self.panel._crop_info.setText(txt)
        self.crop_hint.setText(txt + "  ·  Enter to apply, Esc to cancel")
        self._loading = False

    def _on_crop_committed(self):
        if self._tool != "crop":
            return
        crop = self._crop_edit or [0.0, 0.0, 1.0, 1.0]
        if crop[2] >= 0.999 and crop[3] >= 0.999:
            crop = None
        self.current_adj["geometry"]["crop"] = crop
        self._tool = ""
        self._crop_edit = None
        self.viewer.set_tool(None)
        self.crop_bar.setVisible(False)
        self.panel.set_crop_button(False)
        self.panel.set_active_tool("")
        self._loading = True
        self.panel.set_adjustments(self.current_adj)
        self._loading = False
        if self.current_path:
            self.model.set_edited(self.current_path, bool(A.modified_sections(self.current_adj)))
            self._sync_thumb_geom(self.current_path, self.current_adj)
        self._dirty = True
        self._undo_timer.start()
        self._autosave_timer.start()
        if self._full_res_active:
            # Render fast StageCache preview during live slider drags, then refine to 1:1 on idle
            self._request_preview(want_before=self._want_before(), full_res=False)
            self._full_res_timer.start(350)
        else:
            self._request_preview(want_before=self._want_before())
        self._update_actions()
        self.status_msg.setText("Crop applied")

    def _on_crop_cancelled(self):
        if self._tool != "crop":
            return
        self._tool = ""
        self._crop_edit = None
        self.viewer.set_tool(None)
        self.crop_bar.setVisible(False)
        self.panel.set_crop_button(False)
        self.panel.set_active_tool("")
        self._request_preview(want_before=self._want_before())
        self._update_actions()
        self.status_msg.setText("Crop cancelled")

    def _choose_dust_ref(self):
        if not self.current_path:
            return
        f, _ = QFileDialog.getOpenFileName(self, "Dust Off Reference Image", os.path.dirname(self.current_path),
                                           "Images (*.nef *.nrw *.jpg *.jpeg *.tif *.tiff *.png)")
        if f:
            self.panel.set_dust_ref(f)
            self.current_adj["retouch"].setdefault("dust_off", {})["ref"] = f
            self._dirty = True
            self._undo_timer.start()
            self._autosave_timer.start()
            self._request_preview(want_before=self._want_before())
            self.status_msg.setText(f"Dust Off reference: {os.path.basename(f)}")

    # ------------------------------------------------------------------
    # View options
    # ------------------------------------------------------------------
    def _want_before(self) -> bool:
        return bool(
            self.act_before_after.isChecked()
            or self.act_before_after_sbs.isChecked()
            or self.act_show_original.isChecked()
        )

    def _set_view_mode(self, mode: str):
        if mode not in ("compare2", "compare4") and self._compare_active_path is not None:
            self._compare_active_path = None
            if self.current_record is not None:
                rm = self.current_meta or rec_meta(self.current_record)
                self.info_label.setText(fmt_meta(rm))
                self.shooting_strip.setText(_shooting_summary(rm) or self.current_record.name)
            self._update_actions()
        if mode == "viewer":
            self.stack.setCurrentIndex(1)
            self.act_view_viewer.setChecked(True)
            self._util_thumb_box.setVisible(False)
            self._util_zoom_box.setVisible(True)
            if self.current_path is None:
                idxs = self.thumb_view.selectionModel().selectedIndexes()
                if idxs:
                    rec = self.model.record(idxs[0].row())
                    if rec:
                        self._select_path(rec.path)
                elif self.model.rowCount() > 0:
                    rec = self.model.record(0)
                    if rec:
                        self._select_path(rec.path)
            self.model.prefetch(36)
        elif mode in ("compare2", "compare4"):
            self.compare.set_mode(2 if mode == "compare2" else 4)
            self.stack.setCurrentIndex(2)
            (self.act_compare2 if mode == "compare2" else self.act_compare4).setChecked(True)
            self._util_thumb_box.setVisible(False)
            self._util_zoom_box.setVisible(False)
            self._refresh_compare()
        else:
            self.stack.setCurrentIndex(0)
            self.thumb_view.set_list_mode(mode == "list")
            self._util_thumb_box.setVisible(mode != "list")
            self._util_zoom_box.setVisible(False)
            if mode == "list":
                self.act_view_list.setChecked(True)
            else:
                self.act_view_grid.setChecked(True)
            self.model.prefetch(36)
            self.thumb_view.refresh_layout()
        self._mark_layout_dirty()

    def _toggle_filmstrip(self, checked=False):
        self.filmstrip.setVisible(bool(checked))
        self._mark_layout_dirty()

    def _apply_filmstrip_orientation(self, vertical: bool):
        """Move the filmstrip between bottom row and right column without changing view mode."""
        vertical = bool(vertical)
        self.act_film_h.setChecked(not vertical)
        self.act_film_v.setChecked(vertical)
        if vertical == self._film_vertical:
            return
        self._film_vertical = vertical
        self._viewer_col.removeWidget(self.filmstrip)
        self._viewer_row.removeWidget(self.filmstrip)
        if vertical:
            self._viewer_row.addWidget(self.filmstrip, 0)
            self.filmstrip.setFlow(QListWidget.TopToBottom)
            self.filmstrip.setMinimumHeight(0)
            self.filmstrip.setMaximumHeight(16777215)
            self.filmstrip.setFixedWidth(108)
            self._style_filmstrip(vertical=True)
        else:
            self._viewer_col.addWidget(self.filmstrip)
            self.filmstrip.setFlow(QListWidget.LeftToRight)
            self.filmstrip.setMinimumWidth(0)
            self.filmstrip.setMaximumWidth(16777215)
            self.filmstrip.setFixedHeight(96)
            self._style_filmstrip(vertical=False)

    def _set_filmstrip_vertical(self, vertical: bool):
        vertical = bool(vertical)
        self.act_film_h.setChecked(not vertical)
        self.act_film_v.setChecked(vertical)
        # In Darkframe, clicking Horizontal/Vertical Filmstrip switches to Viewer with filmstrip shown
        if not self.act_filmstrip.isChecked():
            self.act_filmstrip.blockSignals(True)
            self.act_filmstrip.setChecked(True)
            self.act_filmstrip.blockSignals(False)
        if self.stack.currentIndex() != 1:
            self._set_view_mode("viewer")
        self._apply_filmstrip_orientation(vertical)
        self.filmstrip.setVisible(bool(self.act_filmstrip.isChecked()))
        self._mark_layout_dirty()

    def _toggle_stack_pairs(self, checked=False):
        self.model.set_stack("raw_jpeg" if checked else "off")
        self.settings.setValue("stack_pairs", bool(checked))
        self._sync_filmstrip()
        self.status_msg.setText("Stacking RAW + JPEG pairs" if checked else "Stacking off")

    def _toggle_group_bursts(self, checked=False):
        iv = _cfg_float(self.settings.value("burst_interval_s", 5.0), 5.0, 0.5, 120.0)
        self.model.set_group_bursts(bool(checked), interval_s=iv)
        self._sync_filmstrip()
        self.status_msg.setText(
            f"Grouping burst sequences (≤{iv:g}s)" if checked else "Burst sequence grouping off"
        )

    # ------------------------------------------------------------------
    # Compare viewers (2-up / 4-up)
    # ------------------------------------------------------------------
    def _compare_targets(self) -> list[str]:
        n = self.compare.mode()
        sel: list[str] = []
        for idx in sorted(self.thumb_view.selectionModel().selectedIndexes(), key=lambda i: i.row()):
            rec = self.model.record(idx.row())
            if rec and rec.path not in sel:
                sel.append(rec.path)
        paths = sel[:n]
        if len(paths) < n:
            total = self.model.rowCount()
            start = 0
            if self.current_path and self.model.row_for_path(self.current_path) >= 0:
                start = self.model.row_for_path(self.current_path)
            i = 0
            while len(paths) < n and i < total:
                rec = self.model.record((start + i) % total)
                if rec and rec.path not in paths:
                    paths.append(rec.path)
                i += 1
        return paths

    def _refresh_compare(self):
        self._compare_serial += 1
        serial = self._compare_serial
        paths = self._compare_targets()
        self._compare_paths = paths
        self._compare_meta = {p: m for p, m in self._compare_meta.items() if p in paths}
        if self._compare_active_path not in paths:
            self._compare_active_path = paths[0] if paths else None
        # Cap per-pane decode resolution so 2-Up / 4-Up Compare stay fast even at 4000px preview setting
        pane_max = min(self.service.max_side, 2000 if self.compare.mode() == 2 else 1400)
        for i in range(self.compare.pane_count()):
            if i < len(paths):
                p = paths[i]
                if p == self.current_path and self._after_rgb is not None:
                    # Reuse the already-developed current preview immediately (0 ms wait!)
                    self._on_compare_rendered(
                        f"{serial}|{i}|{p}", (self._after_rgb, dict(self.current_meta or {})), ""
                    )
                    continue
                live_adj = copy.deepcopy(self.current_adj) if p == self.current_path else None
                self.compare.set_pane_placeholder(i, "Rendering…")
                self._compare_pool.submit(self._compare_worker, serial, i, p, live_adj, pane_max)
            else:
                self.compare.set_pane_placeholder(i, "Select more images")

    def _compare_worker(self, serial: int, index: int, path: str,
                        live_adj: dict | None = None, max_side: int | None = None):
        if serial != self._compare_serial:
            return
        try:
            if live_adj is not None:
                adj = live_adj
            else:
                side = SC.read_sidecar(path)
                adj = (side or {}).get("adjustments")
            out = None
            meta: dict = {}
            ext = os.path.splitext(path)[1].lower()
            if ext in RAW_EXTS:
                norm = A.normalize(adj) if adj else None
                if norm is None or A.is_default(norm):
                    orig = load_embedded_preview(path, max_side=int(max_side or self.service.max_side))
                    if orig is not None:
                        out = orig.rgb
                        meta = dict(orig.meta or {})
            if out is None:
                img = load_image(path, max_side=int(max_side or self.service.max_side))
                if serial != self._compare_serial:
                    return
                out = pipeline.develop(img, A.normalize(adj) if adj else None)
                meta = dict(img.meta or {})
            if serial != self._compare_serial:
                return
            try:
                self.compareRendered.emit(f"{serial}|{index}|{path}", (out, meta), "")
            except RuntimeError:
                pass
        except Exception as e:  # noqa: BLE001
            if serial == self._compare_serial:
                try:
                    self.compareRendered.emit(f"{serial}|{index}|{path}", None, str(e))
                except RuntimeError:
                    pass

    def _on_compare_rendered(self, token: str, payload, err: str):
        try:
            serial_s, idx_s, path = token.split("|", 2)
            serial, idx = int(serial_s), int(idx_s)
        except ValueError:
            return
        if serial != self._compare_serial:
            return
        # A pane drop can replace the expected path within the same serial; a
        # slower earlier render for the old path must never overwrite it.
        if 0 <= idx < len(self._compare_paths) and self._compare_paths[idx] and self._compare_paths[idx] != path:
            return
        caption = os.path.basename(path)
        if payload is None:
            self.compare.set_pane_placeholder(idx, f"Cannot render: {err[:80]}")
            return
        if isinstance(payload, tuple) and len(payload) == 2:
            rgb, meta = payload
        else:
            rgb, meta = payload, None
        row = self.model.row_for_path(path)
        rec = self.model.record(row) if row >= 0 else None
        if not meta:
            meta = self._compare_meta.get(path) or (rec_meta(rec) if rec is not None else {})
        if meta:
            self._compare_meta[path] = meta
        cam = meta.get("model") or meta.get("camera") or ""
        w_meta = meta.get("width")
        h_meta = meta.get("height")
        sz_str = f"{w_meta}×{h_meta}" if (w_meta and h_meta) else meta.get("image_size", "")
        parts = [cam, meta.get("shutter") or "",
                 f"f/{meta.get('aperture')}" if meta.get("aperture") else "",
                 f"ISO {meta.get('iso')}" if meta.get("iso") else "",
                 sz_str]
        self.compare.set_pane_image(
            idx, path, rgb, caption, " · ".join(p for p in parts if p),
            rating=(rec.rating if rec else 0),
            label=(rec.label if rec else 0),
        )

    def _on_compare_pane_dropped(self, pane_idx: int, path: str):
        if not os.path.isfile(path) or not (0 <= pane_idx < self.compare.pane_count()):
            return
        while len(self._compare_paths) <= pane_idx:
            self._compare_paths.append("")
        self._compare_paths[pane_idx] = path
        self._compare_active_path = path
        pane_max = min(self.service.max_side, 2000 if self.compare.mode() == 2 else 1400)
        if path == self.current_path and self._after_rgb is not None:
            self._on_compare_rendered(
                f"{self._compare_serial}|{pane_idx}|{path}",
                (self._after_rgb, dict(self.current_meta or {})),
                "",
            )
        else:
            live_adj = copy.deepcopy(self.current_adj) if path == self.current_path else None
            self.compare.set_pane_placeholder(pane_idx, "Rendering…")
            self._compare_pool.submit(self._compare_worker, self._compare_serial, pane_idx, path, live_adj, pane_max)
        self.status_msg.setText(f"Loaded {os.path.basename(path)} into Compare pane {pane_idx + 1}")

    def _on_compare_active_changed(self, path: str):
        """Clicking a pane in 2-Up / 4-Up Compare updates Info, Rating, Label & Protect context."""
        row = self.model.row_for_path(path)
        if row < 0:
            return
        rec = self.model.record(row)
        if rec is None:
            return
        self._compare_active_path = path
        meta = (
            self._compare_meta.get(path)
            or (self.current_meta if path == self.current_path and self.current_meta else None)
            or rec_meta(rec)
        )
        self.info_label.setText(fmt_meta(meta))
        self.shooting_strip.setText(_shooting_summary(meta) or rec.name)
        self.quick_star_bar.set_rating(int(rec.rating or 0))
        self.quick_label_bar.set_label(int(rec.label or 0))
        self.act_protect.blockSignals(True)
        self.act_protect.setChecked(bool(rec.protected))
        self.act_protect.blockSignals(False)
        self.status_msg.setText(f"Compare active: {rec.name}")

    def _on_compare_activated(self, path: str):
        self._select_path(path)
        self._set_view_mode("viewer")

    def _toggle_before_after(self, checked=False):
        on = bool(checked)
        self.viewer.before_after = on
        if on:
            self.viewer.before_after_side_by_side = False
            self.viewer.show_original = False
            self.act_before_after_sbs.blockSignals(True)
            self.act_before_after_sbs.setChecked(False)
            self.act_before_after_sbs.blockSignals(False)
            self.act_show_original.blockSignals(True)
            self.act_show_original.setChecked(False)
            self.act_show_original.blockSignals(False)
            if self.current_path:
                self._request_preview(want_before=True)
        elif not self._want_before():
            self._before_rgb = None
            self._before_geom_sig = None
            self.viewer.set_before_image(None)
        self.viewer.update()

    def _toggle_before_after_sbs(self, checked=False):
        on = bool(checked)
        self.viewer.before_after = on
        self.viewer.before_after_side_by_side = on
        self.act_before_after.blockSignals(True)
        self.act_before_after.setChecked(False)
        self.act_before_after.blockSignals(False)
        if on:
            self.viewer.show_original = False
            self.act_show_original.blockSignals(True)
            self.act_show_original.setChecked(False)
            self.act_show_original.blockSignals(False)
            if self.current_path:
                self._request_preview(want_before=True)
        self.viewer.update()

    def _toggle_show_original(self, checked=False):
        on = bool(checked)
        self.viewer.show_original = on
        if on and self.current_path:
            self._request_preview(want_before=True)
        self.viewer.update()

    def _toggle_overlay_grid(self, checked=False):
        self.viewer.show_grid = bool(checked)
        self.viewer.update()

    def _toggle_lost_highlights(self, checked=False):
        self.viewer.show_highlights = bool(checked)
        self.histogram.set_clip_toggles(self.viewer.show_shadows, self.viewer.show_highlights)
        self.viewer.update()

    def _toggle_lost_shadows(self, checked=False):
        self.viewer.show_shadows = bool(checked)
        self.histogram.set_clip_toggles(self.viewer.show_shadows, self.viewer.show_highlights)
        self.viewer.update()

    def _set_soft_proof(self, space: str):
        self.viewer.set_soft_proof(space)
        lbl = dict(icc.SOFT_PROOF_SPACES).get(space, space)
        self.status_msg.setText(f"Soft Proofing: {lbl}")

    def _toggle_gamut_warning(self, checked=False):
        self.viewer.set_gamut_warning(bool(checked))
        self.status_msg.setText("Out-of-Gamut Warning ON" if checked else "Out-of-Gamut Warning OFF")

    def _on_zoom_changed(self, percent: float):
        self.status_zoom.setText(f"{percent:.0f}%")
        self.status_zoom.setVisible(True)
        if self.viewer._fit:
            self._full_res_timer.stop()
            _was_full = bool(self._full_res_active or self.current_meta.get("is_full_res"))
            if self._full_res_active:
                self._full_res_active = False
                self._pending_native_100 = False
                self.service.evict_full_res()
            if _was_full and self.current_path and self.stack.currentIndex() == 1:
                # Drop the full-res frame/status and go back to a scaled preview at Fit.
                self._request_preview(want_before=self._want_before(), full_res=False)
        elif (self.stack.currentIndex() == 1 and self.viewer.isVisible()
              and self.current_path and self.current_meta.get("is_scaled_preview")
              and not self._full_res_active and percent >= 99.0):
            self._pending_native_100 = abs(percent - 100.0) <= 1.0
            self._full_res_timer.start(220)
        if not hasattr(self, "zoom_combo"):
            return
        cb = self.zoom_combo
        cb.blockSignals(True)
        # Remove any previous custom non-preset entry
        custom_idx = cb.findData("custom")
        if custom_idx >= 0:
            cb.removeItem(custom_idx)
        if self.viewer._fit:
            target = "short" if self.viewer._fit_short_edge else "fit"
            idx = cb.findData(target)
            if idx >= 0:
                cb.setCurrentIndex(idx)
        else:
            z = percent / 100.0
            matched = -1
            for i in range(cb.count()):
                d = cb.itemData(i)
                if isinstance(d, (int, float)) and abs(float(d) - z) <= 0.008:
                    matched = i
                    break
            if matched >= 0:
                cb.setCurrentIndex(matched)
            else:
                cb.addItem(f"{percent:.0f}%", "custom")
                cb.setCurrentIndex(cb.count() - 1)
        cb.blockSignals(False)

    def _toggle_fullscreen(self, checked=False):
        if checked:
            self.showFullScreen()
        else:
            self.showNormal()

    # ------------------------------------------------------------------
    # Slideshow
    # ------------------------------------------------------------------
    def _open_slideshow_options(self):
        dlg = SlideshowOptionsDialog(self, self._slideshow_opts)
        try:
            if dlg.exec() != SlideshowOptionsDialog.Accepted:
                return
            opts = dlg.values()
            start_now = bool(dlg.start_immediately)
        finally:
            dlg.deleteLater()
        self._slideshow_opts = opts
        for k, v in self._slideshow_opts.items():
            self.settings.setValue(f"slideshow_{k}", v)
        self._slideshow_opts["interval_s"] = _cfg_float(self._slideshow_opts.get("interval_s"), 3.0, 1.0, 60.0)
        self._slideshow_timer.setInterval(int(round(self._slideshow_opts["interval_s"] * 1000)))
        if start_now:
            self._start_slideshow()

    def _toggle_slideshow(self):
        if self._slideshow_active:
            self._stop_slideshow()
        else:
            self._start_slideshow()

    def _update_slideshow_hud(self, meta: dict):
        if not self._slideshow_opts.get("overlay"):
            self.viewer.set_slideshow_overlay(None)
            return
        name = meta.get("file") or (os.path.basename(self.current_path) if self.current_path else "")
        summ = _shooting_summary(meta)
        txt = f"{name}   ·   {summ}" if summ else name
        self.viewer.set_slideshow_overlay(txt)

    def _start_slideshow(self):
        if self.model.rowCount() == 0:
            return
        self._set_view_mode("viewer")
        if self._slideshow_active:
            return
        self._slideshow_active = True
        self.act_slideshow.setText("Stop S&lideshow")
        self._slideshow_timer.setInterval(
            int(round(_cfg_float(self._slideshow_opts.get("interval_s"), 3.0, 1.0, 60.0) * 1000))
        )
        self._slideshow_timer.start()
        if self.current_meta:
            self._update_slideshow_hud(self.current_meta)
        elif self.current_record is not None:
            self._update_slideshow_hud(rec_meta(self.current_record))
        if self._slideshow_opts.get("fullscreen"):
            self.act_fullscreen.setChecked(True)
            self.showFullScreen()
        self.status_msg.setText("Slideshow running — press Esc to stop")

    def _slideshow_next(self):
        if not self._slideshow_active:
            return
        total = self.model.rowCount()
        if total <= 0:
            self._stop_slideshow()
            return
        row = self.model.row_for_path(self.current_path) if self.current_path else -1
        nrow = row + 1
        if nrow >= total:
            if not self._slideshow_opts.get("loop", True):
                self._stop_slideshow()
                return
            nrow = 0
        rec = self.model.record(nrow)
        if rec:
            self._select_path(rec.path)

    def _stop_slideshow(self):
        if not self._slideshow_active:
            return
        self._slideshow_active = False
        self._slideshow_timer.stop()
        self._stop_voice_memo()
        self.viewer.set_slideshow_overlay(None)
        self.act_slideshow.setText("S&lideshow")
        if self.isFullScreen():
            self.act_fullscreen.setChecked(False)
            self.showNormal()

    # ------------------------------------------------------------------
    # Export / Print / Options
    # ------------------------------------------------------------------
    def _export_targets(self) -> list[str]:
        idxs = self.thumb_view.selectionModel().selectedIndexes()
        paths = []
        seen = set()
        for idx in idxs:
            rec = self.model.record(idx.row())
            if rec and rec.path not in seen:
                seen.add(rec.path)
                paths.append(rec.path)
        if not paths and self.current_path:
            paths = [self.current_path]
        if self.current_path in paths:
            paths.remove(self.current_path)
            paths.insert(0, self.current_path)
        return paths

    def _defaults_for_export(self) -> dict:
        last_dest = str(self.settings.value("export_dest_dir", "") or "")
        if last_dest and not os.path.isdir(last_dest):
            last_dest = ""
        return {
            "dest_dir": last_dest,
            "format": self.settings.value("export_format", "jpeg"),
            "quality": _cfg_int(str(self.settings.value("export_quality", 92)), 92, 1, 100),
            "bit_depth": _cfg_int(str(self.settings.value("export_bit_depth", 8)), 8),
            "jpeg_subsampling": _cfg_int(str(self.settings.value("export_jpeg_subsampling", 1)), 1, 0, 2),
            "tiff_compression": self.settings.value("export_tiff_compression", "lzw"),
            "color_space": self.settings.value("export_color_space", "srgb"),
            "dpi": _cfg_int(str(self.settings.value("export_dpi", 300)), 300, 72, 1200),
            "output_sharpen": self.settings.value("export_output_sharpen", "none"),
            "demosaic": self.settings.value("export_demosaic", "default"),
            "subfolder": self.settings.value("export_subfolder", "none"),
            "conflict": self.settings.value("export_conflict", "rename"),
            "suffix": self.settings.value("export_suffix", "_edited"),
            "template": self.settings.value("export_template", ""),
            "apply": bool(self.settings.value("export_apply", True, type=bool)),
            "embed_icc": bool(self.settings.value("export_embed_icc", True, type=bool)),
            "copy_exif": bool(self.settings.value("export_copy_exif", True, type=bool)),
            "copy_gps": bool(self.settings.value("export_copy_gps", True, type=bool)),
            "copy_iptc": bool(self.settings.value("export_copy_iptc", True, type=bool)),
        }

    def _persist_export_settings(self, values: dict) -> None:
        for key in ("dest_dir", "format", "quality", "bit_depth", "jpeg_subsampling", "tiff_compression",
                    "color_space", "dpi", "output_sharpen", "demosaic", "subfolder", "conflict",
                    "suffix", "template", "apply",
                    "embed_icc", "copy_exif", "copy_gps", "copy_iptc"):
            if key in values:
                self.settings.setValue(f"export_{key}", values[key])

    def _export(self):
        paths = self._export_targets()
        if not paths:
            QMessageBox.information(self, "Export", "Select one or more images first.")
            return
        dlg = ExportDialog(self, paths, self._defaults_for_export())
        try:
            if dlg.exec() != ExportDialog.Accepted:
                return
            values = dlg.values()
            self._persist_export_settings(values)
            self._run_export(paths, values, dlg)
        finally:
            dlg.deleteLater()

    def _save_as(self):
        paths = [self.current_path] if self.current_path else []
        if not paths:
            return
        dlg = ExportDialog(self, paths, self._defaults_for_export())
        dlg.setWindowTitle("Save As")
        try:
            if dlg.exec() != ExportDialog.Accepted:
                return
            values = dlg.values()
            self._persist_export_settings(values)
            self._run_export(paths, values, dlg)
        finally:
            dlg.deleteLater()

    def _run_export(self, paths: list[str], values: dict, dlg: ExportDialog):
        self._flush_history()
        jobs = []
        cur_adj = self.current_adj
        for i, p in enumerate(paths):
            if p == self.current_path:
                adj = cur_adj
            else:
                side = SC.read_sidecar(p)
                adj = (side or {}).get("adjustments")
                if adj is None:
                    adj = A.default_adjustments()
            dust = None
            if (adj.get("retouch") or {}).get("dust_off", {}).get("ref"):
                dust = adj["retouch"]["dust_off"]["ref"]
            jobs.append({
                "path": p, "dest": dlg.dest_for(p, values, i), "adj": adj, "fmt": values["format"],
                "quality": values["quality"], "bit_depth": values["bit_depth"],
                "resize": values["resize"], "apply": values["apply"],
                "dust_ref": dust if values["apply"] else None,
                "color_space": values.get("color_space", "srgb"),
                "embed_icc": values.get("embed_icc", True),
                "copy_exif": values.get("copy_exif", True),
                "copy_gps": values.get("copy_gps", True),
                "copy_iptc": values.get("copy_iptc", True),
                "output_sharpen": values.get("output_sharpen", "none"),
                "demosaic": values.get("demosaic", "default"),
                "dpi": values.get("dpi", 300),
                "jpeg_subsampling": values.get("jpeg_subsampling", 1),
                "tiff_compression": values.get("tiff_compression", "lzw"),
                "conflict": values.get("conflict", "rename"),
            })
        if self._export_worker is not None and self._export_worker.isRunning():
            QMessageBox.information(self, "Export", "An export job is already running in the background.")
            return
        worker = BatchExportWorker(jobs, parent=self)
        skipped = worker.skipped_count
        total_run = len(worker.jobs)
        if total_run == 0:
            self.status_msg.setText(
                f"Export skipped all {skipped} existing image(s) in {values['dest_dir']}"
                if skipped else "Nothing to export."
            )
            return
        self._export_worker = worker
        _etoken = self._begin_status_task(
            f"Exporting {total_run} image(s) ({worker.max_workers} threads)…",
            total_run,
            worker.cancel,
        )
        worker.progress.connect(
            lambda i: self._update_status_task(i, total_run, f"Exporting… ({i}/{total_run})", token=_etoken)
        )

        def finished(ok: int, errors: list):
            self._end_status_task(_etoken)
            skip_note = f" ({skipped} skipped)" if skipped else ""
            msg = (
                f"Exported {ok} of {worker.total_requested} image"
                f"{'s' if worker.total_requested != 1 else ''}{skip_note} to {values['dest_dir']}"
            )
            if errors:
                QMessageBox.warning(self, "Export", msg + "\n\nErrors:\n" + "\n".join(errors[:10]))
            self.status_msg.setText(msg)
            self._export_worker = None
            try:
                worker.deleteLater()
            except Exception:
                pass

        worker.doneOk.connect(finished)
        worker.start()

    def _print(self):
        targets = self._export_targets()
        if not targets:
            return
        if self._print_worker is not None and self._print_worker.isRunning():
            QMessageBox.information(self, "Print", "A print render job is already running.")
            return
        opt_dlg = PrintOptionsDialog(self, count=len(targets))
        try:
            if opt_dlg.exec() != PrintOptionsDialog.Accepted:
                return
            opts = opt_dlg.values()
        finally:
            opt_dlg.deleteLater()
        from PySide6.QtPrintSupport import QPrintDialog, QPrinter
        printer = QPrinter(QPrinter.HighResolution)
        printer.setDocName(os.path.splitext(os.path.basename(targets[0]))[0])
        dlg = QPrintDialog(printer, self)
        dlg.setWindowTitle("Print Image")
        if dlg.exec() != QPrintDialog.Accepted:
            return

        # Fast path: single-image print reusing the already-developed preview when full_res is unchecked
        if (opts["mode"] != "contact" and not opts["full_res"]
                and self._after_rgb is not None and targets[0] == self.current_path):
            try:
                cap = os.path.basename(targets[0]) if opts["caption"] else ""
                ok = print_image(printer, self._after_rgb, mode=opts["mode"], ppi=opts["ppi"],
                                 margin_mm=opts["margin_mm"], caption=cap)
            except Exception as e:  # noqa: BLE001
                self.status_msg.setText(f"Print failed: {e}")
                QMessageBox.warning(self, "Print", f"Printing failed:\n{e}")
                return
            self.status_msg.setText("Printed 1 image" if ok else "Printing failed.")
            if not ok:
                QMessageBox.warning(self, "Print", "Printing failed.")
            return

        # Render full-res / contact-sheet frames off the GUI thread so Qt stays responsive
        jobs: list[dict] = []
        if opts["mode"] == "contact":
            for p in targets:
                adj = (
                    copy.deepcopy(self.current_adj) if p == self.current_path
                    else ((SC.read_sidecar(p) or {}).get("adjustments") or A.default_adjustments())
                )
                jobs.append({
                    "path": p,
                    "label": os.path.basename(p),
                    "adj": adj,
                    "resize": {"mode": "long_edge", "value": 1200},
                })
        else:
            tp = targets[0]
            tadj = (
                copy.deepcopy(self.current_adj) if tp == self.current_path
                else ((SC.read_sidecar(tp) or {}).get("adjustments") or A.default_adjustments())
            )
            jobs.append({"path": tp, "label": os.path.basename(tp), "adj": tadj, "resize": None})

        worker = PrintRenderWorker(jobs, parent=self)
        self._print_worker = worker
        _ptoken = self._begin_status_task(f"Rendering {len(jobs)} image(s) for print…", len(jobs), worker.cancel)
        worker.progress.connect(
            lambda d, t: self._update_status_task(d, t, f"Rendering for print… ({d}/{t})", token=_ptoken)
        )

        def on_ready(items: list, err: str):
            self._end_status_task(_ptoken)
            self._print_worker = None
            try:
                worker.deleteLater()
            except Exception:
                pass
            if err == "Cancelled":
                self.status_msg.setText("Print cancelled")
                return
            if err or not items:
                self.status_msg.setText(f"Print failed: {err}")
                QMessageBox.warning(self, "Print", f"Printing failed:\n{err or 'No images rendered'}")
                return
            try:
                if opts["mode"] == "contact":
                    ok = print_contact_sheet(
                        printer, items, cols=opts["cols"], rows=opts["rows"],
                        margin_mm=opts["margin_mm"], show_captions=opts["caption"],
                    )
                else:
                    cap = items[0][0] if opts["caption"] else ""
                    ok = print_image(
                        printer, items[0][1], mode=opts["mode"], ppi=opts["ppi"],
                        margin_mm=opts["margin_mm"], caption=cap,
                    )
            except Exception as e:  # noqa: BLE001
                self.status_msg.setText(f"Print failed: {e}")
                QMessageBox.warning(self, "Print", f"Printing failed:\n{e}")
                return
            if ok:
                self.status_msg.setText(f"Printed {len(items)} image(s)")
            else:
                QMessageBox.warning(self, "Print", "Printing failed.")

        worker.ready.connect(on_ready)
        worker.start()

    def _export_photo_info(self):
        paths = self._export_targets()
        if not paths:
            QMessageBox.information(self, "Export Photo Info", "Select one or more images first.")
            return
        default = os.path.join(os.path.dirname(paths[0]), "photo_info.csv")
        dest, _sel = QFileDialog.getSaveFileName(self, "Export Photo Info", default,
                                                 "CSV (*.csv);;Text (*.txt)")
        if not dest:
            return
        if not os.path.splitext(dest)[1]:
            dest += ".csv"
        try:
            write_photo_info(paths, dest)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Export Photo Info", f"Could not write file:\n{e}")
            return
        self.status_msg.setText(f"Photo info for {len(paths)} image(s) written to {dest}")

    def _sync_gpu_actions(self):
        if not hasattr(self, "act_gpu_on"):
            return
        # Reflect the saved user choice (even if a GPU is currently unavailable or
        # DARKFRAME_GPU=0 is set); the status line reports the effective backend.
        on = bool(self.settings.value("use_gpu", True, type=bool))
        self.act_gpu_on.setChecked(on)
        self.act_gpu_off.setChecked(not on)

    def _set_gpu_enabled(self, enabled: bool):
        """Switch between GPU acceleration and CPU-only rendering from the menu."""
        enabled = bool(enabled)
        self.settings.setValue("use_gpu", enabled)
        old = bool(engine_gpu.is_enabled())
        engine_gpu.set_enabled(enabled)
        self._sync_gpu_actions()
        st = engine_gpu.status()
        if enabled:
            if st.available and engine_gpu._env_enabled():
                msg = f"GPU acceleration enabled — {st.backend}: {st.device}"
                self.status_gpu.setText("GPU")
                self.status_gpu.setToolTip(f"GPU engine selected · {st.backend} · {st.device}")
            else:
                msg = "GPU acceleration requested, but no supported GPU is available — using CPU"
                self.status_gpu.setText("CPU")
                self.status_gpu.setToolTip(f"CPU fallback · {engine_gpu.error_detail() or st.reason or 'no GPU'}")
        else:
            msg = "CPU-only rendering enabled"
            self.status_gpu.setText("CPU")
            self.status_gpu.setToolTip("CPU engine selected (GPU acceleration disabled)")
        self.status_gpu.setVisible(True)
        if old != enabled:
            self.service.cancel()
            self.service.clear_render_cache()
            if not enabled:
                try:
                    engine_gpu.free_pool()
                except Exception:  # noqa: BLE001
                    pass
        self.status_msg.setText(msg)
        if self.current_path:
            self._request_preview(want_before=self._want_before())

    def _open_preferences(self):
        dlg = PreferencesDialog(self, {
            "export_format": self.settings.value("export_format", "jpeg"),
            "export_quality": _cfg_int(self.settings.value("export_quality", 92), 92, 1, 100),
            "export_color_space": self.settings.value("export_color_space", "srgb"),
            "export_copy_exif": bool(self.settings.value("export_copy_exif", True, type=bool)),
            "preview_max_side": _cfg_int(self.settings.value("preview_max_side", 1600), 1600, 800, 4000),
            "autosave_sidecar": self.settings.value("autosave_sidecar", True, type=bool),
            "thumb_size": self.thumb_size,
            "burst_interval_s": _cfg_float(self.settings.value("burst_interval_s", 5.0), 5.0, 1.0, 30.0),
            "thumb_cache_max_mb": _cfg_int(self.settings.value("thumb_cache_max_mb", thumbs.get_max_cache_mb()),
                                           int(thumbs.get_max_cache_mb()), 64, 4096),
            "filmstrip_wheel_mode": str(self.settings.value("filmstrip_wheel_mode", "advance") or "advance"),
            "use_gpu": bool(self.settings.value("use_gpu", True, type=bool)),
        })
        res = dlg.exec()
        v = dlg.values() if res == PreferencesDialog.Accepted else None
        dlg.deleteLater()
        if v is not None:
            for k, val in v.items():
                self.settings.setValue(k, val)
            thumbs.set_max_cache_mb(v.get("thumb_cache_max_mb", 512))
            self.service.set_max_side(v["preview_max_side"])
            want_gpu = bool(v.get("use_gpu", True))
            gpu_changed = (want_gpu != bool(engine_gpu.is_enabled()))
            if gpu_changed:
                # Reuse the menu path so the status pill/message stay consistent
                # and the in-flight GPU render is cancelled + pool freed on CPU.
                self._set_gpu_enabled(want_gpu)
            else:
                self._sync_gpu_actions()
            self._apply_thumb_size(v["thumb_size"])
            self._set_filmstrip_wheel_mode(v.get("filmstrip_wheel_mode", "advance"))
            if self.model.group_bursts:
                self.model.set_group_bursts(True, interval_s=v.get("burst_interval_s", 5.0))
            if self.current_path and not gpu_changed:
                self._request_preview(want_before=self._want_before())

    # ------------------------------------------------------------------
    # Configurable keyboard shortcuts
    # ------------------------------------------------------------------
    def _load_shortcut_overrides(self) -> dict[str, list[str]]:
        raw = self.settings.value("shortcut_overrides", "")
        if not raw:
            return {}
        try:
            data = json.loads(str(raw))
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}
        out: dict[str, list[str]] = {}
        for k, v in data.items():
            if not isinstance(k, str) or not k:
                continue
            if isinstance(v, str):
                seqs = [v.strip()] if v.strip() else []
            elif isinstance(v, (list, tuple)):
                seqs = [str(x).strip() for x in v if isinstance(x, str) and x.strip()]
            else:
                continue
            out[k] = seqs
        return out

    def _build_shortcut_registry(self) -> dict[str, dict]:
        """Collect QActions and defaults available for remapping."""
        specs: dict[str, dict] = {}

        def add(key: str, label: str, defaults: list[str]):
            if label and key not in specs:
                specs[key] = {"label": label, "defaults": [s for s in defaults if s]}

        def clean(text: str) -> str:
            return str(text or "").replace("&&", "&").replace("&", "").strip()

        for attr, val in sorted(vars(self).items(), key=lambda kv: kv[0]):
            if not isinstance(val, QAction):
                continue
            label = clean(val.text()) or attr
            if attr == "act_next_theme":
                defaults = ["Ctrl+Alt+T"]
            else:
                defaults = [s.toString(QKeySequence.PortableText) for s in val.shortcuts() if not s.isEmpty()]
            add(attr, label, defaults)
        for i, act in enumerate(getattr(self, "rating_actions", [])):
            defaults = [s.toString(QKeySequence.PortableText) for s in act.shortcuts() if not s.isEmpty()]
            add(f"rating_{i}", f"Set Rating: {i}" + (" (clear)" if i == 0 else ""), defaults)
        for i, act in enumerate(getattr(self, "label_actions", [])):
            defaults = [s.toString(QKeySequence.PortableText) for s in act.shortcuts() if not s.isEmpty()]
            add(f"label_{i}", f"Set Colour Label: {clean(act.text())}", defaults)
        for lid, spec in BUILTIN_LAYOUTS.items():
            sc = spec.get("shortcut")
            if sc:
                add(f"layout:builtin:{lid}", f"Workspace Layout: {spec['name']}",
                    [QKeySequence(sc).toString(QKeySequence.PortableText)])
        return specs

    def _shortcut_action_for_key(self, key: str):
        if key.startswith("layout:"):
            return getattr(self, "_layout_actions", {}).get(key[len("layout:"):])
        if key.startswith("rating_"):
            try:
                return getattr(self, "rating_actions", [])[int(key[len("rating_"):])]
            except Exception:
                return None
        if key.startswith("label_"):
            try:
                return getattr(self, "label_actions", [])[int(key[len("label_"):])]
            except Exception:
                return None
        return getattr(self, key, None)

    def _apply_shortcut_overrides(self) -> None:
        for key, spec in getattr(self, "_shortcut_specs", {}).items():
            act = self._shortcut_action_for_key(key)
            if act is None:
                continue
            seqs = self._shortcut_overrides.get(key, spec["defaults"])
            act.setShortcuts([QKeySequence(s) for s in seqs if str(s).strip()])

    def _shortcut_dialog_bindings(self) -> list[dict]:
        out = []
        for key, spec in self._shortcut_specs.items():
            cur = self._shortcut_overrides.get(key, spec["defaults"])
            out.append({
                "key": key,
                "label": spec["label"],
                "defaults": list(spec["defaults"]),
                "current": list(cur),
                "overridden": key in self._shortcut_overrides,
            })
        return out

    def _set_shortcut_overrides(self, overrides: dict) -> None:
        clean_map: dict[str, list[str]] = {}
        for k, v in (overrides or {}).items():
            if k not in self._shortcut_specs:
                continue
            if isinstance(v, str):
                seqs = [v.strip()] if v.strip() else []
            elif isinstance(v, (list, tuple)):
                seqs = [str(x).strip() for x in v if isinstance(x, str) and x.strip()]
            else:
                continue
            clean_map[str(k)] = seqs
        self._shortcut_overrides = clean_map
        self.settings.setValue("shortcut_overrides",
                               json.dumps(clean_map, separators=(",", ":"), sort_keys=True) if clean_map else "")
        self._apply_shortcut_overrides()
        self.status_msg.setText(
            f"Keyboard shortcuts updated ({len(clean_map)} custom)" if clean_map
            else "Keyboard shortcuts reset to defaults"
        )

    def _show_shortcuts(self):
        dlg = ShortcutsDialog(self, self._shortcut_dialog_bindings())
        try:
            if dlg.exec() == ShortcutsDialog.Accepted:
                self._set_shortcut_overrides(dlg.result_overrides())
        finally:
            dlg.deleteLater()

    def _show_diagnostic_log(self):
        LogViewerDialog(self).exec()

    # ------------------------------------------------------------------
    # Action state sync
    # ------------------------------------------------------------------
    def _update_actions(self):
        has = self.current_path is not None
        sel_n = len(self._selected_records())
        for a in (self.act_save, self.act_save_as, self.act_export, self.act_print,
                  self.act_export_info, self.act_copy_adj, self.act_copy_mod_adj,
                  self.act_paste_adj, self.act_paste_sel_adj,
                  self.act_revert_orig, self.act_revert_saved,
                  self.act_rot_cw, self.act_rot_ccw, self.act_rot_180,
                  self.act_flip_h, self.act_flip_v,
                  self.act_before_after, self.act_before_after_sbs, self.act_show_original,
                  self.act_show_grid, self.act_show_focus,
                  self.act_lost_highlights, self.act_lost_shadows,
                  self.act_tool_crop, self.act_tool_straighten, self.act_tool_retouch,
                  self.act_tool_cp, self.act_tool_gray, self.act_save_adjustments,
                  self.act_load_adjustments, self.act_move_to, self.act_copy_to,
                  self.act_rename, self.act_batch_rename, self.act_delete_files,
                  self.act_reveal_explorer, self.act_cut_files, self.act_copy_files):
            a.setEnabled(has)
        self.act_paste_files.setEnabled(bool(self._file_clip_paths) and bool(getattr(self, "current_folder", None)))
        self.act_merge_stack.setEnabled(sel_n >= 2)
        self.act_gpx_geotag.setEnabled(self.model.rowCount() > 0)
        self.act_paste_adj.setEnabled(has and self._clipboard_adj is not None)
        self.act_paste_sel_adj.setEnabled(has and self._clipboard_adj is not None)
        self.act_undo.setEnabled(len(self._history) > 1 and self._hist_index > 0)
        self.act_redo.setEnabled(self._hist_index < len(self._history) - 1)
        self.act_protect.setEnabled(has)
        geom = (self.current_adj or {}).get("geometry") or {}
        for act, gkey in ((self.act_flip_h, "flip_h"), (self.act_flip_v, "flip_v")):
            act.blockSignals(True)
            act.setChecked(bool(has and geom.get(gkey, False)))
            act.blockSignals(False)

        # Sync checkable toolbar tool buttons with active tool
        for act, key in (
            (self.act_tool_crop, "crop"),
            (self.act_tool_straighten, "straighten"),
            (self.act_tool_retouch, "spots"),
            (self.act_tool_cp, "control_points"),
            (self.act_tool_gray, "gray_point"),
        ):
            act.blockSignals(True)
            act.setChecked(self._tool == key)
            act.blockSignals(False)

        # Sync quick bottom rating/label/protect/voice-memo bar
        active_rec = self.current_record
        if self.stack.currentIndex() == 2 and self._compare_active_path:
            crow = self.model.row_for_path(self._compare_active_path)
            if crow >= 0:
                active_rec = self.model.record(crow) or active_rec
        ctx_path = active_rec.path if active_rec is not None else self._active_context_path()
        has_memo = bool(ctx_path and self.model.voice_memo_for(ctx_path))
        self.act_voice_memo.setEnabled(has_memo)
        if active_rec is not None:
            self.act_protect.blockSignals(True)
            self.act_protect.setChecked(bool(active_rec.protected))
            self.act_protect.blockSignals(False)
            self.quick_star_bar.set_rating(int(active_rec.rating or 0))
            self.quick_label_bar.set_label(int(active_rec.label or 0))
        else:
            self.quick_star_bar.set_rating(0)
            self.quick_label_bar.set_label(0)
        self._sync_auto_undo_button()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            if self._slideshow_active:
                self._stop_slideshow()
                return
            if self._tool:
                if self._tool == "crop":
                    self._on_crop_cancelled()
                else:
                    self._on_tool_requested("")
                return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        app_inst = QApplication.instance()
        if app_inst is not None and getattr(self, "_shortcut_guard", None) is not None:
            try:
                app_inst.removeEventFilter(self._shortcut_guard)
            except Exception:
                pass
        self._stop_voice_memo()
        self._cancel_folder_scan()
        for _tmr in (self._full_res_timer, self._undo_timer,
                     self._autosave_timer, self._slideshow_timer):
            try:
                _tmr.stop()
            except Exception:
                pass
        self._flush_history()
        self._save_if_dirty()
        self.settings.setValue("last_folder", getattr(self, "current_folder", ""))
        if self._export_worker is not None:
            self._export_worker.cancel()
            self._export_worker.wait(8000)
        if self._batch_auto_worker is not None:
            self._batch_auto_worker.cancel()
            self._batch_auto_worker.wait(8000)
        if self._merge_worker is not None:
            self._merge_worker.wait(8000)
        if self._print_worker is not None:
            self._print_worker.cancel()
            self._print_worker.wait(8000)
        if self._auto_edit_worker is not None:
            self._auto_edit_gen += 1
            self._auto_edit_worker.wait(8000)
        _running = [w for w in (getattr(self, "_export_worker", None),
                                getattr(self, "_batch_auto_worker", None),
                                getattr(self, "_merge_worker", None),
                                getattr(self, "_print_worker", None),
                                getattr(self, "_auto_edit_worker", None),
                                getattr(self, "_scan_worker", None))
                    if w is not None and w.isRunning()]
        if any(w for w in (getattr(self, "_export_worker", None),
                           getattr(self, "_batch_auto_worker", None),
                           getattr(self, "_merge_worker", None),
                           getattr(self, "_print_worker", None),
                           getattr(self, "_auto_edit_worker", None),
                           getattr(self, "_scan_worker", None))
               if w is not None and w.isRunning()):
            # Never let Qt destroy a QThread while it is still running (hard abort).
            event.ignore()
            self.status_msg.setText("Finishing background task before closing…")
            for w in _running:
                try:
                    w.finished.connect(self.close)
                except Exception:
                    pass
            return
        self._compare_serial += 1
        if hasattr(self.service, "shutdown"):
            try:
                self.service.shutdown(wait=True)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("PreviewService shutdown warning: %s", exc)
        try:
            self._compare_pool.shutdown(wait=True, cancel_futures=True)
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Compare pool shutdown warning: %s", exc)
        if hasattr(self.model, "shutdown"):
            try:
                self.model.shutdown(wait=True)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("ThumbListModel shutdown warning: %s", exc)
        try:
            self.catalog.close()
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Catalog close warning: %s", exc)
        try:
            self._after_rgb = None
            self._before_rgb = None
            if getattr(self, "_restore_workspace_enabled", True):
                self.settings.setValue(
                    "workspace/window_geometry",
                    bytes(self.saveGeometry().toBase64().data()).decode("ascii"))
                self.settings.setValue(
                    "workspace/last_state",
                    json.dumps(self._capture_layout_state(), separators=(",", ":")))
            self.viewer.set_image(None)
            self.viewer.set_before_image(None)
            self.navigator.set_image(None)
            self.compare.clear()
            self.browser.tree.setModel(None)
            self.thumb_view.setModel(None)
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Widget teardown warning: %s", exc)
        super().closeEvent(event)


def rec_meta(rec: FileRecord) -> dict:
    return {
        "file": rec.name, "camera": rec.camera, "lens": rec.lens, "iso": rec.iso,
        "shutter": rec.shutter, "aperture": rec.aperture, "focal_mm": rec.focal,
        "datetime": rec.shot_time, "image_size": f"{rec.width}×{rec.height}" if rec.width else "",
        "bytes": rec.size, "ext": rec.ext, "is_raw": rec.is_raw,
    }


def _resolve_cli_target(argv: list[str]) -> tuple[str | None, str | None]:
    """Parse ``--folder DIR`` or positional folder / image file paths (e.g. Windows 'Open With').

    Returns ``(folder_path, target_image_file_or_None)``.
    """
    args = list(argv[1:]) if len(argv) > 1 else []
    folder: str | None = None
    target_file: str | None = None
    i = 0
    while i < len(args):
        tok = str(args[i])
        if tok == "--folder" and i + 1 < len(args):
            cand = os.path.abspath(args[i + 1])
            if os.path.isdir(cand):
                folder = cand
            elif os.path.isfile(cand) and os.path.splitext(cand)[1].lower() in IMAGE_EXTS:
                folder = os.path.dirname(cand)
                target_file = cand
            i += 2
            continue
        if tok == "--screenshot" and i + 1 < len(args):
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        cand = os.path.abspath(tok)
        if os.path.isfile(cand) and os.path.splitext(cand)[1].lower() in IMAGE_EXTS:
            folder = os.path.dirname(cand)
            target_file = cand
            break
        if os.path.isdir(cand) and folder is None:
            folder = cand
        i += 1
    return folder, target_file


def run(argv=None):
    setup_logging()
    _LOG.info("Starting %s", APP_NAME)
    argv = list(sys.argv if argv is None else argv)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Darkframe.Darkframe")
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("SetCurrentProcessExplicitAppUserModelID failed: %s", exc)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("Darkframe")
    ic = app_icon()
    if not ic.isNull():
        app.setWindowIcon(ic)
    apply_studio_theme(app)
    target_folder, target_file = _resolve_cli_target(argv)
    win = MainWindow(open_last=(target_folder is None))
    if target_folder:
        try:
            win._pending_open_file = target_file
            win.open_folder(target_folder)
            if target_file and win.model.row_for_path(target_file) >= 0:
                win._pending_open_file = None
                win._select_path(target_file)
                win._set_view_mode("viewer")
        except Exception as e:  # noqa: BLE001
            _LOG.warning("Could not open CLI target (%s): %s", target_folder, e)
            print("Could not open folder:", e)
    win.show()
    if "--screenshot" in argv:
        idx = argv.index("--screenshot")
        if idx + 1 < len(argv):
            _run_screenshot_sequence(win, argv[idx + 1])
    return app.exec()
