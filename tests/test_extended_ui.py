"""Extended UI/widget/dialog/theme tests (offscreen)."""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, QSettings, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QEnterEvent, QKeySequence, QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from darkframe.engine import icc  # noqa: E402
from darkframe.model import adjustments as A  # noqa: E402
from darkframe.model import catalog as CAT  # noqa: E402
from darkframe.model import sidecar as SC  # noqa: E402


@pytest.fixture(scope="session")
def qapp(tmp_path_factory):
    from darkframe.ui.theme import apply_studio_theme
    base = tmp_path_factory.mktemp("darkframe_ext_ui")
    os.environ["LOCALAPPDATA"] = str(base)
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(base / "config"))
    app = QApplication.instance() or QApplication([])
    apply_studio_theme(app)
    yield app


def _flush_deferred_deletes():
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()


def _mouse(widget, event_type, pos):
    ev = QMouseEvent(event_type, QPointF(*pos), widget.mapToGlobal(QPointF(*pos)),
                     Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    if event_type == QEvent.MouseButtonPress:
        widget.mousePressEvent(ev)
    elif event_type == QEvent.MouseButtonRelease:
        widget.mouseReleaseEvent(ev)
    elif event_type == QEvent.MouseMove:
        widget.mouseMoveEvent(ev)
    elif event_type == QEvent.MouseButtonDblClick:
        widget.mouseDoubleClickEvent(ev)
    return ev


# ---------------------------------------------------------------------------
# Theme system
# ---------------------------------------------------------------------------

def test_theme_builtins_derivation_styles_and_glyphs(qapp, tmp_path, monkeypatch):
    from darkframe.ui import theme as T
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    ids = [tid for tid, _name, _custom in T.list_themes()]
    assert T.DEFAULT_THEME_ID in ids and len(ids) >= 14
    required = {"bg_canvas", "bg_base", "bg_surface", "bg_elevated", "text_primary",
                "text_secondary", "text_muted", "accent", "accent_blue", "border_subtle",
                "is_light", "bg_selected", "menu_bg"}
    for tid in T.BUILTIN_THEME_SEEDS:
        seed = T.get_theme_seed(tid)
        assert isinstance(seed, dict) and seed.get("name")
        t = T.derive_theme_tokens(seed)
        assert required <= set(t), f"{tid} missing {required - set(t)}"
        for k in ("bg_canvas", "bg_base", "bg_surface", "text_primary", "accent"):
            assert isinstance(t[k], str) and t[k].startswith("#")
        css = T.build_palette_stylesheet(t)
        qss = T.build_app_style(t)
        assert isinstance(css, str) and len(css) > 20
        assert isinstance(qss, str) and len(qss) > 50
        assert T.theme_swatch_icon(tid, 16) is not None
        assert not T.theme_swatch_icon(tid, 16).isNull()
    assert T.build_palette(T.get_theme("studio_dark")) is not None
    assert T.build_dark_palette() is not None
    assert T.resolve_theme_id("does-not-exist") in T.BUILTIN_THEME_SEEDS
    assert T.get_theme("does-not-exist") == T.get_theme(T.DEFAULT_THEME_ID)

    # Apply every builtin theme offscreen
    for tid in T.BUILTIN_THEME_SEEDS:
        T.apply_studio_theme(qapp, force=True, theme_id=tid)
        assert T.current_theme_id() == tid
    T.apply_studio_theme(qapp, force=True, theme_id=T.DEFAULT_THEME_ID)
    assert T.current_theme_id() == T.DEFAULT_THEME_ID

    # Glyphs and asset helpers
    for name in ("folder_open", "export", "crop", "star_filled", "sec_exposure",
                 "theme_palette", "gpx_pin", "nonexistent_glyph_name"):
        pm = T.render_glyph_pixmap(name, 16, "#ffffff")
        assert pm is not None
        ic = T.make_icon(name, 16)
        assert ic is not None
    assert isinstance(T.asset_path("nope.png"), str)
    assert T.app_icon() is not None


def test_theme_custom_save_load_delete_and_corruption(qapp, tmp_path, monkeypatch):
    from darkframe.ui import theme as T
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    path = T.custom_themes_path()
    assert path.startswith(str(tmp_path / "appdata"))
    tid = T.save_custom_theme("My Test Theme", {
        "base": "studio_dark", "bg_canvas": "#101010", "accent": "#ff0000",
        "text_primary": "not-a-colour", "unknown": 5,
    })
    assert tid.startswith("custom:")
    loaded = T.load_custom_themes()
    assert tid in loaded and loaded[tid]["accent"] == "#ff0000"
    assert loaded[tid]["text_primary"] == T.TEXT_PRIMARY  # invalid colour rejected
    seed = T.get_theme_seed(tid)
    assert seed["accent"] == "#ff0000" and seed["name"] == "My Test Theme"
    assert loaded[tid]["base"] == "studio_dark"
    assert any(t == tid and custom for t, _n, custom in T.list_themes())
    assert not T.theme_swatch_icon(tid, 16).isNull()
    assert T.delete_custom_theme(tid) is True
    assert T.delete_custom_theme(tid) is False
    assert tid not in T.load_custom_themes()

    # Corrupt file must load as empty, not crash
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{broken json")
    assert T.load_custom_themes() == {}
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('{"custom:x": 5, "custom:y": {"name": "Y"}}')
    loaded = T.load_custom_themes()
    assert list(loaded) == ["custom:y"]
    # Long names must not crash file creation
    long_tid = T.save_custom_theme("T" * 300, {})
    assert long_tid.startswith("custom:")
    T.delete_custom_theme(long_tid)


def test_theme_custom_survives_unwritable_appdata(qapp, tmp_path, monkeypatch):
    from darkframe.ui import theme as T
    bad = tmp_path / "notadir"
    bad.write_text("x", encoding="utf-8")
    monkeypatch.setenv("LOCALAPPDATA", str(bad))
    assert T.load_custom_themes() == {}
    assert isinstance(T.list_themes(), list)
    with pytest.raises(OSError):
        T.save_custom_theme("X", {})


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

def test_widgets_checkbox_slider_section_header(qapp):
    from darkframe.ui import widgets as W
    cb = W.TickCheckBox("Test", muted=True)
    assert cb.sizeHint().width() > 0
    cb.setChecked(True)
    assert cb.isChecked()
    cb.grab()
    cb.enterEvent(QEnterEvent(QPointF(1, 1), QPointF(1, 1), QPointF(1, 1)))
    cb.leaveEvent(QEvent(QEvent.Leave))

    sl = W.ProSlider(Qt.Horizontal)
    sl.setRange(0, 100); sl.set_default_int(40); sl.setValue(70)
    sl.enterEvent(QEnterEvent(QPointF(1, 1), QPointF(1, 1), QPointF(1, 1)))
    dbl = []
    sl.doubleClicked.connect(lambda: dbl.append(1))
    _mouse(sl, QEvent.MouseButtonDblClick, (10, 5))
    assert dbl == [1]
    sl.leaveEvent(QEvent(QEvent.Leave))
    sl.resize(180, 18); sl.grab()

    row = W.SliderRow("Exposure", -5.0, 5.0, 0.0, step=0.5, decimals=1, suffix=" EV")
    vals = []
    row.valueChanged.connect(vals.append)
    row.set_value(2.5, emit=True)
    assert row.value() == pytest.approx(2.5) and vals and vals[-1] == pytest.approx(2.5)
    row.set_enabled_state(False)
    assert not row.isEnabled()
    row.set_enabled_state(True)
    row._on_reset(None)
    assert row.value() == pytest.approx(0.0)

    hdr = W.ClickableHeader()
    clicks = []
    hdr.clicked.connect(lambda: clicks.append(1))
    QTest.mouseClick(hdr, Qt.LeftButton)
    assert clicks

    sec = W.CollapsibleSection("Section", checkable=True, expanded=False)
    exp, en = [], []
    sec.expandChanged.connect(exp.append); sec.enabledChanged.connect(en.append)
    sec.toggle(); assert sec._expanded
    sec.set_checked(False, emit=True); assert not sec.is_checked()
    sec.set_modified(True); assert sec.is_modified()
    sec.refresh_theme()
    sec.add_tool(cb); sec.add_row(row); sec.add_spacer()
    sec.resize(300, 200); sec.grab()


def test_widgets_histogram_curve_navigator_rating_and_labels(qapp):
    from darkframe.ui import widgets as W
    hw = W.HistogramWidget()
    hw.resize(240, 120)
    rng = np.random.default_rng(1)
    hist = {k: np.histogram(rng.random(100), bins=256, range=(0, 1))[0].astype(np.float32)
            for k in ("r", "g", "b", "luma")}
    hw.set_histogram(hist); hw.set_mode("luma"); hw.set_mode("rgb")
    hw.set_clip_toggles(True, True)
    hw.grab()
    sc, hc = [], []
    hw.shadowClipClicked.connect(lambda: sc.append(1)); hw.highlightClipClicked.connect(lambda: hc.append(1))
    r = hw._left_tri_rect(); tr = hw._right_tri_rect()
    QTest.mouseClick(hw, Qt.LeftButton, pos=r.center().toPoint())
    QTest.mouseClick(hw, Qt.LeftButton, pos=tr.center().toPoint())
    assert sc or hc
    hw.set_histogram(None); hw.grab()

    ed = W.CurveEditor(range_max=255.0)
    ed.resize(260, 200)
    assert ed.points() == [[0, 0], [255, 255]]
    changed = []
    ed.curveChanged.connect(changed.append)
    ed.set_points([[0, 10], [128, 140], [255, 250]])
    assert ed.points()[1] == [128, 140]
    ed.set_points([["bad", 1], [300, -20], [255, 255]])
    assert len(ed.points()) >= 2
    ed.set_histogram(hist, "luma"); ed.set_histogram(None, "r")
    ed.set_channel_color("red"); ed.set_midline_mode(True)
    ed.grab()
    # double click resets the curve
    _mouse(ed, QEvent.MouseButtonDblClick, (80, 40))
    assert ed.points() == [[0, 0], [255, 255]]
    ed.reset()

    nav = W.NavigatorWidget()
    nav.resize(180, 120)
    pans = []
    nav.panRequested.connect(lambda x, y: pans.append((x, y)))
    nav.set_image(np.zeros((20, 30, 3), np.float32))
    nav.set_viewport((0.1, 0.1, 0.5, 0.5))
    nav.grab()
    QTest.mouseClick(nav, Qt.LeftButton, pos=nav.rect().center())
    assert pans
    nav.set_image(None); nav.grab()

    stars = W.StarRatingBar("apply")
    stars.resize(140, 24); stars.set_rating(3); assert stars.rating() == 3
    got = []
    stars.ratingChanged.connect(lambda v: got.append(v))
    QTest.mouseMove(stars, stars.rect().center())
    QTest.mouseClick(stars, Qt.LeftButton, pos=stars.rect().center())
    assert got is not None
    stars.grab()
    stars_f = W.StarRatingBar("filter")
    stars_f.set_rating(None); assert stars_f.rating() is None
    stars_f.grab()

    lab = W.ColorLabelBar("apply")
    lab.resize(220, 24); lab.set_label(2); assert lab.label() == 2
    gl = []
    lab.labelChanged.connect(lambda v: gl.append(v))
    QTest.mouseClick(lab, Qt.LeftButton, pos=lab.rect().center())
    lab.grab()
    lab_f = W.ColorLabelBar("filter"); lab_f.set_label(None); assert lab_f.label() is None
    lab_f.grab()


# ---------------------------------------------------------------------------
# Dialogs
# ---------------------------------------------------------------------------

def test_dialogs_values_sanitisation_and_lifecycle(qapp, tmp_path, monkeypatch):
    from darkframe.ui import dialogs as D
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    imgs = []
    for name in ("a.jpg", "b.jpg"):
        p = tmp_path / name
        p.write_bytes(b"x")
        imgs.append(str(p))

    ex = D.ExportDialog(None, imgs[:1], {
        "format": "bogus", "quality": "bad", "bit_depth": "x", "dpi": 1e309,
        "resize": {"mode": "percent", "percent": "bad"}, "color_space": "unknown",
    })
    vals = ex.values()
    assert vals["format"] in D.EXPORT_FORMATS
    assert 1 <= vals["quality"] <= 100 and 72 <= vals["dpi"] <= 1200
    assert vals["dest_dir"] is not None
    dest = ex.dest_for(imgs[0], {**vals, "dest_dir": str(tmp_path), "format": "jpeg", "template": ""})
    assert dest.endswith(".jpg")
    ex._update_preview(); ex.grab(); ex.close()

    pr = D.PrintOptionsDialog(None, count=2)
    pv = pr.values(); assert pv["cols"] >= 1 and pv["rows"] >= 1 and pv["ppi"] > 0
    pr.grab(); pr.close()

    sp = D.SelectivePasteDialog(None, A.default_adjustments())
    sp.grab(); sp.close()

    br = D.BatchRenameDialog(None, imgs)
    brv = br.values(); assert "{" in brv["template"] or brv["template"]
    br._update_preview(); br.grab(); br.close()

    mg = D.MergeDialog(None, imgs)
    mv = mg.values(); assert mv["mode"] == "noise_reduction" and mv["dest_path"]
    mg.grab(); mg.close()

    gp = D.GpxGeotagDialog(None, 2, 5, start_dir=str(tmp_path))
    gv = gp.values(); assert gv["scope"] in ("selected", "folder") and gv["max_gap_s"] > 0
    gp.grab(); gp.close()

    ss = D.SlideshowOptionsDialog(None, {"interval_s": "bad"})
    sv = ss.values(); assert 1 <= sv["interval_s"] <= 60
    ss.grab(); ss.close()

    dc = D.DeleteConfirmDialog(None, 3, 1); dc.grab()
    pref = D.PreferencesDialog(None, {"export_quality": "bad", "thumb_size": 1e308})
    pv = pref.values(); assert 1 <= pv["export_quality"] <= 100 and pv["thumb_size"] > 0
    pref.grab()
    sc = D.ShortcutsDialog(None)
    ab = D.AboutDialog(None)
    keep = [ex, pr, sp, br, mg, gp, ss, dc, pref, sc, ab]
    for dlg in keep:
        dlg.close()
    QApplication.processEvents()
    assert keep


def test_dialog_custom_theme_and_log_viewer(qapp, tmp_path, monkeypatch):
    from darkframe.ui import dialogs as D
    from darkframe import logging_setup
    from darkframe.ui import theme as T
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    dlg = D.CustomThemeDialog(None, "studio_dark")
    seed = dlg.current_seed(); assert seed["base"] == "studio_dark"
    dlg.name_edit.setText("DialogTheme")
    dlg._save_and_accept()
    assert dlg.saved_theme_id and dlg.saved_theme_id in T.load_custom_themes()
    T.delete_custom_theme(dlg.saved_theme_id)
    dlg.close()

    logp = logging_setup.log_file_path()
    logp.parent.mkdir(parents=True, exist_ok=True)
    logp.write_text("line one\nline two\n", encoding="utf-8")
    lv = D.LogViewerDialog(None)
    text = lv.text_edit.toPlainText()
    assert "line one" in text or text == ""
    lv._reload(); lv.close()
    assert lv is not None


# ---------------------------------------------------------------------------
# ImageViewer / CompareView / BrowserPanel / workers
# ---------------------------------------------------------------------------

def test_image_viewer_zoom_crop_tools_and_softproof(qapp):
    from darkframe.ui.image_view import ImageViewer
    v = ImageViewer()
    v.resize(320, 240)
    assert not v.has_image()
    v.set_image(None)
    rgb = np.linspace(0, 1, 48 * 64 * 3, dtype=np.float32).reshape(48, 64, 3)
    v.set_image(rgb)
    assert v.has_image() and v.image_size() == (64, 48)
    assert v.zoom_percent() > 0
    v.set_zoom(1.0); assert v.zoom_percent() == pytest.approx(100.0, abs=1.0)
    v.set_zoom(None); v.fit_to_screen(); v.fit_short_edge(); v.zoom_in(); v.zoom_out()
    v.center_on(0.5, 0.5)
    v.set_full_size((640, 480))

    crop_events = []
    v.cropChanged.connect(lambda c: crop_events.append(c))
    v.set_tool("crop", crop=[0.1, 0.1, 0.8, 0.8])
    v.set_crop_aspect(1.0)
    assert v.crop is not None and crop_events
    v.set_crop(None); v.set_tool(None)
    assert v.crop is None
    v.set_tool("straighten", points=[{"x": 0.1, "y": 0.1}, {"x": 0.8, "y": 0.2}])
    v.set_tool("control_points", points=[{"x": 0.5, "y": 0.5, "r": 0.1}])
    v.set_active_point_index(0); v.set_tool_points([{"x": 0.4, "y": 0.4, "r": 0.05}])
    v.set_tool("redeye", points=[]); v.set_redeye_radius(0.05)
    v.set_tool(None)
    v.set_before_image(rgb); v.set_soft_proof("cmyk_coated")
    v.set_gamut_warning(True); v.set_focus_rect((0.2, 0.2, 0.2, 0.2))
    v.set_cp_mask(np.zeros((48, 64, 3), np.uint8))
    v.set_slideshow_overlay("1 / 2")
    v.grab()
    # malformed points/rects should not crash
    v.set_tool("control_points", points=[{"x": "bad"}, {"x": 0.5, "y": 0.5, "r": 0.1}])
    v.set_focus_rect(("bad", 1, 2, 3))
    v.set_zoom(float("nan")); v.grab()
    v.set_image(None)


def test_compare_view_panes_zoom_and_drop_normalization(qapp, tmp_path):
    from darkframe.ui.compare_view import CompareView, _extract_image_paths_from_mime
    cv = CompareView()
    cv.resize(800, 500)
    assert cv.mode() in (2, 4)
    cv.set_mode(2); assert cv.pane_count() == 2
    cv.set_mode(4); assert cv.pane_count() == 4
    rgb = np.zeros((24, 32, 3), np.float32)
    cv.set_pane_image(0, "p1", rgb, "cap", "sub", rating=4, label=2)
    cv.set_pane_image(1, "p2", rgb, "cap2")
    cv.set_pane_placeholder(2, "Empty")
    cv.update_pane_meta("p1", 5, 3)
    cv.grab()
    cv.reset_zoom()
    cv._sync_zoom_pan(2.0, 0.1, 0.2)
    cv.clear()
    assert not cv.pane(0).has_image()
    cv.set_mode(2)

    f = tmp_path / "drop.jpg"; f.write_bytes(b"x")
    mime = QMimeData(); mime.setUrls([QUrl.fromLocalFile(str(f))])
    paths = _extract_image_paths_from_mime(mime)
    assert paths == [os.path.normpath(os.path.abspath(str(f)))]


def test_browser_panel_albums_smartlists_favorites(qapp, tmp_path, monkeypatch):
    from darkframe.ui.browser_panel import BrowserPanel
    cat = CAT.Catalog(str(tmp_path / "cat.db"))
    panel = BrowserPanel(cat)
    favs, albums, smart = [], [], []
    panel.folderSelected.connect(favs.append)
    aid = cat.create_album("Album One")
    sid = cat.save_smartlist("List One", {"min_rating": 3})
    panel.refresh_albums(); panel.refresh_smartlists(); panel.refresh_favorites()
    assert panel.album_list.count() == 1 and panel.smart_list.count() == 1
    panel.album_list.setCurrentRow(0)
    panel.smart_list.setCurrentRow(0)
    # deleting with No keeps items; with Yes removes and emits
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    panel._delete_album()
    panel._delete_smartlist()
    assert panel.album_list.count() == 1 and panel.smart_list.count() == 1
    deleted = []
    panel.albumDeleted.connect(deleted.append)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    panel._delete_album()
    panel._delete_smartlist()
    assert panel.album_list.count() == 0 and panel.smart_list.count() == 0
    assert deleted == [aid]
    assert cat.list_smartlists() == []
    panel.grab()
    panel.deleteLater()
    cat.close()


def test_workers_helpers_and_single_auto_edit_worker(qapp, tmp_path):
    from darkframe.ui import workers as W
    assert W._auto_export_workers(1, cores=8, avail_commit_bytes=64 * 1024**3) == 1
    assert W._auto_export_workers(20, cores=8, avail_commit_bytes=64 * 1024**3) == 4
    assert W._auto_export_workers(20, cores=8, avail_commit_bytes=1_000_000) == 1

    from PIL import Image
    p = tmp_path / "test.png"
    Image.new("RGB", (64, 48), (120, 110, 100)).save(p)
    got = []
    w = W.SingleAutoEditWorker(3, str(p), A.default_adjustments(), {}, mode="general", strength=80.0, max_side=64)
    w.ready.connect(lambda gen, path, prop, err: got.append((gen, path, prop, err)))
    w.run()
    assert len(got) == 1
    gen, path, prop, err = got[0]
    assert gen == 3 and path == str(p) and err == "" and prop is not None
    w.deleteLater()

def test_draw_glyph_direct_painter_and_mainwindow_corrupt_settings(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QPainter, QPixmap
    from darkframe.ui import theme as T
    pm = QPixmap(64, 64)
    pm.fill(QColor(0, 0, 0, 0))
    p = QPainter(pm)
    for name in ("folder_open", "crop", "star_filled", "sec_exposure", "gpx_pin", "unknown_glyph"):
        T.draw_glyph(p, name, QRectF(0, 0, 32, 32), QColor("#ffcc00"))
    p.end()
    assert not pm.isNull()

    # Corrupt persisted settings must never raise during startup or workspace restore.
    from darkframe.ui.main_window import MainWindow, _app_settings
    s = _app_settings()
    bad = {
        "ui_theme": "no-such-theme", "thumb_size": "huge", "thumb_cache_max_mb": "nan",
        "preview_max_side": "wide", "slideshow_interval_s": "bad", "burst_interval_s": "inf",
        "sort_key": "??", "sort_desc": "maybe", "workspace/active_layout": 12345,
        "workspace/layouts": "{not json", "workspace/window_geometry": "broken-geometry",
        "workspace/last_state": "broken-state", "export_quality": "bad", "export_dpi": "nan",
        "export_format": "unknown", "export_bit_depth": "bad", "export_color_space": "nope",
        "export_resize_mode": "bogus", "use_gpu": "not-a-bool",
        "auto_edit_ai_denoise": "maybe", "auto_edit_ai_model": 12345,
    }
    for k, v in bad.items():
        s.setValue(k, v)
    s.sync()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    try:
        w = MainWindow(open_last=False, restore_workspace=True)
        w.resize(900, 600)
        assert w.current_adj == A.default_adjustments()
        w.close()
    finally:
        for k in bad:
            s.remove(k)
        s.sync()

def test_modal_dialogs_keep_values_after_exec(qapp, tmp_path, monkeypatch):
    """Regression: WA_DeleteOnClose must not destroy dialogs before callers read them."""
    from darkframe.ui import dialogs as D
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    src = tmp_path / "a.jpg"
    src.write_bytes(b"x")
    dest = tmp_path / "out"
    dest.mkdir()

    dlg = D.ExportDialog(None, [str(src)], {"dest_dir": str(dest)})
    QTimer.singleShot(50, dlg._accept)
    assert dlg.exec() == D.ExportDialog.Accepted
    vals = dlg.values()
    assert vals["dest_dir"] == str(dest)
    assert dlg.dest_for(str(src), vals, 0) == str(dest / "a_edited.jpg")
    dlg.deleteLater()

    pr = D.PreferencesDialog(None, {})
    QTimer.singleShot(50, pr.accept)
    assert pr.exec() == D.PreferencesDialog.Accepted
    assert 1 <= pr.values()["export_quality"] <= 100
    pr.deleteLater()

    br = D.BatchRenameDialog(None, [str(src)])
    QTimer.singleShot(50, br.accept)
    assert br.exec() == D.BatchRenameDialog.Accepted
    assert "template" in br.values()
    br.deleteLater()

    sl = D.SlideshowOptionsDialog(None, {})
    QTimer.singleShot(50, sl.accept)
    assert sl.exec() == D.SlideshowOptionsDialog.Accepted
    assert "interval_s" in sl.values()
    sl.deleteLater()
    QApplication.processEvents()


def test_mainwindow_export_after_modal_dialog_accept(qapp, tmp_path, monkeypatch):
    """End-to-end regression: Export -> modal accept -> worker writes the output file."""
    from PIL import Image
    from darkframe.ui.main_window import MainWindow
    from darkframe.ui import dialogs as D
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    src_dir = tmp_path / "src"
    dest_dir = tmp_path / "dest"
    src_dir.mkdir()
    dest_dir.mkdir()
    src = src_dir / "sample.png"
    Image.new("RGB", (120, 90), (90, 120, 150)).save(src)

    win = MainWindow(open_last=False, restore_workspace=False)
    try:
        assert win.settings.format() == QSettings.IniFormat  # tests must never touch real registry settings
        win.current_path = str(src)
        win.current_adj = A.default_adjustments()
        def auto_accept():
            dlg = QApplication.activeModalWidget()
            if isinstance(dlg, D.ExportDialog):
                dlg.dest_edit.setText(str(dest_dir))
                dlg.format_combo.setCurrentIndex(max(0, dlg.format_combo.findData("jpeg")))
                dlg._accept()
        QTimer.singleShot(80, auto_accept)
        win._export()
        target = dest_dir / "sample_edited.jpg"
        deadline = time.time() + 15.0
        while time.time() < deadline and not target.exists():
            QApplication.processEvents()
            time.sleep(0.02)
        QApplication.processEvents()
        assert target.is_file() and target.stat().st_size > 500
        if win._export_worker is not None:
            win._export_worker.wait(5000)
        assert "Exported 1 of 1 image" in win.status_msg.text()
    finally:
        win.close()
        QApplication.processEvents()

def test_export_preset_restores_saved_destination(qapp, tmp_path, monkeypatch):
    """Regression: presets must remember the destination folder they were saved with."""
    from PySide6.QtWidgets import QInputDialog
    from darkframe.ui import dialogs as D
    from darkframe.engine import export as EXP
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    src_dir = tmp_path / "src"; src_dir.mkdir()
    src = src_dir / "IMG_0001.NEF"; src.write_bytes(b"x")
    dir_a = tmp_path / "preset_dest"; dir_a.mkdir()
    dir_b = tmp_path / "other_dest"; dir_b.mkdir()

    dlg = D.ExportDialog(None, [str(src)], {"dest_dir": str(dir_a), "format": "jpeg",
                                            "quality": 77, "suffix": "_look"})
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("DirPreset", True)))
    dlg._save_preset()
    assert dlg.dest_edit.text() == str(dir_a)
    saved = EXP.list_export_presets()
    assert saved and saved[0]["name"] == "DirPreset"
    assert saved[0]["settings"]["dest_dir"] == str(dir_a)
    dlg.deleteLater()

    # Reopen with a different default destination, then load the preset.
    dlg2 = D.ExportDialog(None, [str(src)], {"dest_dir": str(dir_b)})
    idx = dlg2.preset_combo.findText("DirPreset")
    assert idx > 0
    dlg2.preset_combo.setCurrentIndex(idx)
    assert dlg2.dest_edit.text() == str(dir_a)
    vals = dlg2.values()
    assert vals["dest_dir"] == str(dir_a)
    assert vals["quality"] == 77 and vals["suffix"] == "_look"
    assert dlg2.dest_for(str(src), vals).startswith(str(dir_a))
    dlg2.deleteLater()


def test_gpu_status_pill_for_original_preview(qapp, tmp_path, monkeypatch):
    """Original file previews don't develop, but the pill should show GPU when ready."""
    from darkframe.ui.main_window import MainWindow
    from darkframe.engine import gpu as G
    from darkframe.engine.gpu import GpuStatus
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    win = MainWindow(open_last=False, restore_workspace=False)
    try:
        monkeypatch.setattr(G, "is_enabled", lambda: True)
        monkeypatch.setattr(G, "status", lambda: GpuStatus(True, True, "Test RTX", 1 << 30, 2 << 30, "",
                                                           backend="CuPy CUDA"))
        monkeypatch.setattr(G, "backend_label", lambda: "CuPy CUDA")
        path = str(tmp_path / "x.NEF")
        win.current_path = path
        win.current_adj = A.default_adjustments()
        monkeypatch.setattr(win.service, "current_generation", lambda: 7)
        rgb = np.full((24, 32, 3), 0.5, dtype=np.float32)
        meta = {"original_preview": True, "backend": "CPU", "full_size": (32, 24), "develop_ms": 12}
        win._on_preview_developed(path, 7, rgb, None, meta)
        assert win.status_gpu.text() == "GPU"
        assert "original file preview" in win.status_gpu.toolTip()
        assert "Test RTX" in win.status_gpu.toolTip()
        # Disabled GPU must still show CPU.
        monkeypatch.setattr(G, "status", lambda: GpuStatus(True, False, "Test RTX", 1 << 30, 2 << 30,
                                                           "disabled in preferences", backend="CuPy CUDA"))
        win._on_preview_developed(path, 7, rgb, None, meta)
        assert win.status_gpu.text() == "CPU"
    finally:
        win.close()
        QApplication.processEvents()


def test_shortcuts_remapping_persists_and_detects_conflicts(qapp, tmp_path, monkeypatch):
    from darkframe.ui.main_window import MainWindow
    from darkframe.ui import dialogs as D
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    win = MainWindow(open_last=False, restore_workspace=False)
    try:
        specs = win._shortcut_specs
        assert {"act_export", "layout:builtin:develop", "rating_1", "act_next_theme"} <= set(specs)
        assert win.act_export.shortcut().toString() == "Ctrl+E"
        assert [s.toString() for s in win.act_redo.shortcuts()] == ["Ctrl+Shift+Z", "Ctrl+Y"]
        dlg = D.ShortcutsDialog(win, win._shortcut_dialog_bindings())
        for b, edit, _it in dlg._rows:
            if b["key"] == "act_export":
                edit.setKeySequence(QKeySequence("Ctrl+Alt+E"))
            elif b["key"] == "act_redo":
                edit.clear()
            elif b["key"] == "layout:builtin:develop":
                edit.setKeySequence(QKeySequence("Ctrl+Alt+9"))
        ov = dlg.overrides()
        assert ov["act_export"] == ["Ctrl+Alt+E"]
        assert ov["act_redo"] == []
        assert ov["layout:builtin:develop"] == ["Ctrl+Alt+9"]
        win._set_shortcut_overrides(ov)
        assert win.act_export.shortcut().toString() == "Ctrl+Alt+E"
        assert win.act_redo.shortcuts() == []
        assert win._layout_actions["builtin:develop"].shortcut().toString() == "Ctrl+Alt+9"
        # Conflict: assigning an in-use combo to another action must warn and not accept.
        dlg2 = D.ShortcutsDialog(win, win._shortcut_dialog_bindings())
        for b, edit, _it in dlg2._rows:
            if b["key"] == "act_print":
                edit.setKeySequence(QKeySequence("Ctrl+Alt+E"))
        warned = []
        monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a)))
        dlg2._accept()
        assert warned and dlg2.result() == 0
        dlg2.deleteLater()
        dlg.deleteLater()
    finally:
        win.close()
        QApplication.processEvents()

    win2 = MainWindow(open_last=False, restore_workspace=False)
    try:
        assert win2.act_export.shortcut().toString() == "Ctrl+Alt+E"
        assert win2.act_redo.shortcuts() == []
        assert win2._layout_actions["builtin:develop"].shortcut().toString() == "Ctrl+Alt+9"
        win2._set_shortcut_overrides({})
        assert win2.act_export.shortcut().toString() == "Ctrl+E"
        assert [s.toString() for s in win2.act_redo.shortcuts()] == ["Ctrl+Shift+Z", "Ctrl+Y"]
    finally:
        win2.close()
        QApplication.processEvents()


def test_filmstrip_wheel_modes_and_preferences(qapp, tmp_path, monkeypatch):
    from PIL import Image
    from darkframe.ui.main_window import MainWindow
    from darkframe.ui import dialogs as D
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    folder = tmp_path / "imgs"; folder.mkdir()
    for i in range(6):
        Image.new("RGB", (64, 48), (50 + i * 20, 80, 120)).save(folder / f"img_{i}.png")
    win = MainWindow(open_last=False, restore_workspace=False)
    try:
        win.resize(900, 600)
        win.show()
        win.open_folder(str(folder))
        deadline = time.time() + 15.0
        while time.time() < deadline and win.model.rowCount() < 6:
            QApplication.processEvents()
            time.sleep(0.02)
        assert win.model.rowCount() == 6
        first, second, third = (win.model.record(i).path for i in range(3))
        win._set_view_mode("viewer")
        win._select_path(first)
        QApplication.processEvents()

        def wheel(delta, mods=Qt.NoModifier):
            ev = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, delta),
                             Qt.NoButton, mods, Qt.NoScrollPhase, False)
            win.filmstrip.wheelEvent(ev)

        win._set_filmstrip_wheel_mode("advance")
        assert win.filmstrip.wheel_mode == "advance"
        wheel(-120)
        QApplication.processEvents()
        assert win.current_path == second
        cur = win.current_path
        wheel(-120, Qt.AltModifier)  # Alt scrolls the strip, does not change selection
        QApplication.processEvents()
        assert win.current_path == cur
        win._set_filmstrip_wheel_mode("scroll")
        wheel(-120)
        QApplication.processEvents()
        assert win.current_path == cur
        wheel(-120, Qt.AltModifier)  # Alt advances in scroll mode
        QApplication.processEvents()
        assert win.current_path == third
        pr = D.PreferencesDialog(None, {"filmstrip_wheel_mode": "scroll"})
        assert pr.values()["filmstrip_wheel_mode"] == "scroll"
        pr.deleteLater()
    finally:
        win.close()
        win.deleteLater()
        QApplication.processEvents()

def test_auto_edit_ai_denoise_controls_persistence_and_about_credits(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.main_window import MainWindow, _app_settings
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    s = _app_settings()
    s.remove("auto_edit_ai_denoise"); s.remove("auto_edit_ai_model"); s.sync()
    win = MainWindow(open_last=False, restore_workspace=False)
    try:
        ap = win.auto_panel
        assert ap._auto_ai_chk.text() == "AI Denoise (neural model)"
        assert ap._auto_ai_nafnet.text() == "NAFNet width-32"
        assert ap._auto_ai_nind.text() == "NIND UNet"
        assert ap.ai_denoise_enabled() is False
        assert ap.ai_model() == "nafnet"
        # Auto-Edit Strength defaults to a natural 60%, not 100%.
        assert ap._auto_strength.value() == pytest.approx(60.0)
        assert ap._auto_strength._default == pytest.approx(60.0)
        assert ap._auto_undo_btn.text() == "Undo Auto-Edit"
        assert ap._auto_undo_btn.isEnabled() is False
        # User toggles on and selects a different model -> persisted immediately.
        ap._auto_ai_chk.setChecked(True)
        QApplication.processEvents()
        assert ap.ai_denoise_enabled() is True
        assert s.value("auto_edit_ai_denoise", type=bool) is True
        assert s.value("auto_edit_ai_model") == "nafnet"
        ap._auto_ai_nind.setChecked(True)
        QApplication.processEvents()
        assert ap.ai_model() == "nind"
        assert s.value("auto_edit_ai_model") == "nind"
        # Loaded state does not re-emit/spam settings.
        ap.set_ai_denoise(False, "bogus")
        assert ap.ai_denoise_enabled() is False and ap.ai_model() == "nafnet"
        # About dialog carries both model credits/licenses.
        from darkframe.ui.dialogs import AboutDialog
        ab = AboutDialog(win)
        txt = ab.text()
        assert "NAFNet width-32" in txt and "NIND UNet" in txt
        assert "MIT" in txt and "GPL-3.0" in txt and "ONNX Runtime" in txt
        ab.close(); ab.deleteLater(); _flush_deferred_deletes()
    finally:
        win.close(); win.deleteLater(); _flush_deferred_deletes()
    # Persisted selection is restored in a new window (set true/nind again first).
    s.setValue("auto_edit_ai_denoise", True); s.setValue("auto_edit_ai_model", "nind"); s.sync()
    win2 = MainWindow(open_last=False, restore_workspace=False)
    try:
        assert win2.auto_panel.ai_denoise_enabled() is True
        assert win2.auto_panel.ai_model() == "nind"
        assert win2.auto_panel._auto_ai_nind.isChecked() is True
        # Panel summary includes the AI Denoise status for proposals.
        prop = type("P", (), {})()
        prop.analysis = type("A", (), {"focus_label": "Sharp", "sharpness_score": 88.0,
                                       "noise_label": "High", "iso": 6400})()
        prop.used_mode = "low_light"; prop.detected_scene = "low_light"; prop.strength = 100.0
        prop.findings = ["High noise"]; prop.changes_summary = ["AI Denoise: NIND UNet (50% blend)"]
        nr = A.default_adjustments()["noise_reduction"]
        nr["ai_model"] = "nind"; nr["ai_blend"] = 50.0
        prop.adjustments = {"noise_reduction": nr}
        win2.auto_panel.set_auto_edit_proposal(prop, applied=True)
        summary = win2.auto_panel._auto_summary_lbl.text()
        assert "AI Denoise" in summary and "NIND UNet" in summary and "50%" in summary
    finally:
        win2.close(); win2.deleteLater(); _flush_deferred_deletes()
        s.remove("auto_edit_ai_denoise"); s.remove("auto_edit_ai_model"); s.sync()


def test_auto_edit_ai_denoise_renders_preview(qapp, tmp_path, monkeypatch):
    """Apply Auto-Edit with NAFNet enabled on a noisy image and render the preview."""
    from PIL import Image
    from darkframe.engine import neural_denoise as ND
    from darkframe.ui.main_window import MainWindow, _app_settings
    if not ND.is_available("nafnet"):
        pytest.skip("bundled NAFNet model or inference runtime unavailable")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    s = _app_settings()
    s.remove("auto_edit_ai_denoise"); s.remove("auto_edit_ai_model"); s.sync()
    folder = tmp_path / "noisy"; folder.mkdir()
    rng = np.random.default_rng(7)
    h, w = 160, 220
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([0.10 + 0.5 * xx / w, 0.15 + 0.4 * yy / h, 0.2 + 0.25 * np.sin(xx / 25)], -1)
    img = np.clip(base + rng.normal(0, 0.065, base.shape), 0, 1).astype(np.float32)
    Image.fromarray((img * 255).astype(np.uint8)).save(folder / "noisy.png")
    win = MainWindow(open_last=False, restore_workspace=False)
    try:
        win.resize(1000, 700); win.show(); QApplication.processEvents()
        win.open_folder(str(folder))
        deadline = time.time() + 15.0
        while time.time() < deadline and win.model.rowCount() < 1:
            QApplication.processEvents(); time.sleep(0.02)
        assert win.model.rowCount() == 1
        win._select_path(win.model.record(0).path)
        deadline = time.time() + 15.0
        while time.time() < deadline and win._preview_count < 1:
            QApplication.processEvents(); time.sleep(0.02)
        cnt = win._preview_count
        win.auto_panel.set_ai_denoise(True, "nafnet")
        win._run_auto_edit("general", 100.0, False, apply_changes=True,
                           ai_denoise=True, ai_model="nafnet")
        deadline = time.time() + 30.0
        while time.time() < deadline and win._auto_edit_worker is not None:
            QApplication.processEvents(); time.sleep(0.02)
        assert win._auto_edit_worker is None
        nr = win.current_adj["noise_reduction"]
        assert nr["ai_model"] == "nafnet" and nr["ai_blend"] == 50.0
        deadline = time.time() + 60.0
        while time.time() < deadline and win._preview_count <= cnt:
            QApplication.processEvents(); time.sleep(0.02)
        assert win._preview_count > cnt
        summary = win.auto_panel._auto_summary_lbl.text()
        assert "Applied Edits" in summary and "AI Denoise" in summary and "NAFNet width-32" in summary
        assert win._after_rgb is not None and float(win._after_rgb.max()) <= 1.0 + 1e-4
        # Manual Edit tab shows an explanatory AI status row instead of silently
        # letting the classical NR sliders appear to control the neural output.
        assert "AI Denoise active: NAFNet width-32" in win.panel._noise_ai_lbl.text()
        assert not win.panel._noise_ai_lbl.isHidden()
    finally:
        win.close(); win.deleteLater(); _flush_deferred_deletes()
        s.remove("auto_edit_ai_denoise"); s.remove("auto_edit_ai_model"); s.sync()

def _ae_wait(win, cond, timeout=25.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        QApplication.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def _ae_make_image(path):
    from PIL import Image
    rng = np.random.default_rng(11)
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lum = 0.10 + 0.34 * (xx / w) + 0.12 * (yy / h) + 0.04 * np.sin(xx / 30.0)
    img = np.stack([lum * 1.05, lum, lum * 0.88], -1)
    img = np.clip(img + rng.normal(0, 0.012, img.shape), 0, 1).astype(np.float32)
    Image.fromarray((img * 255.0).astype(np.uint8)).save(path)


def test_auto_edit_undo_button_removes_created_sidecar_and_persists(qapp, tmp_path, monkeypatch):
    """Undo Auto-Edit restores the pre-Auto state, removes its .xmp, and works after reopen."""
    from darkframe.ui.main_window import MainWindow, _app_settings
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    s = _app_settings()
    for k in list(s.allKeys()):
        if k.startswith("auto_edit_undo/"):
            s.remove(k)
    s.sync()
    folder = tmp_path / "undo_auto"; folder.mkdir()
    img_path = folder / "photo.png"
    _ae_make_image(img_path)
    sidecar = SC.sidecar_path(str(img_path))
    assert not os.path.exists(sidecar)

    win = MainWindow(open_last=False, restore_workspace=False)
    try:
        win.resize(1000, 700); win.show(); QApplication.processEvents()
        win.open_folder(str(folder))
        assert _ae_wait(win, lambda: win.model.rowCount() >= 1, 15)
        win._select_path(win.model.record(0).path)
        _ae_wait(win, lambda: win._preview_count >= 1, 15)
        assert win.auto_panel._auto_undo_btn.isEnabled() is False
        win._run_auto_edit("general", 60.0, False, apply_changes=True)
        assert _ae_wait(win, lambda: win._auto_edit_worker is None, 25)
        assert win.auto_panel._auto_undo_btn.isEnabled() is True
        assert not A.is_default(win.current_adj)
        # Autosave writes the XMP sidecar that Auto-Edit is expected to make.
        assert _ae_wait(win, lambda: os.path.isfile(sidecar), 6)
        assert os.path.isfile(sidecar)
    finally:
        win.close(); win.deleteLater(); _flush_deferred_deletes()

    # Reopen the app/window (same isolated QSettings): the undo button is still
    # available and completely removes the sidecar Auto-Edit created.
    win2 = MainWindow(open_last=False, restore_workspace=False)
    try:
        win2.resize(1000, 700); win2.show(); QApplication.processEvents()
        win2.open_folder(str(folder))
        assert _ae_wait(win2, lambda: win2.model.rowCount() >= 1, 15)
        win2._select_path(win2.model.record(0).path)
        _ae_wait(win2, lambda: win2._preview_count >= 1, 15)
        assert win2.auto_panel._auto_undo_btn.isEnabled() is True
        win2.auto_panel._auto_undo_btn.click()
        QApplication.processEvents()
        assert not os.path.exists(sidecar)
        assert A.is_default(win2.current_adj)
        assert win2.auto_panel._auto_undo_btn.isEnabled() is False
        _summary = win2.auto_panel._auto_summary_lbl.text().lower()
        assert "auto-edit undone" in _summary and "removed" in _summary
        assert win2.current_record is not None
        assert win2.current_record.adjustments == A.adjustments_to_json(A.default_adjustments())
    finally:
        win2.close(); win2.deleteLater(); _flush_deferred_deletes()
        for k in list(s.allKeys()):
            if k.startswith("auto_edit_undo/"):
                s.remove(k)
        s.sync()


def test_auto_edit_undo_restores_preexisting_manual_sidecar(qapp, tmp_path, monkeypatch):
    """Undo Auto-Edit restores manual edits and an existing sidecar instead of deleting it."""
    from darkframe.ui.main_window import MainWindow, _app_settings
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    s = _app_settings()
    for k in list(s.allKeys()):
        if k.startswith("auto_edit_undo/"):
            s.remove(k)
    s.sync()
    folder = tmp_path / "undo_manual"; folder.mkdir()
    img_path = folder / "manual.png"
    _ae_make_image(img_path)
    sidecar = SC.sidecar_path(str(img_path))
    manual = A.default_adjustments()
    manual["exposure"]["ev"] = 0.45
    manual["picture_control"]["clarity"] = 12.0
    SC.write_sidecar(str(img_path), manual, rating=3)
    assert os.path.isfile(sidecar)
    before_side = SC.read_sidecar(str(img_path))

    win = MainWindow(open_last=False, restore_workspace=False)
    try:
        win.resize(1000, 700); win.show(); QApplication.processEvents()
        win.open_folder(str(folder))
        assert _ae_wait(win, lambda: win.model.rowCount() >= 1, 15)
        win._select_path(win.model.record(0).path)
        _ae_wait(win, lambda: win._preview_count >= 1, 15)
        assert abs(win.current_adj["exposure"]["ev"] - 0.45) < 1e-6
        win._run_auto_edit("general", 60.0, False, apply_changes=True)
        assert _ae_wait(win, lambda: win._auto_edit_worker is None, 25)
        # Auto-Edit overwrote the adjustments (and autosave the sidecar).
        assert _ae_wait(win, lambda: SC.read_sidecar(str(img_path)) is not None, 5)
        assert win.auto_panel._auto_undo_btn.isEnabled() is True
        win.auto_panel._auto_undo_btn.click()
        QApplication.processEvents()
        assert os.path.isfile(sidecar)
        after_side = SC.read_sidecar(str(img_path))
        assert after_side is not None
        assert abs(after_side["adjustments"]["exposure"]["ev"] - 0.45) < 1e-6
        assert abs(after_side["adjustments"]["picture_control"]["clarity"] - 12.0) < 1e-6
        assert after_side.get("rating") == 3
        assert before_side is not None
        assert win.auto_panel._auto_undo_btn.isEnabled() is False
        assert abs(win.current_adj["exposure"]["ev"] - 0.45) < 1e-6
        _summary = win.auto_panel._auto_summary_lbl.text().lower()
        assert "auto-edit undone" in _summary and "restored" in _summary
    finally:
        win.close(); win.deleteLater(); _flush_deferred_deletes()
        for k in list(s.allKeys()):
            if k.startswith("auto_edit_undo/"):
                s.remove(k)
        s.sync()


def test_logging_setup_rebinds_when_log_directory_changes(tmp_path, monkeypatch):
    """Changing LOCALAPPDATA must rebind the rotating handler (not keep writing to old dir)."""
    from darkframe import logging_setup
    dir_a = tmp_path / "log_a"; dir_b = tmp_path / "log_b"
    monkeypatch.setenv("LOCALAPPDATA", str(dir_a))
    lg = logging_setup.get_logger("test.rebind")
    lg.info("first-dir-marker")
    for h in logging_setup.setup_logging().handlers:
        h.flush()
    path_a = logging_setup.log_file_path()
    assert "first-dir-marker" in path_a.read_text(encoding="utf-8", errors="replace")

    monkeypatch.setenv("LOCALAPPDATA", str(dir_b))
    lg = logging_setup.get_logger("test.rebind")
    lg.info("second-dir-marker")
    for h in logging_setup.setup_logging().handlers:
        h.flush()
    path_b = logging_setup.log_file_path()
    text_b = path_b.read_text(encoding="utf-8", errors="replace")
    assert "second-dir-marker" in text_b
    assert path_a != path_b
