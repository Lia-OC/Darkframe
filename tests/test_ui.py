"""Offscreen UI tests: drive the real MainWindow through typical workflows."""
from __future__ import annotations

import os
import shutil
import sys
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLES = os.path.join(ROOT, "qa", "sample_images")

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(SAMPLES, "DSC_3497.NEF")),
                                reason="sample images not present")


@pytest.fixture(scope="session")
def qapp(tmp_path_factory):
    from darkframe.ui.theme import apply_studio_theme
    base = tmp_path_factory.mktemp("darkframe_ui")
    os.environ["LOCALAPPDATA"] = str(base)
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(base / "config"))
    app = QApplication.instance() or QApplication([])
    apply_studio_theme(app)
    yield app


@pytest.fixture()
def win(qapp, tmp_path):
    from darkframe.ui.main_window import MainWindow
    folder = tmp_path / "images"
    folder.mkdir()
    for f in ("DSC_3497.NEF", "DSC_3500.NEF", "sample.bmp"):
        shutil.copy(os.path.join(SAMPLES, f), folder / f)
    w = MainWindow(open_last=False, restore_workspace=False)
    w.resize(1500, 950)
    w.show()
    w.open_folder(str(folder))
    yield w
    w.close()
    w.deleteLater()
    from PySide6.QtCore import QEvent
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()


def pump_until(cond, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        QApplication.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def pump(seconds=0.1):
    t0 = time.time()
    while time.time() - t0 < seconds:
        QApplication.processEvents()
        time.sleep(0.01)


def wait_preview(w, prev_count, timeout=30.0):
    ok = pump_until(lambda: w._preview_count > prev_count, timeout)
    assert ok, f"preview did not arrive (status={w.status_msg.text()!r})"
    pump(0.05)
    return True


def select_nef(w):
    for i in range(w.model.rowCount()):
        rec = w.model.record(i)
        if rec.is_raw:
            w._select_path(rec.path)
            return rec
    raise AssertionError("no RAW in samples")


# ---------------------------------------------------------------------------


def test_open_folder_and_select(win):
    assert win.model.rowCount() == 3
    rec = select_nef(win)
    assert wait_preview(win, 0)
    assert win._after_rgb is not None
    assert win._after_rgb.shape[2] == 3
    assert win.viewer._qimg is not None
    assert win.histogram._hist is not None
    assert rec.name in win.info_label.text()
    assert win.current_meta.get("iso")
    # Default viewing shows the file's own original preview with no edits applied
    from darkframe.model import adjustments as A
    assert A.is_default(win.current_adj)
    assert A.modified_sections(win.current_adj) == []
    assert win.current_meta.get("original_preview") is True
    # panel knows the adjustment tree
    assert ("exposure", "ev") in win.panel._rows
    assert ("white_balance", "mode") in win.panel._combos
    assert "picture_control" in win.panel._sections
    assert win.filmstrip.count() == 3


def test_panel_slider_undo_redo(win):
    select_nef(win)
    assert wait_preview(win, 0)
    base_mean = float(win._after_rgb.mean())
    cnt = win._preview_count
    win.panel._rows[("exposure", "ev")].set_value(1.0, emit=True)
    wait_preview(win, cnt)
    bright_mean = float(win._after_rgb.mean())
    assert bright_mean > base_mean + 0.02
    assert abs(win.current_adj["exposure"]["ev"] - 1.0) < 1e-6
    # commit history and undo
    win._flush_history()
    assert win.act_undo.isEnabled()
    cnt = win._preview_count
    win.undo()
    wait_preview(win, cnt)
    assert abs(win.current_adj["exposure"]["ev"]) < 1e-6
    assert abs(float(win._after_rgb.mean()) - base_mean) < 0.005
    cnt = win._preview_count
    win.redo()
    wait_preview(win, cnt)
    assert abs(win.current_adj["exposure"]["ev"] - 1.0) < 1e-6


def test_section_toggle_disables_effect(win):
    select_nef(win)
    assert wait_preview(win, 0)
    cnt = win._preview_count
    win.panel._rows[("exposure", "ev")].set_value(1.0, emit=True)
    wait_preview(win, cnt)
    bright = float(win._after_rgb.mean())
    # uncheck the Exposure section checkbox
    sec = win.panel._sections["exposure"]
    cnt = win._preview_count
    sec.check.setChecked(False)
    pump_until(lambda: win._preview_count > cnt, 20)
    assert float(win._after_rgb.mean()) < bright - 0.02


def test_crop_tool_flow(win):
    select_nef(win)
    assert wait_preview(win, 0)
    win._set_view_mode("viewer")
    h0, w0 = win._after_rgb.shape[:2]
    cnt = win._preview_count
    win._on_tool_requested("crop")
    assert win._tool == "crop" and win.viewer.tool == "crop"
    assert win.crop_bar.isVisibleTo(win)
    wait_preview(win, cnt)
    assert win._after_rgb.shape[:2] == (h0, w0)  # crop removed while editing
    win._on_crop_changed([0.1, 0.1, 0.5, 0.5])
    cnt = win._preview_count
    win._on_crop_committed()
    wait_preview(win, cnt)
    assert win._tool == ""
    assert win.current_adj["geometry"]["crop"] == [0.1, 0.1, 0.5, 0.5]
    h1, w1 = win._after_rgb.shape[:2]
    assert abs(w1 - w0 * 0.5) <= 3 and abs(h1 - h0 * 0.5) <= 3
    assert not win.crop_bar.isVisibleTo(win)
    # cancel flow leaves crop untouched
    cnt = win._preview_count
    win._on_tool_requested("crop")
    wait_preview(win, cnt)
    win._on_crop_changed([0.0, 0.0, 0.4, 0.4])
    cnt = win._preview_count
    win._on_crop_cancelled()
    wait_preview(win, cnt)
    assert win.current_adj["geometry"]["crop"] == [0.1, 0.1, 0.5, 0.5]
    assert abs(win._after_rgb.shape[1] - w1) <= 1


def test_control_points_and_spots(win):
    select_nef(win)
    assert wait_preview(win, 0)
    base = win._after_rgb.copy()
    win._on_tool_requested("control_points")
    assert win._tool == "control_points"
    cnt = win._preview_count
    win._on_viewer_clicked(0.5, 0.45)
    wait_preview(win, cnt)
    pts = win.panel._adj["retouch"]["control_points"]
    assert len(pts) == 1 and pts[0]["sample"] is not None
    assert len(win.viewer.tool_points) == 1
    # give it a strong brightness boost and check the render changes locally
    cnt = win._preview_count
    win.panel._on_cp_slider("brightness", 60.0)
    win.panel._on_cp_slider("r", 0.35)
    wait_preview(win, cnt)
    # Default viewing uses the embedded original preview; an edited RAW render can
    # differ by a pixel in preview dimensions, so compare at the current size.
    import cv2
    base_cmp = cv2.resize(base, (win._after_rgb.shape[1], win._after_rgb.shape[0]),
                          interpolation=cv2.INTER_AREA)
    assert abs(win._after_rgb - base_cmp).mean() > 1e-4
    # move + remove
    cnt = win._preview_count
    win._on_point_moved(0, 0.3, 0.3)
    wait_preview(win, cnt)
    assert abs(win.panel._adj["retouch"]["control_points"][0]["x"] - 0.3) < 1e-3
    cnt = win._preview_count
    win._on_point_removed(0)
    wait_preview(win, cnt)
    assert win.panel._adj["retouch"]["control_points"] == []

    win._on_tool_requested("spots")
    cnt = win._preview_count
    win._on_viewer_clicked(0.6, 0.6)
    wait_preview(win, cnt)
    assert len(win.panel._adj["retouch"]["spots"]) == 1
    win._on_tool_requested("")


def test_gray_point_and_rotate(win):
    select_nef(win)
    assert wait_preview(win, 0)
    win._on_tool_requested("gray_point")
    assert win._tool == "gray_point"
    cnt = win._preview_count
    win._on_viewer_clicked(0.5, 0.5)
    wait_preview(win, cnt)
    assert win.current_adj["white_balance"]["mode"] == "gray_point"
    assert win.current_adj["white_balance"]["gray_point"] == [0.5, 0.5]
    assert win._tool == ""

    h0, w0 = win._after_rgb.shape[:2]
    cnt = win._preview_count
    win._rotate(90)
    wait_preview(win, cnt)
    assert win.current_adj["geometry"]["rotation"] == 90
    assert win._after_rgb.shape[:2] == (w0, h0)
    cnt = win._preview_count
    win._rotate(270)
    wait_preview(win, cnt)
    assert win.current_adj["geometry"]["rotation"] == 0


def test_sidecar_is_source_of_truth(win):
    rec = select_nef(win)
    assert wait_preview(win, 0)
    cnt = win._preview_count
    win.panel._rows[("exposure", "ev")].set_value(0.5, emit=True)
    wait_preview(win, cnt)
    win.save_sidecar_now()
    sp = os.path.splitext(rec.path)[0] + ".xmp"
    assert os.path.exists(sp)
    other = [win.model.record(i) for i in range(win.model.rowCount())
             if win.model.record(i).path != rec.path][0]
    win._select_path(other.path)
    pump(0.05)
    os.remove(sp)
    cnt = win._preview_count
    win._select_path(rec.path)
    wait_preview(win, cnt)
    # no sidecar -> original state
    assert win.current_adj["exposure"]["ev"] == 0.0


def test_rating_label_sidecar_persistence(win):
    rec = select_nef(win)
    assert wait_preview(win, 0)
    win._set_rating(4)
    win._set_label(2)
    sp = os.path.splitext(rec.path)[0] + ".xmp"
    assert os.path.exists(sp)
    from darkframe.model import sidecar as SC
    got = SC.read_sidecar(rec.path)
    assert got["rating"] == 4 and got["label"] == 2
    # edit something, save, reload from sidecar after re-selecting
    cnt = win._preview_count
    win.panel._rows[("exposure", "ev")].set_value(-0.5, emit=True)
    wait_preview(win, cnt)
    win.save_sidecar_now()
    got = SC.read_sidecar(rec.path)
    assert abs(got["adjustments"]["exposure"]["ev"] + 0.5) < 1e-6
    assert win._dirty is False
    # switch to another image and back: adjustments come from the sidecar
    other = [win.model.record(i) for i in range(win.model.rowCount()) if win.model.record(i).path != rec.path][0]
    win._select_path(other.path)
    pump(0.05)
    cnt = win._preview_count
    win._select_path(rec.path)
    wait_preview(win, cnt)
    assert abs(win.current_adj["exposure"]["ev"] + 0.5) < 1e-6
    assert win.current_record.rating == 4


def test_before_after_and_view_modes(win):
    select_nef(win)
    assert wait_preview(win, 0)
    assert win.stack.currentIndex() == 0
    win._set_view_mode("viewer")
    assert win.stack.currentIndex() == 1
    cnt = win._preview_count
    win.act_before_after.setChecked(True)
    win._toggle_before_after(True)
    wait_preview(win, cnt)
    assert win._before_rgb is not None and win.viewer.before_after
    win._toggle_before_after(False)
    win.act_before_after.setChecked(False)
    assert not win.viewer.before_after
    win._set_view_mode("grid")
    assert win.stack.currentIndex() == 0
    # overlays
    win._toggle_overlay_grid(True); assert win.viewer.show_grid
    win._toggle_lost_highlights(True); assert win.viewer.show_highlights
    win._toggle_lost_shadows(True); assert win.viewer.show_shadows
    win.viewer.zoom_in()
    assert win.viewer.zoom_percent() > 0
    win.viewer.set_zoom(1.0)
    assert abs(win.viewer.zoom_percent() - 100.0) < 1e-6
    win.viewer.fit_to_screen()


def test_copy_paste_and_revert(win):
    select_nef(win)
    assert wait_preview(win, 0)
    cnt = win._preview_count
    win.panel._rows[("exposure", "ev")].set_value(0.75, emit=True)
    wait_preview(win, cnt)
    win._copy_adjustments()
    assert win.act_paste_adj.isEnabled()
    win._revert_to_original()
    assert win.current_adj["exposure"]["ev"] == 0.0
    win._paste_adjustments()
    assert abs(win.current_adj["exposure"]["ev"] - 0.75) < 1e-6
    win._revert_to_original()
    assert win.current_adj["exposure"]["ev"] == 0.0


def test_export_worker(win, tmp_path):
    from darkframe.ui.main_window import BatchExportWorker
    rec = select_nef(win)
    assert wait_preview(win, 0)
    win.panel._rows[("exposure", "ev")].set_value(0.3, emit=True)
    pump(0.05)
    win._flush_history()
    dest = tmp_path / "out.jpg"
    jobs = [{"path": rec.path, "dest": str(dest), "adj": win.current_adj, "fmt": "jpeg",
             "quality": 85, "bit_depth": 8, "resize": {"mode": "long_edge", "value": 800},
             "apply": True, "dust_ref": None}]
    worker = BatchExportWorker(jobs)
    res = {}
    worker.doneOk.connect(lambda ok, errs: res.update(ok=ok, errs=errs))
    worker.run()  # synchronous for the test
    assert res["ok"] == 1 and not res["errs"]
    assert dest.exists() and dest.stat().st_size > 5000
    from PIL import Image
    with Image.open(dest) as im:
        assert max(im.size) == 800


def test_export_dialog_and_prefs(win, tmp_path):
    from darkframe.ui.dialogs import ExportDialog, PreferencesDialog
    paths = [win.model.record(0).path]
    dlg = ExportDialog(win, paths, {"format": "png", "quality": 90})
    vals = dlg.values()
    assert vals["format"] == "png" and vals["dest_dir"]
    assert vals["color_space"] == "srgb" and vals["embed_icc"] and vals["copy_exif"]
    assert vals["demosaic"] == "default"
    dlg.demosaic_combo.setCurrentIndex(dlg.demosaic_combo.findData("dcb"))
    assert dlg.values()["demosaic"] == "dcb"
    vals["dest_dir"] = str(tmp_path)
    vals["suffix"] = "_x"
    assert dlg.dest_for(paths[0], vals) == os.path.join(str(tmp_path), os.path.splitext(os.path.basename(paths[0]))[0] + "_x.png")
    vals["template"] = "{name}_{seq:3}"
    assert dlg.dest_for(paths[0], vals, 2).endswith("_003.png")
    dlg.deleteLater()

    prefs = PreferencesDialog(win, {"export_format": "tiff", "export_quality": 80,
                                    "export_color_space": "adobe_rgb", "export_copy_exif": False,
                                    "preview_max_side": 1400, "autosave_sidecar": False,
                                    "thumb_size": 192, "use_gpu": False})
    pv = prefs.values()
    assert pv["export_format"] == "tiff" and pv["export_quality"] == 80 and pv["thumb_size"] == 192
    assert pv["export_color_space"] == "adobe_rgb" and pv["export_copy_exif"] is False
    assert pv["use_gpu"] is False and prefs.gpu_status_lbl.text()
    assert prefs.gpu_off_radio.isChecked() and not prefs.gpu_on_radio.isChecked()
    prefs.deleteLater()


def test_preview_service_propagates_gpu_backend_meta(win, monkeypatch):
    """Status-bar tooltip needs gpu_backend from develop info; fallback CPU must not show GPU metadata."""
    import numpy as np
    from darkframe.engine import pipeline
    from darkframe.engine.service import PreviewService

    seen = []
    svc = PreviewService(max_side=64)
    try:
        svc.developed.connect(lambda path, gen, rgb, before, meta: seen.append(dict(meta)))
        real = pipeline.develop

        def fake_gpu(img, adj, **kw):
            info = kw.get("info")
            if info is not None:
                info.update({"backend": "GPU", "gpu_device": "Test GPU", "gpu_backend": "PyTorch XPU"})
            return real(img, adj)

        monkeypatch.setattr(pipeline, "develop", fake_gpu)
        svc.request(os.path.join(SAMPLES, "sample.bmp"), None)
        assert pump_until(lambda: len(seen) >= 1, 10)
        assert seen[-1].get("gpu_backend") == "PyTorch XPU"
        assert seen[-1].get("gpu_device") == "Test GPU"

        def fake_fallback(img, adj, **kw):
            info = kw.get("info")
            if info is not None:
                info.update({"backend": "CPU", "gpu_device": "old GPU", "gpu_backend": "old backend"})
            return real(img, adj)

        monkeypatch.setattr(pipeline, "develop", fake_fallback)
        seen.clear()
        svc.invalidate()
        svc.request(os.path.join(SAMPLES, "sample.bmp"), None)
        assert pump_until(lambda: len(seen) >= 1, 10)
        assert seen[-1].get("backend") == "CPU"
        assert "gpu_backend" not in seen[-1] and "gpu_device" not in seen[-1]
    finally:
        svc.shutdown(wait=True)
        svc.deleteLater()
        pump(0.05)


def test_malformed_sidecar_does_not_crash_selection(win, tmp_path):
    from PIL import Image
    img = tmp_path / "broken.jpg"
    Image.new("RGB", (160, 120), (90, 110, 130)).save(img)
    (tmp_path / "broken.xmp").write_text(
        '<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:darkframe="http://darkframe.local/ns/1.0/"><rdf:Description rdf:about="">'
        '<darkframe:GPS>{"lat":"oops","lon":1234,"alt":"bad"}</darkframe:GPS>'
        '<darkframe:Snapshots>["text", 5, {"name":7}]</darkframe:Snapshots>'
        '</rdf:Description></rdf:RDF>', encoding="utf-8")
    win.open_folder(str(tmp_path))
    pump(0.1)
    row = win.model.row_for_path(str(img))
    assert row >= 0
    win._select_path(str(img))
    pump(0.5)
    assert win.current_path == str(img)
    assert win._current_gps is None
    assert win._snapshots == []


def test_preview_clear_render_cache_replaces_caches(win):
    import numpy as np
    from darkframe.engine.service import PreviewService
    svc = PreviewService(max_side=64)
    try:
        old_stage = svc._stage_cache
        old_before = svc._before_cache
        svc._dust_cache[("x", 64)] = np.zeros((2, 2, 3), np.float32)
        gen = svc.current_generation()
        svc.clear_render_cache()
        assert svc._stage_cache is not old_stage
        assert svc._before_cache is not old_before
        assert not svc._dust_cache
        assert svc.current_generation() > gen
    finally:
        svc.shutdown(wait=True)
        svc.deleteLater()
        pump(0.05)


def test_preferences_gpu_status_label_tracks_radio(win, monkeypatch):
    from darkframe.engine import gpu as engine_gpu
    from darkframe.engine.gpu import GpuStatus
    from darkframe.ui.dialogs import PreferencesDialog
    monkeypatch.setattr(engine_gpu, "status",
                        lambda: GpuStatus(True, True, "Fake RTX", 512 * 1024 * 1024,
                                          8192 * 1024 * 1024, "", backend="CuPy CUDA"))
    dlg = PreferencesDialog(win, {"use_gpu": True})
    try:
        base = dlg.gpu_status_lbl.text()
        assert "Fake RTX" in base and "CPU-only mode selected" not in base
        dlg.gpu_off_radio.setChecked(True)
        assert "CPU-only mode selected" in dlg.gpu_status_lbl.text()
        dlg.gpu_on_radio.setChecked(True)
        assert "CPU-only mode selected" not in dlg.gpu_status_lbl.text()
    finally:
        dlg.deleteLater()
        pump(0.05)


def test_gpu_cpu_options_menu(win):
    """Top-level Options menu lets the user pick GPU acceleration or CPU only."""
    from darkframe.engine import gpu as engine_gpu
    titles = [a.text().replace("&", "") for a in win.menuBar().actions()]
    assert "Options" in titles
    orig = bool(win.settings.value("use_gpu", True, type=bool))
    env_active = bool(engine_gpu._env_enabled())
    try:
        win.act_gpu_off.trigger()
        pump(0.05)
        assert bool(win.settings.value("use_gpu", True, type=bool)) is False
        assert engine_gpu.is_enabled() is False
        assert win.act_gpu_off.isChecked() and not win.act_gpu_on.isChecked()
        assert "CPU" in win.status_gpu.text()
        win.act_gpu_on.trigger()
        pump(0.05)
        assert bool(win.settings.value("use_gpu", True, type=bool)) is True
        if env_active:  # DARKFRAME_GPU=0 is a process-wide kill switch used by CI
            assert engine_gpu.is_enabled() is True
        assert win.act_gpu_on.isChecked() and not win.act_gpu_off.isChecked()
    finally:
        win._set_gpu_enabled(orig)


def test_filter_bar_and_sort_menu(win):
    assert win.model.rowCount() == 3
    win.f_type.setCurrentIndex(win.f_type.findData("raw"))
    assert win.model.rowCount() == 2
    win.f_rating.setCurrentIndex(win.f_rating.findData(5))
    assert win.model.rowCount() == 0
    win.f_clear.click()
    assert win.model.rowCount() == 3
    win.f_text.setText("sample")
    assert win.model.rowCount() == 1
    win.f_text.setText("")
    win.f_label.setCurrentIndex(win.f_label.findData(3))
    assert win.model.rowCount() == 0
    win._clear_filter_ui()
    assert win.model.rowCount() == 3
    win._set_sort("File Size", True)
    assert win.model.sort_desc and win.model.sort_key == "File Size"
    assert win.sort_desc_act.isChecked() and win.sort_actions["File Size"].isChecked()
    win._set_sort("Name", False)
    assert win.model.sort_key == "Name" and not win.model.sort_desc


def test_filter_sort_and_thumb_size(win):
    assert win.model.rowCount() == 3
    win.model.set_filter(type="raw")
    assert win.model.rowCount() == 2
    win.model.set_filter(rating=5)
    assert win.model.rowCount() == 0
    win.model.clear_filter()
    assert win.model.rowCount() == 3
    win.model.set_sort("File Type")
    assert win.model.rowCount() == 3
    win.model.set_sort("Name")
    win._apply_thumb_size(192)
    assert win.model.thumb_size() == 192
    win._apply_thumb_size(160)


def test_load_save_adjustments_file(win, tmp_path):
    select_nef(win)
    assert wait_preview(win, 0)
    cnt = win._preview_count
    win.panel._rows[("exposure", "ev")].set_value(0.4, emit=True)
    wait_preview(win, cnt)
    f = tmp_path / "adj.nka"
    from darkframe.model import sidecar as SC
    SC.save_adjustment_file(str(f), win.current_adj)
    win._revert_to_original()
    assert win.current_adj["exposure"]["ev"] == 0.0
    win._apply_new_adjustments(SC.load_adjustment_file(str(f)))
    assert abs(win.current_adj["exposure"]["ev"] - 0.4) < 1e-6


def test_layout_sanity(win):
    import time as _t
    select_nef(win)
    assert wait_preview(win, 0)
    win._set_view_mode("viewer")
    pump(0.15)
    for name, wdg in (("viewer", win.viewer), ("panel", win.panel), ("histogram", win.histogram),
                      ("filmstrip", win.filmstrip), ("thumb_view", win.thumb_view),
                      ("browser", win.browser)):
        assert wdg.width() > 40 and wdg.height() > 30, f"{name} too small: {wdg.width()}x{wdg.height()}"
    assert win.viewer.image_size()[0] == win._after_rgb.shape[1]
    # the right dock holds the edit palette, Auto-Edit tab, info and versions
    assert win.tabs.count() == 4  # Edit, Auto-Edit, Info, Versions
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == ["Edit", "Auto-Edit", "Info", "Versions"]
    assert "auto_edit" not in win.panel._sections
    assert win.tabs.indexOf(win.auto_panel) == 1
    assert win.panel._sections["exposure"].body.isVisible() is True
    assert win.panel._sections["active_dlighting"].body.isVisible() is False
    assert win.panel._sections["active_dlighting"].check.isChecked() is True
    # zoom label reflects the viewer
    win.viewer.set_zoom(1.0)
    assert "100" in win.status_zoom.text()
    win.viewer.fit_to_screen()
    win._set_view_mode("grid")


def test_slideshow_and_stepping(win):
    rec = select_nef(win)
    assert wait_preview(win, 0)
    row = win.model.row_for_path(rec.path)
    win._step_selection(1 if row + 1 < win.model.rowCount() else -1)
    pump(0.05)
    assert win.current_path != rec.path
    win._start_slideshow()
    assert win._slideshow_active
    win._slideshow_next()
    pump(0.05)
    win._stop_slideshow()
    assert not win._slideshow_active


def test_list_view_and_stacking(win):
    from PySide6.QtWidgets import QListView
    from darkframe.model.catalog import FileRecord
    from darkframe.ui.thumb_view import ROLE_STACK_COUNT, ThumbListModel

    win.act_view_list.trigger()
    assert win.thumb_view.is_list_mode()
    assert win.thumb_view.viewMode() == QListView.ListMode
    assert win.stack.currentIndex() == 0
    win.act_view_grid.trigger()
    assert not win.thumb_view.is_list_mode()
    assert win.thumb_view.viewMode() == QListView.IconMode

    m = ThumbListModel()

    def rec(name, raw):
        return FileRecord(path=os.path.join("C:/x", name), folder="C:/x", name=name,
                          ext=os.path.splitext(name)[1].lstrip(".").lower(), size=1, mtime=1.0,
                          is_raw=raw)

    m.set_records([rec("A.NEF", True), rec("A.JPG", False), rec("B.JPG", False), rec("C.NEF", True)])
    assert m.rowCount() == 4
    m.set_stack("raw_jpeg")
    assert m.rowCount() == 3
    names = {m.record(i).name for i in range(m.rowCount())}
    assert names == {"A.NEF", "B.JPG", "C.NEF"}
    row = m.row_for_path(os.path.join("C:/x", "A.NEF"))
    assert m.data(m.index(row), ROLE_STACK_COUNT) == 2
    assert set(m.stack_members(os.path.join("C:/x", "A.NEF"))) == {
        os.path.join("C:/x", "A.NEF"), os.path.join("C:/x", "A.JPG")}
    m.set_stack("off")
    assert m.rowCount() == 4

    win.act_stack_pairs.trigger()
    assert win.model.stack_mode == "raw_jpeg"
    win.act_stack_pairs.trigger()
    assert win.model.stack_mode == "off"


def test_vertical_filmstrip_and_compare_views(win):
    from PySide6.QtWidgets import QListWidget

    select_nef(win)
    assert wait_preview(win, 0)

    win.act_film_v.trigger()
    assert win._film_vertical
    assert win.filmstrip.flow() == QListWidget.TopToBottom
    assert win.filmstrip.maximumWidth() == 108
    pump(0.05)
    win.act_film_h.trigger()
    assert not win._film_vertical
    assert win.filmstrip.flow() == QListWidget.LeftToRight
    assert win.filmstrip.height() == 96

    win.act_compare2.trigger()
    assert win.stack.currentIndex() == 2
    assert win.compare.mode() == 2 and win.compare.pane_count() == 2
    assert pump_until(lambda: all(p.has_image() for p in win.compare.panes()), 30)
    p0, p1 = win.compare.panes()
    assert p0.path and p1.path and p0.path != p1.path

    win.act_compare4.trigger()
    assert win.compare.mode() == 4 and win.compare.pane_count() == 4
    assert pump_until(lambda: sum(1 for p in win.compare.panes() if p.has_image()) >= 3, 30)

    win.act_view_viewer.trigger()
    assert win.stack.currentIndex() == 1


def test_print_and_photo_info(win, tmp_path):
    import numpy as np
    from PySide6.QtPrintSupport import QPrinter
    from darkframe.engine.photoinfo import write_photo_info
    from darkframe.ui.printing import print_image, target_rect

    r = target_rect(4000, 3000, 800, 800, mode="fit")
    assert abs(r.width() - 800) < 1e-6 and abs(r.height() - 600) < 1e-6
    assert abs(r.top() - 100) < 1e-6
    r2 = target_rect(300, 300, 800, 800, mode="actual", ppi=300, device_dpi=300)
    assert abs(r2.width() - 300) < 1e-6
    r3 = target_rect(3000, 3000, 800, 800, mode="actual", ppi=300, device_dpi=300)
    assert abs(r3.width() - 800) < 1e-6  # too big -> scaled down to fit

    printer = QPrinter(QPrinter.HighResolution)
    printer.setOutputFormat(QPrinter.PdfFormat)
    pdf = tmp_path / "out.pdf"
    printer.setOutputFileName(str(pdf))
    img = np.full((120, 160, 3), 0.5, dtype=np.float32)
    assert print_image(printer, img, mode="fit")
    data = pdf.read_bytes()
    assert data[:4] == b"%PDF" and len(data) > 500

    rec = select_nef(win)
    csv_path = tmp_path / "info.csv"
    write_photo_info([rec.path], str(csv_path))
    text = csv_path.read_text(encoding="utf-8-sig")
    assert "File,Camera" in text and "NIKON" in text
    txt_path = tmp_path / "info.txt"
    write_photo_info([rec.path], str(txt_path))
    assert "\t" in txt_path.read_text(encoding="utf-8")


def test_new_1to1_ui_workflows(win, tmp_path):
    import numpy as np
    from PySide6.QtPrintSupport import QPrinter
    from darkframe.model import adjustments as A
    from darkframe.model import sidecar as SC
    from darkframe.ui.printing import print_contact_sheet

    rec = select_nef(win)
    assert wait_preview(win, 0)

    # 1. Focus Point overlay from Nikon MakerNote AFInfo2
    win.act_show_focus.setChecked(True)
    win._toggle_focus_box(True)
    assert win.viewer.show_focus_box and win.viewer._focus_rect is not None

    # 2. Fit Short Edge + Navigator viewport sync
    win.act_show_nav.trigger()
    assert win.nav_holder.isVisibleTo(win)
    win.viewer.fit_short_edge()
    win.viewer.set_zoom(2.0)
    assert win.navigator._view_rect is not None
    win.viewer.center_on(0.25, 0.25)
    win.viewer.fit_to_screen()

    # 3. Aspect-locked crop (1 : 1)
    win._on_tool_requested("crop")
    win.panel._aspect_combo.setCurrentIndex(win.panel._aspect_combo.findData("1 : 1"))
    assert win.viewer.crop_aspect is not None and abs(win.viewer.crop_aspect - 1.0) < 1e-4
    win._on_crop_cancelled()

    # 4. Interactive Straighten Horizon angle
    cnt = win._preview_count
    win._on_tool_requested("straighten")
    assert win._tool == "straighten"
    win._on_straighten_angle(2.5)
    wait_preview(win, cnt)
    assert abs(win.current_adj["geometry"]["straighten"] - 2.5) < 1e-4

    # 5. Auto Contrast & Levels pipettes
    cnt = win._preview_count
    win._on_auto_contrast()
    wait_preview(win, cnt)
    assert win.current_adj["levels_curves"]["in_white"] > win.current_adj["levels_curves"]["in_black"]
    cnt = win._preview_count
    win._on_tool_requested("pick_gray")
    win._on_viewer_clicked(0.5, 0.5)
    wait_preview(win, cnt)
    assert len(win.current_adj["levels_curves"]["red"]) == 3

    # 6. Color Control Point Show Affected Area mask
    win._on_tool_requested("control_points")
    cnt = win._preview_count
    win._on_viewer_clicked(0.5, 0.5)
    wait_preview(win, cnt)
    win.panel._cp_show_mask_chk.setChecked(True)
    assert win.viewer._cp_mask is not None
    win.panel._cp_show_mask_chk.setChecked(False)
    assert win.viewer._cp_mask is None
    win._on_tool_requested("")

    # 7. Adjustment Preset record & apply
    adj = A.default_adjustments()
    adj["active_dlighting"] = "high"
    p = A.save_preset("Test Look", adj)
    win.panel.refresh_presets()
    idx = win.panel._preset_combo.findText("Test Look")
    assert idx > 0
    win.panel._preset_combo.setCurrentIndex(idx)
    cnt = win._preview_count
    win.panel._apply_selected_preset()
    wait_preview(win, cnt)
    assert win.current_adj["active_dlighting"] == "high"
    A.delete_preset(str(p))

    # 8. IPTC & GPS editor roundtrip to sidecar
    win.iptc_edits["title"].setText("Test Sunset")
    win.iptc_edits["keywords"].setText("nikon, raw")
    win._save_iptc(apply_all=False)
    win.gps_lat_edit.setText("51.5074")
    win.gps_lon_edit.setText("-0.1278")
    win._save_gps()
    side = SC.read_sidecar(rec.path)
    assert side["iptc"]["title"] == "Test Sunset"
    assert side["iptc"]["keywords"] == ["nikon", "raw"]
    assert abs(side["gps"]["lat"] - 51.5074) < 1e-4

    # 9. Albums in BrowserPanel
    aid = win.catalog.create_album("QA Album")
    win.catalog.add_to_album(aid, [rec.path])
    win.browser.refresh_albums()
    win.open_album(aid, "QA Album")
    assert win.model.rowCount() == 1
    win.open_folder(os.path.dirname(rec.path))
    assert win.model.rowCount() == 3

    # 10. Copy Modified + Selective Paste across selection
    select_nef(win)
    win.panel._rows[("exposure", "ev")].set_value(0.5, emit=True)
    win._copy_modified_adjustments()
    assert "exposure" in win._clipboard_sections
    win._revert_to_original()
    win._paste_sections_to_selection(["exposure"])
    assert abs(win.current_adj["exposure"]["ev"] - 0.5) < 1e-6

    # 11. CompareView synchronized zoom/pan & Contact Sheet PDF print
    win.compare.set_mode(2)
    win.compare._sync_zoom_pan(2.0, 0.1, -0.1)
    assert all(abs(p._zoom - 2.0) < 1e-6 for p in win.compare.panes())
    printer = QPrinter(QPrinter.HighResolution)
    printer.setOutputFormat(QPrinter.PdfFormat)
    pdf = tmp_path / "contact.pdf"
    printer.setOutputFileName(str(pdf))
    sample_img = np.full((80, 120, 3), 0.4, dtype=np.float32)
    assert print_contact_sheet(printer, [("A.NEF", sample_img), ("B.NEF", sample_img)], cols=2, rows=2)
    assert pdf.read_bytes()[:4] == b"%PDF"


def test_studio_theme_icons_toolbar_and_zoom_sync(win):
    from darkframe.ui.theme import make_icon

    # Core QPainter vector icons render non-null pixmaps
    for name in ("folder_open", "view_grid", "view_list", "view_single", "view_compare2",
                 "view_compare4", "crop", "straighten", "retouch_brush", "control_point",
                 "gray_point", "focus_point", "before_after", "export", "print",
                 "burst_stack", "smartlist_filter", "merge_frames", "gpx_pin", "voice_memo"):
        ic = make_icon(name, 18)
        assert not ic.isNull() and not ic.pixmap(18, 18).isNull(), name

    # Single-row toolbar fits comfortably at 1500px without overflowing
    assert win.toolbar.sizeHint().width() <= 1500

    # Checkable toolbar tools sync cleanly with active tool
    select_nef(win)
    assert wait_preview(win, 0)
    win._on_tool_requested("control_points")
    assert win.act_tool_cp.isChecked() and not win.act_tool_crop.isChecked()
    win._on_tool_requested("")
    assert not win.act_tool_cp.isChecked()

    # Zoom combo syncs on Fit, 100%, and arbitrary zoom (e.g. 150%)
    win._set_view_mode("viewer")
    win.viewer.set_zoom(1.0)
    pump(0.05)
    assert "100" in win.status_zoom.text()
    assert "100" in win.zoom_combo.currentText()
    win.viewer.set_zoom(1.5)
    pump(0.05)
    assert "150" in win.status_zoom.text()
    assert win.zoom_combo.currentText() != "Fit"
    win.viewer.fit_to_screen()
    pump(0.05)
    assert win.zoom_combo.currentData() == "fit"


def test_interactive_filter_strip_smartlists_and_burst_grouping(win):
    from darkframe.model.catalog import FileRecord
    from darkframe.ui.thumb_view import ROLE_BURST_COUNT, ThumbListModel

    rec = select_nef(win)
    assert wait_preview(win, 0)
    win._set_rating(5)
    win._set_label(3)

    # Interactive filter star bar & color label bar sync with f_rating / f_label
    win._on_filter_star_clicked(5)
    assert win.f_rating.currentData() == 5 and win.model.rowCount() == 1
    win._on_filter_star_clicked(0)  # Unrated filter
    assert win.f_rating.currentData() == 0 and win.model.rowCount() == 2
    win._on_filter_star_clicked(None)
    assert win.model.rowCount() == 3

    win._on_filter_label_clicked(3)
    assert win.f_label.currentData() == 3 and win.model.rowCount() == 1
    win._clear_filter_ui()
    assert win.model.rowCount() == 3

    # Smart Lists in Catalog & BrowserPanel
    sid = win.catalog.save_smartlist("Top RAWs", {"type": "raw", "rating": 5})
    win.browser.refresh_smartlists()
    assert win.browser.smart_list.count() >= 1
    win._apply_smartlist({"type": "raw", "rating": 5}, "Top RAWs")
    assert win.model.rowCount() == 1
    win._clear_filter_ui()
    win.catalog.delete_smartlist(sid)
    win.browser.refresh_smartlists()

    # Burst Sequence Grouping (interval <= 5s collapses burst into single SEQ xN item)
    m = ThumbListModel()
    m.set_records([
        FileRecord(path="C:/b/B1.NEF", folder="C:/b", name="B1.NEF", ext="nef", is_raw=True, shot_time="2026:07:27 10:00:00"),
        FileRecord(path="C:/b/B2.NEF", folder="C:/b", name="B2.NEF", ext="nef", is_raw=True, shot_time="2026:07:27 10:00:01"),
        FileRecord(path="C:/b/B3.NEF", folder="C:/b", name="B3.NEF", ext="nef", is_raw=True, shot_time="2026:07:27 10:00:02"),
        FileRecord(path="C:/b/C1.NEF", folder="C:/b", name="C1.NEF", ext="nef", is_raw=True, shot_time="2026:07:27 10:05:00"),
    ])
    assert m.rowCount() == 4
    m.set_group_bursts(True, interval_s=5.0)
    assert m.rowCount() == 2
    r0 = m.row_for_path("C:/b/B1.NEF")
    assert m.data(m.index(r0), ROLE_BURST_COUNT) == 3
    m.set_group_bursts(False)
    assert m.rowCount() == 4
    m._pool.shutdown(wait=False)


def test_edit_panel_32_picture_controls_and_modified_dots(win):
    from darkframe.model import adjustments as A

    select_nef(win)
    assert wait_preview(win, 0)

    # All 32 Picture Controls exist in the dropdown
    pc_combo = win.panel._combos[("picture_control", "name")]
    combo_values = {pc_combo.itemData(i) for i in range(pc_combo.count()) if pc_combo.itemData(i)}
    assert set(A.PICTURE_CONTROLS).issubset(combo_values)

    # Amber modified-section indicator lights up on change and clears on revert
    assert win.panel._sections["exposure"]._modified is False
    cnt = win._preview_count
    win.panel._rows[("exposure", "ev")].set_value(0.5, emit=True)
    wait_preview(win, cnt)
    assert win.panel._sections["exposure"]._modified is True

    # All 3 Monochrome profiles disable Saturation/Hue sliders
    for mono in A.MONOCHROME_CONTROLS:
        idx = pc_combo.findData(mono)
        assert idx >= 0
        pc_combo.setCurrentIndex(idx)
        pump(0.05)
        assert not win.panel._rows[("picture_control", "saturation")].isEnabled()
        assert not win.panel._rows[("picture_control", "hue")].isEnabled()
        assert win.panel._combos[("picture_control", "filter")].isEnabled()
        assert win.panel._combos[("picture_control", "toning")].isEnabled()

    win._revert_to_original()
    assert win.panel._sections["exposure"]._modified is False
    assert win.panel._sections["picture_control"]._modified is False


def test_filmstrip_thumbnails_bottom_utility_bar_and_voice_memo(win):
    rec = select_nef(win)
    assert wait_preview(win, 0)
    # Wait for async thumbnails to populate filmstrip icons via model.dataChanged
    assert pump_until(lambda: len(win.model._pixmaps) >= 2, 20.0)
    pump(0.1)
    assert any(not win.filmstrip.item(i).icon().isNull() for i in range(win.filmstrip.count()))

    # Bottom utility bar quick rating/label sync
    win._set_rating(3)
    win._set_label(4)
    assert win.quick_star_bar._rating == 3
    assert win.quick_label_bar._label == 4

    # Paired WAV voice memo detection enables act_voice_memo
    assert not win.act_voice_memo.isEnabled()
    wav_path = os.path.splitext(rec.path)[0] + ".WAV"
    with open(wav_path, "wb") as fh:
        fh.write(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88X\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00")
    win._refresh_folder()
    win._select_path(rec.path)
    assert win.model.voice_memo_for(rec.path) is not None
    assert win.act_voice_memo.isEnabled()


def test_file_management_and_selection_submenu_ui(win):
    from PySide6.QtWidgets import QDialogButtonBox
    from darkframe.ui.dialogs import BatchRenameDialog, DeleteConfirmDialog

    rec = select_nef(win)
    assert wait_preview(win, 0)
    win._set_rating(4)
    win._toggle_protect(True)

    # Edit -> Select submenu helpers
    win.act_sel_raw.trigger()
    assert len(win._selected_records()) == 2
    win.act_sel_rated.trigger()
    assert len(win._selected_records()) == 1
    win.act_sel_unrated.trigger()
    assert len(win._selected_records()) == 2
    win.act_sel_protected.trigger()
    assert len(win._selected_records()) == 1
    win.act_sel_invert.trigger()
    assert len(win._selected_records()) == 2
    win.act_select_all.trigger()
    assert len(win._selected_records()) == 3

    # Copy & Paste files in-folder creates a collision-renamed copy + sidecar
    win._select_path(rec.path)
    win._clip_files("copy")
    assert win._file_clip_mode == "copy" and win._file_clip_paths == [rec.path]
    win._paste_files()
    assert win.model.rowCount() == 4

    # BatchRenameDialog live preview
    paths = [win.model.record(i).path for i in range(win.model.rowCount())]
    brd = BatchRenameDialog(win, paths[:2])
    assert brd.preview_table.rowCount() == 2
    assert brd.values()["template"] == "{name}_{seq:3}"
    brd.deleteLater()

    # DeleteConfirmDialog blocks OK when all selected files are protected
    dcd_all_prot = DeleteConfirmDialog(win, total_count=2, protected_count=2)
    bb1 = dcd_all_prot.findChild(QDialogButtonBox)
    assert not bb1.button(QDialogButtonBox.Ok).isEnabled()
    dcd_all_prot.deleteLater()

    dcd_mix = DeleteConfirmDialog(win, total_count=3, protected_count=1)
    bb2 = dcd_mix.findChild(QDialogButtonBox)
    assert bb2.button(QDialogButtonBox.Ok).isEnabled()
    dcd_mix.deleteLater()


def test_v03_dialogs_webp_merge_gpx_slideshow_and_focus_rotation(win, tmp_path):
    from darkframe.ui.dialogs import (ExportDialog, GpxGeotagDialog, MergeDialog,
                                   PrintOptionsDialog, ShortcutsDialog, SlideshowOptionsDialog)

    paths = [win.model.record(i).path for i in range(win.model.rowCount())]

    # ExportDialog WebP enables quality slider, disables JPEG chroma & bit depth
    dlg_w = ExportDialog(win, paths[:1], {"format": "webp", "quality": 85})
    assert dlg_w.values()["format"] == "webp"
    assert dlg_w._quality_row.isEnabled()
    assert not dlg_w.subsample_combo.isEnabled()
    assert not dlg_w.depth_combo.isEnabled()
    assert dlg_w.dest_for(paths[0], dlg_w.values()).endswith(".webp")
    dlg_w.deleteLater()

    # MergeDialog mode selection & no single-ampersand mnemonic typo
    dlg_m = MergeDialog(win, paths[:2])
    assert "&&" in dlg_m._rb_nr.text() or "&" not in dlg_m._rb_nr.text()
    assert dlg_m.values()["mode"] == "noise_reduction"
    dlg_m._rb_sr.setChecked(True)
    assert dlg_m.values()["mode"] == "super_res"
    dlg_m._rb_hdr.setChecked(True)
    assert dlg_m.values()["mode"] == "hdr"
    dlg_m.deleteLater()

    # GpxGeotagDialog offline parser preview
    gpx_file = tmp_path / "demo.gpx"
    gpx_file.write_text(
        '<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>'
        '<trkpt lat="35.6" lon="139.7"><ele>12</ele><time>2026-07-27T12:00:00Z</time></trkpt>'
        '<trkpt lat="35.7" lon="139.8"><ele>18</ele><time>2026-07-27T12:05:00Z</time></trkpt>'
        '</trkseg></trk></gpx>',
        encoding="utf-8",
    )
    dlg_g = GpxGeotagDialog(win, selected_count=1, folder_count=3, start_dir=str(tmp_path))
    dlg_g.gpx_edit.setText(str(gpx_file))
    assert "2 trackpoints" in dlg_g.summary_label.text()
    dlg_g.tz_spin.setValue(9.0)
    assert dlg_g.values()["tz_offset_hours"] == 9.0
    dlg_g.deleteLater()

    # SlideshowOptionsDialog & PrintOptionsDialog & ShortcutsDialog
    dlg_s = SlideshowOptionsDialog(win, {"interval_s": 5.0, "loop": False, "overlay": True,
                                         "play_voice": True, "fullscreen": False})
    assert dlg_s.values()["interval_s"] == 5.0 and dlg_s.values()["loop"] is False
    dlg_s.deleteLater()

    dlg_p = PrintOptionsDialog(win, count=3)
    dlg_p.layout_combo.setCurrentIndex(2)
    assert dlg_p.values()["mode"] == "contact" and dlg_p._preview._mode == "contact"
    dlg_p.deleteLater()

    dlg_k = ShortcutsDialog(win)
    assert dlg_k.windowTitle() == "Keyboard Shortcuts"
    dlg_k.deleteLater()

    # Focus point rotation math matches 90 CW / 270 CCW geometry fix
    select_nef(win)
    assert wait_preview(win, 0)
    win.current_meta["focus_box"] = (0.1, 0.2, 0.1, 0.1)  # cx=0.15, cy=0.25
    win.current_adj["geometry"]["rotation"] = 90
    win._update_focus_box()
    fx, fy, fw, fh = win.viewer._focus_rect
    # 90 CW maps (cx=0.15, cy=0.25) -> (1-0.25=0.75, 0.15)
    assert abs((fx + fw / 2.0) - 0.75) < 1e-3 and abs((fy + fh / 2.0) - 0.15) < 1e-3
    win.current_adj["geometry"]["rotation"] = 270
    win._update_focus_box()
    fx2, fy2, fw2, fh2 = win.viewer._focus_rect
    # 270 CCW maps (cx=0.15, cy=0.25) -> (0.25, 1-0.15=0.85)
    assert abs((fx2 + fw2 / 2.0) - 0.25) < 1e-3 and abs((fy2 + fh2 / 2.0) - 0.85) < 1e-3


def test_qc_thumbnails_viewer_cold_open_meta_refresh_and_rotation(win):
    from darkframe.ui.thumb_view import ROLE_ROTATION

    folder = win.current_folder
    # 1. Opening a folder while already in Viewer mode must populate filmstrip thumbnails
    #    and auto-select the first image without requiring a Grid/List round-trip.
    win._set_view_mode("viewer")
    win.model._pixmaps.clear()
    win.open_folder(folder)
    assert win.current_path is not None
    assert pump_until(lambda: len(win.model._pixmaps) >= 2, 20.0)
    pump(0.1)
    assert win.filmstrip.count() == win.model.rowCount()
    assert any(not win.filmstrip.item(i).icon().isNull() for i in range(win.filmstrip.count()))

    # 2. Rating / label / protect updates use refresh_meta() without evicting cached pixmaps
    win._set_view_mode("grid")
    rec = select_nef(win)
    assert wait_preview(win, 0)
    assert pump_until(lambda: rec.path in win.model._pixmaps, 15.0)
    pm_before = win.model._pixmaps[rec.path]
    win._set_rating(5)
    win._set_label(2)
    win._toggle_protect(True)
    assert win.model._pixmaps.get(rec.path) is pm_before

    # 3. Rotate updates ROLE_ROTATION immediately and Undo reverts thumbnail rotation back to 0
    row = win.model.row_for_path(rec.path)
    assert win.model.data(win.model.index(row), ROLE_ROTATION) == 0
    cnt = win._preview_count
    win._rotate(90)
    wait_preview(win, cnt)
    assert win.model.data(win.model.index(row), ROLE_ROTATION) == 90
    win._flush_history()
    cnt = win._preview_count
    win.undo()
    wait_preview(win, cnt)
    assert win.model.data(win.model.index(row), ROLE_ROTATION) == 0


def test_qc_browser_tree_shortcut_guard_edit_tools_and_compare(win):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    # 1. BrowserPanel keeps Folders tree rooted at Computer/drives (not locked to parent dir)
    assert win.browser.tree.rootIndex() == win.browser.fs_model.index("")

    # 2. _InputShortcutGuard prevents single-key / arrow / Ctrl+Z shortcuts from stealing focus in QLineEdit
    for key, mod, ch in (
        (Qt.Key_5, Qt.NoModifier, "5"),
        (Qt.Key_Left, Qt.NoModifier, ""),
        (Qt.Key_A, Qt.ControlModifier, ""),
        (Qt.Key_Z, Qt.ControlModifier, ""),
    ):
        ev = QKeyEvent(QEvent.ShortcutOverride, key, mod, ch)
        win._shortcut_guard.eventFilter(win.f_text, ev)
        assert ev.isAccepted(), f"ShortcutOverride should be accepted inside QLineEdit for key={key}"

    # 3. EditPanel._reset_crop syncs geometry sliders & live crop; set_active_tool syncs all tool buttons
    rec = select_nef(win)
    assert wait_preview(win, 0)
    win.panel._rows[("geometry", "straighten")].set_value(5.0, emit=True)
    win.panel._rows[("geometry", "perspective_h")].set_value(10.0, emit=True)
    win._on_tool_requested("crop")
    win.viewer.set_crop([0.2, 0.2, 0.5, 0.5])
    win.panel._reset_crop()
    assert abs(win.panel._rows[("geometry", "straighten")].value()) < 1e-6
    assert abs(win.panel._rows[("geometry", "perspective_h")].value()) < 1e-6
    assert win.viewer.crop == [0.0, 0.0, 1.0, 1.0]
    win._on_crop_cancelled()

    win._on_tool_requested("gray_point")
    assert win.panel._wb_gray_btn.isChecked()
    win._on_tool_requested("straighten")
    assert not win.panel._wb_gray_btn.isChecked() and win.panel._straighten_btn.isChecked()
    win._on_tool_requested("")
    assert not win.panel._straighten_btn.isChecked()

    # 4. Before/After Side-by-Side, Show Original, and Sort Bar sync
    win._set_view_mode("viewer")
    cnt = win._preview_count
    win.act_before_after_sbs.setChecked(True)
    win._toggle_before_after_sbs(True)
    wait_preview(win, cnt)
    assert win.viewer.before_after and win.viewer.before_after_side_by_side
    assert win._before_rgb is not None

    win.act_show_original.setChecked(True)
    win._toggle_show_original(True)
    assert win.viewer.show_original
    win.act_show_original.setChecked(False)
    win._toggle_show_original(False)
    win.act_before_after_sbs.setChecked(False)
    win._toggle_before_after_sbs(False)

    idx_sz = win.f_sort_combo.findData("File Size")
    assert idx_sz >= 0
    win.f_sort_combo.setCurrentIndex(idx_sz)
    assert win._sort_key == "File Size" and win.sort_actions["File Size"].isChecked()
    win.f_sort_dir_btn.click()
    assert win._sort_desc is True and win.f_sort_dir_btn.text() == "↓"
    win._set_sort("Name", False)

    # 5. CompareView activePathChanged updates active compare target without corrupting current_record
    win._set_view_mode("compare2")
    assert len(win._compare_paths) >= 2
    orig_cur = win.current_record
    second_path = win._compare_paths[1]
    win._on_compare_active_changed(second_path)
    assert win._compare_active_path == second_path
    assert win.current_record is orig_cur  # never desync current_record from current_path!
    assert [r.path for r in win._selected_records()] == [second_path]
    win._set_view_mode("grid")
    assert win._compare_active_path is None


def test_auto_edit_section_and_themes_menu_customizer(win, tmp_path, monkeypatch):
    from darkframe.ui import theme as T
    from darkframe.ui.dialogs import CustomThemeDialog

    # Isolate custom themes file in tmp_path
    monkeypatch.setattr(T, "custom_themes_path", lambda: str(tmp_path / "themes.json"))

    # 1. All Auto-Edit controls live in their own tab, never inside the manual Edit palette
    assert "auto_edit" not in win.panel._sections
    assert win.tabs.tabText(win.tabs.indexOf(win.auto_panel)) == "Auto-Edit"
    assert win.tabs.indexOf(win.auto_panel) == 1
    assert "Nothing is applied automatically" in win.auto_panel._auto_summary_lbl.text()

    # Analyze & Apply Auto-Edit (Card / Document / Text mode) non-destructively + Undo
    rec = select_nef(win)
    assert wait_preview(win, 0)
    from PySide6.QtWidgets import QApplication
    def wait_auto(timeout=20.0):
        app = QApplication.instance()
        t0 = time.time()
        while time.time() - t0 < timeout:
            if app is not None:
                app.processEvents()
            if win._auto_edit_worker is None:
                return True
            time.sleep(0.02)
        return False

    win._run_auto_edit("card_document", 100.0, False, apply_changes=False)
    assert wait_auto()
    assert "Proposed Edits" in win.auto_panel._auto_summary_lbl.text()
    assert win.current_adj["picture_control"]["clarity"] == 0.0  # Analyze must not apply yet

    cnt = win._preview_count
    win._run_auto_edit("card_document", 100.0, False, apply_changes=True)
    assert wait_auto()
    wait_preview(win, cnt)
    assert "Applied Edits" in win.auto_panel._auto_summary_lbl.text()
    assert win.current_adj["picture_control"]["clarity"] > 10.0
    assert win.current_adj["sharpness"]["mode"] == "unsharp"
    win._flush_history()
    cnt = win._preview_count
    win.undo()
    wait_preview(win, cnt)
    assert win.current_adj["picture_control"]["clarity"] == 0.0

    # 2. Top-level Themes menu switches built-in themes (Studio Dark, AMOLED, Light Studio, Midnight Slate)
    assert win.themes_menu is not None
    assert T.DEFAULT_THEME_ID == "studio_dark"
    assert T.get_theme(T.DEFAULT_THEME_ID)["name"] == "Studio Dark"
    assert T.resolve_theme_id("unknown_legacy_theme") == T.DEFAULT_THEME_ID
    for tid, expect_light in (("amoled", False), ("light_studio", True), ("midnight_slate", False), ("studio_dark", False)):
        assert tid in win._theme_actions
        win._apply_theme(tid, persist=True)
        assert T.current_theme_id() == tid
        assert T.current_theme()["is_light"] is expect_light
        assert win._theme_actions[tid].isChecked()

    # 3. CustomThemeDialog saves, applies, lists in Themes menu, and deletes custom theme cleanly
    dlg = CustomThemeDialog(win, "amoled", preview_cb=win._preview_theme_live)
    dlg.name_edit.setText("Neon Emerald")
    dlg._colors["accent"] = "#22c55e"
    dlg._emit_preview()
    assert T.current_theme()["accent"] == "#22c55e"
    dlg._save_and_accept()
    assert dlg.saved_theme_id == "custom:neon_emerald"
    win._rebuild_themes_menu()
    win._apply_theme(dlg.saved_theme_id, persist=True)
    assert "custom:neon_emerald" in win._theme_actions
    assert T.current_theme()["accent"] == "#22c55e"
    assert T.delete_custom_theme("custom:neon_emerald") is True
    win._rebuild_themes_menu()
    win._apply_theme("studio_dark", persist=True)
    # 4. Application Option 2A icon & AboutDialog logo pixmap load cleanly
    assert not T.app_icon().isNull()
    assert not T.app_logo_pixmap(96).isNull()
    assert not win.windowIcon().isNull()
    from darkframe.ui.dialogs import AboutDialog
    abt = AboutDialog(win)
    assert not abt.iconPixmap().isNull()
    abt.deleteLater()

    dlg.deleteLater()


def test_v045_redeye_ui_freehand_strokes_flip_and_curve_sampling(win):
    from darkframe.model import adjustments as A

    rec = select_nef(win)
    assert wait_preview(win, 0)

    # 1. Red-Eye lives under Portrait Enhancements (toggles, resets, & lights up Portrait modified dot)
    win._on_tool_requested("redeye")
    assert win._tool == "redeye"
    cnt = win._preview_count
    win._on_viewer_clicked(0.45, 0.42)
    wait_preview(win, cnt)
    assert len(win.current_adj["portrait"]["red_eye"]["regions"]) == 1
    assert "1 red-eye" in win.panel._redeye_info.text()
    assert win.panel._sections["portrait"]._modified is True
    assert win.panel._sections["retouch"]._modified is False
    # Reset Portrait section clears Red-Eye cleanly
    cnt = win._preview_count
    win.panel._reset_section("portrait")
    wait_preview(win, cnt)
    assert win.current_adj["portrait"]["red_eye"]["regions"] == []
    assert win.panel._sections["portrait"]._modified is False
    win._on_tool_requested("")

    # 2. Freehand Retouch Brush stroke
    win._on_tool_requested("spots")
    cnt = win._preview_count
    win._on_viewer_stroke_added([[0.25, 0.35], [0.45, 0.35], [0.65, 0.40]])
    wait_preview(win, cnt)
    spots = win.current_adj["retouch"]["spots"]
    assert len(spots) == 1 and len(spots[0].get("points", [])) == 3
    assert "1 stroke" in win.panel._spot_info.text()
    win.panel._clear_spots()
    assert win.current_adj["retouch"]["spots"] == []
    win._on_tool_requested("")

    # 3. Flip Horizontal & Flip Vertical + focus box mirroring
    cnt = win._preview_count
    win.act_flip_h.trigger()
    wait_preview(win, cnt)
    assert win.current_adj["geometry"]["flip_h"] is True
    assert win.panel._flip_h_btn.isChecked() is True
    win.current_meta["focus_box"] = (0.10, 0.20, 0.10, 0.10)  # cx=0.15, cy=0.25
    win._update_focus_box()
    fx, fy, fw, fh = win.viewer._focus_rect
    assert abs((fx + fw / 2.0) - 0.85) < 1e-3 and abs((fy + fh / 2.0) - 0.25) < 1e-3
    cnt = win._preview_count
    win.act_flip_v.trigger()
    wait_preview(win, cnt)
    assert win.current_adj["geometry"]["flip_v"] is True
    win.current_meta["focus_box"] = (0.10, 0.20, 0.10, 0.10)
    win._update_focus_box()
    fx2, fy2, fw2, fh2 = win.viewer._focus_rect
    assert abs((fx2 + fw2 / 2.0) - 0.85) < 1e-3 and abs((fy2 + fh2 / 2.0) - 0.75) < 1e-3
    win._revert_to_original()
    assert win.current_adj["geometry"]["flip_h"] is False and win.current_adj["geometry"]["flip_v"] is False

    # 4. On-image Levels & Tone Curve anchor sampling + LCH anchor sampling
    win._on_tool_requested("sample_curve")
    assert win._tool == "sample_curve"
    win._on_viewer_clicked(0.5, 0.5)
    assert len(win.current_adj["levels_curves"]["rgb"]) >= 3

    win._on_tool_requested("sample_lch")
    assert win._tool == "sample_lch"
    win._on_viewer_clicked(0.5, 0.5)
    assert len(win.current_adj["lch"]["master"]) >= 3
    win._on_tool_requested("")


def test_workspace_layouts_theme_presets_and_utility_bar(win):
    import json
    from darkframe.ui import theme as T
    from darkframe.ui.layouts import BUILTIN_LAYOUTS

    assert set(win._layout_actions) >= {f"builtin:{k}" for k in BUILTIN_LAYOUTS}

    win._apply_builtin_layout("browse")
    assert win.right_dock.isHidden() and not win.left_dock.isHidden()
    assert win._current_view_mode() == "grid" and win.thumb_size == 200
    assert win.hist_holder.isHidden() and win.filmstrip.isHidden()

    win._apply_builtin_layout("edit_focus")
    assert win.left_dock.isHidden() and not win.right_dock.isHidden()
    assert win._current_view_mode() == "viewer" and win.nav_holder.isVisibleTo(win)
    assert win.hist_holder.isVisibleTo(win)
    assert win.filmstrip.isVisibleTo(win)

    win._apply_builtin_layout("minimal")
    assert win.toolbar.isHidden() and win.utility_bar.isHidden() and win.filmstrip.isHidden()
    assert win.stack.currentIndex() == 1

    win._apply_builtin_layout("develop")
    assert not win.left_dock.isHidden() and not win.right_dock.isHidden()
    assert not win.toolbar.isHidden() and not win.utility_bar.isHidden()
    assert win.hist_holder.isVisibleTo(win) and win.nav_holder.isHidden()

    win.act_show_utility.trigger()
    assert win.utility_bar.isHidden()
    win.act_show_utility.trigger()
    assert not win.utility_bar.isHidden()

    # Custom layout capture / save / apply / re-apply after simulated restart / delete
    win._set_hist_visible(False)
    win._apply_thumb_size(224)
    win.act_filmstrip.setChecked(False)
    win._toggle_filmstrip(False)
    name = win._save_custom_layout("My Cull")
    assert name == "My Cull" and "custom:My Cull" in win._layout_actions
    assert win._active_layout_id == "custom:My Cull"
    stored = json.loads(str(win.settings.value("workspace/layouts", "{}")))
    assert "My Cull" in stored and "window" in stored["My Cull"]
    win._apply_builtin_layout("minimal")
    assert win._apply_custom_layout("My Cull") is True
    assert win.hist_holder.isHidden() and win.thumb_size == 224 and win.filmstrip.isHidden()
    assert not win.left_dock.isHidden()
    assert win.act_delete_layout.isEnabled()

    # Simulate app restart: active layout persisted and restored from QSettings
    win._apply_builtin_layout("minimal")
    win._active_layout_id = "custom:My Cull"
    win.settings.setValue("workspace/active_layout", "custom:My Cull")
    win._restore_workspace()
    assert win.hist_holder.isHidden() and win.thumb_size == 224
    assert win._delete_custom_layout("My Cull") is True
    assert win._active_layout_id == "builtin:develop"
    assert "custom:My Cull" not in win._layout_actions
    win.settings.remove("workspace")

    # Built-in theme catalogue: all seeds derive valid tokens; new themes render
    new_themes = ("graphite_pro", "nord_frost", "forest_dark", "plum_dark",
                  "teal_ocean", "solarized_light", "warm_paper", "contrast_light")
    builtin_ids = [tid for tid, _name, is_custom in T.list_themes() if not is_custom]
    assert set(new_themes) <= set(builtin_ids) and len(builtin_ids) >= 14
    for tid in builtin_ids:
        tok = T.get_theme(tid)
        for key in ("bg_canvas", "bg_surface", "bg_input", "text_primary", "text_secondary",
                    "accent", "accent_blue", "border_subtle", "bg_selected", "slider_thumb"):
            assert isinstance(tok.get(key), str) and tok[key].startswith("#"), (tid, key)
        assert tok["is_light"] is T._is_light_hex(tok["bg_surface"])
    for tid, expect_light in (("nord_frost", False), ("warm_paper", True), ("contrast_light", True)):
        win._apply_theme(tid, persist=True)
        assert T.current_theme_id() == tid
        assert T.current_theme()["is_light"] is expect_light
        assert win._theme_actions[tid].isChecked()
        assert not T.theme_swatch_icon(tid).isNull()
    win._apply_theme("studio_dark", persist=True)
    win._cycle_theme()
    assert T.current_theme_id() != "studio_dark"
    win._apply_theme("studio_dark", persist=True)


def test_corrupt_theme_widgets_and_dialogs_are_resilient(qapp, tmp_path, monkeypatch):
    import json
    from darkframe.ui import dialogs as D
    from darkframe.ui import theme as T
    from darkframe.ui import widgets as W

    theme_file = tmp_path / "themes.json"
    monkeypatch.setattr(T, "custom_themes_path", lambda: str(theme_file))
    theme_file.write_text(json.dumps({
        "custom:bad": {
            "name": ["not", "a", "string"],
            "base": ["unhashable"],
            "bg_surface": ["#000000"],
            "accent": 123,
        },
    }), encoding="utf-8")
    # Listing and deriving must not raise on non-string names / list colours.
    listed = T.list_themes()
    assert any(tid == "custom:bad" for tid, _name, _custom in listed)
    tokens = T.get_theme("custom:bad")
    assert isinstance(tokens["bg_surface"], str) and tokens["bg_surface"].startswith("#")
    assert isinstance(tokens["accent"], str) and tokens["accent"].startswith("#")
    assert isinstance(T.get_theme(None)["bg_surface"], str)  # type: ignore[arg-type]
    assert T.get_theme(None)["bg_surface"].startswith("#")  # type: ignore[arg-type]
    dlg_theme = D.CustomThemeDialog(None, "custom:bad")
    assert isinstance(dlg_theme._colors["bg_surface"], str)
    assert dlg_theme._colors["bg_surface"].startswith("#")
    T.apply_studio_theme(qapp, force=True, theme_id="custom:bad")
    T.save_custom_theme("BadSeed", {"bg_surface": ["#fff"], "accent": 5})
    assert T.get_theme("custom:badseed")["bg_surface"].startswith("#")
    T.apply_studio_theme(qapp, force=True, theme_id="studio_dark")

    hist = W.HistogramWidget()
    hist.resize(300, 110)
    for payload in ({"luma": [0.0] * 256}, {"r": [0.5, 0.5, 0.5]}, {"r": [float("nan")] * 256},
                    {"r": [2.0, -1.0] * 10}, None, ["bad"]):
        hist.set_histogram(payload)  # type: ignore[arg-type]
        hist.grab()
    curve = W.CurveEditor()
    curve.resize(300, 200)
    for pts in ([[0, 0], [1]], [[0, 0], [255, 255]], [[float("nan"), 1], [5, 6], [5, 9]],
                "bad", None):
        curve.set_points(pts)
        assert len(curve.points()) >= 2
        curve.set_histogram({"luma": [0.2] * 256}, "r")
        curve.grab()

    sdlg = D.SlideshowOptionsDialog(None, {"interval_s": "bad", "loop": "yes"})
    assert sdlg.values()["interval_s"] == 3.0
    assert D.SlideshowOptionsDialog(None, {}).values()["interval_s"] == 3.0
    prefs = D.PreferencesDialog(None, {
        "export_quality": "bad", "preview_max_side": "nan", "thumb_size": "big",
        "burst_interval_s": "inf", "thumb_cache_max_mb": "huge",
    })
    assert 1 <= prefs.values()["export_quality"] <= 100
    assert 800 <= prefs.values()["preview_max_side"] <= 4000
    assert 96 <= prefs.values()["thumb_size"] <= 320
    assert 1.0 <= prefs.values()["burst_interval_s"] <= 30.0
    assert 64 <= prefs.values()["thumb_cache_max_mb"] <= 4096

    exp = D.ExportDialog(None, [str(tmp_path / "x.jpg")], {
        "dest_dir": str(tmp_path), "quality": "bad", "dpi": "bad",
        "bit_depth": "bad", "jpeg_subsampling": "bad",
    })
    assert 1 <= exp.values()["quality"] <= 100
    exp.resize_combo.setCurrentIndex(exp.resize_combo.findData("long_edge"))
    exp.resize_value.setValue(2048)
    exp.resize_combo.setCurrentIndex(exp.resize_combo.findData("percent"))
    assert exp.resize_value.value() == 50
    assert exp.values()["resize"] == {"mode": "percent", "percent": 50.0}
    exp.close()
    sdlg.close()
    prefs.close()
    dlg_theme.close()


def test_pass10_dialogs_viewer_compare_and_edit_panel_resilience(qapp, tmp_path):
    import numpy as np
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from darkframe.ui import dialogs as D
    from darkframe.ui import widgets as W
    from darkframe.ui.compare_view import ComparePane
    from darkframe.ui.edit_panel import EditPanel
    from darkframe.ui.image_view import ImageViewer

    # Pass 10 dialog robustness: non-int/None counts and None/unknown theme IDs
    pdlg1 = D.PrintOptionsDialog(None, "bad")  # type: ignore[arg-type]
    pdlg2 = D.PrintOptionsDialog(None, None)  # type: ignore[arg-type]
    assert pdlg1.values()["mode"] == "fit" and pdlg2.values()["mode"] == "fit"
    pdlg1.close(); pdlg2.close()

    gdlg1 = D.GpxGeotagDialog(None, "3", None)  # type: ignore[arg-type]
    assert gdlg1.rb_selected.isEnabled() and gdlg1.rb_selected.isChecked()
    gdlg2 = D.GpxGeotagDialog(None, "bad", "10")  # type: ignore[arg-type]
    assert not gdlg2.rb_selected.isEnabled() and gdlg2.rb_folder.isChecked()
    gdlg1.close(); gdlg2.close()

    tdlg1 = D.CustomThemeDialog(None, None)  # type: ignore[arg-type]
    tdlg2 = D.CustomThemeDialog(None, "nonexistent_theme_id")
    assert tdlg1._colors["bg_surface"].startswith("#")
    assert tdlg2._colors["bg_surface"].startswith("#")
    tdlg1.close(); tdlg2.close()

    # ComparePane: non-finite zoom/pan guarded & portrait 1:1 pan tracks actual drawn image width
    pane = ComparePane(0)
    pane.resize(600, 300)
    portrait = np.full((400, 200, 3), 0.4, dtype=np.float32)
    pane.set_image("p.jpg", portrait, "p.jpg")
    pane.set_zoom_pan(float("nan"), float("inf"), float("-inf"))
    assert pane._zoom == 1.0 and pane._pan.x() == 0.0 and pane._pan.y() == 0.0
    pane.set_zoom_pan(2.0, 0.0, 0.0)
    _ir, _x, _y, tw, th = pane._image_draw_rect()
    assert tw < pane.width()  # portrait image is narrower than wide pane
    pane._dragging = True
    pane._drag_last = QPointF(100.0, 100.0)
    ev = QMouseEvent(QMouseEvent.MouseMove, QPointF(120.0, 110.0), QPointF(120.0, 110.0),
                     Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    pane.mouseMoveEvent(ev)
    assert pane._pan.x() == pytest.approx(20.0 / tw, rel=1e-3)
    assert pane._pan.y() == pytest.approx(10.0 / th, rel=1e-3)
    pane.close()

    # ImageViewer: corrupt tool points, stroke coords, crop, focus rect, and non-finite zoom
    viewer = ImageViewer()
    viewer.resize(360, 260)
    viewer.set_image(np.full((120, 160, 3), 0.5, dtype=np.float32))
    viewer.set_zoom(float("nan"))
    viewer.set_zoom(0.0)
    viewer.set_zoom(-2.0)
    assert viewer._zoom > 0.0
    viewer.center_on(float("nan"), float("inf"))
    viewer.set_tool("spots", points=[
        "not-a-dict",  # type: ignore[list-item]
        {"x": None, "y": "bad", "r": float("nan")},
        {"x": 0.5, "y": 0.5, "r": 0.04, "points": [[0.1], ["x", None], [0.2, 0.2], [0.4, 0.4]]},
    ])
    viewer.set_focus_rect((float("nan"), 0.1, 0.2, 0.2))
    viewer.show_focus_box = True
    viewer.grab()
    viewer.set_tool("crop", crop=[0.1, float("nan"), 0.5, 0.5])
    viewer.grab()
    viewer.close()

    # SliderRow & EditPanel handle non-finite / malformed values safely
    sr = W.SliderRow("Test", -100, 100, 0.0, default=12.0)
    sr.set_value(float("nan"))
    assert sr.value() == 12.0
    sr.set_value("bad")  # type: ignore[arg-type]
    assert sr.value() == 12.0
    sr.close()

    ep = EditPanel()
    ep._adj["geometry"]["crop"] = [0.1, 0.2]  # malformed short crop
    ep._adj["sharpness"]["channels"] = {"rgb": "bad"}
    ep._adj["retouch"]["control_points"] = [{"x": 0.5, "y": 0.5, "r": "bad", "brightness": float("nan")}]
    ep._cp_index = 0
    ep._sync_all()
    assert ep._crop_info.text() == "Crop: full frame"
    # Malformed parent containers and unhashable channel keys must not crash _sync_special
    ep._adj["picture_control"]["blender"] = "bad"
    ep._adj["picture_control"]["grading"] = "bad"
    ep._adj["sharpness"]["ui_channel"] = ["bad"]
    ep._sync_special()
    assert ep._usm_channel == "rgb" and ep._blender_band in ("red", "orange", "yellow", "green",
                                                             "cyan", "blue", "purple", "magenta")
    ep.close()


def test_readonly_sidecar_write_failure_preserves_catalog_and_continues_batch(win, tmp_path, monkeypatch):
    from PIL import Image
    from PySide6.QtCore import QItemSelectionModel
    from PySide6.QtWidgets import QMessageBox
    from darkframe.model import sidecar as SC

    # Create two clean local images in an isolated folder
    d = tmp_path / "ro_batch"
    d.mkdir()
    p1 = str(d / "a_locked.jpg")
    p2 = str(d / "b_writable.jpg")
    Image.new("RGB", (64, 48), (110, 120, 130)).save(p1, "JPEG")
    Image.new("RGB", (64, 48), (130, 120, 110)).save(p2, "JPEG")

    win.open_folder(str(d))
    assert pump_until(lambda: win.model.rowCount() == 2, timeout=10.0)
    win._select_path(p1)
    assert wait_preview(win, 0)

    # Select BOTH rows in thumb_view so batch slots target [p1, p2]
    sm = win.thumb_view.selectionModel()
    sm.clearSelection()
    sm.select(win.model.index(0, 0), QItemSelectionModel.Select)
    sm.select(win.model.index(1, 0), QItemSelectionModel.Select)
    assert len(win._selected_records()) == 2

    real_write = SC.write_sidecar

    def flaky_write(image_path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(image_path)) == os.path.normcase(os.path.abspath(p1)):
            raise PermissionError("read-only sidecar")
        return real_write(image_path, *args, **kwargs)

    monkeypatch.setattr(SC, "write_sidecar", flaky_write)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)

    r1 = win.model.record(win.model.row_for_path(p1))
    r2 = win.model.record(win.model.row_for_path(p2))

    # 1. Rating: p1 fails -> stays 0 in record & catalog; p2 succeeds -> becomes 4
    win._set_rating(4)
    assert r1.rating == 0 and win.catalog.get(p1).rating == 0
    assert r2.rating == 4 and win.catalog.get(p2).rating == 4
    assert SC.read_sidecar(p2)["rating"] == 4
    assert "failed" in win.status_msg.text().lower()

    # 2. Label: p1 stays 0; p2 becomes 2
    win._set_label(2)
    assert r1.label == 0 and win.catalog.get(p1).label == 0
    assert r2.label == 2 and win.catalog.get(p2).label == 2

    # 3. Protect: p1 stays False; p2 becomes True
    win._toggle_protect(True)
    assert r1.protected is False and win.catalog.get(p1).protected is False
    assert r2.protected is True and win.catalog.get(p2).protected is True

    # 4. IPTC & GPS: p1 stays untouched; p2 persists
    win.iptc_edits["title"].setText("Locked Test")
    win._save_iptc(apply_all=True)
    assert r1.iptc is None and win.catalog.get(p1).iptc is None
    assert r2.iptc is not None and "Locked Test" in r2.iptc

    win.gps_lat_edit.setText("51.5000")
    win.gps_lon_edit.setText("-0.1200")
    win._save_gps()
    assert r1.gps_lat is None and win.catalog.get(p1).gps_lat is None
    assert r2.gps_lat == pytest.approx(51.5) and win.catalog.get(p2).gps_lat == pytest.approx(51.5)

    # 5. Non-current batch rotate / flip / paste / revert when p2 is current and p1 is locked
    win._select_path(p2)
    sm.clearSelection()
    sm.select(win.model.index(0, 0), QItemSelectionModel.Select)
    sm.select(win.model.index(1, 0), QItemSelectionModel.Select)
    win._rotate(90)
    assert win.current_adj["geometry"]["rotation"] == 90
    assert win.catalog.get(p1).adjustments is None
    win._toggle_flip("h")
    assert win.current_adj["geometry"]["flip_h"] is True
    assert win.catalog.get(p1).adjustments is None
    win._copy_adjustments()
    win._paste_sections_to_selection(None)
    assert win.catalog.get(p1).adjustments is None
    win._revert_to_original()
    assert win.current_adj["geometry"]["rotation"] == 0
    assert win.catalog.get(p1).adjustments is None


def test_pass10_export_suffix_and_print_rect_guards(tmp_path):
    import math
    from darkframe.ui import dialogs as D
    from darkframe.ui import printing as PR

    src = str(tmp_path / "src.jpg")
    base_vals = {"format": "jpeg", "template": "", "suffix": "/../../evil",
                 "dest_dir": str(tmp_path), "subfolder": "none"}
    dest = D.ExportDialog.dest_for(None, src, base_vals)  # type: ignore[arg-type]
    assert os.path.dirname(os.path.abspath(dest)).lower() == os.path.abspath(str(tmp_path)).lower()
    base_name = os.path.basename(dest)
    assert "/" not in base_name and "\\" not in base_name and not base_name.startswith(".")
    # Non-string template values are coerced instead of raising AttributeError.
    v2 = dict(base_vals, template=123, suffix="_x")
    dest2 = D.ExportDialog.dest_for(None, src, v2)  # type: ignore[arg-type]
    assert os.path.basename(dest2).endswith(".jpg")

    for args in ((10, 10, 100, 100, "bad"), (10, 10, float("nan"), 100, "fit"),
                 (-1, 10, 100, 100, "fit"), (10, 10, 100, 100, "actual")):
        r = PR.target_rect(*args)
        assert math.isfinite(r.x()) and math.isfinite(r.y())
        assert math.isfinite(r.width()) and math.isfinite(r.height())
        assert r.width() >= 0 and r.height() >= 0
    assert PR.target_rect(10, 10, 100, 100, "bad").width() == pytest.approx(100.0)
    assert PR.target_rect(10, 10, float("nan"), 100, "fit").width() == 0.0


def test_readonly_sidecar_current_adjustment_slots_not_mutated(win, tmp_path, monkeypatch):
    from PIL import Image
    from darkframe.model import sidecar as SC
    from darkframe.model import adjustments as A
    from darkframe.ui.thumb_view import ROLE_ROTATION

    d = tmp_path / "ro_current"
    d.mkdir()
    p = str(d / "only.jpg")
    Image.new("RGB", (64, 48), (120, 130, 140)).save(p, "JPEG")
    win.open_folder(str(d))
    assert pump_until(lambda: win.model.rowCount() == 1, timeout=10.0)
    win._select_path(p)
    assert wait_preview(win, 0)

    def deny_write(*_a, **_k):
        raise PermissionError("read-only current sidecar")

    monkeypatch.setattr(SC, "write_sidecar", deny_write)
    rec = win.model.record(win.model.row_for_path(p))
    assert rec is not None

    # Batch slots targeting the current record: sidecar write fails first, visible
    # adjustments and catalog state must stay unchanged and no exception may escape.
    win._rotate(90)
    assert win.current_adj["geometry"]["rotation"] == 0
    assert win.model.data(win.model.index(0, 0), ROLE_ROTATION) == 0
    assert "failed" in win.status_msg.text().lower()

    win._toggle_flip("h")
    assert win.current_adj["geometry"]["flip_h"] is False
    assert "failed" in win.status_msg.text().lower()

    win._clipboard_adj = A.default_adjustments()
    win._clipboard_adj["exposure"]["ev"] = 1.0
    win._paste_sections_to_selection(None)
    assert win.current_adj["exposure"]["ev"] == 0.0
    assert "failed" in win.status_msg.text().lower()

    win.current_adj["exposure"]["ev"] = 0.6
    win._revert_to_original()
    assert win.current_adj["exposure"]["ev"] == pytest.approx(0.6)
    assert "failed" in win.status_msg.text().lower()

    win._set_rating(5)
    assert rec.rating == 0 and win.catalog.get(p).rating == 0
    assert "failed" in win.status_msg.text().lower()

def test_ui_review_fixes_filter_count_theme_selection_and_status_tokens(win, monkeypatch):
    # Scan progress path must not crash on the removed attribute.
    win._update_filter_count()

    # Theme switching refreshes the Auto-Edit section styling.
    calls = []
    monkeypatch.setattr(win.auto_panel, "refresh_theme", lambda: calls.append(1))
    win._apply_theme("light_studio", persist=False)
    assert calls, "Auto-Edit panel was not refreshed on theme change"
    win._apply_theme("studio_dark", persist=False)
    assert len(calls) >= 2

    # Selecting another image clears stale rendered/after/meta state immediately.
    rec = win.model.record(1)
    assert rec is not None
    win._select_path(rec.path)
    assert win._after_rgb is None
    assert win.current_meta == {}
    assert pump_until(lambda: win._after_rgb is not None and bool(win.current_meta), 20.0)

    # A finishing background task must not clear a newer active status task.
    win._cancel_folder_scan()
    t1 = win._begin_status_task("task A", 10)
    t2 = win._begin_status_task("task B", 5)
    win._end_status_task(t1)
    assert win._active_status_task == t2
    win._update_status_task(2, 5, "B", token=t1)
    assert win.status_progress.maximum() == 5
    win._end_status_task(t2)
    assert win._active_status_task is None

def test_ui_review2_fixes_custom_aspect_drop_focus_meta_compare_softproof(win, monkeypatch, tmp_path):
    import numpy as np
    from PySide6.QtCore import QMimeData, QUrl
    from darkframe.ui.browser_panel import _extract_dropped_paths
    from darkframe.ui import image_view as IV
    from darkframe.model import adjustments as A

    # Custom aspect spinbox now emits an adjustment change and survives in current_adj.
    combo = win.panel._aspect_combo
    ci = combo.findData("Custom")
    if ci >= 0:
        combo.setCurrentIndex(ci)
    win.panel._custom_aw.setValue(16.0)
    win.panel._custom_ah.setValue(9.0)
    win.panel._on_custom_aspect(16.0)
    assert win.current_adj["geometry"]["custom_aspect"][0] == pytest.approx(16.0)

    # Info rich text escapes metadata values.
    from darkframe.ui.main_window import fmt_meta
    html = fmt_meta({"camera": "Cam & Co <Ltd>", "file": "R&D<1>.bmp"})
    assert "&lt;Ltd&gt;" in html and "&amp; Co" in html and "<Ltd>" not in html.replace("&lt;Ltd&gt;", "")

    # Focus box respects enabled.geometry.
    win.current_meta = {**(win.current_meta or {}), "focus_box": [0.4, 0.4, 0.2, 0.1]}
    win.current_adj = A.default_adjustments()
    win.current_adj["geometry"]["rotation"] = 90
    win.current_adj["enabled"]["geometry"] = False
    win._update_focus_box()
    assert win.viewer._focus_rect == pytest.approx((0.4, 0.4, 0.2, 0.1))
    win.current_adj["enabled"]["geometry"] = True
    win._update_focus_box()
    assert win.viewer._focus_rect == pytest.approx((0.5, 0.4, 0.1, 0.2))

    # A stale compare render for a replaced pane path is ignored.
    win._compare_serial = 7
    win._compare_paths = ["new-path"]
    win._compare_meta = {}
    win._on_compare_rendered("7|0|old-path", (np.zeros((8, 8, 3), np.float32), {"model": "OLD"}), "")
    assert "old-path" not in win._compare_meta

    # Explorer URL drops are normalized to native paths.
    mime = QMimeData()
    f = os.path.join(str(tmp_path), "drop.bmp")
    with open(f, "wb") as fh:
        fh.write(b"BM")
    mime.setUrls([QUrl.fromLocalFile(f)])
    assert _extract_dropped_paths(mime) == [os.path.normpath(os.path.abspath(f))]

    # Soft-proof allocation failure falls back to the unproofed image.
    def boom(*_a, **_k):
        raise MemoryError("simulated")
    monkeypatch.setattr(IV._icc, "soft_proof", boom)
    win.viewer._rgb = np.zeros((16, 16, 3), np.float32)
    win.viewer.soft_proof_space = "cmyk_coated"
    win.viewer._rebuild_soft_proof()
    assert win.viewer._proof_q is None


def test_ui_review2_album_refresh_keeps_name_and_delete_returns(win):
    paths = [win.model.record(i).path for i in range(min(2, win.model.rowCount()))]
    aid = win.catalog.create_album("ReviewAlbum")
    win.catalog.add_to_album(aid, paths)
    win.browser.refresh_albums()
    win.open_album(aid, "ReviewAlbum")
    assert "ReviewAlbum" in win.status_msg.text()
    win._refresh_folder()
    assert "ReviewAlbum" in win.status_msg.text()
    win._on_album_deleted(aid)
    assert win._current_album_id is None
