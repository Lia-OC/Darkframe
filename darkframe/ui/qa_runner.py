"""Scripted UI smoke-test / screenshot driver (`darkframe.app --folder DIR --screenshot DIR`)."""
from __future__ import annotations

import copy
import os
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication


def run_screenshot_sequence(win, out_dir: str):
    """Drive the real UI through a scripted session, capture each stage and quit."""
    os.makedirs(out_dir, exist_ok=True)
    log = lambda *a: print("[qa]", *a, flush=True)

    def grab(name):
        QApplication.processEvents()
        pm = win.grab()
        pm.save(os.path.join(out_dir, name))
        log("screenshot", name)

    def wait_for(cond, then, timeout_s: float = 40.0, interval_ms: int = 120):
        deadline = time.time() + timeout_s

        def poll():
            try:
                ok = cond()
            except Exception as e:  # noqa: BLE001
                log("wait error", e)
                ok = False
            if ok:
                try:
                    then()
                except Exception:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    QApplication.instance().quit()
            elif time.time() > deadline:
                log("TIMEOUT waiting")
                QApplication.instance().quit()
            else:
                QTimer.singleShot(interval_ms, poll)

        QTimer.singleShot(interval_ms, poll)

    def select_first_nef():
        for i in range(win.model.rowCount()):
            rec = win.model.record(i)
            if rec and rec.is_raw:
                win._select_path(rec.path)
                return True
        if win.model.rowCount():
            win._select_path(win.model.record(0).path)
        return True

    def step_grid():
        wait_for(lambda: win.model.rowCount() > 0, do_grid, 20)

    def do_grid():
        win._set_view_mode("grid")
        select_first_nef()
        wait_for(lambda: len(win.model._pixmaps) >= min(2, win.model.rowCount())
                 and win._after_rgb is not None,
                 lambda: QTimer.singleShot(300, after_grid), 30)

    def after_grid():
        grab("01_grid.png")
        win._set_view_mode("viewer")
        step_viewer()

    def step_viewer():
        wait_for(lambda: win._after_rgb is not None and (win.status_saved.text().startswith("Preview") or win.status_saved.text().startswith("Original")),
                 lambda: (QTimer.singleShot(250, lambda: (grab("02_viewer.png"), step_before_after())), None)[0], 40)

    def step_before_after():
        base = win._preview_count
        win.act_before_after.setChecked(True)
        win._toggle_before_after(True)
        wait_for(lambda: win._before_rgb is not None and win._preview_count > base, lambda: (
            QTimer.singleShot(250, lambda: (grab("03_before_after.png"), step_edit())), None)[0], 40)

    def step_edit():
        win.act_before_after.setChecked(False)
        win._toggle_before_after(False)
        win.panel._sections["exposure"].set_expanded(True)
        win.panel._sections["picture_control"].set_expanded(True)
        win.panel._sections["active_dlighting"].set_expanded(True)
        adj = copy.deepcopy(win.current_adj)
        adj["exposure"]["ev"] = 0.5
        adj["picture_control"]["name"] = "vivid"
        adj["picture_control"]["clarity"] = 25
        adj["picture_control"]["sharpening"] = 4.0
        adj["active_dlighting"] = "normal"
        base = win._preview_count
        win._apply_new_adjustments(adj)
        wait_for(lambda: win._preview_count > base, lambda: (
            QTimer.singleShot(250, lambda: (grab("04_develop_vivid.png"), step_crop())), None)[0], 40)

    def step_crop():
        base = win._preview_count
        win._on_tool_requested("crop")
        wait_for(lambda: win._preview_count > base, lambda: do_crop(), 40)

    def do_crop():
        crop = [0.12, 0.06, 0.72, 0.84]
        win.viewer.set_crop(crop)
        win._on_crop_changed(crop)
        QApplication.processEvents()
        grab("05_crop_tool.png")
        base = win._preview_count
        win._on_crop_committed()
        wait_for(lambda: win._preview_count > base, lambda: (
            QTimer.singleShot(250, lambda: (grab("06_crop_applied.png"), step_retouch())), None)[0], 40)

    def step_retouch():
        win.panel._sections["retouch"].set_expanded(True)
        win._on_tool_requested("control_points")
        win._on_viewer_clicked(0.5, 0.45)
        win._on_viewer_clicked(0.25, 0.6)
        panel_pts = win.panel._adj["retouch"]["control_points"]
        base = win._preview_count
        if panel_pts:
            win.panel._adj["retouch"]["control_points"][-1]["brightness"] = 35.0
            win.panel._adj["retouch"]["control_points"][-1]["saturation"] = 25.0
            win.panel.set_adjustments(win.panel._adj)
            win._apply_new_adjustments(copy.deepcopy(win.panel._adj))
        wait_for(lambda: win._preview_count > base, lambda: (
            QTimer.singleShot(300, lambda: (grab("07_control_points.png"), step_final())), None)[0], 40)

    def step_final():
        win._on_tool_requested("")
        win._set_view_mode("grid")
        win.tabs.setCurrentIndex(0)
        grab("08_grid_final.png")
        if str(os.environ.get("DARKFRAME_QA_AI", "")).strip().lower() in ("1", "true", "yes", "on"):
            step_ai_denoise()
            return
        log("done")
        QTimer.singleShot(200, QApplication.instance().quit)

    def step_ai_denoise():
        # Optional QC extension (DARKFRAME_QA_AI=1): exercise the bundled neural
        # Auto-Edit path end-to-end on a real preview (model load + tiled inference).
        win.tabs.setCurrentWidget(win.auto_panel)
        win.auto_panel.set_ai_denoise(True, "nafnet")
        adj = copy.deepcopy(win.current_adj)
        adj["noise_reduction"]["ai_model"] = "nafnet"
        adj["noise_reduction"]["ai_blend"] = 50.0
        adj["noise_reduction"]["luminance"] = 50.0
        adj["noise_reduction"]["color"] = 20.0
        base = win._preview_count
        win._apply_new_adjustments(adj)
        wait_for(lambda: win._preview_count > base, lambda: (
            QTimer.singleShot(250, lambda: (grab("09_ai_denoise.png"), log("done"),
                                            QTimer.singleShot(200, QApplication.instance().quit))), None)[0], 90)

    QTimer.singleShot(600, step_grid)
