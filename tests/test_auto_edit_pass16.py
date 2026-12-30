"""Pass-16 Auto-Edit regressions: Auto Levels headroom, high-key/backlit safety,
subject-aware exposure, geometry baseline and single/batch consistency."""
from __future__ import annotations

import copy
import os
import shutil

import cv2
import numpy as np
import pytest

from darkframe.engine import auto_edit as AE
from darkframe.engine import pipeline
from darkframe.engine.icc import srgb_to_linear
from darkframe.engine.rawio import ImageData, load_image
from darkframe.model import adjustments as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _dev(rgb):
    lin = np.clip(srgb_to_linear(np.clip(rgb, 0.0, 1.0)), 0.0, 50.0).astype(np.float32)
    return ImageData(rgb=lin, meta={}, is_raw=False)


def _stats(rgb):
    rgb = np.clip(rgb, 0.0, 1.0)
    l = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    return {
        "mean": float(l.mean()), "med": float(np.median(l)),
        "p95": float(np.percentile(l, 95)), "p99": float(np.percentile(l, 99)),
        "span": float(np.percentile(l, 99) - np.percentile(l, 1)),
        "clip": float((rgb.max(axis=2) >= 0.985).mean()),
        "clip_luma": float((l >= 0.985).mean()),
    }


def test_auto_edit_auto_levels_saturated_headroom_and_median():
    h, w = 320, 480
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.zeros((h, w, 3), np.float32)
    lum = 0.40 + 0.16 * (xx / w)
    rgb[:] = lum[..., None]
    rgb[:, int(w * 0.55):] = [0.90, 0.42, 0.20]  # saturated block above luma white
    rgb = cv2.GaussianBlur(rgb, (0, 0), 0.8)
    base = pipeline.develop(_dev(rgb), None)
    b0 = _stats(base)
    for strength in (60.0, 100.0):
        prop = AE.propose_edits(rgb, mode="landscape", strength=strength)
        out = pipeline.develop(_dev(rgb), prop.adjustments)
        o = _stats(out)
        # 0.2% any-channel clipping budget (old code clipped ~44% here).
        assert o["clip"] <= 0.005, (strength, o["clip"])
        assert o["clip_luma"] <= b0["clip_luma"] + 0.002
        assert abs(o["med"] - b0["med"]) <= 0.02
        assert o["span"] >= b0["span"] * 1.05


def test_auto_edit_high_key_low_contrast_not_darkened():
    h, w = 320, 480
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lum = 0.74 + 0.12 * (xx / w) + 0.012 * np.sin(xx / 30.0) * np.cos(yy / 25.0)
    rgb = np.stack([lum * 0.94, lum * 0.98, lum * 1.06], -1).astype(np.float32)
    base = pipeline.develop(_dev(rgb), None)
    b0 = _stats(base)
    for strength in (60.0, 100.0):
        prop = AE.propose_edits(rgb, mode="general", strength=strength)
        aj = prop.adjustments
        assert aj["exposure"]["ev"] == 0.0
        out = pipeline.develop(_dev(rgb), aj)
        o = _stats(out)
        # Previously clamped the window incorrectly (1.82x gain) and darkened
        # the median ~-0.07 to -0.08.
        assert o["med"] >= b0["med"] - 0.015
        assert o["med"] <= b0["med"] + 0.02
        assert o["clip"] <= b0["clip"] + 0.002
        if aj["levels_curves"]["in_black"] > 0 or aj["levels_curves"]["in_white"] < 255:
            width = aj["levels_curves"]["in_white"] - aj["levels_curves"]["in_black"]
            assert width >= 255.0 / 1.30 - 1.0


def test_auto_edit_high_key_ev_guard_lower_p95_cluster():
    h, w = 320, 480
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lum = 0.70 + 0.10 * (xx / w) + 0.03 * np.sin(yy / 30.0)
    rgb = np.stack([lum * 0.96, lum, lum * 1.05], -1).astype(np.float32)
    base = pipeline.develop(_dev(rgb), None)
    b0 = _stats(base)
    prop = AE.propose_edits(rgb, mode="general", strength=100.0)
    assert prop.adjustments["exposure"]["ev"] == 0.0
    o = _stats(pipeline.develop(_dev(rgb), prop.adjustments))
    assert o["med"] >= b0["med"] - 0.02 and o["med"] <= b0["med"] + 0.015
    assert o["clip"] <= b0["clip"] + 0.002


def test_auto_edit_low_contrast_strength_continuous_and_median_stable():
    h, w = 320, 480
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lum = 0.24 + 0.10 * (xx / w) + 0.03 * np.sin(xx / 50.0)
    rgb = np.stack([lum * 0.95, lum, lum * 1.06], -1).astype(np.float32)
    base = pipeline.develop(_dev(rgb), None)
    b0 = _stats(base)
    meds = []
    in_ws = []
    for strength in (60.0, 80.0, 90.0, 100.0):
        prop = AE.propose_edits(rgb, mode="general", strength=strength)
        aj = prop.adjustments
        assert aj["levels_curves"]["in_white"] < 250.0  # levels never drop out
        in_ws.append(aj["levels_curves"]["in_white"])
        out = pipeline.develop(_dev(rgb), aj)
        o = _stats(out)
        assert o["clip"] <= b0["clip"] + 0.002
        assert abs(o["med"] - b0["med"]) <= 0.05
        meds.append(o["med"])
    # Increasing strength should not wildly reverse the Levels response.
    assert meds[-1] >= meds[0] - 0.005
    assert in_ws[0] >= in_ws[-1] - 1.0


def test_auto_edit_strength_zero_preserves_manual_tonal_base():
    rgb = np.full((64, 64, 3), 0.35, np.float32)
    base = A.default_adjustments()
    base["exposure"]["ev"] = 1.0
    base["picture_control"]["contrast"] = 25.0
    base["picture_control"]["clarity"] = 12.0
    base["white_balance"]["fine_temp"] = 12.0
    base["levels_curves"]["gamma"] = 1.4
    base["light_color"]["shadow"] = 20.0
    prop = AE.propose_edits(rgb, mode="general", strength=0.0, base_adj=base)
    aj = prop.adjustments
    assert aj["exposure"]["ev"] == 1.0
    assert aj["picture_control"]["contrast"] == 25.0
    assert aj["picture_control"]["clarity"] == 12.0
    assert aj["white_balance"]["fine_temp"] == 12.0
    assert aj["levels_curves"]["gamma"] == 1.4
    assert aj["light_color"]["shadow"] == 20.0
    assert "no changes applied" in prop.changes_summary[0].lower()


def test_auto_edit_backlit_low_contrast_and_bright_background():
    h, w = 320, 480
    two = np.full((h, w, 3), 0.17, np.float32)
    two[:int(h * 0.40)] = [0.80, 0.80, 0.80]
    two = cv2.GaussianBlur(two, (0, 0), 2.0)
    for mode in ("general", "portrait"):
        prop = AE.propose_edits(two, mode=mode, strength=100.0)
        aj = prop.adjustments
        assert aj["levels_curves"]["in_black"] == 0.0
        assert aj["light_color"]["shadow"] >= 20.0

    bright = np.full((h, w, 3), 0.85, np.float32)
    bright[int(h * 0.55):] = [0.14, 0.14, 0.14]
    bright[int(h * 0.68):int(h * 0.95), int(w * 0.40):int(w * 0.60)] = [0.30, 0.22, 0.17]
    bright = cv2.GaussianBlur(bright, (0, 0), 2.0)
    prop = AE.propose_edits(bright, mode="portrait", strength=100.0)
    assert prop.analysis.median_luma > 0.62
    assert prop.analysis.backlit_score > 0.32
    assert prop.adjustments["levels_curves"]["in_black"] == 0.0
    assert prop.adjustments["light_color"]["shadow"] >= 30.0
    o = _stats(pipeline.develop(_dev(bright), prop.adjustments))
    b0 = _stats(pipeline.develop(_dev(bright), None))
    assert o["clip"] <= b0["clip"] + 0.002


def test_auto_edit_card_crop_geometry_applied_no_double_warp():
    canvas = np.full((360, 480, 3), 0.10, np.float32)
    quad = np.array([[155, 55], [325, 55], [355, 305], [125, 305]], np.int32)
    cv2.fillConvexPoly(canvas, quad, (0.88, 0.86, 0.80))
    for y in range(195, 285, 16):
        cv2.rectangle(canvas, (165, y), (315, y + 6), (0.12, 0.12, 0.12), -1)
    base = A.default_adjustments()
    base["geometry"]["straighten"] = 4.0
    geom_adj = A.default_adjustments()
    geom_adj["geometry"]["straighten"] = 4.0
    warped = pipeline.develop(_dev(canvas), geom_adj)
    prop = AE.propose_edits(warped, mode="card_document", strength=100.0,
                            include_straighten=True, include_card_crop=True,
                            base_adj=base, geometry_applied=True)
    assert prop.analysis.card_rect_found
    crop = prop.adjustments["geometry"]["crop"]
    assert crop is not None
    assert crop == pytest.approx(list(prop.analysis.card_crop), abs=1e-3)
    # The old double-warp path produced a much wider crop on a warped baseline.
    old = AE.propose_edits(warped, mode="card_document", strength=100.0,
                           include_straighten=True, include_card_crop=True,
                           base_adj=base, geometry_applied=False)
    assert old.adjustments["geometry"]["crop"] != crop


def test_auto_edit_scene_stable_across_resolutions(tmp_path):
    src = os.path.join(ROOT, "qa", "sample_images", "he_scenes", "z9_he.jpg")
    if not os.path.isfile(src):
        pytest.skip("HE scene sample not present")
    scenes = []
    for side in (1200, 1400):
        im = load_image(src, max_side=side)
        base = pipeline.develop(im, None)
        prop = AE.propose_edits(base, mode="auto", strength=60.0, meta=im.meta)
        scenes.append(prop.detected_scene)
    assert scenes == ["outdoor_urban", "outdoor_urban"]


def test_auto_edit_single_batch_workers_identical_and_geometry_shared(tmp_path):
    src = os.path.join(ROOT, "qa", "sample_images", "DSC_3500.NEF")
    if not os.path.isfile(src):
        pytest.skip("NEF sample not present")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    _ = QApplication.instance() or QApplication([])
    from darkframe.model import catalog as CAT
    from darkframe.model import sidecar as SC
    from darkframe.ui import workers as W

    assert W.AUTO_EDIT_MAX_SIDE == 1200
    p = str(tmp_path / "DSC_3500.NEF")
    shutil.copy2(src, p)
    base_adj = A.default_adjustments()
    got = []
    sw = W.SingleAutoEditWorker(1, p, base_adj, {}, mode="auto", strength=60.0)
    sw.ready.connect(lambda gen, path, prop, err: got.append((gen, path, prop, err)))
    sw.run()
    assert got and got[0][3] == "" and got[0][2] is not None
    sp = got[0][2]
    cat_path = str(tmp_path / "ae16.db")
    cat = CAT.Catalog(cat_path)
    try:
        cat.upsert_files_batch([CAT.FileRecord(path=p, folder=str(tmp_path),
                                                name="DSC_3500.NEF", ext=".nef")])
    finally:
        cat.close()
    items = []
    bw = W.BatchAutoEditWorker([p], cat_path, mode="auto", strength=60.0)
    bw.itemUpdated.connect(lambda path, adj, summary: items.append((path, adj, summary)))
    bw.run()
    assert items
    badj = items[0][1]
    for key in ("exposure", "white_balance", "levels_curves", "light_color",
                "picture_control", "sharpness", "color_booster", "noise_reduction",
                "portrait"):
        assert sp.adjustments[key] == badj[key], key

    # Geometry baseline is applied once and card crop is not double-warped.
    geom_adj = A.default_adjustments()
    geom_adj["geometry"]["straighten"] = 3.0
    got2 = []
    sw2 = W.SingleAutoEditWorker(2, p, geom_adj, {}, mode="card_document",
                                 strength=100.0, include_straighten=True,
                                 include_card_crop=True)
    sw2.ready.connect(lambda gen, path, prop, err: got2.append((gen, path, prop, err)))
    sw2.run()
    assert got2 and got2[0][3] == "" and got2[0][2] is not None
    sp2 = got2[0][2]
    SC.write_sidecar(p, adjustments=geom_adj, rating=None, label=None,
                     orientation=0, protected=None)
    cat2 = CAT.Catalog(str(tmp_path / "ae16b.db"))
    try:
        cat2.upsert_files_batch([CAT.FileRecord(path=p, folder=str(tmp_path),
                                                 name="DSC_3500.NEF", ext=".nef")])
    finally:
        cat2.close()
    items2 = []
    bw2 = W.BatchAutoEditWorker([p], str(tmp_path / "ae16b.db"), mode="card_document",
                                strength=100.0, include_straighten=True,
                                include_card_crop=True)
    bw2.itemUpdated.connect(lambda path, adj, summary: items2.append((path, adj, summary)))
    bw2.run()
    assert items2
    assert sp2.adjustments == items2[0][1]
