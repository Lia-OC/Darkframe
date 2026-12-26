"""Comprehensive tests verifying all 12 architectural, image-quality, and UX improvements."""
from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
import pytest

from darkframe import logging_setup
from darkframe.engine import auto_edit as AE
from darkframe.engine import icc, lens_profiles, ops, pipeline, rawio, thumbs
from darkframe.model import adjustments as A
from darkframe.model import sidecar as SC
from darkframe.model.catalog import Catalog, FileRecord


def _synthetic_img(h: int = 128, w: int = 192) -> rawio.ImageData:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.clip(xx / max(w - 1, 1), 0.05, 0.92)
    g = np.clip(yy / max(h - 1, 1), 0.05, 0.92)
    b = np.clip(0.5 * (1.0 - r) + 0.3 * g, 0.05, 0.92)
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    return rawio.ImageData(
        rgb=rgb, is_raw=False, source_size=(w, h), full_size=(w, h), scaled=False,
        meta={"lens": "AF-P DX NIKKOR 18-55mm f/3.5-5.6G VR", "focal_mm": 18.0,
              "lens_min_fl": 18.0, "lens_max_fl": 55.0},
    )


def _save_jpeg(path, w: int = 240, h: int = 160, color=(140, 110, 90), icc_profile: bytes | None = None):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = color
    arr[20:h - 20, 20:w - 20] = (min(255, color[0] + 40), color[1], max(0, color[2] - 20))
    im = Image.fromarray(arr, "RGB")
    kw = {"quality": 95}
    if icc_profile:
        kw["icc_profile"] = icc_profile
    im.save(str(path), "JPEG", **kw)
    return str(path)


# ---------------------------------------------------------------------------
# 1. Before/After flip alignment + Thumbnail flip mirroring
# ---------------------------------------------------------------------------

def test_before_after_geom_key_includes_flips():
    from darkframe.engine.service import PreviewService
    adj_h = A.default_adjustments()
    adj_h["geometry"]["flip_h"] = True
    adj_v = A.default_adjustments()
    adj_v["geometry"]["flip_v"] = True
    adj_none = A.default_adjustments()

    k_none, b_none = PreviewService._before_geom_key("p.nef", 1600, adj_none)
    k_h, b_h = PreviewService._before_geom_key("p.nef", 1600, adj_h)
    k_v, b_v = PreviewService._before_geom_key("p.nef", 1600, adj_v)

    assert b_none is None
    assert b_h is not None and b_h["geometry"]["flip_h"] is True
    assert b_v is not None and b_v["geometry"]["flip_v"] is True
    assert len({k_none, k_h, k_v}) == 3


def test_thumb_model_flip_roles_and_pixmap_mirror():
    from PySide6.QtGui import QColor, QImage, QPixmap
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.thumb_view import ROLE_FLIP_H, ROLE_FLIP_V, ThumbListModel, _transform_pixmap

    app = QApplication.instance() or QApplication([])
    img = QImage(4, 4, QImage.Format_RGB888)
    img.fill(QColor(0, 0, 0))
    img.setPixelColor(0, 0, QColor(255, 0, 0))  # top-left red
    pm = QPixmap.fromImage(img)

    pm_h = _transform_pixmap(pm, 0, flip_h=True, flip_v=False).toImage()
    assert pm_h.pixelColor(3, 0).red() > 200 and pm_h.pixelColor(0, 0).red() < 20

    pm_v = _transform_pixmap(pm, 0, flip_h=False, flip_v=True).toImage()
    assert pm_v.pixelColor(0, 3).red() > 200 and pm_v.pixelColor(0, 0).red() < 20

    model = ThumbListModel()
    try:
        rec = FileRecord(path="a.jpg", folder=".", name="a.jpg", ext="jpg")
        model.set_records([rec])
        model.set_flip("a.jpg", True, False)
        idx = model.index(0, 0)
        assert model.data(idx, ROLE_FLIP_H) is True
        assert model.data(idx, ROLE_FLIP_V) is False
        assert model.flip_for("a.jpg") == (True, False)
    finally:
        model.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 2. XMP sidecar DMS GPS, HEIF/WebP MIME, 3rd-party XMP preservation, atomic presets
# ---------------------------------------------------------------------------

def test_xmp_dms_gps_heif_mime_and_third_party_preservation(tmp_path):
    heif_path = tmp_path / "shot.hif"
    heif_path.write_bytes(b"")
    xmp_path = tmp_path / "shot.xmp"

    # Pre-seed a Lightroom/Nikon third-party XMP sidecar
    third_party_xmp = """<?xml version="1.0" encoding="UTF-8"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:xmp="http://ns.adobe.com/xap/1.0/"
         xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
         xmlns:ast="http://ns.nikon.com/ast/1.0/">
  <rdf:Description rdf:about="" xmp:Rating="3" xmp:CreateDate="2025-05-01T12:00:00"
                   crs:Exposure2012="+0.50">
    <crs:ToneCurvePV2012>
      <rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq>
    </crs:ToneCurvePV2012>
  </rdf:Description>
  <rdf:Description rdf:about="nikon-ast-block/1.0">
    <ast:CustomTag>KeepMeIntact</ast:CustomTag>
  </rdf:Description>
</rdf:RDF>
"""
    xmp_path.write_text(third_party_xmp, encoding="utf-8")

    # Update via Darkframe with negative GPS lat/lon/alt
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.65
    SC.write_sidecar(
        str(heif_path), adjustments=adj, rating=5, label=2,
        gps={"lat": -33.8688, "lon": -151.2093, "alt": -12.5},
    )
    raw_xml = xmp_path.read_text(encoding="utf-8")
    # Valid XML
    ET.fromstring(raw_xml)
    # Standard XMP DMS GPS + rational altitude + ref + HEIF MIME
    assert "<dc:format>image/heif</dc:format>" in raw_xml
    assert "33,52.128000S" in raw_xml
    assert "151,12.558000W" in raw_xml
    assert "<exif:GPSAltitude>125/10</exif:GPSAltitude>" in raw_xml
    assert "<exif:GPSAltitudeRef>1</exif:GPSAltitudeRef>" in raw_xml
    # Preserved 3rd-party Lightroom & Nikon blocks
    assert 'crs:Exposure2012="+0.50"' in raw_xml
    assert "ToneCurvePV2012" in raw_xml
    assert "KeepMeIntact" in raw_xml
    assert "2025-05-01T12:00:00" in raw_xml

    # Round-trip read back (including GPS parsing even without darkframe:GPS!)
    got = SC.read_sidecar(str(heif_path))
    assert got["rating"] == 5 and got["label"] == 2
    assert abs(got["gps"]["lat"] - (-33.8688)) < 1e-4
    assert abs(got["gps"]["lon"] - (-151.2093)) < 1e-4
    assert abs(got["gps"]["alt"] - (-12.5)) < 0.2


def test_atomic_preset_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.4
    p1 = A.save_preset("AtomicTest", adj)
    assert p1.is_file()
    assert not list(p1.parent.glob("*.tmp"))
    assert abs(A.load_preset(str(p1))["exposure"]["ev"] - 0.4) < 1e-6

    from darkframe.engine import export as exporter
    p2 = exporter.save_export_preset("WebExport", {"format": "webp", "quality": 85})
    assert p2.is_file()
    assert not list(p2.parent.glob("*.tmp"))

    p3 = SC.save_iptc_preset("StudioCredit", {"creator": "Photographer", "keywords": ["raw", "test"]})
    assert p3.is_file()
    assert not list(p3.parent.glob("*.tmp"))


# ---------------------------------------------------------------------------
# 3. Fast SQLite Catalog batch upsert + persistent conn + FolderScanWorker
# ---------------------------------------------------------------------------

def test_catalog_batch_upsert_and_incremental_scanner(tmp_path):
    db_path = str(tmp_path / "cat.db")
    cat = Catalog(db_path)
    try:
        recs = [
            FileRecord(path=str(tmp_path / f"img_{i:02d}.jpg"), folder=str(tmp_path),
                       name=f"img_{i:02d}.jpg", ext="jpg", size=1000 + i, mtime=1700000000.0 + i)
            for i in range(25)
        ]
        cat.upsert_files_batch(recs)
        fmap = cat.get_folder_map(str(tmp_path))
        assert len(fmap) == 25
        assert fmap[recs[5].path].size == 1005
    finally:
        cat.close()

    # Create real JPEGs and test FolderScanWorker + EXIF cache hit
    img_dir = tmp_path / "scan"
    img_dir.mkdir()
    for i in range(6):
        _save_jpeg(img_dir / f"photo_{i}.jpg")

    from PySide6.QtWidgets import QApplication
    from darkframe.ui.workers import FolderScanWorker, build_file_record

    _ = QApplication.instance() or QApplication([])
    batches = []
    finished = []
    w = FolderScanWorker(1, str(img_dir), db_path, batch_size=8)
    w.batchReady.connect(lambda sid, b: batches.extend(b))
    w.finishedScan.connect(lambda sid, f, n: finished.append((sid, f, n)))
    w.run()  # synchronous in test
    assert len(batches) == 6
    assert finished and finished[0][2] == 6

    # Second call to build_file_record with unchanged (size, mtime) returns changed=False
    rec2, changed = build_file_record(batches[0].path, cached=batches[0])
    assert rec2 is not None and changed is False


# ---------------------------------------------------------------------------
# 4. Develop Pipeline Stage-Checkpoint Cache
# ---------------------------------------------------------------------------

def test_stage_cache_bit_exact_and_hits():
    img = _synthetic_img(160, 240)
    sc = pipeline.StageCache()

    adj1 = A.default_adjustments()
    adj1["exposure"]["ev"] = 0.35
    adj1["active_dlighting"] = "normal"
    adj1["picture_control"]["name"] = "vivid"
    adj1["picture_control"]["clarity"] = 20.0
    out1 = pipeline.develop(img, adj1, stage_cache=sc)
    assert sc.misses == 1 and sc.hits_s5 == 0 and sc.hits_s10 == 0

    # Stage 7 edit (Light & Color) -> must hit Stage-5 cache and match uncached bit-for-bit!
    adj2 = A.copy_adjustments(adj1)
    adj2["light_color"]["contrast"] = 18.0
    out2_cached = pipeline.develop(img, adj2, stage_cache=sc)
    out2_ref = pipeline.develop(img, adj2, stage_cache=None)
    assert sc.hits_s5 == 1
    assert np.allclose(out2_cached, out2_ref, atol=0.0)

    # Stage 13 edit (Sharpness) -> must hit Stage-10 cache and match uncached bit-for-bit!
    adj3 = A.copy_adjustments(adj2)
    adj3["sharpness"]["mode"] = "unsharp"
    adj3["sharpness"]["amount"] = 35.0
    out3_cached = pipeline.develop(img, adj3, stage_cache=sc)
    out3_ref = pipeline.develop(img, adj3, stage_cache=None)
    assert sc.hits_s10 == 1
    assert np.allclose(out3_cached, out3_ref, atol=0.0)

    # Stage 11 edit (Retouch spot) -> also hits Stage-10 cache!
    adj4 = A.copy_adjustments(adj3)
    adj4["retouch"]["spots"] = [{"x": 0.5, "y": 0.5, "r": 0.03, "enabled": True}]
    out4_cached = pipeline.develop(img, adj4, stage_cache=sc)
    out4_ref = pipeline.develop(img, adj4, stage_cache=None)
    assert sc.hits_s10 == 2
    assert np.allclose(out4_cached, out4_ref, atol=0.0)


# ---------------------------------------------------------------------------
# 5. Parallel Multi-Core BatchExportWorker
# ---------------------------------------------------------------------------

def test_parallel_batch_export_worker(tmp_path):
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.main_window import BatchExportWorker as MWBatchExportWorker
    from darkframe.ui.workers import BatchExportWorker

    assert MWBatchExportWorker is BatchExportWorker
    _ = QApplication.instance() or QApplication([])
    jobs = []
    for i in range(4):
        src = _save_jpeg(tmp_path / f"src_{i}.jpg", w=200, h=140)
        dst = str(tmp_path / f"out_{i}.jpg")
        jobs.append({
            "path": src, "dest": dst, "adj": A.default_adjustments(),
            "fmt": "jpeg", "quality": 85, "bit_depth": 8,
            "resize": None, "apply": True, "dust_ref": None,
        })
    worker = BatchExportWorker(jobs, max_workers=2)
    prog = []
    done = {}
    worker.progress.connect(prog.append)
    worker.doneOk.connect(lambda ok, errs: done.update(ok=ok, errs=errs))
    worker.run()
    assert done["ok"] == 4 and not done["errs"]
    assert prog[-1] == 4
    for j in jobs:
        assert os.path.isfile(j["dest"]) and os.path.getsize(j["dest"]) > 500


# ---------------------------------------------------------------------------
# 6. Bounded ThumbCache LRU Cap + HEIF/WebP Filter
# ---------------------------------------------------------------------------

def test_thumb_cache_lru_prune_and_heif_webp_filter(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    cdir = thumbs.cache_dir()
    now = time.time()
    files = []
    for i in range(6):
        fp = os.path.join(cdir, f"thumb_{i}.jpg")
        with open(fp, "wb") as f:
            f.write(b"x" * 2048)
        os.utime(fp, (now - (100 - i * 10), now - (100 - i * 10)))
        files.append(fp)

    assert thumbs.cache_size_bytes() == 6 * 2048
    removed = thumbs.prune_cache(max_bytes=5000)
    assert removed >= 3
    assert thumbs.cache_size_bytes() <= 5000
    # Oldest deleted, newest preserved
    assert not os.path.exists(files[0])
    assert os.path.exists(files[-1])

    from PySide6.QtWidgets import QApplication
    from darkframe.ui.thumb_view import ThumbListModel
    _ = QApplication.instance() or QApplication([])
    m = ThumbListModel()
    try:
        m.set_records([
            FileRecord(path="a.hif", folder=".", name="a.hif", ext="hif"),
            FileRecord(path="b.webp", folder=".", name="b.webp", ext="webp"),
            FileRecord(path="c.jpg", folder=".", name="c.jpg", ext="jpg"),
        ])
        m.set_filter(type="heif")
        assert m.rowCount() == 1 and m.record(0).ext == "hif"
        m.set_filter(type="webp")
        assert m.rowCount() == 1 and m.record(0).ext == "webp"
        m.set_filter(type="image")
        assert m.rowCount() == 3
    finally:
        m.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 7. On-Demand 1:1 Native Zoom & Viewport Preservation
# ---------------------------------------------------------------------------

def test_viewer_preserve_view_across_resolution_upgrade():
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.image_view import ImageViewer

    _ = QApplication.instance() or QApplication([])
    v = ImageViewer()
    v.resize(600, 400)
    low = np.full((200, 300, 3), 0.4, dtype=np.float32)
    high = np.full((600, 900, 3), 0.4, dtype=np.float32)

    v.set_image(low)
    v.set_zoom(1.0)
    v.center_on(0.35, 0.65)
    before_center = v._widget_to_norm(v.rect().center())

    v.set_image(high, preserve_view=True)
    after_center = v._widget_to_norm(v.rect().center())
    assert abs(before_center[0] - after_center[0]) < 1e-3
    assert abs(before_center[1] - after_center[1]) < 1e-3
    assert v.image_size() == (900, 600)


# ---------------------------------------------------------------------------
# 8. Built-In Offline Lens Profile Database & Lensfun XML Loader
# ---------------------------------------------------------------------------

def test_lens_profile_lookup_interpolation_and_lensfun_xml(tmp_path):
    p18 = lens_profiles.lookup_lens_profile("AF-P DX NIKKOR 18-55mm f/3.5-5.6G VR", focal_mm=18.0)
    p30 = lens_profiles.lookup_lens_profile("18-55mm f/3.5-5.6 G VR", focal_mm=30.0, min_fl=18.0, max_fl=55.0)
    p55 = lens_profiles.lookup_lens_profile("AF-P DX NIKKOR 18-55mm f/3.5-5.6G VR", focal_mm=55.0)
    assert p18 is not None and p30 is not None and p55 is not None
    assert p18.b < p30.b < p55.b  # smooth interpolation from wide barrel to tele pincushion

    # Custom Lensfun XML parsing
    xml_file = tmp_path / "custom_lens.xml"
    xml_file.write_text("""<lensdatabase>
  <lens>
    <maker>Nikon</maker>
    <model>NIKKOR Z 40mm f/2</model>
    <calibration>
      <distortion model="ptlens" focal="40" a="0.002" b="-0.025" c="0.004" />
      <tca model="linear" focal="40" kr="1.0004" kb="0.9997" />
      <vignetting model="pa" focal="40" k1="-0.35" k2="0.09" />
    </calibration>
  </lens>
</lensdatabase>""", encoding="utf-8")
    parsed = lens_profiles.load_lensfun_xml(xml_file)
    assert len(parsed) == 1
    matched = lens_profiles.lookup_lens_profile("NIKKOR Z 40mm f/2", focal_mm=40.0, extra_profiles=parsed)
    assert matched is not None
    assert abs(matched.b - (-0.025)) < 1e-6
    assert abs(matched.tca_r - 1.0004) < 1e-6
    assert abs(matched.vig_k1 - (-0.35)) < 1e-6

    # Wired into ops.apply_lens_corrections
    img = _synthetic_img(120, 180)
    adj = A.default_adjustments()
    adj["lens"]["auto_distortion"] = "on"
    out = pipeline.develop(img, adj)
    ref = pipeline.develop(img, A.default_adjustments())
    assert not np.allclose(out, ref)


# ---------------------------------------------------------------------------
# 9. Input ICC Profile Conversion + Soft Proofing / Gamut Warning
# ---------------------------------------------------------------------------

def test_input_icc_conversion_and_soft_proofing(tmp_path):
    # Round-trip linear math across wide-gamut spaces
    sample = np.array([[[0.75, 0.35, 0.20], [0.25, 0.65, 0.45]]], dtype=np.float32)
    for sp in ("adobe_rgb", "display_p3", "prophoto_rgb"):
        enc = icc.convert(sample, sp)
        back = icc.linear_to_srgb(icc.to_srgb_linear(enc, sp))
        assert np.allclose(back, sample, atol=1e-3), f"round-trip failed for {sp}"

    # Input ICC honoured on JPEG decode (Adobe RGB green rendered brighter/wider when converted to sRGB)
    p_srgb = _save_jpeg(tmp_path / "tag_srgb.jpg", color=(40, 210, 60), icc_profile=icc.profile_bytes("srgb"))
    p_adobe = _save_jpeg(tmp_path / "tag_adobe.jpg", color=(40, 210, 60), icc_profile=icc.profile_bytes("adobe_rgb"))
    d_srgb = rawio.load_image(p_srgb)
    d_adobe = rawio.load_image(p_adobe)
    assert "Adobe RGB" in d_adobe.meta.get("input_icc", "")
    assert not np.allclose(d_srgb.rgb, d_adobe.rgb, atol=0.01)

    # Soft proof & Out-of-Gamut warning
    neon = np.zeros((16, 16, 3), dtype=np.float32)
    neon[:8, :, :] = [0.0, 0.05, 1.0]  # hyper-saturated electric blue -> OOG in CMYK
    neon[8:, :, :] = [0.5, 0.5, 0.5]   # neutral gray -> in gamut
    mask = icc.out_of_gamut_mask(neon, "cmyk_coated")
    assert mask[:8].all()
    assert not mask[8:].any()
    proof = icc.soft_proof(neon, "cmyk_matte")
    assert proof.shape == neon.shape and proof.dtype == np.float32
    assert float(proof[0, 0, 2]) < float(neon[0, 0, 2])  # desaturated + matte paper white


# ---------------------------------------------------------------------------
# 10. Smart Auto-Edit Pro: Card Keystone Deskew, Auto-Crop & BatchAutoEditWorker
# ---------------------------------------------------------------------------

def test_auto_edit_card_keystone_crop_and_batch_worker(tmp_path):
    # Draw a bright trapezoidal trading card on a dark matte desk
    canvas = np.full((360, 480, 3), 0.10, dtype=np.float32)
    quad = np.array([[155, 55], [325, 55], [355, 305], [125, 305]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, quad, (0.88, 0.86, 0.80))
    # Add text-like dark bars inside the card
    for y in range(195, 285, 16):
        cv2.rectangle(canvas, (165, y), (315, y + 6), (0.12, 0.12, 0.12), -1)

    prop = AE.propose_edits(canvas, mode="card_document", strength=100.0,
                            include_straighten=True, include_card_crop=True)
    assert prop.analysis.card_rect_found is True
    assert prop.analysis.keystone_v > 5.0
    assert prop.adjustments["geometry"]["perspective_v"] > 5.0
    crop = prop.adjustments["geometry"]["crop"]
    assert crop is not None and len(crop) == 4
    assert 0.15 < crop[0] < 0.35 and 0.40 < crop[2] < 0.70

    # BatchAutoEditWorker
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.workers import BatchAutoEditWorker
    _ = QApplication.instance() or QApplication([])
    db_path = str(tmp_path / "batch_ae.db")
    p1 = _save_jpeg(tmp_path / "ae1.jpg", color=(60, 55, 50))
    p2 = _save_jpeg(tmp_path / "ae2.jpg", color=(90, 80, 75))
    cat = Catalog(db_path)
    try:
        cat.upsert_files_batch([
            FileRecord(path=p1, folder=str(tmp_path), name="ae1.jpg", ext="jpg"),
            FileRecord(path=p2, folder=str(tmp_path), name="ae2.jpg", ext="jpg"),
        ])
    finally:
        cat.close()

    updated = []
    done = {}
    bw = BatchAutoEditWorker([p1, p2], db_path, mode="auto", strength=80.0)
    bw.itemUpdated.connect(lambda p, adj, s: updated.append((p, adj, s)))
    bw.doneOk.connect(lambda ok, errs: done.update(ok=ok, errs=errs))
    bw.run()
    assert done["ok"] == 2 and not done["errs"]
    assert len(updated) == 2
    assert os.path.isfile(SC.sidecar_path(p1)) and os.path.isfile(SC.sidecar_path(p2))


# ---------------------------------------------------------------------------
# 11 & 12. Descriptive Undo, CompareView Polish, Drag-Drop MIME, Keys, Logs
# ---------------------------------------------------------------------------

def test_descriptive_undo_diff_labels():
    base = A.default_adjustments()
    a1 = A.copy_adjustments(base); a1["exposure"]["ev"] = 0.75
    assert "Exposure +0.75 EV" == A.describe_diff(base, a1)

    a2 = A.copy_adjustments(a1); a2["geometry"]["flip_h"] = True
    assert "Flip Horizontal" == A.describe_diff(a1, a2)

    a3 = A.copy_adjustments(a2); a3["picture_control"]["name"] = "vivid"
    assert "Picture Control: Vivid" == A.describe_diff(a2, a3)

    assert "Reset All Adjustments" == A.describe_diff(a3, base)


def test_compare_view_theme_bugfix_badges_drop_and_shortcuts(tmp_path):
    from PySide6.QtCore import QEvent, QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.compare_view import CompareView
    from darkframe.ui.dialogs import LogViewerDialog, PreferencesDialog
    from darkframe.ui.image_view import ImageViewer
    from darkframe.ui.thumb_view import MIME_DARKFRAME_PATHS, ThumbListModel

    _ = QApplication.instance() or QApplication([])
    p_jpg = _save_jpeg(tmp_path / "drop_test.jpg")

    # CompareView: 4-up survives refresh_theme(), stores rating/label, and accepts drop
    cv_w = CompareView()
    cv_w.set_mode(4)
    rgb = np.full((60, 80, 3), 0.5, dtype=np.float32)
    cv_w.set_pane_image(1, p_jpg, rgb, "drop_test.jpg", "ISO 100", rating=4, label=3)
    cv_w.refresh_theme()
    assert cv_w.mode() == 4
    assert cv_w.pane(1).path == p_jpg
    assert cv_w.pane(1)._rating == 4 and cv_w.pane(1)._label == 3

    # Drag-drop MIME from ThumbListModel
    tm = ThumbListModel()
    try:
        tm.set_records([FileRecord(path=p_jpg, folder=str(tmp_path), name="drop_test.jpg", ext="jpg")])
        md = tm.mimeData([tm.index(0, 0)])
        assert md.hasFormat(MIME_DARKFRAME_PATHS)
        assert json.loads(bytes(md.data(MIME_DARKFRAME_PATHS)).decode("utf-8")) == [p_jpg]
        assert [u.toLocalFile() for u in md.urls()] == [os.path.abspath(p_jpg).replace("\\", "/")] or len(md.urls()) == 1
    finally:
        tm.shutdown(wait=True)

    # ImageViewer: '[' / ']' brush resize + Space temporary pan + Soft Proof / Gamut Warning
    iv = ImageViewer()
    iv.set_image(rgb)
    iv.set_tool("spots")
    scales = []
    iv.brushScaleRequested.connect(scales.append)
    iv.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_BracketRight, Qt.NoModifier))
    iv.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_BracketLeft, Qt.NoModifier))
    assert scales == [1.18, 0.85]
    iv.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier))
    assert iv._space_pan is True
    iv.keyReleaseEvent(QKeyEvent(QEvent.KeyRelease, Qt.Key_Space, Qt.NoModifier))
    assert iv._space_pan is False
    iv.set_soft_proof("cmyk_coated")
    iv.set_gamut_warning(True)
    assert iv._proof_q is not None and iv._gamut_mask is not None

    # Local rotating log + LogViewerDialog + PreferencesDialog cache limit
    log = logging_setup.get_logger("test.improvements")
    log.info("Diagnostic log test marker")
    for h in logging_setup.setup_logging().handlers:
        h.flush()
    dlg_log = LogViewerDialog()
    assert "Diagnostic log test marker" in dlg_log.text_edit.toPlainText()
    dlg_log.close()

    prefs = PreferencesDialog(None, {"thumb_cache_max_mb": 256})
    assert prefs.values()["thumb_cache_max_mb"] == 256
    assert prefs.values()["use_gpu"] is True
    prefs.close()


def test_gpu_status_toggle_contract():
    """GPU preference toggles the backend decision without requiring CUDA hardware."""
    from darkframe.engine import gpu
    prev = gpu.is_enabled()
    gpu.set_enabled(False)
    try:
        st = gpu.status()
        assert st.enabled is False
        assert "disabled" in st.label().lower()
        assert gpu.should_use(1_000_000) is False
    finally:
        gpu.set_enabled(prev)


# ---------------------------------------------------------------------------
# 13. Audit Fixes: JPEG draft full_size, Export Race, XMP GPS, WAV Ops,
#     CLI Args, Incremental Append, Light Theme, Streaming Merge, Compare EXIF
# ---------------------------------------------------------------------------

def test_large_jpeg_draft_preserves_full_size(tmp_path):
    """im.draft() must never corrupt full_size / meta width & height."""
    big_jpg = tmp_path / "big_landscape.jpg"
    arr = np.full((1200, 2000, 3), 128, dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(big_jpg, format="JPEG", quality=90)

    img = rawio.load_image(str(big_jpg), max_side=400)
    assert img.full_size == (2000, 1200)
    assert img.meta["width"] == 2000 and img.meta["height"] == 1200
    assert max(img.rgb.shape[0], img.rgb.shape[1]) <= 400

    # Also test EXIF Orientation=6 (90° CW -> portrait full_size 1200x2000)
    rot_jpg = tmp_path / "big_rotated.jpg"
    ex = Image.Exif()
    ex[274] = 6
    Image.fromarray(arr, "RGB").save(rot_jpg, format="JPEG", quality=90, exif=ex)
    img_r = rawio.load_image(str(rot_jpg), max_side=400)
    assert img_r.full_size == (1200, 2000)
    assert img_r.meta["width"] == 1200 and img_r.meta["height"] == 2000
    assert img_r.rgb.shape[0] > img_r.rgb.shape[1]


def test_parallel_batch_export_same_filename_no_collision(tmp_path):
    """Parallel export jobs sharing one target path must reserve distinct names."""
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.workers import BatchExportWorker

    _ = QApplication.instance() or QApplication([])
    same_dest = str(tmp_path / "shared_export.jpg")
    jobs = []
    for i in range(4):
        src = _save_jpeg(tmp_path / f"coll_src_{i}.jpg", w=160, h=120, color=(40 + i * 40, 100, 150))
        jobs.append({
            "path": src, "dest": same_dest, "adj": A.default_adjustments(),
            "fmt": "jpeg", "quality": 85, "bit_depth": 8,
            "resize": None, "apply": True, "dust_ref": None,
            "conflict": "rename",
        })
    worker = BatchExportWorker(jobs, max_workers=4)
    done = {}
    worker.doneOk.connect(lambda ok, errs: done.update(ok=ok, errs=errs))
    worker.run()
    assert done["ok"] == 4 and not done["errs"]
    expected = [
        tmp_path / "shared_export.jpg",
        tmp_path / "shared_export_1.jpg",
        tmp_path / "shared_export_2.jpg",
        tmp_path / "shared_export_3.jpg",
    ]
    for p in expected:
        assert p.is_file() and p.stat().st_size > 400


def test_export_xmp_gps_uses_standard_dms_and_altitude_ref():
    from darkframe.engine import exifcopy

    pkt = exifcopy.build_xmp_packet(gps={"lat": -33.8688, "lon": 151.2093, "alt": -5.0}).decode("utf-8")
    assert "<exif:GPSLatitude>33,52.128000S</exif:GPSLatitude>" in pkt
    assert "<exif:GPSLongitude>151,12.558000E</exif:GPSLongitude>" in pkt
    assert "<exif:GPSAltitude>50/10</exif:GPSAltitude>" in pkt
    assert "<exif:GPSAltitudeRef>1</exif:GPSAltitudeRef>" in pkt

    pkt_pos = exifcopy.build_xmp_packet(gps={"lat": 35.6762, "lon": 139.6503, "alt": 42.5}).decode("utf-8")
    assert "35,40.572000N" in pkt_pos
    assert "139,39.018000E" in pkt_pos
    assert "<exif:GPSAltitude>425/10</exif:GPSAltitude>" in pkt_pos
    assert "<exif:GPSAltitudeRef>0</exif:GPSAltitudeRef>" in pkt_pos


def test_fileops_carry_paired_voice_memo_wav(tmp_path):
    from darkframe.model import fileops

    src_dir = tmp_path / "src"
    cp_dir = tmp_path / "copied"
    mv_dir = tmp_path / "moved"
    src_dir.mkdir()

    img_p = _save_jpeg(src_dir / "photo_01.jpg")
    wav_p = src_dir / "photo_01.WAV"
    wav_p.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    SC.write_sidecar(img_p, A.default_adjustments(), rating=4)

    # Copy preserves both .xmp and .WAV
    copied = fileops.copy_files([img_p], str(cp_dir))
    assert len(copied) == 1
    assert (cp_dir / "photo_01.jpg").is_file()
    assert (cp_dir / "photo_01.WAV").is_file()
    assert (cp_dir / "photo_01.xmp").is_file()

    # Rename renames paired .WAV and .xmp
    renamed = fileops.rename_file(copied[0][1], "renamed_01.jpg")
    assert os.path.isfile(renamed)
    assert (cp_dir / "renamed_01.WAV").is_file()
    assert not (cp_dir / "photo_01.WAV").is_file()

    # Batch rename also carries paired .WAV
    b_res = fileops.batch_rename_files([renamed], "trip_{seq:3}", start_seq=1)
    assert len(b_res) == 1
    assert (cp_dir / "trip_001.WAV").is_file()
    assert not (cp_dir / "renamed_01.WAV").is_file()

    # Move moves paired .WAV and .xmp
    moved = fileops.move_files([b_res[0][1]], str(mv_dir))
    assert len(moved) == 1
    assert (mv_dir / "trip_001.jpg").is_file()
    assert (mv_dir / "trip_001.WAV").is_file()
    assert not (cp_dir / "trip_001.WAV").is_file()


def test_cli_positional_file_and_folder_resolution(tmp_path):
    from darkframe.ui.main_window import _resolve_cli_target

    img_p = _save_jpeg(tmp_path / "open_me.jpg")
    ss_dir = tmp_path / "shots"
    ss_dir.mkdir()

    # Explicit --folder flag (must ignore --screenshot path)
    f, t = _resolve_cli_target(["Darkframe.exe", "--folder", str(tmp_path), "--screenshot", str(ss_dir)])
    assert os.path.normcase(f) == os.path.normcase(str(tmp_path))
    assert t is None

    # Positional folder path
    f2, t2 = _resolve_cli_target(["Darkframe.exe", str(tmp_path)])
    assert os.path.normcase(f2) == os.path.normcase(str(tmp_path))
    assert t2 is None

    # Positional image file ("Open With")
    f3, t3 = _resolve_cli_target(["Darkframe.exe", img_p])
    assert os.path.normcase(f3) == os.path.normcase(str(tmp_path))
    assert os.path.normcase(t3) == os.path.normcase(os.path.abspath(img_p))


def test_thumb_model_incremental_append_and_light_theme_refresh(tmp_path):
    from PySide6.QtWidgets import QApplication
    from darkframe.ui import theme as TH
    from darkframe.ui.thumb_view import ThumbListModel

    app = QApplication.instance() or QApplication([])
    m = ThumbListModel()
    try:
        resets = []
        inserts = []
        m.modelReset.connect(lambda: resets.append(1))
        m.rowsInserted.connect(lambda _p, first, last: inserts.append((first, last)))

        r1 = [FileRecord(path=str(tmp_path / f"img_{i:02d}.jpg"), folder=str(tmp_path),
                         name=f"img_{i:02d}.jpg", ext="jpg") for i in range(4)]
        r2 = [FileRecord(path=str(tmp_path / f"img_{i:02d}.jpg"), folder=str(tmp_path),
                         name=f"img_{i:02d}.jpg", ext="jpg") for i in range(4, 8)]

        assert m.append_records(r1) is False
        assert m.append_records(r2) is False
        assert len(resets) == 0
        assert inserts == [(0, 3), (4, 7)]
        assert m.rowCount() == 8

        # Theme switch refreshes placeholder brightness cleanly
        TH.apply_studio_theme(app, force=True, theme_id="studio_dark")
        m.refresh_theme()
        dark_luma = m._placeholder.toImage().pixelColor(10, 10).lightness()
        TH.apply_studio_theme(app, force=True, theme_id="light_studio")
        m.refresh_theme()
        light_luma = m._placeholder.toImage().pixelColor(10, 10).lightness()
        assert light_luma > dark_luma + 80
    finally:
        TH.apply_studio_theme(app, force=True, theme_id=TH.DEFAULT_THEME_ID)
        m.shutdown(wait=True)


def test_merge_refuses_to_overwrite_source(tmp_path):
    from darkframe.engine import merge
    a = tmp_path / "a.nef"
    b = tmp_path / "b.nef"
    a.write_bytes(b"source-a")
    b.write_bytes(b"source-b")
    with pytest.raises(merge.MergeError, match="Refusing"):
        merge.merge_stack([str(a), str(b)], str(a))
    with pytest.raises(merge.MergeError, match="Refusing"):
        merge.merge_stack([str(a), str(b)], str(b))
    assert a.read_bytes() == b"source-a" and b.read_bytes() == b"source-b"


def test_he_cache_prune_respects_in_use_pins(tmp_path):
    from darkframe.engine import rawio
    cache = tmp_path / "he_cache"
    cache.mkdir()
    files = []
    import time
    for i in range(4):
        p = cache / f"f{i}.dng"
        p.write_bytes(b"x" * 5000)
        os.utime(p, (time.time() - i * 10, time.time() - i * 10))
        files.append(p)
    keep = files[0]
    pinned = files[-1]
    rawio._HE_INUSE.add(os.path.abspath(str(pinned)))
    try:
        rawio._prune_he_cache(str(cache), keep=str(keep), max_files=1, max_bytes=10**9)
        assert pinned.exists(), "pinned cache DNG was deleted while a decoder may open it"
        assert keep.exists()
        assert not files[1].exists()
    finally:
        rawio._release_he_pin(str(pinned))
    rawio._prune_he_cache(str(cache), keep=str(keep), max_files=1, max_bytes=10**9)
    assert not pinned.exists()


def test_auto_edit_bright_neutral_scenes_are_not_documents():
    import cv2
    from darkframe.engine import auto_edit as AE
    rng = np.random.default_rng(0)
    h, w = 240, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    snow = 0.80 + 0.07 * np.sin(xx / 60.0) + 0.05 * np.cos(yy / 30.0)
    sky = 0.68 + 0.02 * np.sin(xx / 100.0)
    lum = np.where(yy < 75, sky, snow)
    img = np.stack([lum * 0.99, lum, lum * 1.01], -1).astype(np.float32)
    img += rng.normal(0, 0.008, img.shape).astype(np.float32)
    snow_img = cv2.GaussianBlur(np.clip(img, 0, 1), (0, 0), 1.0).astype(np.float32)
    assert AE.analyze_image(snow_img).detected_scene != "card_document"

    studio = np.full((h, w, 3), 0.88, dtype=np.float32)
    studio[int(h * 0.25):int(h * 0.85), int(w * 0.40):int(w * 0.60)] = [0.35, 0.37, 0.36]
    studio = cv2.GaussianBlur(studio, (0, 0), 0.8)
    assert AE.analyze_image(studio).detected_scene != "card_document"

    portrait = np.full((h, w, 3), 0.90, dtype=np.float32)
    cv2.ellipse(portrait, (180, 110), (52, 70), 0, 0, 360, (0.80, 0.62, 0.50), -1)
    cv2.rectangle(portrait, (150, 175), (210, 240), (0.55, 0.45, 0.40), -1)
    portrait = cv2.GaussianBlur(portrait, (0, 0), 1.5)
    assert AE.analyze_image(portrait).detected_scene == "portrait"


def test_streaming_multi_frame_merge_modes(tmp_path):
    import tifffile
    from darkframe.engine import merge

    srcs = []
    for i, val in enumerate((95, 130, 175)):
        arr = np.full((120, 160, 3), val, dtype=np.uint8)
        cv2.rectangle(arr, (40, 30), (120, 90), (min(255, val + 50), max(0, val - 30), 200), -1)
        p = tmp_path / f"frame_{i}.jpg"
        Image.fromarray(arr, "RGB").save(p, format="JPEG", quality=95)
        srcs.append(str(p))

    out_nr = merge.merge_stack(srcs, str(tmp_path / "nr.tif"), mode="noise_reduction", align=True)
    im_nr = tifffile.imread(out_nr)
    assert im_nr.dtype == np.uint16 and im_nr.shape == (120, 160, 3)

    out_sr = merge.merge_stack(srcs, str(tmp_path / "sr.tif"), mode="super_res", align=True)
    im_sr = tifffile.imread(out_sr)
    assert im_sr.dtype == np.uint16 and im_sr.shape == (240, 320, 3)

    out_hdr = merge.merge_stack(srcs, str(tmp_path / "hdr.tif"), mode="hdr", align=True)
    im_hdr = tifffile.imread(out_hdr)
    assert im_hdr.dtype == np.uint16 and im_hdr.shape == (120, 160, 3)


def test_modular_browser_qa_and_compare_zero_ui_exif(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from darkframe.ui import browser_panel, main_window, qa_runner

    assert main_window.BrowserPanel is browser_panel.BrowserPanel
    assert main_window._run_screenshot_sequence is qa_runner.run_screenshot_sequence

    _ = QApplication.instance() or QApplication([])
    p1 = _save_jpeg(tmp_path / "cmp1.jpg", w=120, h=80)
    p2 = _save_jpeg(tmp_path / "cmp2.jpg", w=120, h=80)

    win = main_window.MainWindow(open_last=False, restore_workspace=False)
    try:
        win.open_folder(str(tmp_path))
        # Fail loudly if UI thread tries synchronous read_metadata() in Compare callbacks
        def _forbid_sync_exif(_path):
            raise AssertionError("Synchronous read_metadata() called on UI thread!")

        monkeypatch.setattr(main_window, "read_metadata", _forbid_sync_exif)
        rgb = np.full((80, 120, 3), 0.5, dtype=np.float32)
        meta = {"camera": "Darkframe TestCam", "iso": 400, "shutter": "1/250s",
                "aperture": 4.0, "width": 120, "height": 80}
        win._compare_serial += 1
        win._on_compare_rendered(f"{win._compare_serial}|0|{p1}", (rgb, meta), "")
        win._on_compare_active_changed(p1)
        assert "Darkframe TestCam" in win.info_label.text()
        assert "ISO 400" in win.shooting_strip.text()
        # Even for unrendered pane, fallback uses cached FileRecord metadata without read_metadata()
        win._on_compare_active_changed(p2)
        assert "cmp2.jpg" in win.info_label.text()
    finally:
        win.close()


# ---------------------------------------------------------------------------
# 14. Second-Pass Audit Fixes: Auto-Edit Flips, Catalog Album Sync, Skip
#     Tracking, GPS Validation, Print Worker, Full-Res Cache Cap, Light
#     Theme Cold-Start, and Native AVIF Support
# ---------------------------------------------------------------------------

def test_auto_edit_preserves_flips_and_include_no_data():
    base = A.default_adjustments()
    base["geometry"]["rotation"] = 90
    base["geometry"]["flip_h"] = True
    base["geometry"]["flip_v"] = True
    base["geometry"]["include_no_data"] = True
    rgb = np.full((120, 160, 3), 0.35, dtype=np.float32)
    prop = AE.propose_edits(rgb, mode="general", strength=80.0, base_adj=base)
    g = prop.adjustments["geometry"]
    assert g["rotation"] == 90
    assert g["flip_h"] is True
    assert g["flip_v"] is True
    assert g["include_no_data"] is True


def test_catalog_rename_remove_album_sync_and_cross_thread_close(tmp_path):
    import threading

    db = str(tmp_path / "sync.db")
    cat = Catalog(db)
    p1 = str(tmp_path / "a.jpg")
    p2 = str(tmp_path / "b.jpg")
    p1_new = str(tmp_path / "sub" / "a_moved.jpg")
    cat.upsert_files_batch([
        FileRecord(path=p1, folder=str(tmp_path), name="a.jpg", ext="jpg", rating=5),
        FileRecord(path=p2, folder=str(tmp_path), name="b.jpg", ext="jpg", rating=3),
    ])
    aid = cat.create_album("Favorites")
    cat.add_to_album(aid, [p1, p2])

    # Swap + move rename updates both files & album_files atomically
    cat.rename_paths({p1: p1_new})
    assert cat.get(p1) is None
    rec_new = cat.get(p1_new)
    assert rec_new is not None and rec_new.name == "a_moved.jpg" and rec_new.rating == 5
    assert set(cat.album_paths(aid)) == {p1_new, p2}

    # Overlapping swap rename (p1_new <-> p2) works cleanly via two-phase staging
    cat.rename_paths({p1_new: p2, p2: p1_new})
    assert cat.get(p2).rating == 5
    assert cat.get(p1_new).rating == 3
    assert set(cat.album_paths(aid)) == {p1_new, p2}

    # Removing deleted path purges album_files so album count stays accurate
    cat.remove_paths([p2])
    assert cat.get(p2) is None
    assert cat.album_paths(aid) == [p1_new]
    assert cat.list_albums()[0]["count"] == 1

    # Open a connection on a worker thread and ensure close() on main thread closes cleanly
    t = threading.Thread(target=lambda: cat.get(p1_new))
    t.start()
    t.join()
    assert len(cat._conns) >= 2
    cat.close()
    assert len(cat._conns) == 0


def test_batch_export_skip_tracking(tmp_path):
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.workers import BatchExportWorker

    _ = QApplication.instance() or QApplication([])
    src1 = _save_jpeg(tmp_path / "s1.jpg", w=120, h=90)
    src2 = _save_jpeg(tmp_path / "s2.jpg", w=120, h=90)
    existing = _save_jpeg(tmp_path / "out_exists.jpg", w=60, h=40)
    fresh = str(tmp_path / "out_fresh.jpg")
    jobs = [
        {"path": src1, "dest": existing, "adj": A.default_adjustments(), "fmt": "jpeg",
         "quality": 85, "bit_depth": 8, "resize": None, "apply": True, "conflict": "skip"},
        {"path": src2, "dest": fresh, "adj": A.default_adjustments(), "fmt": "jpeg",
         "quality": 85, "bit_depth": 8, "resize": None, "apply": True, "conflict": "skip"},
    ]
    w = BatchExportWorker(jobs, max_workers=2)
    assert w.total_requested == 2
    assert w.skipped_count == 1
    assert len(w.jobs) == 1
    done = {}
    w.doneOk.connect(lambda ok, errs: done.update(ok=ok, errs=errs))
    w.run()
    assert done["ok"] == 1 and not done["errs"]
    assert os.path.isfile(fresh)


def test_gps_validation_and_compare_voice_memo(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from darkframe.ui import main_window

    _ = QApplication.instance() or QApplication([])
    p1 = _save_jpeg(tmp_path / "img1.jpg", w=120, h=90)
    p2 = _save_jpeg(tmp_path / "img2.jpg", w=120, h=90)
    (tmp_path / "img2.WAV").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: warnings.append(a))

    win = main_window.MainWindow(open_last=False, restore_workspace=False)
    try:
        win.open_folder(str(tmp_path))
        win._select_path(p1)
        # Out-of-range latitude must be rejected with warning
        win.gps_lat_edit.setText("123.45")
        win.gps_lon_edit.setText("10.0")
        win._save_gps()
        assert len(warnings) == 1
        assert win._current_gps is None

        # Compare mode voice memo tracks active pane (p2 has WAV, p1 does not)
        win.stack.setCurrentIndex(2)
        win._compare_active_path = p2
        win._update_actions()
        assert win.act_voice_memo.isEnabled() is True
        win._compare_active_path = p1
        win._update_actions()
        assert win.act_voice_memo.isEnabled() is False
    finally:
        win.close()


def test_preview_service_caps_full_res_before_cache_and_light_cold_start(tmp_path):
    from PySide6.QtWidgets import QApplication
    from darkframe.engine.service import PreviewService
    from darkframe.ui import theme as TH
    from darkframe.ui.widgets import CollapsibleSection

    app = QApplication.instance() or QApplication([])
    p = _save_jpeg(tmp_path / "full_before.jpg", w=160, h=120)
    svc = PreviewService(max_side=1600)
    try:
        for deg in (0, 90, 180):
            adj = A.default_adjustments()
            adj["geometry"]["rotation"] = deg
            svc._work(svc._gen, svc._cache_epoch, None, p, adj, want_before=True)
        full_keys = [k for k in svc._before_cache if isinstance(k, tuple) and len(k) >= 2 and k[1] is None]
        assert len(full_keys) <= 1
        svc.evict_full_res()
        assert len([k for k in svc._before_cache if isinstance(k, tuple) and len(k) >= 2 and k[1] is None]) == 0
    finally:
        svc.shutdown(wait=True)

    # Light Studio cold startup: CollapsibleSection icons & chevrons must use dark theme text immediately
    TH.apply_studio_theme(app, force=True, theme_id="light_studio")
    try:
        sec = CollapsibleSection("Exposure", icon_name="sec_exposure", expanded=False)
        assert sec._icon_widget._color.lightness() < 120
        assert sec.arrow._color.lightness() < 140
    finally:
        TH.apply_studio_theme(app, force=True, theme_id=TH.DEFAULT_THEME_ID)


def test_default_view_uses_original_file_preview_without_auto_edits(tmp_path):
    import pytest
    from darkframe.engine.service import PreviewService
    from darkframe.engine import rawio

    nef = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "qa", "sample_images", "DSC_3497.NEF")
    if not os.path.exists(nef):
        pytest.skip("sample NEF not present")

    adj0 = A.default_adjustments()
    assert A.is_default(adj0)
    assert A.modified_sections(adj0) == []

    orig = rawio.load_embedded_preview(nef, max_side=360)
    assert orig is not None
    assert orig.meta.get("original_preview") is True
    assert orig.rgb.dtype == np.float32 and orig.rgb.min() >= 0.0 and orig.rgb.max() <= 1.0

    svc = PreviewService(max_side=360)
    got: dict = {}
    svc.developed.connect(lambda p, g, rgb, bef, meta: got.update(rgb=rgb, bef=bef, meta=dict(meta)))
    try:
        svc._gen = 1
        svc._work(1, svc._cache_epoch, 360, nef, adj0, False)
        assert got["meta"].get("original_preview") is True
        assert got["meta"].get("is_scaled_preview") is True
        assert got["meta"].get("is_full_res") is False
        assert got["rgb"].shape == orig.rgb.shape
        assert float(np.abs(got["rgb"] - orig.rgb).mean()) < 1e-4

        # Any real adjustment switches to the develop pipeline.
        adj1 = A.default_adjustments()
        adj1["exposure"]["ev"] = 0.5
        got.clear()
        svc._gen += 1
        svc._work(svc._gen, svc._cache_epoch, 360, nef, adj1, False)
        assert "original_preview" not in got["meta"]
        assert not np.allclose(got["rgb"], orig.rgb, atol=1e-4)
    finally:
        svc.shutdown(wait=True)


def test_print_render_worker_and_elided_caption(tmp_path):
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication
    from darkframe.ui import printing
    from darkframe.ui.workers import PrintRenderWorker

    _ = QApplication.instance() or QApplication([])
    p1 = _save_jpeg(tmp_path / "very_long_sample_filename_for_contact_sheet_cell_0001.jpg", w=160, h=120)
    w = PrintRenderWorker([{"path": p1, "label": os.path.basename(p1), "adj": A.default_adjustments(),
                            "resize": {"mode": "long_edge", "value": 100}}])
    out = {}
    w.ready.connect(lambda items, err: out.update(items=items, err=err))
    w.run()
    assert not out["err"] and len(out["items"]) == 1
    assert out["items"][0][1].shape == (75, 100, 3)

    canvas = QImage(300, 400, QImage.Format_RGB888)
    canvas.fill(0xFFFFFF)
    assert printing.print_contact_sheet(canvas, out["items"], cols=2, rows=2, margin_mm=5.0, show_captions=True)


def test_native_avif_support_and_filter(tmp_path):
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.thumb_view import ThumbListModel

    assert ".avif" in rawio.IMAGE_EXTS
    assert SC._MIME_BY_EXT.get(".avif") == "image/avif"
    avif_path = tmp_path / "sample.avif"
    arr = np.full((64, 96, 3), (180, 90, 60), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(avif_path, format="AVIF")
    img = rawio.load_image(str(avif_path))
    assert img.full_size == (96, 64) and img.rgb.shape == (64, 96, 3)

    _ = QApplication.instance() or QApplication([])
    m = ThumbListModel()
    try:
        m.set_records([
            FileRecord(path=str(avif_path), folder=str(tmp_path), name="sample.avif", ext="avif"),
            FileRecord(path=str(tmp_path / "other.jpg"), folder=str(tmp_path), name="other.jpg", ext="jpg"),
        ])
        m.set_filter(type="avif")
        assert m.rowCount() == 1 and m.record(0).ext == "avif"
        m.set_filter(type="image")
        assert m.rowCount() == 2
    finally:
        m.shutdown(wait=True)


# ---------------------------------------------------------------------------
# R&D pass: highlight roll-off, luma sharpening, denoiser tuning
# ---------------------------------------------------------------------------

def test_camera_look_shoulder_rolls_off_highlights_and_exposes_headroom(monkeypatch):
    vals = np.array([0.1, 0.2, 0.35, 0.5, 0.65, 0.85, 1.0, 1.4, 2.2], dtype=np.float32)
    img = np.repeat(vals[None, :, None], 3, axis=2).repeat(4, axis=0)
    monkeypatch.setattr(ops, "CAMERA_LOOK_SHOULDER", 1.0)
    raw_out = ops.camera_look_tone(img)          # tone curve only, no shoulder
    monkeypatch.setattr(ops, "CAMERA_LOOK_SHOULDER", 0.85)
    out, headroom = ops.camera_look_tone(img, return_headroom=True)
    assert out.shape == img.shape and np.isfinite(out).all()
    assert float(out.max()) <= 1.0 and float(out.min()) >= 0.0
    assert float(raw_out.max()) > 1.0            # pre-shoulder extended highlights
    # below the knee (pre-shoulder luma < 0.85) the shoulder is a no-op
    below = raw_out[:, :, 0] < 0.85 - 1e-3
    assert below.any() and np.allclose(out[:, :, 0][below], raw_out[:, :, 0][below], atol=2e-4)
    # above the knee output is compressed below pre-shoulder level and monotonic
    assert np.all(out[0, :, 0] <= raw_out[0, :, 0] + 1e-4)
    row = out[0, :, 0]
    assert np.all(np.diff(row) >= -2e-4)
    assert float(row[-1]) < 0.999 and float(row[-1]) > float(row[5])
    # pre-shoulder excess above 1.0 is available for downstream recovery
    assert headroom is not None and float(headroom.max()) > 0.05
    # no headroom for a low-key image
    low = np.full((8, 8, 3), 0.3, dtype=np.float32)
    out_low, hr_low = ops.camera_look_tone(low, return_headroom=True)
    assert hr_low is None and np.allclose(out_low, ops.camera_look_tone(low), atol=1e-6)


def test_luma_usm_sharpens_luminance_without_colour_fringes():
    h, w = 96, 128
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :w // 2] = (0.25, 0.45, 0.70)
    img[:, w // 2:] = (0.75, 0.50, 0.20)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    sharp = ops.luma_usm(img, 0.8, 1.0, 0.0)
    assert sharp.shape == img.shape and float(sharp.min()) >= 0.0 and float(sharp.max()) <= 1.0
    l0, l1 = img @ ops.LUMA, sharp @ ops.LUMA
    g0 = np.abs(np.diff(l0, axis=1)).max()
    g1 = np.abs(np.diff(l1, axis=1)).max()
    assert g1 > g0 * 1.05  # luma edge steepened
    chroma0 = img - l0[..., None]
    chroma1 = sharp - l1[..., None]
    assert float(np.abs(chroma1 - chroma0).mean()) < 0.01  # hue preserved
    # channel weights: cyan applies to G+B pair without touching R
    out = ops.apply_sharpness(img, {"mode": "unsharp", "amount": 60, "radius": 1.0,
                                    "threshold": 0.0, "channels": {"cyan": 100.0}}, {"radius_scale": 1.0})
    assert np.allclose(out[..., 0], img[..., 0], atol=1e-6)
    assert not np.allclose(out[..., 1], img[..., 1], atol=1e-6)


def test_noise_reduction_methods_reduce_luma_noise_and_keep_range():
    rng = np.random.default_rng(11)
    base = np.full((96, 128, 3), (0.28, 0.32, 0.36), dtype=np.float32)
    base[32:64, 40:88] = (0.82, 0.82, 0.82)
    noisy = np.clip(base + rng.normal(0, 0.05, base.shape).astype(np.float32), 0, 1)
    ctx = {"radius_scale": 1.0}
    flat = (slice(4, 24), slice(4, 40))
    l_noisy = noisy @ ops.LUMA
    noise_before = float(l_noisy[flat].std())
    for method in ("faster", "better", "camera_compatible", "better2013"):
        out = ops.apply_noise_reduction(noisy, {"luminance": 60, "color": 0, "method": method}, ctx)
        assert out.shape == noisy.shape and out.dtype == np.float32
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
        l_out = out @ ops.LUMA
        assert float(l_out[flat].std()) < noise_before * 0.88, method
        # edge retained (not a flat blur): white box vs dark background
        assert float(l_out[44:52, 56:72].mean() - l_out[44:52, 4:24].mean()) > 0.4, method


def test_raw_demosaic_export_option(monkeypatch, tmp_path):
    """DCB and friends are selectable for export and actually change the decode."""
    import rawpy
    from darkframe.engine import export as exporter
    from darkframe.ui import workers as W

    keys = [k for k, _ in rawio.RAW_DEMOSAIC_CHOICES]
    assert keys[0] == "default" and "dcb" in keys and "ahd" in keys and "ppg" in keys
    assert rawio.resolve_demosaic("default") is None
    assert rawio.resolve_demosaic("bogus") is None
    assert rawio.resolve_demosaic("DCB") is rawpy.DemosaicAlgorithm.DCB
    assert rawio.resolve_demosaic("ahd") is rawpy.DemosaicAlgorithm.AHD

    # Worker plumbing: job dict carries the chosen demosaic to export_image
    seen = {}

    def fake_export(*args, **kwargs):
        seen.update(kwargs)
        return args[1]

    monkeypatch.setattr(W.exporter, "export_image", fake_export)
    ok, err = W._run_export_job({
        "path": "x.raw", "dest": str(tmp_path / "y.jpg"), "adj": A.default_adjustments(),
        "fmt": "jpeg", "quality": 85, "bit_depth": 8, "resize": None, "apply": True,
        "demosaic": "dcb",
    })
    assert ok and not err and seen.get("demosaic") == "dcb"
    monkeypatch.undo()  # restore the real export_image before the integration check

    # Integration: explicit DCB decode forces a real full demosaic (not the
    # half-size preview path) and differs from the default decode.
    nef = os.path.join(os.path.dirname(__file__), "..", "qa", "sample_images", "DSC_3497.NEF")
    if os.path.exists(nef):
        fast = rawio.load_image(nef, max_side=240)
        dcb = rawio.load_image(nef, max_side=240, demosaic="dcb")
        assert dcb.rgb.shape == fast.rgb.shape and dcb.full_size == (6016, 4016)
        assert float(np.abs(dcb.rgb - fast.rgb).mean()) > 1e-5
        out = exporter.export_image(nef, str(tmp_path / "dcb_small.jpg"),
                                    adj=A.default_adjustments(), fmt="jpeg",
                                    resize={"mode": "long_edge", "value": 240},
                                    demosaic="dcb")
        assert os.path.exists(out) and os.path.getsize(out) > 1000


def test_batch_export_worker_memory_guard():
    from darkframe.ui.workers import _auto_export_workers
    # healthy machine: uses core-based default, capped at 4
    assert _auto_export_workers(10, cores=16, avail_commit_bytes=32 * 1024 ** 3) == 4
    assert _auto_export_workers(10, cores=4, avail_commit_bytes=32 * 1024 ** 3) == 2
    # low commit charge: reduce workers so 24 MP exports cannot OOM
    assert _auto_export_workers(10, cores=16, avail_commit_bytes=2 * 1024 ** 3) == 1
    assert _auto_export_workers(10, cores=16, avail_commit_bytes=4 * 1024 ** 3) == 1
    assert _auto_export_workers(10, cores=16, avail_commit_bytes=6 * 1024 ** 3) == 3
    # fewer jobs than workers never exceeds job count
    assert _auto_export_workers(1, cores=16, avail_commit_bytes=32 * 1024 ** 3) == 1


def test_preview_service_fullres_memory_guard():
    from darkframe.engine.service import can_retain_fullres
    assert can_retain_fullres(3_000_000_000) is True
    assert can_retain_fullres(2_200_000_000) is True
    assert can_retain_fullres(2_199_999_999) is False
    assert can_retain_fullres(512 * 1024 ** 2) is False


def test_normalize_malformed_adjustments_is_crash_safe():
    """Hostile/hand-edited trees (wrong types, nulls, garbage curves) normalize to safe defaults."""
    bad = {
        "version": 1,
        "enabled": ["exposure"],              # wrong type -> default dict
        "exposure": {"ev": None, "junk": 1},   # null scalar -> default 0.0
        "white_balance": "camera",            # wrong type -> default dict
        "picture_control": {"grading": None, "blender": {"reds": "x"}},
        "levels_curves": {"rgb": [[0, 0], [255, "a"]], "in_black": "x"},
        "lch": {"lightness": [1, 2], "master": [[0.5, "nan"]]},  # wrong types
        "geometry": {"crop": "nope", "custom_aspect": [0, -2]},
        "retouch": {"spots": [{"x": "a"}, {"x": 0.2, "y": 0.3, "r": 0.01}],
                    "control_points": [None, {"x": 0.1, "y": 0.2}]},
        "portrait": {"red_eye": {"auto": True, "regions": ["bad", {"x": 1, "y": 1}]}},
    }
    n = A.normalize(bad)
    assert isinstance(n["enabled"], dict) and n["enabled"]["exposure"] is True
    assert n["exposure"]["ev"] == 0.0
    assert isinstance(n["white_balance"], dict)
    assert isinstance(n["picture_control"]["grading"], dict)
    assert n["levels_curves"]["rgb"] == [[0, 0], [255, 255]]
    assert n["lch"]["master"] == [] and n["lch"]["lightness"] == {}
    assert n["geometry"]["crop"] is None and n["geometry"]["custom_aspect"] == [3.0, 2.0]
    # NaN / inf / zero-size crops must be rejected (they crashed geometry with
    # ValueError/OverflowError); inf aspect is rejected too.
    for bad_crop in ([float("nan"), 0.1, 0.8, 0.8], [0.1, 0.1, float("inf"), 0.8],
                     [0.1, 0.1, 0.0, 0.8], [0.1, 0.1, 0.8, float("-inf")]):
        a = A.default_adjustments()
        a["geometry"]["crop"] = bad_crop
        a["geometry"]["custom_aspect"] = [float("inf"), 2.0]
        n2 = A.normalize(a)
        assert n2["geometry"]["crop"] is None
        assert n2["geometry"]["custom_aspect"] == [3.0, 2.0]
    # Infinite spot/control-point coordinates also used to reach int() in ops.
    a = A.default_adjustments()
    a["retouch"]["spots"] = [{"x": float("inf"), "y": 0.5, "r": 0.02},
                             {"x": 0.4, "y": 0.4, "r": 0.02}]
    a["retouch"]["control_points"] = [
        {"x": float("inf"), "y": 0.5, "r": 0.1},
        {"x": 0.3, "y": float("nan"), "r": 0.1},
        {"x": 0.5, "y": 0.5, "r": float("inf")},
        {"x": 0.2, "y": 0.3, "r": 0.1},
    ]
    n3 = A.normalize(a)
    assert len(n3["retouch"]["spots"]) == 1
    assert len(n3["retouch"]["control_points"]) == 1
    a = A.default_adjustments()
    a["portrait"]["red_eye"]["regions"] = [{"x": float("nan"), "y": 0.5, "r": 0.02},
                                           {"x": 0.5, "y": float("inf"), "r": 0.02},
                                           {"x": 0.5, "y": 0.5, "r": 0.02}]
    assert len(A.normalize(a)["portrait"]["red_eye"]["regions"]) == 1
    assert len(n["retouch"]["spots"]) == 1 and n["retouch"]["spots"][0]["r"] == 0.01
    assert len(n["retouch"]["control_points"]) == 1
    assert len(n["portrait"]["red_eye"]["regions"]) == 1
    # The cleaned tree must develop without raising
    im = _synthetic_img()
    out = pipeline.develop(im, n)
    assert out.shape[:2] == (128, 192) and np.isfinite(out).all()


def test_legacy_red_eye_merges_with_portrait_block():
    leg = {"version": 1, "retouch": {"red_eye": {"auto": True, "regions": []},
                                     "spots": [{"x": 0.4, "y": 0.4, "r": 0.02}]},
           "portrait": {"skin_softening": "weak"}}
    n = A.normalize(leg)
    assert n["version"] == 2
    assert "red_eye" not in n["retouch"]
    assert n["portrait"]["red_eye"]["auto"] is True
    assert n["portrait"]["skin_softening"] == "weak"
    assert len(n["retouch"]["spots"]) == 1


def test_sidecar_xml_entities_roundtrip_without_double_unescape(tmp_path):
    img = tmp_path / "entity_test.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")
    iptc = SC.empty_iptc()
    iptc["title"] = "Rock & Roll <Live> \"2024\""
    iptc["keywords"] = ["a&b", "<tag>"]
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.42
    SC.write_sidecar(str(img), adj, iptc=iptc)
    side = SC.read_sidecar(str(img))
    assert side is not None
    assert side["iptc"]["title"] == "Rock & Roll <Live> \"2024\""
    assert side["iptc"]["keywords"] == ["a&b", "<tag>"]
    assert abs(side["adjustments"]["exposure"]["ev"] - 0.42) < 1e-9


def test_camera_look_tone_headroom_zero_for_midtones_sharing_block():
    y = np.linspace(0.02, 1.35, 32 * 32, dtype=np.float32).reshape(32, 32)
    x = np.repeat(y[..., None], 3, axis=2)
    out, hr = ops.camera_look_tone(x, return_headroom=True)
    assert hr is not None
    assert float(hr[y <= 1.0].max()) == 0.0      # no fabricated headroom below clip
    assert float(hr[y > 1.0].max()) > 0.0
    assert out.shape == x.shape and np.isfinite(out).all()


def test_output_size_matches_actual_crop_rounding():
    adj = A.default_adjustments()
    adj["geometry"]["rotation"] = 90
    adj["geometry"]["crop"] = [0.1, 0.2, 0.5, 0.4]
    w, h = pipeline.output_size(adj, 101, 67)
    im = rawio.ImageData(rgb=np.zeros((67, 101, 3), np.float32), is_raw=False,
                         source_size=(101, 67), full_size=(101, 67), scaled=False)
    out = pipeline.develop(im, adj)
    assert (w, h) == (out.shape[1], out.shape[0])


def test_export_never_overwrites_source_and_leaves_no_temp(tmp_path):
    from darkframe.engine import export as exporter
    src = tmp_path / "photo.jpg"
    Image.new("RGB", (32, 24), (120, 90, 60)).save(src)
    before = src.read_bytes()
    with pytest.raises(exporter.ExportError):
        exporter.export_image(str(src), str(src), adj=A.default_adjustments(), fmt="jpeg")
    assert src.read_bytes() == before
    dest = tmp_path / "out.jpg"
    written = exporter.export_image(str(src), str(dest), adj=A.default_adjustments(), fmt="jpeg")
    assert written == str(dest) and dest.exists()
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
    # conflict=skip reports None rather than pretending a file was written
    assert exporter.export_image(str(src), str(dest), adj=A.default_adjustments(),
                                 fmt="jpeg", conflict="skip") is None


def test_export_forwards_all_demosaic_and_output_sharpen_modes(tmp_path, monkeypatch):
    """ExportDialog offers DHT/PPG/AAHD/VNG/Linear demosaic and Screen/Print
    sharpening; export_image must not silently reset them to default/none."""
    from darkframe.engine import export as exporter
    from darkframe.engine.rawio import RAW_DEMOSAIC_CHOICES

    src = tmp_path / "src.jpg"
    src.write_bytes(b"\xff\xd8\xff\xd9")
    seen = []

    def fake_reserved(image_path, dest_path, **kw):
        seen.append(kw)
        with open(dest_path, "wb") as fh:
            fh.write(b"x")
        return dest_path

    monkeypatch.setattr(exporter, "_export_image_reserved", fake_reserved)
    for i, (key, _label) in enumerate(RAW_DEMOSAIC_CHOICES):
        out = tmp_path / f"d{i}.jpg"
        exporter.export_image(str(src), str(out), adj=None, fmt="jpeg", demosaic=key)
        assert seen[-1]["demosaic"] == key
    for i, mode in enumerate(("none", "screen", "print")):
        out = tmp_path / f"s{i}.jpg"
        exporter.export_image(str(src), str(out), adj=None, fmt="jpeg", output_sharpen=mode)
        assert seen[-1]["output_sharpen"] == mode
    # Legacy aliases still work; junk falls back safely.
    out = tmp_path / "alias.jpg"
    exporter.export_image(str(src), str(out), adj=None, fmt="jpeg",
                          demosaic="lin", output_sharpen="high")
    assert seen[-1]["demosaic"] == "linear" and seen[-1]["output_sharpen"] == "print"
    exporter.export_image(str(src), str(out), adj=None, fmt="jpeg",
                          demosaic="bogus", output_sharpen="bogus")
    assert seen[-1]["demosaic"] == "default" and seen[-1]["output_sharpen"] == "none"


def test_export_suffix_and_template_do_not_double_extension():
    from darkframe.ui.dialogs import ExportDialog  # class-level helper only needs values
    values = {"format": "jpeg", "suffix": ".jpg", "template": "", "subfolder": "none",
              "dest_dir": str(os.path.abspath("."))}
    path = ExportDialog.dest_for(None, "C:/photos/IMG_1.NEF", values)
    assert path.lower().endswith("img_1.jpg") and not path.lower().endswith(".jpg.jpg")


# ---------------------------------------------------------------------------
# Multi-vendor GPU backend (PyTorch: ROCm/HIP, Intel XPU, DirectML, MPS)
# ---------------------------------------------------------------------------
def test_torch_device_selection_rocm_xpu_directml_and_mps(monkeypatch):
    """Vendor device selection logic works without vendor hardware installed."""
    from darkframe.engine import gpu

    class _Cuda:
        def __init__(self, avail=False, name="NVIDIA RTX"):
            self._avail, self._name = avail, name
        def is_available(self):
            return self._avail
        def get_device_name(self, i=0):
            return self._name

    class _Xpu:
        def __init__(self, avail=False, name="Intel Arc A770"):
            self._avail, self._name = avail, name
        def is_available(self):
            return self._avail
        def get_device_name(self, i=0):
            return self._name

    class _Mps:
        def __init__(self, avail=False):
            self._avail = avail
        def is_available(self):
            return self._avail

    class _Backends:
        def __init__(self, mps=False):
            self.mps = _Mps(mps)

    class _Ver:
        hip = None

    class _FT:
        def __init__(self, cuda=False, xpu=False, mps=False, name="GPU", hip=None):
            self.cuda = _Cuda(cuda, name)
            self.xpu = _Xpu(xpu, name if xpu else "Intel Arc A770")
            self.backends = _Backends(mps)
            self.version = _Ver()
            self.version.hip = hip
        def device(self, spec):
            return str(spec)

    monkeypatch.delenv("DARKFRAME_TORCH_DEVICE", raising=False)
    monkeypatch.setattr(gpu, "_dml_module", lambda: None)

    # AMD ROCm/HIP reports through torch.cuda with torch.version.hip set
    dev, name, label = gpu._torch_pick_device(_FT(cuda=True, name="AMD Radeon RX 7900 XTX", hip="6.2"))
    assert str(dev) == "cuda:0" and label == "PyTorch ROCm (HIP)" and "ROCm/HIP" in name

    # Intel XPU
    dev, name, label = gpu._torch_pick_device(_FT(xpu=True, name="Intel(R) Arc(TM) A770 Graphics"))
    assert str(dev) == "xpu:0" and label == "PyTorch XPU" and "Arc" in name

    # DirectML fallback (AMD/Intel Windows) when no native runtime is present
    class _Dml:
        def device(self):
            return "privateuseone:0"
        def device_name(self, i=0):
            return "AMD Radeon RX 7600"
    monkeypatch.setattr(gpu, "_dml_module", lambda: _Dml())
    dev, name, label = gpu._torch_pick_device(_FT())
    assert str(dev) == "privateuseone:0" and label == "PyTorch DirectML" and "DirectML" in name

    # Apple MPS
    monkeypatch.setattr(gpu, "_dml_module", lambda: None)
    dev, name, label = gpu._torch_pick_device(_FT(mps=True))
    assert str(dev) == "mps" and label == "PyTorch MPS"

    # No device -> clean CPU reason
    dev, _name, reason = gpu._torch_pick_device(_FT())
    assert dev is None and "no PyTorch GPU device" in reason

    # Forced XPU without hardware -> explicit reason
    monkeypatch.setenv("DARKFRAME_TORCH_DEVICE", "xpu")
    dev, _name, reason = gpu._torch_pick_device(_FT())
    assert dev is None and "XPU" in reason
    monkeypatch.delenv("DARKFRAME_TORCH_DEVICE", raising=False)


def test_gpu_forced_cupy_missing_does_not_fall_through_to_torch(monkeypatch):
    """DARKFRAME_GPU_BACKEND=cupy must report missing CuPy, not use PyTorch."""
    import builtins
    from darkframe.engine import gpu

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "cupy":
            raise ImportError("blocked CuPy for test")
        return real_import(name, *args, **kwargs)

    tried_torch = []
    monkeypatch.setenv("DARKFRAME_GPU", "1")
    monkeypatch.setenv("DARKFRAME_GPU_BACKEND", "cupy")
    monkeypatch.setattr(builtins, "__import__", blocked_import)
    monkeypatch.setattr(gpu, "_probe_torch", lambda reason: tried_torch.append(reason) or False)
    gpu._reset_probe_for_tests()
    try:
        assert gpu.available() is False
        assert tried_torch == []
        assert "CuPy not installed" in gpu.error_detail()
    finally:
        gpu._reset_probe_for_tests()
        monkeypatch.delenv("DARKFRAME_GPU_BACKEND", raising=False)
        gpu._reset_probe_for_tests()


def test_malformed_adjustment_trees_never_crash_develop():
    """Corrupt sidecar/preset values must be sanitised before reaching ops."""
    import numpy as np
    from darkframe.engine import pipeline
    from darkframe.engine.rawio import ImageData

    rgb = np.random.default_rng(4).random((48, 64, 3)).astype(np.float32)
    im = ImageData(rgb=rgb, is_raw=False, source_size=(64, 48), full_size=(64, 48))
    cases = [
        ("gray_string", {"white_balance": {"mode": "gray_point", "gray_point": "abc"}}),
        ("gray_len1", {"white_balance": {"mode": "gray_point", "gray_point": [0.5]}}),
        ("gray_len3", {"white_balance": {"mode": "gray_point", "gray_point": [0.1, 0.2, 0.3]}}),
        ("gray_dict", {"white_balance": {"mode": "gray_point", "gray_point": {"x": 1}}}),
        ("spot_points", {"retouch": {"spots": [{"x": 0.3, "y": 0.3, "r": 0.02,
                                                 "points": [[0.1], [0.2, 0.3], "x"]}]}}),
        ("spot_huge_r", {"retouch": {"spots": [{"x": 0.5, "y": 0.5, "r": 1e9}]}}),
        ("cp_sample_dict", {"retouch": {"control_points": [
            {"x": 0.5, "y": 0.5, "r": 0.2, "sample": {"r": 1}}]}}),
        ("cp_sample_len4", {"retouch": {"control_points": [
            {"x": 0.5, "y": 0.5, "r": 0.2, "sample": [1, 2, 3, 4]}]}}),
        ("cp_bad_num", {"retouch": {"control_points": [
            {"x": 0.5, "y": 0.5, "r": "big", "brightness": "x"}]}}),
        ("red_eye_bad", {"portrait": {"red_eye": {"auto": False, "regions": [
            {"x": None, "y": "abc", "r": "big"}, {"x": 0.5, "y": 0.5, "r": 0.02}]}}}),
        ("sharp_extra_key", {"sharpness": {"mode": "unsharp", "amount": 20.0,
                                            "channels": {"rgb": 100.0, "bogus": "x"}}}),
        ("ev_huge", {"exposure": {"ev": 1e30}}),
    ]
    for name, patch in cases:
        adj = A.default_adjustments()
        for sec, vals in patch.items():
            adj[sec].update(vals)
        out = pipeline.develop(im, adj)
        assert out.shape == (48, 64, 3) and np.isfinite(out).all(), name


def test_export_filename_template_seq_width_is_bounded():
    from darkframe.engine.export import render_filename_template
    out = render_filename_template("{seq:999999999}", "photo.NEF", index=0)
    assert len(out) <= 16 and out.startswith("0") and "1" in out


def test_sidecar_concurrent_writes_do_not_lose_fields(tmp_path):
    import threading
    from darkframe.model import sidecar

    img = tmp_path / "race.NEF"
    img.write_bytes(b"raw")
    for _ in range(12):
        sidecar.delete_sidecar(str(img))
        barrier = threading.Barrier(2)
        errors = []

        def writer_a():
            try:
                barrier.wait(timeout=2)
                sidecar.write_sidecar(str(img), rating=5)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def writer_b():
            try:
                barrier.wait(timeout=2)
                sidecar.write_sidecar(str(img), label=2)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        ta, tb = threading.Thread(target=writer_a), threading.Thread(target=writer_b)
        ta.start(); tb.start(); ta.join(10); tb.join(10)
        assert not errors, errors
        data = sidecar.read_sidecar(str(img))
        assert data["rating"] == 5 and data["label"] == 2, data


def test_export_worker_skip_is_not_reported_as_success(monkeypatch):
    from darkframe.ui import workers
    monkeypatch.setattr(workers.exporter, "export_image", lambda *a, **k: None)
    job = {"path": "a.NEF", "dest": "a.jpg", "adj": None, "fmt": "jpeg",
           "quality": 90, "bit_depth": 8, "resize": None, "apply": True}
    ok, msg = workers._run_export_job(job)
    assert ok is False and "skipped" in msg.lower()


def test_gpu_ops_active_helpers_tolerate_malformed_dicts():
    from darkframe.engine import gpu_ops
    assert gpu_ops._color_blender_active({"red": "junk", "blue": None}) is False
    assert gpu_ops._color_blender_active({"red": {"hue": 10}}) is True
    assert gpu_ops._grading_active({"shadow": "junk"}) is False
    assert gpu_ops._grading_active({"shadow": {"hue": 10}}) is True


def test_export_sanitizes_malformed_params_and_extensions(tmp_path):
    from darkframe.engine import export as exporter
    src = tmp_path / "src.png"
    Image.new("RGB", (64, 48), (90, 120, 150)).save(src)
    # Invalid resize / bit depth specs are ignored or clamped, never crash/OOM.
    out = tmp_path / "a.jpg"
    r = exporter.export_image(str(src), str(out), adj=A.default_adjustments(), fmt="jpeg",
                              bit_depth="bad", resize={"mode": "long_edge"})
    assert r == str(out) and Image.open(out).size == (64, 48)
    out2 = tmp_path / "b.jpg"
    exporter.export_image(str(src), str(out2), adj=A.default_adjustments(), fmt="jpeg",
                          resize={"mode": "percent", "percent": 100000})
    assert Image.open(out2).size == (256, 192)  # clamped to 400 %
    # Oversized pixel dimensions hit the safety ceiling instead of OpenCV OOM.
    with pytest.raises(exporter.ExportError, match="safety limit"):
        exporter.export_image(str(src), str(tmp_path / "big.png"), adj=A.default_adjustments(),
                              fmt="png", resize={"mode": "pixels", "w": 20000, "h": 20000})
    # Format/suffix mismatch is rejected; extension-less names get the canonical suffix.
    with pytest.raises(exporter.ExportError, match="does not match format"):
        exporter.export_image(str(src), str(tmp_path / "wrong.jpg"), adj=A.default_adjustments(), fmt="png")
    noext = tmp_path / "noext"
    written = exporter.export_image(str(src), str(noext), adj=A.default_adjustments(), fmt="jpeg")
    assert written == str(noext) + ".jpg" and os.path.isfile(written)


def test_sidecar_legacy_cleanup_delete_and_malformed_values(tmp_path):
    from darkframe.model import sidecar
    img = tmp_path / "shot.NEF"
    img.write_bytes(b"raw")
    # Legacy alternate <file>.xmp is folded into canonical <stem>.xmp and removed.
    legacy = tmp_path / "shot.NEF.xmp"
    legacy.write_text(
        '<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:darkframe="http://darkframe.local/ns/1.0/">'
        '<rdf:Description rdf:about=""><darkframe:GPS>{"lat":"bad","lon":999,"alt":"x"}</darkframe:GPS>'
        '<darkframe:Snapshots>["junk", {"name":"ok","adjustments":{}}]</darkframe:Snapshots>'
        '<darkframe:Rating>99</darkframe:Rating></rdf:Description></rdf:RDF>',
        encoding="utf-8",
    )
    data = sidecar.read_sidecar(str(img))
    assert data is not None and data["gps"] is None
    assert data["rating"] == 5
    assert len(data["snapshots"]) == 1 and data["snapshots"][0]["name"] == "ok"
    # A sidecar dedicated to the exact file is preferred over a shared stem sidecar
    # and is not deleted when rewriting it.
    canon = sidecar.write_sidecar(str(img), rating=4)
    assert canon == str(tmp_path / "shot.NEF.xmp")
    assert legacy.exists() and not os.path.exists(tmp_path / "shot.xmp")
    # delete_sidecar removes both canonical and any alternate leftovers.
    (tmp_path / "shot.xmp").write_text("<x/>", encoding="utf-8")
    assert sidecar.delete_sidecar(str(img)) is True
    assert not legacy.exists() and not os.path.exists(tmp_path / "shot.xmp")


def test_catalog_remove_missing_cleans_album_members(tmp_path):
    from darkframe.model.catalog import Catalog
    cat = Catalog(str(tmp_path / "c.db"))
    try:
        cat.upsert_files_batch([
            FileRecord(path=str(tmp_path / "a.jpg"), folder=str(tmp_path), name="a.jpg", ext="jpg"),
            FileRecord(path=str(tmp_path / "b.jpg"), folder=str(tmp_path), name="b.jpg", ext="jpg"),
        ])
        aid = cat.create_album("Keep")
        cat.add_to_album(aid, [str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")])
        cat.remove_missing(str(tmp_path), {str(tmp_path / "a.jpg")})
        assert cat.get(str(tmp_path / "b.jpg")) is None
        assert cat.album_paths(aid) == [str(tmp_path / "a.jpg")]
        assert cat.list_albums()[0]["count"] == 1
    finally:
        cat.close()


def test_batch_rename_rolls_back_on_midway_failure(tmp_path, monkeypatch):
    from darkframe.model import fileops, sidecar
    a = tmp_path / "A.NEF"; b = tmp_path / "B.NEF"
    a.write_bytes(b"aaa"); b.write_bytes(b"bbb")
    sidecar.write_sidecar(str(a), rating=3)
    sidecar.write_sidecar(str(b), rating=4)
    real_rename = fileops.os.rename
    calls = {"n": 0, "failed": False}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == 6 and not calls["failed"]:
            calls["failed"] = True
            raise OSError("simulated mid-batch failure")
        return real_rename(src, dst)

    monkeypatch.setattr(fileops.os, "rename", flaky)
    with pytest.raises(OSError, match="simulated"):
        fileops.batch_rename_files([str(a), str(b)], "Renamed")
    assert calls["failed"]
    assert a.read_bytes() == b"aaa" and b.read_bytes() == b"bbb"
    assert sidecar.read_sidecar(str(a))["rating"] == 3
    assert sidecar.read_sidecar(str(b))["rating"] == 4
    assert not list(tmp_path.glob(".darkframe_ren_*"))


def test_auto_edit_degenerate_previews_never_crash():
    import math
    from darkframe.engine import auto_edit as AE
    rng = np.random.default_rng(42)
    cases = [
        np.zeros((32, 48, 3), dtype=np.float32),
        np.ones((32, 48, 3), dtype=np.float32),
        np.full((1, 1, 3), 0.4, dtype=np.float32),
        rng.random((2, 3, 3)).astype(np.float32),
        np.full((32, 48, 3), np.nan, dtype=np.float32),
        np.full((32, 48, 3), np.inf, dtype=np.float32),
        np.full((32, 48, 3), -5.0, dtype=np.float32),
        np.full((4, 4, 3), 1e6, dtype=np.float32),
    ]
    for img in cases:
        prop = AE.propose_edits(img)
        ev = float(prop.adjustments["exposure"]["ev"])
        assert math.isfinite(ev) and -5.0 <= ev <= 5.0
        # Proposal must always be a valid, normalizable tree.
        norm = A.normalize(prop.adjustments)
        assert norm["version"] == 2


def test_before_after_geom_key_handles_malformed_geometry():
    from darkframe.engine.service import PreviewService
    bad_adj = {
        "geometry": {
            "rotation": "sideways",
            "flip_h": False,
            "crop": [float("nan"), 0.0, 0.5],
            "straighten": "oops",
            "perspective_h": float("inf"),
            "perspective_v": None,
        },
        "enabled": {"geometry": True},
    }
    key, before = PreviewService._before_geom_key("p.nef", 1600, bad_adj)
    assert key[0] == "p.nef" and key[1] == 1600
    assert before is None or isinstance(before, dict)
    # Non-dict adjustment trees and plain defaults stay safe.
    assert PreviewService._before_geom_key("p.nef", 1600, ["bad"])[1] is None
    assert PreviewService._before_geom_key("p.nef", 1600, A.default_adjustments())[1] is None


def test_tiff_export_roundtrips_exif_subifd_gps_and_xmp(tmp_path):
    import tifffile
    from darkframe.engine import exifcopy, export, rawio

    meta = {
        "camera": "NIKON CORPORATION NIKON Z 50", "make": "NIKON CORPORATION",
        "model": "NIKON Z 50", "lens": "NIKKOR Z 50mm f/1.8 S", "iso": 400,
        "shutter_s": 0.004, "aperture": 2.8, "focal_mm": 50.0, "focal_35mm": 75,
        "exposure_bias": -0.3, "exposure_program": "Aperture Priority",
        "metering_mode": "Matrix / Multi-Segment", "flash": 0, "wb_mode": 1,
        "datetime": "2024:05:06 07:08:09", "gps_lat": 51.5, "gps_lon": -0.12,
        "gps_alt": 12.3, "artist": "Alice", "copyright": "ACME",
    }
    src = str(tmp_path / "src.jpg")
    Image.new("RGB", (64, 48), (120, 110, 100)).save(
        src, "JPEG", exif=b"Exif\x00\x00" + exifcopy.build_exif(meta, 64, 48))
    out = export.export_image(src, str(tmp_path / "out.tif"), fmt="tiff", conflict="overwrite")
    with tifffile.TiffFile(out) as tf:
        pg = tf.pages[0]
        assert 34665 in pg.tags and 34853 in pg.tags
    with Image.open(out) as im:
        exif = im.getexif()
        sub = exif.get_ifd(34665)
        assert sub.get(33434) == pytest.approx(0.004)
        assert sub.get(34855) == 400
        assert sub.get(42036) == meta["lens"]
        assert im.getexif().get_ifd(34853)  # GPS sub-IFD present
    got = rawio.read_metadata(out)
    expect = {
        "lens": meta["lens"], "iso": meta["iso"], "shutter": "1/250 s",
        "aperture": meta["aperture"], "focal_mm": meta["focal_mm"],
        "exposure_bias": meta["exposure_bias"], "gps_lat": meta["gps_lat"],
        "gps_lon": meta["gps_lon"], "gps_alt": meta["gps_alt"],
        "artist": meta["artist"], "copyright": meta["copyright"], "datetime": meta["datetime"],
    }
    for key, value in expect.items():
        assert got.get(key) == pytest.approx(value) if isinstance(value, float) else got.get(key) == value, key


def test_gpx_geotag_uses_mtime_utc_for_no_exif_images(tmp_path):
    import datetime as _dt
    from darkframe.engine import gpx

    img = str(tmp_path / "noexif.jpg")
    Image.new("RGB", (32, 24), (80, 90, 100)).save(img, "JPEG")
    ts = _dt.datetime(2024, 5, 6, 7, 8, 9, tzinfo=_dt.timezone.utc).timestamp()
    os.utime(img, (ts, ts))
    gpx_file = tmp_path / "track.gpx"
    gpx_file.write_text(
        '<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>'
        f'<trkpt lat="51.5000" lon="-0.1200"><ele>12.0</ele>'
        f'<time>2024-05-06T07:08:09Z</time></trkpt>'
        '</trkseg></trk></gpx>', encoding="utf-8")
    # A non-zero camera offset must NOT be applied to file mtime (already UTC).
    res = gpx.geotag_images([img], str(gpx_file), tz_offset_hours=2.0, max_gap_s=60)
    assert img in res["matched"] and res["matched"][img]["lat"] == pytest.approx(51.5)
    side = SC.read_sidecar(img)
    assert side and side["gps"] and side["gps"]["lat"] == pytest.approx(51.5)


def test_batch_auto_edit_prefers_sidecar_metadata_and_ignores_stale_catalog(tmp_path):
    from PySide6.QtWidgets import QApplication
    from darkframe.ui.workers import BatchAutoEditWorker

    _ = QApplication.instance() or QApplication([])
    p = _save_jpeg(tmp_path / "sidecar_truth.jpg", color=(70, 80, 90))
    # Sidecar exists with rating/label/protected but no adjustments payload.
    SC.write_sidecar(p, adjustments=None, rating=5, label=2, orientation=0, protected=True)
    db_path = str(tmp_path / "sidecar_truth.db")
    stale_adj = A.default_adjustments()
    stale_adj["geometry"]["rotation"] = 90
    cat = Catalog(db_path)
    try:
        cat.upsert_files_batch([FileRecord(
            path=p, folder=str(tmp_path), name="sidecar_truth.jpg", ext="jpg",
            rating=1, label=0, protected=False, adjustments=A.adjustments_to_json(stale_adj))])
    finally:
        cat.close()
    done = {}
    bw = BatchAutoEditWorker([p], db_path, mode="general", strength=60.0)
    bw.doneOk.connect(lambda ok, errs: done.update(ok=ok, errs=errs))
    bw.run()
    assert done.get("ok") == 1 and not done.get("errs")
    side = SC.read_sidecar(p)
    assert side is not None and side.get("adjustments") is not None
    assert int(side["adjustments"]["geometry"]["rotation"]) == 0
    assert side["rating"] == 5 and side["label"] == 2 and side["protected"] is True


def test_16bit_grayscale_alpha_tiff_loads(tmp_path):
    import tifffile
    work = tmp_path / "ga16.tif"
    arr = np.zeros((40, 60, 2), dtype=np.uint16)
    arr[..., 0] = 40000
    arr[..., 1] = 65535
    tifffile.imwrite(str(work), arr, photometric="minisblack",
                     extrasamples=["unassalpha"], planarconfig="contig")
    img = rawio.load_image(str(work))
    assert img.rgb.shape == (40, 60, 3) and img.full_size == (60, 40)
    assert 0.30 < float(img.rgb.mean()) < 0.36
    # Planar (separate) layout must load identically.
    sep = tmp_path / "ga16_sep.tif"
    sep_arr = np.zeros((2, 40, 60), dtype=np.uint16)
    sep_arr[0] = 40000
    sep_arr[1] = 65535
    tifffile.imwrite(str(sep), sep_arr, photometric="minisblack",
                     extrasamples=["unassalpha"], planarconfig="separate")
    img2 = rawio.load_image(str(sep))
    assert img2.rgb.shape == (40, 60, 3)
    assert float(img2.rgb.mean()) == pytest.approx(float(img.rgb.mean()), rel=1e-3)


def test_adjustment_and_iptc_preset_loaders_tolerate_malformed_files(tmp_path, monkeypatch):
    from darkframe.model import adjustments as A
    from darkframe.model import sidecar as SC

    adir = tmp_path / "adj_presets"
    adir.mkdir()
    (adir / "list.json").write_text("[1, 2, 3]", encoding="utf-8")
    (adir / "bad.json").write_text("{not json", encoding="utf-8")
    (adir / "weirdname.json").write_text(json.dumps({"name": [1], "adjustments": {}}), encoding="utf-8")
    monkeypatch.setattr(A, "presets_dir", lambda: adir)
    listed = A.list_presets()
    assert [p["name"] for p in listed] == ["weirdname"]
    assert A.load_preset(str(adir / "list.json"))["version"] == 2
    assert A.load_preset(str(adir / "weirdname.json"))["version"] == 2
    assert A.save_preset(123, A.default_adjustments()).is_file()

    idir = tmp_path / "iptc_presets"
    idir.mkdir()
    (idir / "list.json").write_text("[1, 2, 3]", encoding="utf-8")
    (idir / "weird.json").write_text(json.dumps({"name": 5, "iptc": {"title": "T"}}), encoding="utf-8")
    monkeypatch.setattr(SC, "iptc_presets_dir", lambda: idir)
    listed_ip = SC.list_iptc_presets()
    assert [p["name"] for p in listed_ip] == ["weird"]
    assert SC.load_iptc_preset(str(idir / "list.json")) == SC.empty_iptc()
    assert SC.load_iptc_preset(str(idir / "weird.json"))["title"] == "T"
    assert SC.save_iptc_preset(123, {"title": "X"}).is_file()


def test_build_file_record_sidecar_truth_clears_stale_metadata(tmp_path):
    from darkframe.engine import exifcopy
    from darkframe.ui.workers import build_file_record

    p = _save_jpeg(tmp_path / "truth.jpg")
    SC.write_sidecar(p, rating=5, label=2, protected=True, iptc={"title": "T", "keywords": ["k"]},
                     gps={"lat": 51.5, "lon": -0.12, "alt": 12.0})
    rec, _ = build_file_record(p, None)
    assert rec is not None and rec.rating == 5 and rec.label == 2 and rec.protected is True
    assert rec.iptc is not None and json.loads(rec.iptc)["title"] == "T"
    assert rec.gps_lat == pytest.approx(51.5)

    # Removing the sidecar restores the original state; cached values must not linger.
    SC.delete_sidecar(p)
    rec2, changed = build_file_record(p, rec)
    assert rec2 is not None and changed is True
    assert (rec2.rating, rec2.label, rec2.protected) == (0, 0, False)
    assert rec2.iptc is None and rec2.adjustments is None
    assert rec2.gps_lat is None and rec2.gps_lon is None

    # A minimal sidecar (rating only) clears stale label/protected/IPTC/GPS too.
    SC.write_sidecar(p, rating=3)
    rec3, changed3 = build_file_record(p, rec)
    assert rec3 is not None and changed3 is True and rec3.rating == 3
    assert (rec3.label, rec3.protected) == (0, False)
    assert rec3.iptc is None and rec3.gps_lat is None

    # Embedded EXIF GPS survives sidecar removal/minimal sidecars as the fallback.
    gps_img = str(tmp_path / "gps_embedded.jpg")
    meta = {"make": "NIKON", "model": "Z 50",
            "gps_lat": 35.6762, "gps_lon": 139.6503, "gps_alt": 42.5,
            "datetime": "2024:05:06 07:08:09"}
    Image.new("RGB", (32, 24), (100, 110, 120)).save(
        gps_img, "JPEG", exif=b"Exif\x00\x00" + exifcopy.build_exif(meta, 32, 24))
    grec, _ = build_file_record(gps_img, None)
    assert grec is not None and grec.gps_lat == pytest.approx(35.6762) and grec.gps_lon == pytest.approx(139.6503)
    SC.write_sidecar(gps_img, rating=4)
    grec2, _ = build_file_record(gps_img, grec)
    assert grec2 is not None and grec2.rating == 4 and grec2.gps_lat == pytest.approx(35.6762)
    SC.delete_sidecar(gps_img)
    grec3, _ = build_file_record(gps_img, grec2)
    assert grec3 is not None and grec3.rating == 0 and grec3.gps_lat == pytest.approx(35.6762)


def test_catalog_recovers_from_corrupt_database_and_missing_parent(tmp_path):
    from darkframe.model.catalog import Catalog

    corrupt = tmp_path / "catalog.db"
    corrupt.write_bytes(b"this is not a sqlite database" * 50)
    cat = Catalog(str(corrupt))
    try:
        cat.add_folder(str(tmp_path), favorite=1)
        assert str(tmp_path) in cat.favorites()
    finally:
        cat.close()
    backups = list(tmp_path.glob("catalog.db.corrupt-*"))
    assert backups, "corrupt catalog should have been quarantined"
    dirs = list(tmp_path.glob("catalog.db.corrupt-*-wal")) + list(tmp_path.glob("catalog.db.corrupt-*-shm"))
    assert all(p.is_file() for p in dirs)
    # A missing parent directory is created instead of failing to open SQLite.
    nested = tmp_path / "nested" / "deeper" / "catalog.db"
    cat2 = Catalog(str(nested))
    try:
        cat2.add_folder("x")
        assert "x" in cat2.recent_folders()
    finally:
        cat2.close()
    assert nested.is_file()


def test_gpu_unknown_memory_device_pixel_gate(monkeypatch):
    from darkframe.engine import gpu

    class _Dev:
        type = "privateuseone"

    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "min_pixels", lambda: 1)
    monkeypatch.setattr(gpu, "in_cooldown", lambda: False)
    monkeypatch.setattr(gpu, "_AVAILABLE", True)
    monkeypatch.setattr(gpu, "_ENGINE", "torch")
    monkeypatch.setattr(gpu, "_TORCH_DEVICE", _Dev())
    monkeypatch.setattr(gpu, "_torch_mem_info", lambda *a, **k: (0, 0))
    monkeypatch.setenv("DARKFRAME_GPU_UNKNOWN_MEM_MAX_PIXELS", "12000000")
    assert gpu.should_use(20_000_000) is False
    assert gpu.should_use(8_000_000) is True
    # A normal CUDA/torch device with memory info still respects free VRAM.
    monkeypatch.setattr(gpu, "_torch_mem_info", lambda *a, **k: (64 * 1024 * 1024, 8 * 1024 ** 3))
    assert gpu.should_use(8_000_000) is False


def test_torch_compat_pad_modes_match_numpy():
    pytest.importorskip("torch")
    from darkframe.engine import torch_compat as tc
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    for mode in ("symmetric", "reflect", "edge", "wrap", "constant"):
        for pw in ((2, 1), ((2, 1), (0, 2)), 3):
            got = tc.asnumpy(tc.pad(tc.asarray(arr), pw, mode=mode, value=7.0))
            exp = (np.pad(arr, pw, mode=mode, constant_values=7.0) if mode == "constant"
                   else np.pad(arr, pw, mode=mode))
            assert got.shape == exp.shape and np.allclose(got, exp), (mode, pw)
    # scipy-semantic gaussian modes all execute with the right shape/finite values.
    x = tc.asarray(np.random.default_rng(1).random((48, 48, 3)).astype(np.float32))
    for mode in ("reflect", "mirror", "nearest", "constant", "wrap"):
        y = tc.asnumpy(tc.gaussian_filter(x, 2.0, mode=mode))
        assert y.shape == (48, 48, 3) and np.isfinite(y).all(), mode


def test_torch_backend_cpu_subprocess_pipeline_parity():
    """Run the full develop pipeline through torch_compat on CPU and compare to CPU engine."""
    import importlib.util
    import subprocess
    import sys
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch not installed (optional AMD/Intel backend runtime)")
    script = os.path.join(os.path.dirname(__file__), "..", "tools", "check_torch_parity.py")
    if not os.path.isfile(script):
        pytest.skip("parity helper missing")
    env = dict(os.environ)
    env.update({"DARKFRAME_GPU": "1", "DARKFRAME_GPU_BACKEND": "torch", "DARKFRAME_TORCH_DEVICE": "cpu"})
    r = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env, timeout=240)
    assert r.returncode == 0, (r.stdout[-2000:] + "\n" + r.stderr[-2000:])
    assert "TORCH PARITY OK" in r.stdout
    assert "PyTorch CPU (dev/test)" in r.stdout


def test_gpx_parse_rejects_non_finite_altitude(tmp_path):
    from darkframe.engine import gpx
    gpx_file = tmp_path / "bad_ele.gpx"
    gpx_file.write_text(
        '<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>'
        '<trkpt lat="51.5000" lon="-0.1200"><ele>NaN</ele><time>2024-05-06T07:08:09Z</time></trkpt>'
        '<trkpt lat="51.5005" lon="-0.1205"><ele>inf</ele><time>2024-05-06T07:08:20Z</time></trkpt>'
        '<trkpt lat="51.5010" lon="-0.1210"><ele>142.34</ele><time>2024-05-06T07:08:30Z</time></trkpt>'
        '</trkseg></trk></gpx>',
        encoding="utf-8",
    )
    pts = gpx.parse_gpx(str(gpx_file))
    assert len(pts) == 3
    assert pts[0]["alt"] is None
    assert pts[1]["alt"] is None
    assert pts[2]["alt"] == pytest.approx(142.3)
    # Writing the parsed GPS dict to a sidecar must never raise ValueError.
    img = _save_jpeg(tmp_path / "pt.jpg")
    SC.write_sidecar(img, gps={"lat": pts[0]["lat"], "lon": pts[0]["lon"], "alt": pts[0]["alt"]})
    side = SC.read_sidecar(img)
    assert side is not None and side["gps"]["lat"] == pytest.approx(51.5) and side["gps"]["alt"] is None


def test_sidecar_write_sanitizes_invalid_gps_dict(tmp_path):
    img = _save_jpeg(tmp_path / "bad_gps.jpg")
    # Valid GPS written first
    SC.write_sidecar(img, gps={"lat": 35.6762, "lon": 139.6503, "alt": 15.0})
    assert SC.read_sidecar(img)["gps"]["lat"] == pytest.approx(35.6762)
    # Non-finite / out-of-range GPS clears cleanly instead of raising ValueError
    for bad in (
        {"lat": float("nan"), "lon": 10.0, "alt": 5.0},
        {"lat": 95.0, "lon": 10.0, "alt": 5.0},
        {"lat": 10.0, "lon": float("inf"), "alt": 5.0},
        {"lat": "not-a-num", "lon": 10.0},
    ):
        SC.write_sidecar(img, gps=bad)
        side = SC.read_sidecar(img)
        assert side is not None and side["gps"] is None
    # Valid lat/lon with NaN alt keeps lat/lon and drops alt
    SC.write_sidecar(img, gps={"lat": 48.8566, "lon": 2.3522, "alt": float("nan")})
    side = SC.read_sidecar(img)
    assert side["gps"]["lat"] == pytest.approx(48.8566) and side["gps"]["alt"] is None
    # Huge Python ints raise OverflowError inside float(); must clear/bound instead of crashing
    assert SC._sanitize_gps_dict({"lat": 10 ** 1000, "lon": 10.0}) is None
    assert SC._sanitize_gps_dict({"lat": 10.0, "lon": 10.0, "alt": 10 ** 1000}) == {
        "lat": 10.0, "lon": 10.0, "alt": None,
    }
    SC.write_sidecar(img, gps={"lat": 10 ** 1000, "lon": 10.0})
    side = SC.read_sidecar(img)
    assert side is not None and side["gps"] is None


def test_rawio_makernote_lens_spec_and_dms_guards(monkeypatch):
    # _dms_to_deg rejects non-numeric and non-finite DMS triples
    assert rawio._dms_to_deg([51, 30, 0], "N") == pytest.approx(51.5)
    assert rawio._dms_to_deg([float("nan"), 0, 0], "N") is None
    assert rawio._dms_to_deg([51, float("inf"), 0], "S") is None
    assert rawio._dms_to_deg(["bad", 0, 0], "E") is None
    assert rawio._dms_to_deg([51, 30], "N") is None
    # _parse_nikon_makernote handles non-numeric LensSpec entries cleanly
    mn_header = b"Nikon\x00\x02\x10\x00\x00II\x2a\x00\x08\x00\x00\x00\x00\x00"
    monkeypatch.setattr(rawio, "_read_ifd", lambda *a, **k: {0x0084: ["bad", None, 2.8, 4.0], 0x0083: 4})
    parsed = rawio._parse_nikon_makernote(mn_header)
    assert isinstance(parsed, dict) and "lens_makernote" not in parsed
    # Non-finite LensSpec values must not produce an "infmm" lens string
    monkeypatch.setattr(rawio, "_read_ifd", lambda *a, **k: {0x0084: [float("inf"), 50.0, 1.8, 1.8], 0x0083: 4})
    parsed_inf = rawio._parse_nikon_makernote(mn_header)
    assert isinstance(parsed_inf, dict) and "lens_makernote" not in parsed_inf


def test_ops_direct_corrupt_inputs_resilient():
    from darkframe.engine import ops
    img = np.full((32, 32, 3), 0.5, dtype=np.float32)

    # Curve helpers ignore non-numeric / NaN / malformed entries
    bad_pts = [[0, "bad"], [float("nan"), 128], [128], "junk", [255, float("inf")]]
    lut = ops.curve_lut(bad_pts, n=64)
    assert lut.shape == (64,) and np.isfinite(lut).all()
    assert ops._curve_lut_for(bad_pts) is None
    assert ops._is_identity_curve(bad_pts) is True
    assert ops._is_flat_midline(bad_pts) is True
    assert ops._is_centered_hue_curve(bad_pts) is False

    # Spots, control points, red-eye, dust-off, portrait balance survive malformed direct inputs
    out = ops.apply_spots(img, [
        "not-a-dict",
        {"x": None, "y": "bad", "r": 0.05, "enabled": True},
        {"x": float("nan"), "y": 0.5, "r": float("inf"), "enabled": True},
        {"x": 0.5, "y": 0.5, "r": -1.0, "enabled": True},
    ])
    assert out.shape == img.shape and np.isfinite(out).all()

    assert ops.control_point_mask_roi(img, "not-a-dict") is None  # type: ignore[arg-type]
    assert ops.control_point_mask_roi(img, {"x": float("nan"), "y": 0.5, "r": 0.2}) is None
    out_cp = ops.apply_control_points(img, [
        "bad",
        {"x": 0.5, "y": 0.5, "r": 0.2, "brightness": float("nan"), "contrast": "bad",
         "saturation": None, "hue": float("inf"), "warmth": 10.0, "tolerance": "bad", "enabled": True},
    ])
    assert out_cp.shape == img.shape and np.isfinite(out_cp).all()

    out_re = ops.apply_red_eye(img, {"auto": False, "regions": ["bad", {"x": float("nan"), "y": None, "r": "x"}]})
    assert out_re.shape == img.shape and np.isfinite(out_re).all()

    out_do = ops.apply_dust_off(img, {"ref": "x.jpg", "intensity": float("nan")}, {"dust_ref": img})
    assert out_do.shape == img.shape and np.isfinite(out_do).all()

    out_pb = ops.apply_portrait_balance(img, {"brightness": float("nan"), "hue": "bad"})
    assert out_pb.shape == img.shape and np.isfinite(out_pb).all()


def test_ops_malformed_containers_lens_geometry_skin_guards():
    from typing import Any
    from darkframe.engine import ops
    img = np.full((32, 48, 3), 0.5, dtype=np.float32)
    bad: Any = "bad"
    bad_ctx: Any = "bad-ctx"
    bad_list: Any = ["bad"]
    cases = [
        lambda: ops.apply_dust_off(img, bad, {"dust_ref": img}),
        lambda: ops.apply_dust_off(img, {"ref": "x.jpg"}, bad_ctx),
        lambda: ops.apply_skin_softening(img, bad_list, {}),
        lambda: ops.apply_skin_softening(img, "natural", bad_ctx),
        lambda: ops.apply_lens_corrections(img, {"distortion": "bad", "vignette": float("nan"),
                                                 "lateral_ca": None, "auto_distortion": ["x"]}, {}),
        lambda: ops.apply_lens_corrections(img, {"vignette": 20}, bad_ctx),
        lambda: ops.apply_lens_corrections(img, bad, {}),
        lambda: ops.apply_geometry(img, {"crooked": "bad", "rotation": "bad", "straighten": "bad",
                                         "perspective_h": float("nan"), "crop": 5}, {}),
        lambda: ops.apply_geometry(img, bad, {}),
        lambda: ops.apply_geometry(img, {"crop": [0.1, float("nan"), 0.5, 0.5]}, {}),
    ]
    for fn in cases:
        out = fn()
        assert out.shape == img.shape and np.isfinite(out).all()


def test_merge_anisotropic_affine_and_tiny_strip_hdr():
    from darkframe.engine import merge
    # Tiny 2x40 strip must not fail OpenCV pyrDown/pyrUp inside Mertens HDR fusion
    f1 = np.full((2, 40, 3), 20000, dtype=np.uint16)
    f2 = np.full((2, 40, 3), 45000, dtype=np.uint16)
    out = merge._merge_hdr_mertens_u16([f1, f2])
    assert out.shape == (2, 40, 3) and out.dtype == np.float32 and np.isfinite(out).all()

    # Anisotropic proxy (w=300, h=40 -> proxy 300x32 => sx != sy): small rotation must still align accurately
    h, w = 40, 300
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ref = np.stack([
        0.5 + 0.35 * np.sin(xx / 12.0) * np.cos(yy / 5.0),
        0.5 + 0.35 * np.cos(xx / 15.0 + yy / 6.0),
        0.5 + 0.25 * np.sin((xx - yy) / 10.0),
    ], axis=-1).astype(np.float32)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 1.5, 1.0)
    M[0, 2] += 2.0
    mov = cv2.warpAffine(ref, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    ref_proxy = cv2.resize(0.2126 * ref[..., 0] + 0.7152 * ref[..., 1] + 0.0722 * ref[..., 2], (300, 32))
    aligned = merge._align_to_ref(ref_proxy, (h, w), mov, out_scale=1.0)
    inner_err_before = float(np.abs(mov[6:-6, 20:-20] - ref[6:-6, 20:-20]).mean())
    inner_err_after = float(np.abs(aligned[6:-6, 20:-20] - ref[6:-6, 20:-20]).mean())
    assert inner_err_after < inner_err_before * 0.5


def test_fileops_avoids_orphan_companion_collision_and_keeps_raw_jpeg_pair(tmp_path):
    from darkframe.model import fileops
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()

    # 1. Pre-existing orphan DSC_001.xmp in dst must NOT be clobbered by copy_files or crash move_files
    orphan = dst_dir / "DSC_001.xmp"
    orphan.write_text("ORPHAN_KEEP", encoding="utf-8")

    src_nef = src_dir / "DSC_001.NEF"
    src_nef.write_bytes(b"NEFDATA")
    SC.write_sidecar(str(src_nef), rating=5)

    copied = fileops.copy_files([str(src_nef)], str(dst_dir))
    assert len(copied) == 1
    assert os.path.basename(copied[0][1]) == "DSC_001_1.NEF"
    assert orphan.read_text(encoding="utf-8") == "ORPHAN_KEEP"
    assert SC.read_sidecar(copied[0][1])["rating"] == 5

    # move_files also avoids colliding with pre-existing orphan sidecar instead of raising FileExistsError
    orphan2 = dst_dir / "DSC_002.xmp"
    orphan2.write_text("ORPHAN2_KEEP", encoding="utf-8")
    src_nef2 = src_dir / "DSC_002.NEF"
    src_nef2.write_bytes(b"NEFDATA2")
    SC.write_sidecar(str(src_nef2), rating=4)
    moved = fileops.move_files([str(src_nef2)], str(dst_dir))
    assert len(moved) == 1
    assert os.path.basename(moved[0][1]) == "DSC_002_1.NEF"
    assert orphan2.read_text(encoding="utf-8") == "ORPHAN2_KEEP"
    assert SC.read_sidecar(moved[0][1])["rating"] == 4

    # 2. rename_file avoids colliding with an existing orphan .xmp at target stem
    ren_src = src_dir / "OLD.NEF"
    ren_src.write_bytes(b"RENDATA")
    SC.write_sidecar(str(ren_src), rating=3)
    (src_dir / "TARGET.xmp").write_text("TARGET_ORPHAN", encoding="utf-8")
    new_path = fileops.rename_file(str(ren_src), "TARGET")
    assert os.path.basename(new_path) == "TARGET_1.NEF"
    assert (src_dir / "TARGET.xmp").read_text(encoding="utf-8") == "TARGET_ORPHAN"
    assert SC.read_sidecar(new_path)["rating"] == 3

    # 3. RAW + JPEG pair sharing one .xmp keeps the same stem when copied together to an empty folder
    pair_dst = tmp_path / "pair_dst"
    pair_nef = src_dir / "PAIR.NEF"
    pair_jpg = src_dir / "PAIR.JPG"
    pair_nef.write_bytes(b"RAW")
    pair_jpg.write_bytes(b"JPG")
    SC.write_sidecar(str(pair_nef), rating=2)
    pair_res = fileops.copy_files([str(pair_nef), str(pair_jpg)], str(pair_dst))
    assert [os.path.basename(d) for _, d in pair_res] == ["PAIR.NEF", "PAIR.JPG"]
    assert SC.read_sidecar(pair_res[0][1])["rating"] == 2

    # 4. Legacy `<file>.xmp` sidecar must not be shadowed by an unrelated canonical orphan at target stem
    legacy_src = src_dir / "LEGACY.JPG"
    legacy_src.write_bytes(b"LEG")
    legacy_sp = str(legacy_src) + ".xmp"
    with open(legacy_sp, "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                 'xmlns:xmp="http://ns.adobe.com/xap/1.0/"><rdf:Description rdf:about="" xmp:Rating="4"/></rdf:RDF>')
    canonical_orphan = src_dir / "LEGTARGET.xmp"
    canonical_orphan.write_text("LEGACY_ORPHAN", encoding="utf-8")
    leg_new = fileops.rename_file(str(legacy_src), "LEGTARGET")
    assert os.path.basename(leg_new).startswith("LEGTARGET_")
    assert canonical_orphan.read_text(encoding="utf-8") == "LEGACY_ORPHAN"
    leg_side = SC.read_sidecar(leg_new)
    assert leg_side is not None and leg_side["rating"] == 4
    # Batch preview and execution agree for legacy sidecar collisions too
    legacy_batch = src_dir / "LEGBATCH.JPG"
    legacy_batch.write_bytes(b"LEGB")
    with open(str(legacy_batch) + ".xmp", "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                 'xmlns:xmp="http://ns.adobe.com/xap/1.0/"><rdf:Description rdf:about="" xmp:Rating="5"/></rdf:RDF>')
    canonical_orphan2 = src_dir / "LEGBATCH_1.xmp"
    canonical_orphan2.write_text("LEGACY_ORPHAN2", encoding="utf-8")
    pv = fileops.preview_batch_rename([str(legacy_batch)], "LEGBATCH_1")
    assert pv[0][1] != "LEGBATCH_1.JPG"
    leg_batch_res = fileops.batch_rename_files([str(legacy_batch)], "LEGBATCH_1")
    assert leg_batch_res[0][1].endswith(pv[0][1])
    assert canonical_orphan2.read_text(encoding="utf-8") == "LEGACY_ORPHAN2"
    leg_batch_side = SC.read_sidecar(leg_batch_res[0][1])
    assert leg_batch_side is not None and leg_batch_side["rating"] == 5

    # 5. Moving a RAW+JPEG pair sharing one sidecar into a colliding destination keeps
    #    both moved images paired (the second gets its own copy of the shared sidecar).
    pair_src2 = tmp_path / "pair2_src"
    pair_dst2 = tmp_path / "pair2_dst"
    pair_src2.mkdir(); pair_dst2.mkdir()
    p2_nef = pair_src2 / "PAIR2.NEF"
    p2_jpg = pair_src2 / "PAIR2.JPG"
    p2_nef.write_bytes(b"RAW2"); p2_jpg.write_bytes(b"JPG2")
    SC.write_sidecar(str(p2_nef), rating=3)
    (pair_dst2 / "PAIR2.JPG").write_bytes(b"EXISTING")
    p2_moved = fileops.move_files([str(p2_nef), str(p2_jpg)], str(pair_dst2))
    names = [os.path.basename(d) for _, d in p2_moved]
    assert names[0] == "PAIR2.NEF" and names[1].startswith("PAIR2_")
    for _, d in p2_moved:
        p2_side = SC.read_sidecar(d)
        assert p2_side is not None and p2_side["rating"] == 3
    assert (pair_dst2 / "PAIR2.JPG").read_bytes() == b"EXISTING"


def test_catalog_upsert_clears_stale_sidecar_fields(tmp_path):
    from PIL import Image
    from darkframe.model import catalog as C
    from darkframe.model import sidecar as SC
    from darkframe.ui.workers import build_file_record

    p = str(tmp_path / "a.jpg")
    Image.new("RGB", (16, 12), (50, 60, 70)).save(p, "JPEG")
    cat = C.Catalog(str(tmp_path / "catalog.db"))
    try:
        SC.write_sidecar(p, rating=3, gps={"lat": 10.0, "lon": 20.0, "alt": 30.0},
                         iptc={"title": "T"})
        rec, _changed = build_file_record(p)
        assert rec is not None
        cat.upsert_file(rec)
        row = cat.get(p)
        assert row is not None and row.gps_lat == 10.0 and row.iptc is not None
        # Clearing GPS/IPTC in the sidecar must clear the cached catalog columns too.
        SC.write_sidecar(p, gps={}, iptc={})
        rec2, changed2 = build_file_record(p, row)
        assert rec2 is not None and changed2 is True
        assert rec2.gps_lat is None and rec2.iptc is None
        cat.upsert_file(rec2)
        row2 = cat.get(p)
        assert row2 is not None and row2.gps_lat is None and row2.gps_lon is None
        assert row2.gps_alt is None and row2.iptc is None
    finally:
        cat.close()


def test_gpx_extreme_timestamps_and_export_mtime_guards(tmp_path):
    from PIL import Image
    from darkframe.engine import export, gpx

    # Offsets that cross the datetime year boundary must return None, not OverflowError.
    assert gpx._parse_iso_utc("0001-01-01T00:00:00+14:00") is None
    assert gpx._parse_iso_utc("9999-12-31T23:59:59-14:00") is None
    assert gpx._parse_exif_dt("0001:01:01 00:00:00", 5.5) is None
    assert gpx._parse_exif_dt("9999:12:31 23:59:59", -12.0) is None
    assert gpx._parse_exif_dt("2024:01:01 00:00:00", 5.5) == pytest.approx(1704047400.0)

    p = str(tmp_path / "d.jpg")
    Image.new("RGB", (20, 20), (120, 130, 140)).save(p, "JPEG")
    for bad_mtime in (float("nan"), float("inf"), 1e308, -1e308, "bad"):
        assert export._image_date_parts(p, {"mtime": bad_mtime}) == ("0000", "00", "00")
    # Infinite export parameters must clamp instead of raising OverflowError.
    out = export.export_image(p, str(tmp_path / "inf.jpg"), None, fmt="jpeg",
                              quality=float("inf"), dpi=float("inf"), bit_depth=float("inf"))
    assert out is not None and os.path.isfile(out)
    assert export._sanitize_resize({"mode": "long_edge", "value": float("inf")}) is None
    assert export._sanitize_resize({"mode": "pixels", "w": float("inf"), "h": 10}) is None


def test_sidecar_altitude_bounds_and_rawio_exif_sanitising(tmp_path):
    from PIL import Image
    from darkframe.model import sidecar as SC

    p = str(tmp_path / "gps.jpg")
    Image.new("RGB", (8, 8)).save(p, "JPEG")
    # Extreme finite altitudes used to overflow rational formatting in write_sidecar.
    for bad_alt in (1e308, -1e308, float("inf")):
        SC.write_sidecar(p, gps={"lat": 1.0, "lon": 2.0, "alt": bad_alt})
        side = SC.read_sidecar(p)
        assert side is not None and side["gps"] is not None
        assert side["gps"]["lat"] == pytest.approx(1.0)
        assert side["gps"]["alt"] is None
    assert SC._sanitize_gps_dict({"lat": 1.0, "lon": 2.0, "alt": 1e308})["alt"] is None

    # Malformed EXIF containers/values must not crash metadata extraction.
    assert rawio._fmt_shutter(float("nan")) == ""
    assert rawio._fmt_shutter(float("inf")) == ""
    assert rawio._fmt_shutter(-1.0) == ""
    exif = {
        "_ifd0": {"_": 1}, "_nikon": {"lens_makernote": 5}, "_gps": {},
        42036: 123, 33434: float("nan"), 34855: float("nan"),
        33437: float("inf"), 37386: float("inf"), 37380: float("nan"),
        41989: 1e308, 37385: float("nan"), 41987: float("inf"),
    }
    meta = rawio._meta_from_exif(exif, "x.nef", True, 10, 10)
    assert meta["lens"] == "5"
    assert meta["shutter"] == "" and meta["shutter_s"] is None
    assert meta["aperture"] is None and meta["focal_mm"] is None
    assert meta["iso"] is None and meta["exposure_bias"] is None
    assert meta["focal_35mm"] is None and meta["flash"] is None and meta["wb_mode"] is None
    # Non-dict top-level EXIF structures are treated as empty rather than raising.
    assert rawio._meta_from_exif({"x": 1}, "x.nef", True, 5, 5)["lens"] == ""


def test_exifcopy_exif_fields_ignore_nonfinite_values():
    from darkframe.engine import exifcopy
    base = {"datetime": "2024:01:01 00:00:00", "shutter_s": 0.01, "aperture": 2.8,
            "iso": 100, "focal_mm": 50.0, "exposure_bias": 0.0, "flash": 0,
            "wb_mode": 0, "focal_35mm": 75, "make": "Nikon", "model": "Z8",
            "lens": "50mm"}
    for key, val in (("iso", float("inf")), ("iso", float("nan")), ("flash", float("nan")),
                     ("flash", float("inf")), ("wb_mode", float("nan")),
                     ("wb_mode", float("inf")), ("focal_35mm", float("inf")),
                     ("shutter_s", float("inf")), ("aperture", float("nan")),
                     ("exposure_bias", float("nan"))):
        m = dict(base)
        m[key] = val
        b = exifcopy.build_exif(m, 100, 80, "srgb")
        assert isinstance(b, bytes) and len(b) > 8
    assert isinstance(exifcopy.build_exif(None, 10, 10, "srgb"), bytes)  # type: ignore[arg-type]


def test_fileops_trash_keeps_shared_companions_while_sibling_remains(tmp_path, monkeypatch):
    from darkframe.model import fileops

    d = tmp_path / "pair_trash"
    d.mkdir()
    nef = d / "SHOT.NEF"
    jpg = d / "SHOT.JPG"
    nef.write_bytes(b"RAW"); jpg.write_bytes(b"JPG")
    SC.write_sidecar(str(nef), rating=3)
    (d / "SHOT.WAV").write_bytes(b"WAV")
    side = d / "SHOT.xmp"
    assert side.exists()

    calls: list[list[str]] = []

    def fake_recycle(paths):
        calls.append([os.path.basename(p) for p in paths])
        for p in paths:
            try:
                os.remove(p)
            except OSError:
                pass
        return True, ""

    monkeypatch.setattr(fileops, "_recycle_paths_win32", fake_recycle)
    monkeypatch.setattr(fileops.sys, "platform", "win32")

    # Deleting the JPEG while the RAW sibling remains keeps the shared sidecar/WAV.
    res = fileops.trash_files([str(jpg)])
    assert res["deleted"] == [str(jpg)]
    assert "SHOT.xmp" not in calls[0] and "SHOT.WAV" not in calls[0]
    assert side.exists() and (d / "SHOT.WAV").exists() and nef.exists()

    # Deleting the last remaining sibling removes the shared companions with it.
    calls.clear()
    res2 = fileops.trash_files([str(jpg), str(nef)])
    assert str(jpg) in res2["deleted"] or str(nef) in res2["deleted"]
    assert not side.exists() and not (d / "SHOT.WAV").exists()


def test_thumbs_cache_path_accepts_malformed_mtime(tmp_path, monkeypatch):
    from darkframe.engine import thumbs
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    p = str(tmp_path / "a.jpg")
    for bad in (float("nan"), float("inf"), None, "bad"):
        cp = thumbs.cached_thumb_path(p, bad, 100, 320)
        assert cp.endswith(".jpg")  # type: ignore[arg-type]
    assert thumbs.prune_cache("bad") == 0 or isinstance(thumbs.prune_cache("bad"), int)


def test_torch_compat_flip_gaussian_and_device_rebind(monkeypatch):
    torch = pytest.importorskip("torch")
    from darkframe.engine import gpu, gpu_ops, gpu_pipeline, ops, torch_compat as tc

    arr = np.arange(36, dtype=np.float32).reshape(3, 4, 3)
    t = tc.asarray(arr)
    assert np.array_equal(tc.asnumpy(tc.flip(t, axis=1)), arr[:, ::-1])
    assert np.array_equal(tc.asnumpy(tc.flip(t, axis=0)), arr[::-1, :])

    # Large-sigma gaussian_filter runs single-downsample separable path and matches finite bounds
    big = np.random.default_rng(9).random((160, 160, 3)).astype(np.float32)
    blurred = tc.asnumpy(tc.gaussian_filter(tc.asarray(big), (12.0, 12.0, 0.0), mode="reflect"))
    assert blurred.shape == big.shape and np.isfinite(blurred).all()
    assert float(blurred.min()) >= -1e-4 and float(blurred.max()) <= 1.0 + 1e-4

    # Full PyTorch CPU develop_gpu with flip_h, flip_v, and rot90+flip_h matches CPU pipeline
    monkeypatch.setenv("DARKFRAME_GPU", "1")
    monkeypatch.setenv("DARKFRAME_GPU_BACKEND", "torch")
    monkeypatch.setenv("DARKFRAME_TORCH_DEVICE", "cpu")
    gpu._reset_probe_for_tests()
    try:
        rgb = np.random.default_rng(11).uniform(0.1, 0.9, (64, 80, 3)).astype(np.float32)
        im = rawio.ImageData(rgb=rgb, is_raw=False, source_size=(80, 64), full_size=(80, 64))
        for g_patch in ({"flip_h": True}, {"flip_v": True}, {"rotation": 90, "flip_h": True, "flip_v": True}):
            adj = A.default_adjustments()
            adj["geometry"].update(g_patch)
            cpu_out = pipeline.develop(im, adj)
            gpu_out = gpu_pipeline.develop_gpu(im, adj)
            assert gpu_out.shape == cpu_out.shape
            assert float(np.max(np.abs(gpu_out - cpu_out))) < 1e-3, g_patch
        # _bind_backend invalidates cached tensors when target torch device string changes
        gpu_ops._SRGB_LUT_GPU = tc.asarray([0.0, 1.0])
        gpu_ops._BOUND_DEVICE = "fake:99"
        assert gpu_ops._bind_backend() is True
        assert gpu_ops._SRGB_LUT_GPU is None
        assert gpu_ops._BOUND_DEVICE == str(torch.device("cpu"))
        # Thread-safe cooldown helpers toggle cleanly
        gpu.note_success()
        assert gpu.in_cooldown() is False
        gpu.note_failure()
        gpu.note_failure()
        assert gpu.in_cooldown() is True
        gpu.note_success()
        assert gpu.in_cooldown() is False
    finally:
        gpu._reset_probe_for_tests()

