"""Regression tests for the 2026-12-25 full code-review findings."""
from __future__ import annotations

import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from darkframe.engine import auto_edit as AE
from darkframe.engine import export as exporter
from darkframe.engine import exifcopy, lens_profiles, ops, pipeline, rawio, thumbs
from darkframe.engine import service as svc_mod
from darkframe.model import adjustments as A
from darkframe.model import fileops
from darkframe.model import sidecar as SC
from darkframe.ui import printing

ROOT = Path(__file__).resolve().parent.parent
NEF = ROOT / "qa" / "sample_images" / "DSC_3497.NEF"


def test_default_preview_skips_raw_decode_and_falls_back(tmp_path, monkeypatch):
    if not NEF.exists():
        pytest.skip("sample NEF not present")
    called = {"raw": 0}

    def boom(*_a, **_k):
        called["raw"] += 1
        raise rawio.LoadError("simulated RAW decode failure")

    monkeypatch.setattr(svc_mod, "load_image", boom)
    svc = svc_mod.PreviewService(max_side=360)
    got = {}
    svc.developed.connect(lambda p, g, rgb, bef, meta: got.update(rgb=rgb, bef=bef, meta=dict(meta)))
    try:
        svc._gen = 1
        svc._work(1, svc._cache_epoch, 360, str(NEF), A.default_adjustments(), False)
        assert called["raw"] == 0
        assert got["meta"].get("original_preview") is True
        assert got["meta"].get("is_full_res") is False
        assert got["rgb"] is not None and got["rgb"].shape[0] > 0
        assert len(svc._cache) == 0
    finally:
        svc.shutdown(wait=True)


def test_embedded_preview_small_is_marked_scaled_and_display_referred():
    if not NEF.exists():
        pytest.skip("sample NEF not present")
    orig = rawio.load_embedded_preview(str(NEF), 360)
    assert orig is not None
    assert orig.meta.get("display_referred_srgb") is True
    assert orig.scaled is True
    assert max(orig.rgb.shape[:2]) <= 360


def test_pair_rename_move_batch_preserve_shared_companions(tmp_path):
    d = tmp_path / "pair"
    d.mkdir()
    nef, jpg = d / "IMG.NEF", d / "IMG.JPG"
    nef.write_bytes(b"raw")
    jpg.write_bytes(b"jpg")
    SC.write_sidecar(str(nef), rating=5)
    (d / "IMG.wav").write_bytes(b"wav")

    new = fileops.rename_file(str(nef), "IMG_edited")
    assert (d / "IMG.xmp").exists() and (d / "IMG_edited.xmp").exists()
    assert (d / "IMG_edited.wav").exists() and (d / "IMG.wav").exists()
    assert (SC.read_sidecar(str(jpg)) or {}).get("rating") == 5
    assert (SC.read_sidecar(new) or {}).get("rating") == 5

    # move one member: destination gets metadata; source sibling keeps its sidecar
    src2, dst2 = tmp_path / "move_src", tmp_path / "move_dst"
    src2.mkdir(); dst2.mkdir()
    nef2, jpg2 = src2 / "M.NEF", src2 / "M.JPG"
    nef2.write_bytes(b"raw"); jpg2.write_bytes(b"jpg")
    SC.write_sidecar(str(nef2), rating=4)
    (src2 / "M.wav").write_bytes(b"wav")
    moved = fileops.move_files([str(nef2)], str(dst2))
    assert moved
    assert (SC.read_sidecar(str(jpg2)) or {}).get("rating") == 4
    assert (SC.read_sidecar(moved[0][1]) or {}).get("rating") == 4
    assert (src2 / "M.wav").exists() and (dst2 / "M.wav").exists()

    # batch rename both members -> both destinations keep a sidecar copy
    b = tmp_path / "batch"; b.mkdir()
    bn, bj = b / "B.NEF", b / "B.JPG"
    bn.write_bytes(b"raw"); bj.write_bytes(b"jpg")
    SC.write_sidecar(str(bn), rating=3)
    res = fileops.batch_rename_files([str(bn), str(bj)], "Shot_{seq}")
    assert len(res) == 2
    for _src, dst in res:
        assert (SC.read_sidecar(dst) or {}).get("rating") == 3


def test_sidecar_utf16_partial_refusal_huge_orientation_and_dedicated(tmp_path):
    d = tmp_path / "sc"; d.mkdir()
    img = d / "u.NEF"; img.write_bytes(b"raw")
    xml = ('<?xml version="1.0" encoding="UTF-16"?>'
           '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
           'xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:darkframe="http://darkframe.local/ns/1.0/">'
           '<rdf:Description rdf:about="" xmp:Rating="4" xmp:Label="Red">'
           '<darkframe:Protected>true</darkframe:Protected></rdf:Description></rdf:RDF>')
    (d / "u.xmp").write_bytes(xml.encode("utf-16"))
    r = SC.read_sidecar(str(img))
    assert r and r["rating"] == 4 and r["label"] == 1 and r["protected"] is True
    SC.write_sidecar(str(img), rating=3)
    r2 = SC.read_sidecar(str(img))
    assert r2["rating"] == 3 and r2["label"] == 1 and r2["protected"] is True

    # Malformed sidecar: read partial, refuse destructive write, back up original.
    img2 = d / "m.NEF"; img2.write_bytes(b"raw")
    SC.write_sidecar(str(img2), protected=True, iptc={"title": "Fish & Chips"})
    sp = SC.sidecar_path(str(img2))
    Path(sp).write_text(Path(sp).read_text(encoding="utf-8").replace("Fish &amp; Chips", "Fish & Chips"),
                        encoding="utf-8")
    assert (SC.read_sidecar(str(img2)) or {}).get("partial") is True
    with pytest.raises(OSError):
        SC.write_sidecar(str(img2), rating=4)
    assert Path(sp + ".bad").exists()
    tr = fileops.trash_files([str(img2)])
    assert tr["skipped_protected"] == [str(img2)] and img2.exists()

    # Huge numeric rating must not raise.
    img3 = d / "h.NEF"; img3.write_bytes(b"raw")
    Path(SC.sidecar_path(str(img3))).write_text(
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/"><rdf:Description rdf:about="" xmp:Rating="'
        + "9" * 5000 + '"/></rdf:RDF>', encoding="utf-8")
    assert (SC.read_sidecar(str(img3)) or {}).get("rating") is None

    # mdat orientation is read and preserved on an unrelated write.
    img4 = d / "o.NEF"; img4.write_bytes(b"raw")
    SC.write_sidecar(str(img4), rating=4, orientation=6)
    assert SC.read_sidecar(str(img4))["orientation"] == 6
    SC.write_sidecar(str(img4), rating=5)
    assert SC.read_sidecar(str(img4))["orientation"] == 6

    # Dedicated sidecar is preferred and shared canonical is not deleted.
    img5, jpg5 = d / "pair.NEF", d / "pair.JPG"
    img5.write_bytes(b"raw"); jpg5.write_bytes(b"jpg")
    SC.write_sidecar(str(img5), rating=5)
    dedicated = d / "pair.NEF.xmp"
    dedicated.write_text(dedicated_text := Path(SC.sidecar_path(str(img5))).read_text(encoding="utf-8")
                         .replace('xmp:Rating="5"', 'xmp:Rating="2"'), encoding="utf-8")
    assert SC.read_sidecar(str(img5))["rating"] == 2
    SC.write_sidecar(str(img5), rating=3)
    assert SC.read_sidecar(str(img5))["rating"] == 3
    assert (SC.read_sidecar(str(jpg5)) or {}).get("rating") == 5


def test_adjustments_clamp_autoedit_preserve_and_robustness():
    adj = A.default_adjustments()
    adj["levels_curves"]["in_black"] = -1e300
    adj["light_color"]["dlighting_hs"] = 1e300
    adj["color_booster"]["amount"] = 1e300
    n = A.normalize(adj)
    assert n["levels_curves"]["in_black"] == 0.0
    assert n["light_color"]["dlighting_hs"] == 100.0
    assert n["color_booster"]["amount"] == 100.0

    base = A.default_adjustments()
    base["portrait"]["red_eye"] = {"auto": True, "regions": [{"x": 0.2, "y": 0.3, "r": 0.05}]}
    base["geometry"]["custom_aspect"] = [2.5, 1.0]
    base["enabled"]["lens"] = False
    rgb = np.full((64, 64, 3), 0.4, np.float32)
    prop = AE.propose_edits(rgb, "general", 100.0, base_adj=base)
    assert prop.adjustments["portrait"]["red_eye"]["auto"] is True
    assert prop.adjustments["portrait"]["red_eye"]["regions"]
    assert prop.adjustments["geometry"]["custom_aspect"] == [2.5, 1.0]
    assert prop.adjustments["enabled"]["lens"] is False
    # Non-numeric strength must fall back, not raise.
    prop2 = AE.propose_edits(rgb, "general", "abc")
    assert prop2.strength == AE.DEFAULT_STRENGTH == 60.0
    # 2-D grayscale analysis must not raise.
    AE.analyze_image(np.full((32, 32), 128, np.uint8), {})
    # natural skin softening is no longer a silent no-op
    rng = np.random.default_rng(3)
    face = np.clip(np.full((48, 48, 3), [0.80, 0.55, 0.42], np.float32) + rng.normal(0, 0.05, (48, 48, 3)), 0, 1).astype(np.float32)
    off = ops.apply_skin_softening(face, "off", {})
    nat = ops.apply_skin_softening(face, "natural", {})
    assert nat is not off and float(np.abs(nat - off).mean()) > 1e-5


def test_float_tiff_nan_inf_sanitized_and_histogram(tmp_path):
    arr = np.full((16, 16), 0.5, np.float32)
    arr[0, 0] = np.nan
    arr[0, 1] = np.inf
    p = tmp_path / "float.tif"
    try:
        Image.fromarray(arr, mode="F").save(p)
    except Exception as e:
        pytest.skip(f"Pillow float TIFF write unavailable: {e}")
    img = rawio.load_image(str(p))
    assert np.all(np.isfinite(img.rgb))
    out = pipeline.develop(img, None)
    assert np.all(np.isfinite(out))
    h = pipeline.histogram(np.array([[[np.nan, 0.5, np.inf]]], dtype=np.float32))
    assert all(np.all(np.isfinite(np.asarray(v))) for v in h.values())


def test_gray_point_inverse_geometry_matches_forward():
    H, W = 100, 200
    src = np.zeros((H, W, 3), np.float32)
    src[50, 50] = 1.0
    geom = {**A.default_adjustments()["geometry"], "straighten": 20.0, "perspective_h": 30.0}
    out = ops.apply_geometry(src, geom, {"width": W, "height": H})
    ys, xs = np.unravel_index(out[..., 0].argmax(), out[..., 0].shape)
    ix, iy = pipeline._inv_geometry_point(xs / W, ys / H, geom, img_w=W, img_h=H)
    assert abs(ix - 0.2525) < 0.015 and abs(iy - 0.505) < 0.015


def test_export_gps_without_exif_and_metadata_limits(tmp_path):
    src = tmp_path / "src.jpg"
    meta = {"make": "NIKON", "model": "T", "gps_lat": 51.5, "gps_lon": -0.12, "gps_alt": 12.3}
    exif = b"Exif\x00\x00" + exifcopy.build_exif(meta, 64, 48)
    Image.new("RGB", (64, 48), (100, 120, 140)).save(src, "JPEG", exif=exif)
    SC.write_sidecar(str(src), rating=4)
    out = tmp_path / "out.jpg"
    exporter.export_image(str(src), str(out), None, fmt="jpeg", apply_adjustments=False,
                          copy_exif=False, copy_iptc=True, copy_gps=True)
    with Image.open(out) as im:
        xmp = im.info.get("xmp") or b""
    assert b"GPSLatitude" in xmp

    # Long EXIF description is truncated so JPEG save doesn't abort.
    exif_b = exifcopy.build_exif({}, 64, 48, "srgb", iptc={"title": "A" * 70000})
    assert len(exif_b) < 65535

    # Oversized XMP in JPEG raises clearly; PNG keeps it.
    kw = "K" * 70000
    SC.write_sidecar(str(src), rating=3, iptc={"title": "short", "keywords": [kw]})
    with pytest.raises(exporter.ExportError, match="too large"):
        exporter.export_image(str(src), str(tmp_path / "big.jpg"), None, fmt="jpeg", apply_adjustments=False)
    png_out = tmp_path / "big.png"
    exporter.export_image(str(src), str(png_out), None, fmt="png", apply_adjustments=False)
    with Image.open(png_out) as im:
        assert len(im.info.get("xmp") or b"") > 65000


def test_lens_lookup_requires_model_match(tmp_path):
    assert lens_profiles.lookup_lens_profile("UNKNOWN LENS", 50.0, 50.0, 50.0) is None
    assert lens_profiles.lookup_lens_profile("", 50.0, 50.0, 50.0) is None
    p = lens_profiles.lookup_lens_profile("NIKON AF-S 16-35mm f/4G ED VR", 16.0, 16.0, 35.0)
    assert p is None or "16-35" in p.matched_name


def test_thumb_cache_key_uses_fractional_mtime(tmp_path):
    p = str(tmp_path / "x.jpg")
    k1 = thumbs._key(p, 1700000000.10, 679, 32)
    k2 = thumbs._key(p, 1700000000.90, 679, 32)
    assert k1 != k2
    assert thumbs.cached_thumb_path(p, 1700000000.10, 679, 32) != thumbs.cached_thumb_path(p, 1700000000.90, 679, 32)


def test_photoinfo_refuses_source_overwrite_and_is_atomic(tmp_path):
    from darkframe.engine import photoinfo
    img = tmp_path / "photo.jpg"
    Image.new("RGB", (16, 16), (80, 90, 100)).save(img)
    before = img.read_bytes()
    with pytest.raises(ValueError):
        photoinfo.write_photo_info([str(img)], str(img))
    assert img.read_bytes() == before
    dest = tmp_path / "info.csv"
    photoinfo.write_photo_info([str(img)], str(dest))
    assert dest.exists() and dest.read_text(encoding="utf-8-sig").startswith("File,Camera")


def test_printing_target_rect_extreme_values_finite():
    for args in ((10, 10, 100, 100, "actual", 1e-320, 300),
                 (1e308, 1e308, 1e308, 1e308, "actual", 1e-320, 300),
                 (4000, 3000, 800, 800, "fit", 300, 300)):
        r = printing.target_rect(*args)
        vals = (r.x(), r.y(), r.width(), r.height())
        assert all(math.isfinite(v) for v in vals)
        assert r.width() >= 0 and r.height() >= 0


def test_export_filename_unknown_tokens_with_dash_and_dot():
    for tmpl in ("{name}-{foo-bar}", "{name}-{foo.bar}", "{name}-{unknown}"):
        out = exporter.render_filename_template(tmpl, "DSC_3497.NEF")
        assert "{" not in out and "}" not in out


def test_find_ticoraw_ignores_relative_cwd_candidate(tmp_path, monkeypatch):
    fake = tmp_path / "ticoraw.exe"
    fake.write_bytes(b"not an executable")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DARKFRAME_TICORAW", "relative/ticoraw.exe")
    found = rawio.find_ticoraw()
    assert found is None or os.path.isabs(found)
    assert found != str(fake)

def test_dust_off_runs_before_lens_distortion_stage():
    from darkframe.engine import pipeline as pipe
    H, W = 180, 240
    img = np.full((H, W, 3), 0.65, np.float32)
    img[90:95, 120:125] = 0.05
    im = rawio.ImageData(rgb=img, is_raw=False, camera_wb=(1, 1, 1, 1),
                         daylight_wb=(1, 1, 1, 1), source_size=(W, H), full_size=(W, H),
                         scaled=False, meta={})
    ref = np.full((H, W, 3), 0.65, np.float32)
    ref[90:95, 120:125] = 0.05  # dust specks in the reference define the sensor mask
    adj_clean = A.default_adjustments()
    adj_clean["lens"]["distortion"] = 60.0
    adj_dust = A.default_adjustments()
    adj_dust["lens"]["distortion"] = 60.0
    adj_dust["retouch"]["dust_off"] = {"ref": "dummy", "intensity": 90.0}
    without = pipe.develop(im, adj_clean, dust_ref=None)
    with_dust = pipe.develop(im, adj_dust, dust_ref=ref)
    # Without dust removal the warped speck stays dark; with dust removed first
    # (before the lens remap) it is inpainted and no dark speck remains.
    assert float(without.min()) < 0.4
    assert float(with_dust.min()) > float(without.min()) + 0.25


@pytest.mark.parametrize("angle,ph,pv", [(0, 100, 100), (45, 60, -100), (40, 100, -100)])
def test_geometry_extreme_fit_never_collapses_to_flat_smear(angle, ph, pv):
    H, W = 160, 200
    y, x = np.mgrid[0:H, 0:W]
    img = np.stack([x / W, y / H, (x + y) / (W + H)], -1).astype(np.float32)
    geom = {**A.default_adjustments()["geometry"], "straighten": angle,
            "perspective_h": ph, "perspective_v": pv}
    out = ops.apply_geometry(img, geom, {"width": W, "height": H})
    assert out.shape == (H, W, 3) and np.all(np.isfinite(out))
    assert float(out.std(axis=(0, 1)).mean()) > 0.04


def test_batch_rename_keeps_shared_sidecar_for_heic_sibling(tmp_path):
    d = tmp_path / "heic"; d.mkdir()
    nef, heic = d / "IMG.NEF", d / "IMG.HEIC"
    nef.write_bytes(b"raw"); heic.write_bytes(b"heic")
    SC.write_sidecar(str(nef), rating=5, label=2, protected=True)
    res = fileops.batch_rename_files([str(nef)], "Shot_{seq}")
    assert len(res) == 1
    assert (d / "IMG.xmp").exists()
    sib = SC.read_sidecar(str(heic))
    assert sib and sib["rating"] == 5 and sib["protected"] is True
    assert (SC.read_sidecar(res[0][1]) or {})["rating"] == 5


def test_move_files_rollback_preserves_shared_sidecar(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir(); dst.mkdir()
    pn, pj = src / "P.NEF", src / "P.JPG"
    qn = src / "Q.NEF"
    for f in (pn, pj, qn):
        f.write_bytes(b"x")
    SC.write_sidecar(str(pn), rating=5)
    real_move = fileops.shutil.move

    def flaky(a, b):
        if os.path.basename(a) == "Q.NEF":
            raise PermissionError("simulated lock")
        return real_move(a, b)

    monkeypatch.setattr(fileops.shutil, "move", flaky)
    with pytest.raises(PermissionError):
        fileops.move_files([str(pn), str(pj), str(qn)], str(dst))
    assert (src / "P.xmp").exists()
    assert (SC.read_sidecar(str(pj)) or {}).get("rating") == 5
    assert (SC.read_sidecar(str(pn)) or {}).get("rating") == 5
    assert not list(src.glob(".darkframe_ren_*"))


def test_batch_rename_rollback_leaves_no_temp_sidecar(tmp_path, monkeypatch):
    d = tmp_path / "rb"; d.mkdir()
    nef, jpg = d / "P.NEF", d / "P.JPG"
    nef.write_bytes(b"r"); jpg.write_bytes(b"j")
    SC.write_sidecar(str(nef), rating=5)
    real_rename = fileops.os.rename
    state = {"fired": False}

    def flaky(a, b):
        if (not state["fired"] and os.path.basename(a).startswith(".darkframe_ren_")
                and a.endswith(".JPG")):
            state["fired"] = True
            raise PermissionError("simulated failure")
        return real_rename(a, b)

    monkeypatch.setattr(fileops.os, "rename", flaky)
    with pytest.raises(PermissionError):
        fileops.batch_rename_files([str(nef), str(jpg)], "Shot_{seq}", start_seq=1)
    assert not list(d.glob(".darkframe_ren_*"))
    assert (d / "P.xmp").exists() and (SC.read_sidecar(str(jpg)) or {}).get("rating") == 5


def test_sidecar_decimal_rating_is_accepted_and_not_partial(tmp_path):
    d = tmp_path / "dec"; d.mkdir()
    img = d / "R.NEF"; img.write_bytes(b"raw")
    xml = ('<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
           'xmlns:xmp="http://ns.adobe.com/xap/1.0/"><rdf:Description rdf:about="" '
           'xmp:Rating="4.5" xmp:Label="Blue Jay"/></rdf:RDF>')
    (d / "R.xmp").write_text(xml, encoding="utf-8")
    r = SC.read_sidecar(str(img))
    assert r["rating"] == 4 and not r.get("partial")
    SC.write_sidecar(str(img), rating=3)
    r2 = SC.read_sidecar(str(img))
    assert r2["rating"] == 3 and r2.get("foreign_label") == "Blue Jay"


def test_adjustments_normalize_survives_huge_integer_overflows():
    huge = 10 ** 400
    n = A.normalize({"exposure": {"ev": huge}, "levels_curves": {"rgb": [[huge, 0], [255, 255]]}})
    assert n["exposure"]["ev"] == 0.0
    assert A.is_default({"exposure": {"ev": huge}}) is True


def test_catalog_memory_thread_and_case_insensitive_paths(tmp_path):
    import threading
    cat = svc_cat = __import__("darkframe.model.catalog", fromlist=["Catalog"])
    mem = cat.Catalog(":memory:")
    mem.add_folder("X")
    out = {}
    def worker():
        try:
            out["recent"] = mem.recent_folders()
        except Exception as e:
            out["err"] = repr(e)
    t = threading.Thread(target=worker); t.start(); t.join()
    assert out.get("recent") == ["X"], out

    c = cat.Catalog(str(tmp_path / "case.db"))
    upper = r"C:\Pics\CaseTest\A.NEF"
    lower = r"c:\pics\casetest\A.NEF"
    rec = cat.FileRecord(path=upper, folder=r"C:\Pics\CaseTest", name="A.NEF", ext="nef")
    c.upsert_file(rec)
    c.upsert_file(cat.FileRecord(path=lower, folder=r"c:\pics\casetest", name="A.NEF", ext="nef"))
    c.add_folder(r"C:\Pics\CaseTest"); c.add_folder(r"c:\pics\casetest")
    aid = c.create_album("Trip")
    c.add_to_album(aid, [upper]); c.add_to_album(aid, [lower])
    assert len(c.list_folder(r"c:\pics\casetest")) == 1
    assert len(c.recent_folders()) == 1
    assert len(c.album_paths(aid)) == 1
    assert c.get(lower) is not None
    c.close(); mem.close()


def test_export_presets_long_names_collisions_and_unwritable_root(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    f1 = exporter.save_export_preset("A" * 300, {"quality": 90})
    assert f1.exists() and len(f1.name) <= 110
    assert exporter.list_export_presets()
    exporter.save_export_preset("A/B", {"quality": 80})
    with pytest.raises(OSError):
        exporter.save_export_preset("A?B", {"quality": 70})
    # app-data root points at a regular file -> read/lookup paths must not raise
    bad = tmp_path / "not_a_dir"
    bad.write_text("x", encoding="utf-8")
    monkeypatch.setenv("LOCALAPPDATA", str(bad))
    assert exporter.list_export_presets() == []
    from darkframe.engine import lens_profiles as LP
    assert LP.lookup_lens_profile("AF-S NIKKOR 50mm f/1.8G", 50.0, 50.0, 50.0) is not None
    from darkframe import logging_setup
    assert logging_setup.read_recent_log() == ""
    assert thumbs.cache_dir()


def test_lensfun_multiple_calibrations_and_poly5(tmp_path):
    from darkframe.engine import lens_profiles as LP
    xml = """<?xml version="1.0"?><lensdatabase><lens>
      <maker>TestMaker</maker><model>TestZoom 24-70mm f/2.8</model>
      <calibration>
        <distortion model="ptlens" focal="24" a="0.0" b="-0.01" c="0.0"/>
      </calibration>
      <calibration>
        <distortion model="poly5" focal="70" k1="-0.02" k2="0.001"/>
      </calibration>
    </lens></lensdatabase>"""
    p = tmp_path / "test.xml"; p.write_text(xml, encoding="utf-8")
    profs = LP.load_lensfun_xml(p)
    assert len(profs) == 1
    pts = profs[0]["points"]
    assert len(pts) == 2
    by_fl = {pt[0]: pt for pt in pts}
    assert by_fl[24.0][2] == pytest.approx(-0.01)
    assert by_fl[70.0][1] == pytest.approx(0.001)
    assert by_fl[70.0][2] == pytest.approx(-0.02)


def test_exifcopy_truncates_long_creator_copyright_and_lens(tmp_path):
    meta = {"make": "NIKON", "model": "T", "lens": "L" * 70000, "gps_lat": 51.5, "gps_lon": -0.12}
    exif = exifcopy.build_exif(meta, 16, 16, iptc={"creator": "C" * 70000, "copyright": "R" * 70000})
    assert len(exif) < 65535
    src = tmp_path / "long.jpg"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(src)
    # IPTC strings big enough to overflow the 64 KiB EXIF block if untruncated,
    # but still within the JPEG XMP limit so the export itself succeeds.
    SC.write_sidecar(str(src), iptc={"creator": "C" * 10000, "copyright": "R" * 10000})
    exporter.export_image(str(src), str(tmp_path / "out.jpg"), None, fmt="jpeg", apply_adjustments=False)
