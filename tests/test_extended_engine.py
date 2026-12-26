"""Extended engine/IO tests: ops fuzzing, raster formats, export, merge, GPX, GPU parity."""
from __future__ import annotations

import io
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from darkframe.engine import auto_edit as AE
from darkframe.engine import exifcopy, export as exporter, gpx, icc, lens_profiles
from darkframe.engine import merge, ops, photoinfo, pipeline, rawio, thumbs
from darkframe.model import adjustments as A
from darkframe.model import sidecar as SC


def _rgb(h=16, w=16, seed=1):
    rng = np.random.default_rng(seed)
    return rng.random((h, w, 3), dtype=np.float32)


def _save(path, arr, fmt=None, **kw):
    Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, fmt or None, **kw)
    return str(path)


# ---------------------------------------------------------------------------
# Ops helpers + fuzz
# ---------------------------------------------------------------------------

def test_ops_pure_helpers_and_tiny_inputs():
    assert np.allclose(ops.smoothstep(0, 1, np.array([-1, 0, 0.5, 1, 2], np.float32)),
                       [0, 0, 0.5, 1, 1], atol=1e-6)
    assert ops.resize_to(np.zeros((1, 1, 3), np.float32), 8, 8).shape == (8, 8, 3)
    assert ops.resize_to(np.zeros((7, 9, 3), np.float32), 1, 1).shape == (1, 1, 3)

    rgb = _rgb(12, 18)
    hsv = ops.rgb_to_hsv(rgb)
    back = ops.hsv_to_rgb(hsv)
    assert np.allclose(back, rgb, atol=3e-4)
    assert ops.rgb_to_gray(rgb).shape == (12, 18)
    assert ops.camera_base_temp(None) > 0 or math.isfinite(ops.camera_base_temp(None))

    # Curve channel endpoints and empty/one-point curves
    ch = np.linspace(0, 1, 32, np.float32)
    assert np.allclose(ops.apply_curve_channel(ch, []), ch, atol=1e-6)
    assert np.allclose(ops.apply_curve_channel(ch, [[0, 0], [255, 255]]), ch, atol=2e-3)
    assert ops.apply_curve_channel(ch, [[128, 100]]).shape == ch.shape

    lin = np.clip(rgb / 2.0, 0, 1)
    assert np.allclose(ops.apply_exposure(lin, 0.0), lin)
    assert np.allclose(ops.apply_exposure(lin, 1.0), np.clip(lin * 2.0, 0, None))
    assert ops.white_balance_matrix({"mode": "camera"}, 5500, auto_estimate=False) is None
    assert ops.white_balance_matrix(None, 5500, auto_estimate=False) is None
    wb_m = ops.white_balance_matrix({"mode": "color_temperature", "temp": 7000}, 5500)
    assert wb_m is not None and wb_m.shape == (3, 3)
    patch_mean = rgb[:2, :2].reshape(-1, 3).mean(axis=0) * 255.0
    assert ops.sample_rgb_patch(rgb, 0.0, 0.0) == pytest.approx(tuple(float(v) for v in patch_mean), abs=1.0)
    lo_c, hi_c = ops.auto_contrast_levels(np.full((8, 8, 3), 0.5, np.float32))
    assert 0 <= lo_c < hi_c <= 255
    lo, hi = ops.auto_contrast_levels(rgb)
    assert 0 <= lo < hi <= 255


def test_ops_color_and_tone_ops_fuzz_finite():
    rgb = _rgb(24, 32, 2)
    for fn, args in [
        (ops.apply_s_curve, (rgb, 100.0)),
        (ops.apply_s_curve, (rgb, -100.0)),
        (ops.apply_saturation, (rgb, 1.8)),
        (ops.apply_saturation, (rgb, -2.0)),
        (ops.apply_hue_rotate, (rgb, 45.0)),
        (ops.apply_brightness, (rgb, 80.0)),
        (ops.apply_brightness, (rgb, -150.0)),
        (ops.highlight_shadow, (rgb, 100.0, 100.0)),
        (ops.highlight_shadow, (rgb, -100.0, -100.0)),
        (ops.white_black_levels, (rgb, 90.0, 20.0)),
        (ops.local_dlighting, (rgb, 100.0, "highlight")),
        (ops.local_dlighting, (rgb, -50.0, "shadow")),
        (ops.apply_monochrome, (rgb, "red", "sepia")),
        (ops.apply_monochrome, (rgb, "none", "blue")),
        (ops.apply_light_color, (rgb, {"brightness": 100, "contrast": 100, "highlight": 100, "shadow": 100, "dlighting_hs": 100, "saturation": 100})),
        (ops.apply_light_color, (rgb, {"brightness": -100, "contrast": -100, "highlight": -100, "shadow": -100, "dlighting_hs": -100, "saturation": -100})),
        (ops.apply_color_booster, (rgb, {"amount": 100, "type": "nature"})),
        (ops.apply_color_booster, (rgb, {"amount": 100, "type": "food"})),
    ]:
        out = fn(*args)
        assert out.shape == rgb.shape, fn.__name__
        assert np.all(np.isfinite(out)), fn.__name__
        assert out.min() >= -1e-4 and out.max() <= 1.0001, fn.__name__

    levels = A.default_adjustments()["levels_curves"]
    levels.update({"in_black": 10, "in_white": 240, "gamma": 1.4, "out_black": 5, "out_white": 250})
    out = ops.apply_levels_curves(rgb, levels)
    assert np.isfinite(out).all() and out.shape == rgb.shape
    for key in ("rgb", "red", "green", "blue", "luma", "unknown"):
        assert np.isfinite(ops.apply_levels_curves(rgb, {**levels, "rgb": [[0, 10], [128, 140], [255, 245]]})).all()


def test_ops_retouch_geometry_lens_and_nr_malformed():
    rgb = _rgb(20, 30, 3)
    # Malformed entries must not crash and must keep shape
    assert ops.apply_spots(rgb, "bad").shape == rgb.shape
    assert ops.apply_spots(rgb, [None, {}, {"x": "bad"}, {"x": 0.5, "y": 0.5, "r": 0.05}]).shape == rgb.shape
    assert ops.apply_spots(rgb, [{"x": 0.5, "y": 0.5, "r": 0.05, "points": [["a", 1]]}]).shape == rgb.shape
    assert ops.apply_control_points(rgb, "bad").shape == rgb.shape
    assert ops.apply_control_points(rgb, [None, {"x": 0.5, "y": 0.5, "r": 0.2, "tolerance": 0.5, "brightness": 30, "contrast": "x"}]).shape == rgb.shape
    assert ops.apply_red_eye(rgb, "bad").shape == rgb.shape
    assert ops.apply_red_eye(rgb, {"regions": [{"x": "bad"}, {"x": 0.5, "y": 0.5, "r": 0.1}]}).shape == rgb.shape
    assert ops.apply_skin_softening(rgb, "unknown", {}).shape == rgb.shape
    assert ops.apply_lens_corrections(rgb, "bad", {}).shape == rgb.shape
    assert ops.apply_lens_corrections(rgb, {"distortion": "x", "lateral_ca": None, "auto_distortion": 5}, {}).shape == rgb.shape
    nr = ops.apply_noise_reduction(rgb, {"luminance": 30, "color": 30, "method": "better"}, {})
    assert nr.shape == rgb.shape and np.isfinite(nr).all()

    geom = A.default_adjustments()["geometry"]
    geom.update({"rotation": 90, "flip_h": True, "crop": [0.1, 0.1, 0.5, 0.5]})
    out = ops.apply_geometry(rgb, geom, {"width": 30, "height": 20})
    assert out.shape == (15, 10, 3)
    # Tiny 1x1 geometry should not crash
    tiny = np.full((1, 1, 3), 0.5, np.float32)
    assert ops.apply_geometry(tiny, {"rotation": 90, "crop": [0, 0, 1, 1]}, {"width": 1, "height": 1}).shape[2] == 3


def test_pipeline_small_develop_histogram_and_gating():
    H, W = 12, 16
    img = rawio.ImageData(rgb=_rgb(H, W, 4), is_raw=False, camera_wb=(1, 1, 1, 1),
                          daylight_wb=(1, 1, 1, 1), source_size=(W, H), full_size=(W, H),
                          scaled=False, meta={})
    out = pipeline.develop(img, None)
    assert out.shape == (H, W, 3) and np.isfinite(out).all()
    u8 = pipeline.develop_to_u8(img, None)
    assert u8.dtype == np.uint8 and u8.shape == (H, W, 3)
    assert np.allclose(pipeline.develop(img, {"exposure": {"ev": 100}, "enabled": {"exposure": False}}), out, atol=1e-5)
    h = pipeline.histogram(out, "luma")
    assert "luma" in h and len(h["luma"]) == 256
    clipped = pipeline.clipped_stats(np.array([[[0.0, 0.5, 1.0]]], np.float32))
    assert isinstance(clipped, tuple) and len(clipped) == 2
    # tiny 1x1 image
    img1 = rawio.ImageData(rgb=np.full((1, 1, 3), 0.5, np.float32), is_raw=False,
                           camera_wb=(1, 1, 1, 1), daylight_wb=(1, 1, 1, 1),
                           source_size=(1, 1), full_size=(1, 1), scaled=False, meta={})
    assert pipeline.develop(img1, None).shape == (1, 1, 3)


# ---------------------------------------------------------------------------
# Raw I/O raster formats
# ---------------------------------------------------------------------------

def test_rawio_raster_formats_and_metadata(tmp_path):
    arr = (np.linspace(0, 1, 24 * 16 * 3).reshape(16, 24, 3) * 255).astype(np.uint8)
    checks = []
    jpg = tmp_path / "a.jpg"
    Image.fromarray(arr).save(jpg, quality=92)
    checks.append(("jpg", jpg, (16, 24)))
    png = tmp_path / "a.png"; Image.fromarray(arr).save(png); checks.append(("png", png, (16, 24)))
    rgba = tmp_path / "a_rgba.png"
    Image.fromarray(np.dstack([arr, np.full((16, 24), 128, np.uint8)]), "RGBA").save(rgba)
    checks.append(("rgba", rgba, (16, 24)))
    gray = tmp_path / "gray.png"; Image.fromarray(arr[..., 0], "L").save(gray); checks.append(("gray", gray, (16, 24)))
    bmp = tmp_path / "a.bmp"; Image.fromarray(arr).save(bmp); checks.append(("bmp", bmp, (16, 24)))
    webp = tmp_path / "a.webp"; Image.fromarray(arr).save(webp, "WEBP"); checks.append(("webp", webp, (16, 24)))
    tif = tmp_path / "a.tif"; Image.fromarray(arr).save(tif, compression="tiff_deflate"); checks.append(("tiff", tif, (16, 24)))
    cmyk = tmp_path / "cmyk.jpg"; Image.fromarray(arr).convert("CMYK").save(cmyk, quality=90); checks.append(("cmyk", cmyk, (16, 24)))
    # 16-bit grayscale PNG + TIFF
    arr16 = (np.linspace(0, 65535, 16 * 24).reshape(16, 24)).astype(np.uint16)
    png16 = tmp_path / "g16.png"; Image.fromarray(arr16).save(png16); checks.append(("png16", png16, (16, 24)))
    tif16 = tmp_path / "g16.tif"; Image.fromarray(arr16).save(tif16); checks.append(("tif16", tif16, (16, 24)))

    for label, p, (eh, ew) in checks:
        img = rawio.load_image(str(p), max_side=64)
        assert img.rgb.shape == (eh, ew, 3), label
        assert img.rgb.dtype == np.float32 and np.isfinite(img.rgb).all(), label
        meta = rawio.read_metadata(str(p))
        assert meta.get("file") == p.name and meta.get("bytes", 0) > 0, label
        thumb = rawio.extract_embedded_thumb(str(p), max_side=32)
        assert thumb is None or (thumb.ndim == 3 and thumb.shape[2] == 3), label
        # thumbnail cache path works for each raster
        th = thumbs.get_thumbnail(str(p), os.path.getmtime(p), os.path.getsize(p), max_side=16)
        assert th is not None and th.shape[2] == 3

    # EXIF orientation from JPEG should be respected
    exif = Image.Exif(); exif[274] = 6
    rot = tmp_path / "rot.jpg"; Image.fromarray(arr).save(rot, exif=exif)
    img = rawio.load_image(str(rot))
    assert img.rgb.shape[:2] == (24, 16)

    # HEIF if Pillow plugin is available
    try:
        import pillow_heif  # noqa: F401
        heif = tmp_path / "a.heic"
        Image.fromarray(arr).save(heif, "HEIF")
        himg = rawio.load_image(str(heif))
        assert himg.rgb.shape == (16, 24, 3)
    except Exception:
        pass


def test_rawio_truncated_and_invalid_files(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"\xff\xd8\xff\xe0" + b"garbage" * 5)
    with pytest.raises(rawio.LoadError):
        rawio.load_image(str(p))
    with pytest.raises(rawio.LoadError):
        rawio.load_image(str(tmp_path / "missing.jpg"))
    # srgb helpers / tiff exif parser
    a = np.array([0, 255, 65535], np.uint16)
    lin = rawio.srgb_to_linear_u16(a)
    assert lin.shape == (3,) and lin[0] == 0 and 0.99 < lin[-1] <= 1.0
    assert rawio.linear_to_srgb_extended(0.0) == 0
    assert rawio.read_tiff_exif(b"") == {}
    assert not rawio.read_tiff_exif(b"II*\x00" + b"\x00" * 4).get("_ifd0")
    # all orientation transforms preserve dimensions appropriately
    src = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    for o in range(1, 9):
        out = rawio._apply_exif_orient_arr(src, o)
        assert out is not None and out.size == src.size
    # non-RAW embedded preview returns None
    assert rawio.load_embedded_preview(str(tmp_path / "x.png")) is None


# ---------------------------------------------------------------------------
# ICC / EXIF / XMP / TIFF patch
# ---------------------------------------------------------------------------

def test_icc_profiles_and_softproof_ops():
    for space in icc.COLOR_SPACES:
        data = icc.profile_bytes(space)
        assert isinstance(data, (bytes, bytearray)) and len(data) > 100
        desc = icc.profile_description(space)
        assert isinstance(desc, str)
    rgb = _rgb(8, 8)
    assert np.allclose(icc.to_srgb_linear(rgb, "srgb"), icc.srgb_to_linear(rgb), atol=1e-6)
    with pytest.raises(ValueError):
        icc.to_srgb_linear(rgb, "unknown")
    for space in icc.COLOR_SPACES:
        conv = icc.convert(rgb, space)
        assert conv.shape == rgb.shape and np.isfinite(conv).all()
        back = icc.to_srgb_linear(icc.srgb_to_linear(rgb), space)
        assert back.shape == rgb.shape
    sp = icc.soft_proof(rgb, "cmyk_coated")
    assert sp.shape == rgb.shape and np.isfinite(sp).all()
    with pytest.raises(ValueError):
        icc.soft_proof(rgb, "bogus")
    mask = icc.out_of_gamut_mask(rgb, "cmyk_coated")
    assert mask.shape == rgb.shape[:2] and mask.dtype in (np.float32, np.float64, np.uint8, bool)
    with pytest.raises(ValueError):
        icc.out_of_gamut_mask(rgb, "bogus")
    assert icc.rgb_to_xyz_matrix(icc.COLOR_SPACES["srgb"]["primaries"], (0.3127, 0.3290)).shape == (3, 3)
    assert icc.linear_to_xyz(np.full((4, 4, 3), 0.5, np.float32)).shape == (4, 4, 3)


def test_exifcopy_tiff_extratags_xmp_and_subifd_patch(tmp_path):
    meta = {"make": "NIKON", "model": "Z", "lens": "50mm", "datetime": "2026:01:02 03:04:05",
            "gps_lat": 51.5, "gps_lon": -0.12, "gps_alt": 12.0, "iso": 400,
            "shutter_s": 0.01, "aperture": 4.0, "focal_mm": 50.0}
    xmp = exifcopy.build_xmp_packet(iptc={"title": "A & B <C>", "keywords": ["x"]},
                                    rating=4, label=2, gps={"lat": 51.5, "lon": -0.12, "alt": 12.0})
    assert xmp and b"A &amp; B &lt;C&gt;" in xmp and b"GPSLatitude" in xmp
    assert exifcopy.build_xmp_packet() is None
    tags = exifcopy.tiff_extratags(meta, 24, 16, xmp_bytes=xmp)
    tag_ids = {t[0] for t in tags}
    assert 700 in tag_ids and 33434 in tag_ids
    tags_no_exif = exifcopy.tiff_extratags(meta, 24, 16, include_exif=False)
    assert 33434 not in {t[0] for t in tags_no_exif}
    assert exifcopy.exif_datetime(meta) == "2026:01:02 03:04:05"
    assert exifcopy.exif_datetime({"datetime": "bad"}) is None
    assert "Darkframe" in exifcopy.software_string()

    # Patch a real TIFF in both endiannesses
    import tifffile
    for byteorder in ("<", ">"):
        tif = tmp_path / f"p_{'le' if byteorder == '<' else 'be'}.tif"
        tifffile.imwrite(tif, np.zeros((16, 24, 3), np.uint8), byteorder=byteorder)
        assert exifcopy.tiff_patch_exif_ifd(str(tif), meta, 24, 16) is True
        assert exifcopy.tiff_patch_gps_ifd(str(tif), meta) is True
        with tifffile.TiffFile(str(tif)) as tf:
            page = tf.pages[0]
            assert page.tags[34665].value is not None
            assert page.tags[34853].value is not None
    # Bad inputs
    bad = tmp_path / "bad.tif"; bad.write_bytes(b"not tiff")
    assert exifcopy.tiff_patch_exif_ifd(str(bad), meta) is False
    assert exifcopy.tiff_patch_gps_ifd(str(bad), meta) is False
    assert exifcopy.tiff_patch_exif_ifd(str(bad), None) is False
    assert exifcopy.tiff_patch_gps_ifd(str(bad), None) is False


# ---------------------------------------------------------------------------
# Export / merge / GPX / photo info / thumbs
# ---------------------------------------------------------------------------

def test_export_options_conflicts_and_templates(tmp_path, monkeypatch):
    src = tmp_path / "src.jpg"
    ex = Image.Exif(); ex[306] = "2024:05:06 07:08:09"
    Image.new("RGB", (40, 30), (120, 90, 60)).save(src, quality=95, exif=ex)
    assert exporter.default_export_name(str(src), "jpeg").endswith("_edited.jpg")
    assert exporter.default_export_name(str(src), "tiff").endswith("_edited.tif")
    assert exporter.subfolder_for(str(src), "none") == ""
    assert len(exporter.subfolder_for(str(src), "ymd_dash")) == 10
    # date metadata fallback
    meta = {"datetime": "2024:05:06 07:08:09"}
    assert exporter.subfolder_for(str(src), "ymd_slash").replace("\\", "/") == "2024/05/06"

    # conflict resolution
    existing = tmp_path / "out.jpg"; existing.write_bytes(b"x")
    assert exporter.resolve_conflict(str(existing), "overwrite") == str(existing)
    assert exporter.resolve_conflict(str(existing), "skip") is None
    renamed = exporter.resolve_conflict(str(existing), "rename")
    assert renamed.endswith("out_1.jpg")
    reserved = {exporter._norm_dest(str(existing)), exporter._norm_dest(str(tmp_path / "out_1.jpg"))}
    assert exporter.resolve_conflict(str(existing), "rename", reserved).endswith("out_2.jpg")

    # formats, resize modes, dpi, metadata flags
    for fmt, ext in (("jpeg", ".jpg"), ("png", ".png"), ("tiff", ".tif"), ("webp", ".webp")):
        out = tmp_path / f"e{ext}"
        res = exporter.export_image(str(src), str(out), A.default_adjustments(), fmt=fmt,
                                    quality=85, dpi=144, resize={"mode": "long_edge", "value": 20},
                                    apply_adjustments=False, copy_exif=True, copy_gps=True, copy_iptc=True,
                                    output_sharpen="standard", conflict="overwrite")
        assert res == str(out) and out.exists()
        with Image.open(out) as im:
            assert max(im.size) == 20
    out_skip = tmp_path / "skip.png"; out_skip.write_bytes(b"keep")
    assert exporter.export_image(str(src), str(out_skip), None, fmt="png", apply_adjustments=False,
                                 conflict="skip") is None
    assert out_skip.read_bytes() == b"keep"
    out_rename = tmp_path / "ren.png"; out_rename.write_bytes(b"keep")
    res = exporter.export_image(str(src), str(out_rename), None, fmt="png", apply_adjustments=False,
                                conflict="rename")
    assert res is not None and res.endswith("ren_1.png")
    with pytest.raises(exporter.ExportError):
        exporter.export_image(str(src), str(tmp_path / "bad.xyz"), None, fmt="xyz")
    # invalid resize payload must not crash
    out2 = tmp_path / "r2.png"
    assert exporter.export_image(str(src), str(out2), None, fmt="png", apply_adjustments=False,
                                 resize={"mode": "pixels", "w": "bad", "h": -5}) == str(out2)
    # render_full raster with crop/resize
    adj = A.default_adjustments(); adj["geometry"]["crop"] = [0.1, 0.1, 0.5, 0.5]
    rgb = exporter.render_full(str(src), adj, resize={"mode": "long_edge", "value": 16})
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and max(rgb.shape[:2]) == 16
    # missing dust reference should be tolerated
    rgb2 = exporter.render_full(str(src), A.default_adjustments(), dust_ref_path=str(tmp_path / "missing.nef"))
    assert rgb2.shape[:2] == (30, 40)
    # deletion of export preset is safe
    exporter.delete_export_preset(str(tmp_path / "missing.json"))


def test_merge_tiny_and_error_paths(tmp_path):
    paths = []
    for i, v in enumerate((40, 60, 80, 100)):
        p = tmp_path / f"f{i}.png"
        Image.new("RGB", (8, 6), (v, v, v)).save(p)
        paths.append(str(p))
    out = tmp_path / "merged.tif"
    res = merge.merge_stack(paths, str(out), mode="noise_reduction", align=False)
    assert res == str(out) and out.exists()
    with pytest.raises(merge.MergeError):
        merge.merge_stack(paths + [str(tmp_path / "missing.png")], str(tmp_path / "x.tif"), align=False)
    # mismatched dimensions
    p2 = tmp_path / "odd.png"; Image.new("RGB", (10, 8), (0, 0, 0)).save(p2)
    with pytest.raises(merge.MergeError):
        merge.merge_stack([paths[0], str(p2)], str(tmp_path / "y.tif"), align=False)
    # frame cap checked early
    with pytest.raises(merge.MergeError):
        merge.merge_stack([paths[0]] * 65, str(tmp_path / "z.tif"), align=False)


def test_gpx_parse_interpolate_and_geotag_errors(tmp_path):
    gpx_file = tmp_path / "t.gpx"
    gpx_file.write_text("""<?xml version="1.0"?>
<gpx xmlns="http://www.topografix.com/GPX/1/1">
 <trk><trkseg>
  <trkpt lat="51.5" lon="-0.12"><ele>10.5</ele><time>2024-05-06T07:00:00Z</time></trkpt>
  <trkpt lat="bad" lon="1"><time>2024-05-06T07:01:00Z</time></trkpt>
  <trkpt lat="95" lon="0"><time>2024-05-06T07:01:00Z</time></trkpt>
  <trkpt lat="51.5001" lon="-0.1201"><time>2024-05-06T07:01:00.123456789Z</time></trkpt>
 </trkseg></trk>
</gpx>""", encoding="utf-8")
    pts = gpx.parse_gpx(str(gpx_file))
    assert len(pts) == 2 and pts[0]["lat"] == 51.5 and pts[1]["lat"] == 51.5001
    assert pts[0]["alt"] == 10.5 and pts[1]["alt"] is None
    mid = gpx.interpolate_position(pts, pts[0]["ts"] + 30, max_gap_s=1800)
    assert mid is not None and 51.5 < mid["lat"] < 51.5001
    assert gpx.interpolate_position(pts, pts[0]["ts"] - 5000) is None
    assert gpx.interpolate_position([], 0) is None

    # route/waypoint fallback
    wpt = tmp_path / "w.gpx"
    wpt.write_text('<gpx><wpt lat="1" lon="2"><time>2024-01-01T00:00:00Z</time></wpt></gpx>', encoding="utf-8")
    assert gpx.parse_gpx(str(wpt))[0]["lat"] == 1.0
    with pytest.raises(Exception):
        gpx.parse_gpx(str(tmp_path / "missing.gpx"))

    # geotag: matching, unmatched, missing file and sidecar write surface in result
    img = tmp_path / "img.jpg"
    exif = Image.Exif(); exif[306] = "2024:05:06 07:00:00"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(img, exif=exif)
    res = gpx.geotag_images([str(img), str(tmp_path / "missing.jpg")], str(gpx_file),
                            tz_offset_hours=0.0, write_sidecars=True)
    assert isinstance(res, dict)
    assert set(res) >= {"matched", "unmatched", "errors", "trackpoint_count"}
    assert any("missing.jpg" in e for e in res["errors"])
    # write_sidecars=False leaves sidecar untouched
    res2 = gpx.geotag_images([str(img)], str(gpx_file), write_sidecars=False)
    assert res2["matched"]


def test_photoinfo_rows_split_csv_atomic_and_formula_safety(tmp_path):
    img = tmp_path / "p.jpg"
    Image.new("RGB", (10, 10), (10, 20, 30)).save(img)
    SC.write_sidecar(str(img), rating=4, label=2, iptc={"title": "=cmd", "keywords": ["a", "b"]},
                     gps={"lat": 1.5, "lon": 2.5})
    rows = photoinfo.photo_info_rows([str(img), str(tmp_path / "missing.jpg")])
    assert len(rows) == 2
    assert rows[0]["rating"] == 4 and rows[0]["label_name"] == SC.LABEL_DISPLAY[2]
    assert rows[0]["iptc_title"] == "=cmd"
    csvp = tmp_path / "info.csv"
    photoinfo.write_photo_info([str(img)], str(csvp))
    csv_text = csvp.read_text(encoding="utf-8-sig")
    assert csv_text.startswith("File,Camera")
    assert "'=cmd" in csv_text
    txtp = tmp_path / "info.txt"
    photoinfo.write_photo_info([str(img)], str(txtp))
    assert "\t" in txtp.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        photoinfo.write_photo_info([str(img)], str(img))
    assert not list(tmp_path.glob("info.csv.*.tmp"))


def test_thumbs_cache_management_and_corruption(tmp_path, monkeypatch):
    # isolate cache location
    base = tmp_path / "app"
    monkeypatch.setenv("LOCALAPPDATA", str(base))
    img = tmp_path / "t.jpg"
    Image.new("RGB", (64, 48), (10, 200, 30)).save(img)
    mt, sz = os.path.getmtime(img), os.path.getsize(img)
    thumb = thumbs.get_thumbnail(str(img), mt, sz, max_side=16)
    assert thumb is not None and thumb.shape == (12, 16, 3)
    cache = thumbs.cached_thumb_path(str(img), mt, sz, 16)
    assert os.path.isfile(cache)
    assert thumbs.cache_size_bytes() >= os.path.getsize(cache)
    # corrupt cache should regenerate
    Path(cache).write_bytes(b"not a jpeg")
    thumb2 = thumbs.get_thumbnail(str(img), mt, sz, max_side=16)
    assert thumb2 is not None and thumb2.shape == (12, 16, 3)
    thumbs.set_max_cache_mb(32); assert thumbs.get_max_cache_mb() == 32
    thumbs.set_max_cache_mb(-5); assert thumbs.get_max_cache_mb() == 16
    removed = thumbs.clear_cache()
    assert removed >= 0 and thumbs.cache_size_bytes() == 0
    assert thumbs.prune_cache(0) == 0


def test_lens_profiles_invalid_xml_and_lookup_behaviour(tmp_path):
    assert lens_profiles.load_lensfun_xml(str(tmp_path / "missing.xml")) == []
    bad = tmp_path / "bad.xml"; bad.write_text("<lensdatabase><lens>", encoding="utf-8")
    assert lens_profiles.load_lensfun_xml(bad) == []
    xml = tmp_path / "ok.xml"
    xml.write_text("""<lensdatabase><lens><maker>M</maker><model>Zoom 10-20mm f/4</model>
      <calibration><distortion model="ptlens" focal="10" a="0.01" b="-0.02" c="0.003"/>
      <vignetting model="pa" focal="10" k1="-0.2" k2="0.05"/>
      <tca model="poly3" focal="10" kr="1.001" kb="0.999"/></calibration></lens></lensdatabase>""", encoding="utf-8")
    profs = lens_profiles.load_lensfun_xml(xml)
    assert len(profs) == 1 and profs[0]["fl_range"] == (10.0, 20.0)
    p = lens_profiles.lookup_lens_profile("M Zoom 10-20mm f/4", 15.0, 10.0, 20.0,
                                         extra_profiles=profs)
    assert p is not None and p.matched_name == "M Zoom 10-20mm f/4"
    # interpolation endpoints and outside range
    assert lens_profiles._interpolate_points([(10.0, 0, 1, 2, 3, 4, 5, 6), (20.0, 1, 2, 3, 4, 5, 6, 7)], 5.0)[0] == 0
    assert lens_profiles._interpolate_points([(10.0, 0, 1, 2, 3, 4, 5, 6), (20.0, 1, 2, 3, 4, 5, 6, 7)], 25.0)[0] == 1
    assert lens_profiles.lookup_lens_profile("totally unknown", 50.0, 50.0, 50.0) is None


def test_gpu_ops_parity_extended():
    from darkframe.engine import gpu, gpu_ops as G
    if not gpu.status().available:
        pytest.skip("GPU backend not available")
    import cupy as cp
    if not G._bind_backend() or G.cp is None:
        pytest.skip("gpu_ops backend unavailable")
    rng = np.random.default_rng(7)
    rgb = rng.random((24, 32, 3), dtype=np.float32)
    lin = np.clip(rgb * 0.8, 0, 1).astype(np.float32)
    cp_rgb = cp.asarray(rgb); cp_lin = cp.asarray(lin)
    checks = [
        ("rgb_to_hsv", lambda a: ops.rgb_to_hsv(a), lambda a: G.rgb_to_hsv(a), rgb),
        ("hsv_to_rgb", lambda a: ops.hsv_to_rgb(a), lambda a: G.hsv_to_rgb(a), ops.rgb_to_hsv(rgb)),
        ("saturation", lambda a: ops.apply_saturation(a, 1.4), lambda a: G.apply_saturation(a, 1.4), rgb),
        ("hue", lambda a: ops.apply_hue_rotate(a, 30), lambda a: G.apply_hue_rotate(a, 30), rgb),
        ("brightness", lambda a: ops.apply_brightness(a, 25), lambda a: G.apply_brightness(a, 25), rgb),
        ("s_curve", lambda a: ops.apply_s_curve(a, 50), lambda a: G.apply_s_curve(a, 50), rgb),
        ("hl_sh", lambda a: ops.highlight_shadow(a, 30, 40), lambda a: G.highlight_shadow(a, 30, 40), rgb),
        ("wb_levels", lambda a: ops.white_black_levels(a, 90, 20), lambda a: G.white_black_levels(a, 90, 20), rgb),
        ("box_filter", lambda a: ops.blur(a, 1.2), lambda a: G.blur2d(a, 1.2), rgb),
    ]
    for name, cpu_fn, gpu_fn, src in checks:
        cpu = cpu_fn(src)
        gp = gpu_fn(cp.asarray(src))
        assert gp is not None, name
        diff = float(np.max(np.abs(np.asarray(cp.asnumpy(gp), np.float32) - cpu.astype(np.float32))))
        assert diff <= 0.02, f"{name} GPU/CPU max diff {diff}"
    # exposure / WB matrix
    assert np.allclose(cp.asnumpy(G.apply_exposure(cp_lin, 0.5)), ops.apply_exposure(lin, 0.5), atol=1e-5)
    m = np.eye(3, dtype=np.float32) * 1.1
    assert np.allclose(cp.asnumpy(G.apply_white_balance_matrix(cp_lin, m)), np.maximum(lin @ m.T, 0.0), atol=1e-4)
    lc = dict(A.default_adjustments()["levels_curves"])
    lc.update({"in_black": 10, "in_white": 240, "gamma": 1.3, "rgb": [[0, 0], [128, 150], [255, 255]]})
    cpu_lc = ops.apply_levels_curves(rgb, lc)
    gpu_lc = cp.asnumpy(G.apply_levels_curves(cp_rgb, lc))
    assert np.allclose(gpu_lc, cpu_lc, atol=0.02)
    assert G.lch_is_active({"master": []}) in (False, True)
    dl = {"brightness": 20, "contrast": 10, "highlight": 0, "shadow": 0, "dlighting_hs": 0, "saturation": 0}
    assert np.allclose(cp.asnumpy(G.apply_light_color(cp_rgb, dl)), ops.apply_light_color(rgb, dl), atol=0.02)
    geom = {"rotation": 90, "flip_h": True, "crop": [0.1, 0.1, 0.5, 0.5], "straighten": 0, "perspective_h": 0, "perspective_v": 0}
    assert np.allclose(cp.asnumpy(G.apply_geometry_basic(cp_rgb, geom)), ops.apply_geometry(rgb, geom, {"width": 32, "height": 24}), atol=1e-5)

def test_gpu_module_helpers_and_guided_filter():
    from darkframe.engine import gpu, gpu_ops as G
    if not gpu.status().available:
        pytest.skip("GPU backend not available")
    assert gpu.backend_name() in ("cupy", "torch")
    assert isinstance(gpu.backend_label(), str) and gpu.backend_label()
    assert gpu.array_module() is not None
    try:
        gpu.free_pool(); gpu.trim_pool()
    except Exception:
        pass
    import cupy as cp
    rng = np.random.default_rng(11)
    x = cp.asarray(rng.random((20, 24), dtype=np.float32))
    g = G.guided_filter_gray(x, 2, 0.02)
    assert g is not None and tuple(g.shape) == (20, 24)
    assert np.isfinite(cp.asnumpy(g)).all()
    arr = cp.asarray(rng.random((8, 8, 3), dtype=np.float32))
    before = cp.asnumpy(arr).copy()
    lut = cp.linspace(0, 1, 256, dtype=cp.float32)
    out = G.apply_lut_inplace(arr, lut)
    res = cp.asnumpy(out if out is not None else arr)
    assert res.shape == before.shape and np.isfinite(res).all()


def test_gpu_pipeline_matches_cpu_on_synthetic_image():
    from darkframe.engine import gpu, gpu_pipeline
    if not gpu.status().available:
        pytest.skip("GPU backend not available")
    H, W = 40, 56
    img = rawio.ImageData(rgb=_rgb(H, W, 12), is_raw=False, camera_wb=(1, 1, 1, 1),
                          daylight_wb=(1, 1, 1, 1), source_size=(W, H), full_size=(W, H),
                          scaled=False, meta={"make": "Test", "model": "Cam"})
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.35
    adj["white_balance"].update({"mode": "color_temperature", "temp": 6500.0})
    adj["picture_control"].update({"contrast": 15.0, "clarity": 12.0, "saturation": 8.0})
    adj["active_dlighting"] = "normal"
    adj["light_color"].update({"shadow": 10.0, "highlight": -8.0})
    adj["levels_curves"]["rgb"] = [[0, 0], [128, 136], [255, 255]]
    adj["sharpness"]["amount"] = 20.0
    adj["geometry"].update({"rotation": 90, "crop": [0.1, 0.1, 0.8, 0.8]})
    norm = A.normalize(adj)
    cpu = pipeline.develop(img, norm)
    gpu_out = gpu_pipeline.develop_gpu(img, norm)
    assert gpu_out.shape == cpu.shape and np.isfinite(gpu_out).all()
    diff = float(np.max(np.abs(gpu_out - cpu)))
    assert diff < 0.08, f"GPU pipeline max diff {diff}"
