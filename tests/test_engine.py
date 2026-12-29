"""Engine tests: adjustments, pipeline, sidecar, export, catalog."""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pytest

from darkframe.engine import ops, pipeline
from darkframe.engine.export import export_image
from darkframe.engine.rawio import load_image, read_metadata
from darkframe.model import adjustments as A
from darkframe.model import sidecar as SC
from darkframe.model.catalog import Catalog, FileRecord

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NEF = os.path.join(ROOT, "qa", "sample_images", "DSC_3497.NEF")
NEF2 = os.path.join(ROOT, "qa", "sample_images", "DSC_3500.NEF")
BMP = os.path.join(ROOT, "qa", "sample_images", "sample.bmp")

# Sample-dependent tests skip individually; pure unit tests still run in clean clones.
_needs_nef = pytest.mark.skipif(not os.path.exists(NEF), reason="sample NEF not present")
_needs_bmp = pytest.mark.skipif(not os.path.exists(BMP), reason="sample BMP not present")


# ---------------------------------------------------------------------------
# Adjustments model
# ---------------------------------------------------------------------------

def test_default_adjustments_roundtrip():
    a = A.default_adjustments()
    assert A.normalize(a) == a
    txt = A.adjustments_to_json(a)
    assert A.adjustments_from_json(txt) == A.normalize(a)
    assert A.is_default(a)
    a2 = A.normalize({"exposure": {"ev": 1.0}})
    assert a2["exposure"]["ev"] == 1.0
    assert not A.is_default(a2)
    # unknown keys survive normalization
    a3 = A.normalize({"custom_key": 42})
    assert a3["custom_key"] == 42


def test_curve_lut_identity_and_monotone():
    lut = ops.curve_lut([(0, 0), (1, 1)])
    xs = np.linspace(0, 1, 50, dtype=np.float32)
    assert np.allclose(ops.apply_lut(xs, lut), xs, atol=1e-3)
    lut2 = ops.curve_lut([(0, 0), (0.25, 0.1), (0.5, 0.7), (1, 1)])
    assert np.all(np.diff(lut2) >= -1e-5)


def test_temp_to_mult_direction():
    warm = ops.temp_to_mult(2800)
    cool = ops.temp_to_mult(9000)
    assert warm[0] / warm[2] > cool[0] / cool[2]  # warmer light -> redder multipliers


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def nef_preview():
    return load_image(NEF, max_side=480)


@pytest.fixture(scope="module")
def base_render(nef_preview):
    return pipeline.develop(nef_preview, None)


def _mean(img):
    return float(np.asarray(img).mean())


@_needs_nef
def test_load_nef_metadata():
    img = load_image(NEF, max_side=480)
    assert img.is_raw
    assert img.rgb.shape[2] == 3
    assert img.rgb.shape[0] < img.full_size[1]  # preview is downscaled
    meta = img.meta
    assert "NIKON" in meta["camera"].upper()
    assert meta["iso"]
    assert meta["shutter"]
    assert meta["width"] > 0 and meta["height"] > 0


@_needs_nef
def test_default_render_reasonable(nef_preview, base_render):
    out = base_render
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.shape == nef_preview.rgb.shape
    m = _mean(out)
    assert 0.15 < m < 0.95
    # default RAW rendering should be in the right ballpark of the camera's
    # embedded JPEG preview
    cam = ops.luma(out)
    assert 0.20 < float(np.median(cam)) < 0.95


@_needs_nef
def test_exposure_changes_brightness(nef_preview, base_render):
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 1.0
    up = pipeline.develop(nef_preview, adj)
    assert _mean(up) > _mean(base_render) + 0.03
    adj["exposure"]["ev"] = -1.0
    down = pipeline.develop(nef_preview, adj)
    assert _mean(down) < _mean(base_render) - 0.02


@_needs_nef
def test_white_balance_and_adl(nef_preview, base_render):
    adj = A.default_adjustments()
    adj["white_balance"].update(mode="color_temperature", temp=3000)
    warm = pipeline.develop(nef_preview, adj)
    assert np.abs(warm - base_render).mean() > 0.005
    assert warm[..., 0].mean() / max(warm[..., 2].mean(), 1e-4) > base_render[..., 0].mean() / max(base_render[..., 2].mean(), 1e-4)

    adj = A.default_adjustments()
    adj["active_dlighting"] = "high"
    adl = pipeline.develop(nef_preview, adj)
    assert _mean(adl) > _mean(base_render)


@_needs_nef
def test_picture_controls(nef_preview, base_render):
    for name in ("standard", "vivid", "portrait", "landscape", "flat", "neutral", "monochrome", "auto"):
        adj = A.default_adjustments()
        adj["picture_control"]["name"] = name
        out = pipeline.develop(nef_preview, adj)
        assert out.shape == base_render.shape
        if name == "monochrome":
            d = np.abs(out[..., 0] - out[..., 1]).mean() + np.abs(out[..., 1] - out[..., 2]).mean()
            assert d < 0.02, "monochrome output must be grey"
    adj = A.default_adjustments()
    adj["picture_control"].update(name="vivid")
    vivid = pipeline.develop(nef_preview, adj)
    assert np.abs(vivid - base_render).mean() > 0.005


@_needs_nef
def test_all_adjustments_run_and_change(nef_preview, base_render):
    cases = {
        "levels": lambda a: a["levels_curves"].update(rgb=[[0, 0], [64, 50], [192, 210], [255, 255]]),
        "gamma": lambda a: a["levels_curves"].update(gamma=1.4),
        "lch": lambda a: a["lch"].update(master=[[0, 0], [0.5, 0.58], [1, 1]]),
        "lch_chroma": lambda a: a["lch"].update(chroma={"greens": [[0, 0], [0.5, 0.7], [1, 1]]}),
        "light_color": lambda a: a["light_color"].update(brightness=15, contrast=20, highlight=-30,
                                                         shadow=35, dlighting_hs=45, saturation=10),
        "booster": lambda a: a["color_booster"].update(amount=60),
        "sharpness": lambda a: a["sharpness"].update(mode="unsharp", amount=80, radius=1.2, threshold=3),
        "sharp_quick": lambda a: a["sharpness"].update(mode="sharpening", amount=60),
        "noise": lambda a: a["noise_reduction"].update(luminance=40, color=60, sharpness=20, moire=30),
        "lens": lambda a: a["lens"].update(auto_distortion="on", lateral_ca=40, axial_ca=30,
                                           vignette=45, pf_flare=50, diffraction=30),
        "fisheye": lambda a: a["lens"].update(fisheye=True),
        "spots": lambda a: a["retouch"]["spots"].append({"x": 0.3, "y": 0.3, "r": 0.03}),
        "control_points": lambda a: a["retouch"]["control_points"].append(
            {"x": 0.5, "y": 0.5, "r": 0.3, "brightness": 30, "saturation": 20}),
        "red_eye": lambda a: a["portrait"]["red_eye"].update(auto=True),
        "skin": lambda a: a["portrait"].update(skin_softening="standard", balance={"brightness": 20, "hue": 10}),
        "grading": lambda a: a["picture_control"]["grading"]["shadow"].update(hue=200, chroma=30, brightness=10),
        "blender": lambda a: a["picture_control"]["blender"]["blue"].update(hue=10, saturation=30, brightness=10),
        "mono_filter": lambda a: a["picture_control"].update(name="monochrome", filter="red", toning="sepia"),
    }
    for name, fn in cases.items():
        adj = A.default_adjustments()
        fn(adj)
        out = pipeline.develop(nef_preview, adj)
        assert out.shape == base_render.shape, name
        assert np.isfinite(out).all(), name
        if name != "red_eye":  # auto red-eye may find nothing in a given photo
            assert np.abs(out - base_render).mean() > 1e-5, f"{name} had no effect"


@_needs_nef
def test_disabled_sections_are_noops(nef_preview):
    # a disabled section is skipped regardless of its values
    a = A.default_adjustments()
    a["enabled"]["exposure"] = False
    a["exposure"]["ev"] = 2.0
    b = A.default_adjustments()
    b["exposure"]["ev"] = 0.0
    assert np.allclose(pipeline.develop(nef_preview, a), pipeline.develop(nef_preview, b), atol=1e-5)

    a = A.default_adjustments()
    a["enabled"]["picture_control"] = False
    a["picture_control"]["name"] = "monochrome"
    b = A.default_adjustments()
    b["enabled"]["picture_control"] = False
    b["picture_control"]["name"] = "vivid"
    assert np.allclose(pipeline.develop(nef_preview, a), pipeline.develop(nef_preview, b), atol=1e-5)


@_needs_nef
def test_geometry_crop_rotate(nef_preview, base_render):
    h, w = base_render.shape[:2]
    adj = A.default_adjustments()
    adj["geometry"]["crop"] = [0.1, 0.2, 0.5, 0.5]
    out = pipeline.develop(nef_preview, adj)
    assert abs(out.shape[1] - round(w * 0.5)) <= 2
    assert abs(out.shape[0] - round(h * 0.5)) <= 2

    adj = A.default_adjustments()
    adj["geometry"]["rotation"] = 90
    out = pipeline.develop(nef_preview, adj)
    assert out.shape[1] == h and out.shape[0] == w

    adj = A.default_adjustments()
    adj["geometry"].update(straighten=3.0, perspective_v=10)
    out = pipeline.develop(nef_preview, adj)
    assert out.shape == base_render.shape
    assert abs(_mean(out) - _mean(base_render)) < 0.15


def test_output_size_helper():
    adj = A.default_adjustments()
    assert pipeline.output_size(adj, 6000, 4000) == (6000, 4000)
    adj["geometry"]["crop"] = [0.0, 0.0, 0.5, 0.25]
    assert pipeline.output_size(adj, 6000, 4000) == (3000, 1000)
    adj["geometry"]["rotation"] = 90
    # rotated frame is 4000x6000, crop 50% x 25% -> 2000x1500
    assert pipeline.output_size(adj, 6000, 4000) == (2000, 1500)


@_needs_nef
def test_histogram_and_clip_stats(base_render):
    h = pipeline.histogram(base_render)
    assert set(h) == {"r", "g", "b", "luma"}
    for v in h.values():
        assert len(v) == 256
        assert 0.0 <= float(v.max()) <= 1.0 + 1e-6
    hi, lo = pipeline.clipped_stats(base_render)
    assert 0.0 <= hi <= 1.0 and 0.0 <= lo <= 1.0


@_needs_bmp
def test_raster_load():
    img = load_image(BMP, max_side=400)
    assert not img.is_raw
    out = pipeline.develop(img, None)
    assert out.shape[2] == 3 and out.max() <= 1.0


# ---------------------------------------------------------------------------
# Sidecar
# ---------------------------------------------------------------------------

@_needs_nef
def test_sidecar_roundtrip(tmp_path):
    img = tmp_path / "photo.NEF"
    img.write_bytes(b"fake")
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.75
    adj["picture_control"]["name"] = "vivid"
    adj["retouch"]["spots"] = [{"x": 0.5, "y": 0.5, "r": 0.02}]
    sp = SC.write_sidecar(str(img), adj, rating=4, label=3)
    assert os.path.exists(sp) and sp.endswith("photo.xmp")
    text = open(sp, encoding="utf-8").read()
    assert "xmp:Rating=\"4\"" in text
    assert 'xmp:Label="yellow"' in text
    assert "<mdat:rating>4</mdat:rating>" in text
    assert "http://ns.nikon.com/sdc/1.0/" in text
    got = SC.read_sidecar(str(img))
    assert got["rating"] == 4 and got["label"] == 3
    assert got["adjustments"]["exposure"]["ev"] == 0.75
    assert got["adjustments"]["picture_control"]["name"] == "vivid"
    assert got["adjustments"]["retouch"]["spots"][0]["x"] == 0.5


def test_sidecar_reads_nikon_mdat_rating(tmp_path):
    img = tmp_path / "IMG_0001.JPG"
    img.write_bytes(b"fake")
    (tmp_path / "IMG_0001.xmp").write_text(
        '<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:mdat="http://ns.nikon.com/mdat/1.0/"><rdf:Description rdf:about="core-nine-tags/1.0">'
        '<mdat:rating>5</mdat:rating><mdat:label>2</mdat:label></rdf:Description></rdf:RDF>',
        encoding="utf-8")
    got = SC.read_sidecar(str(img))
    assert got["rating"] == 5 and got["label"] == 2


def test_adjustment_file_roundtrip(tmp_path):
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = -1.5
    f = tmp_path / "preset.nka"
    SC.save_adjustment_file(str(f), adj)
    back = SC.load_adjustment_file(str(f))
    assert back["exposure"]["ev"] == -1.5


def test_presets(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    adj = A.normalize({"active_dlighting": "high"})
    p = A.save_preset("My Preset", adj)
    assert p.exists()
    assert any(x["name"] == "My Preset" for x in A.list_presets())
    loaded = A.load_preset(str(p))
    assert loaded["active_dlighting"] == "high"
    A.delete_preset(str(p))
    assert not p.exists()


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

@_needs_nef
def test_export_formats(tmp_path):
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.4
    adj["geometry"]["crop"] = [0.0, 0.0, 0.5, 0.5]
    adj["sharpness"].update(mode="sharpening", amount=30)
    jpg = export_image(NEF, str(tmp_path / "out.jpg"), adj, "jpeg", quality=88, resize={"mode": "long_edge", "value": 640})
    tif16 = export_image(NEF, str(tmp_path / "out16.tif"), adj, "tiff", bit_depth=16, resize={"mode": "long_edge", "value": 640})
    png8 = export_image(NEF, str(tmp_path / "out.png"), adj, "png", bit_depth=8, resize={"mode": "long_edge", "value": 640})
    for f in (jpg, tif16, png8):
        assert os.path.exists(f) and os.path.getsize(f) > 1000
    from PIL import Image
    with Image.open(jpg) as im:
        assert im.size == (640, 427)  # 3:2 after 0.5 crop of full frame
        assert im.mode == "RGB"
    with Image.open(png8) as im:
        assert im.size == (640, 427)
    import cv2
    t = cv2.imread(tif16, cv2.IMREAD_UNCHANGED)
    assert t.dtype == np.uint16 and t.shape[:2] == (427, 640)


@_needs_bmp
def test_export_without_adjustments(tmp_path):
    out = tmp_path / "plain.jpg"
    export_image(BMP, str(out), adj=None, fmt="jpeg", apply_adjustments=False)
    assert out.exists() and out.stat().st_size > 500


# ---------------------------------------------------------------------------
# Colour spaces, ICC profiles, EXIF copy, filename templates
# ---------------------------------------------------------------------------

def test_icc_profiles_load_and_match_lcms():
    import io

    from PIL import Image, ImageCms
    from darkframe.engine import icc

    for sp in ("srgb", "adobe_rgb", "display_p3"):
        prof = ImageCms.ImageCmsProfile(io.BytesIO(icc.profile_bytes(sp)))
        assert ImageCms.getProfileDescription(prof).strip()
    x = np.random.default_rng(3).random((24, 36, 3)).astype(np.float32)
    assert np.array_equal(icc.convert(x, "srgb"), x)
    u8 = np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)
    for sp in ("adobe_rgb", "display_p3"):
        ref = ImageCms.profileToProfile(Image.fromarray(u8), icc.open_profile("srgb"),
                                        icc.open_profile(sp), outputMode="RGB")
        ref = np.asarray(ref).astype(np.float32) / 255.0
        ours = icc.convert(u8.astype(np.float32) / 255.0, sp)
        assert float(np.abs(ref - ours).mean() * 255) < 1.0
    # sRGB pure red lies inside Adobe RGB: r ~ 0.859, no green/blue spill
    red = icc.convert(np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32), "adobe_rgb")
    assert abs(float(red[0, 0, 0]) - 0.8588) < 0.01 and float(red[0, 0, 1]) < 0.01


@_needs_nef
def test_export_carries_exif_and_icc(tmp_path):
    import cv2
    import tifffile
    from PIL import Image, ImageCms
    from darkframe.engine import icc

    adj = A.default_adjustments()
    meta = read_metadata(NEF)
    small = {"mode": "long_edge", "value": 640}

    jpg = export_image(NEF, str(tmp_path / "exif.jpg"), adj, "jpeg", quality=88, resize=small)
    with Image.open(jpg) as im:
        ex = im.getexif()
        sub = ex.get_ifd(0x8769)
        assert ex.get(271) == meta["make"] and ex.get(272) == meta["model"]
        assert str(ex.get(305, "")).startswith("Darkframe")
        assert sub.get(34855) == meta["iso"]
        assert abs(float(sub.get(33434, 0)) - meta["shutter_s"]) < 1e-4
        assert abs(float(sub.get(33437, 0)) - meta["aperture"]) < 0.01
        assert sub.get(40962) == 640 and sub.get(40963) == im.size[1]
        assert im.info.get("icc_profile")
        prof = ImageCms.ImageCmsProfile(__import__("io").BytesIO(im.info["icc_profile"]))
        assert ImageCms.getProfileDescription(prof).strip() == icc.profile_description("srgb")

    p8 = export_image(NEF, str(tmp_path / "m8.png"), adj, "png", resize=small)
    with Image.open(p8) as im:
        assert im.info.get("icc_profile") and im.getexif().get(271) == meta["make"]

    p16 = export_image(NEF, str(tmp_path / "m16.png"), adj, "png", bit_depth=16, resize=small)
    raw = open(p16, "rb").read()
    assert b"iCCP" in raw and b"eXIf" in raw
    arr = cv2.imread(p16, cv2.IMREAD_UNCHANGED)
    assert arr is not None and arr.dtype == np.uint16 and arr.shape[:2] == (427, 640)
    with Image.open(p16) as im:
        assert im.info.get("icc_profile")

    t16 = export_image(NEF, str(tmp_path / "m16.tif"), adj, "tiff", bit_depth=16, resize=small)
    with tifffile.TiffFile(t16) as tf:
        pg = tf.pages[0]
        assert pg.dtype == np.uint16 and "InterColorProfile" in pg.tags
        assert pg.tags["Make"].value == meta["make"]
        assert 34665 in pg.tags
        with Image.open(t16) as im:
            exif_ifd = im.getexif().get_ifd(34665)
            assert 33434 in exif_ifd and 34855 in exif_ifd
            assert exif_ifd.get(42036) == meta.get("lens")

    t8 = export_image(NEF, str(tmp_path / "m8.tif"), adj, "tiff", bit_depth=8, resize=small)
    with Image.open(t8) as im:
        assert im.info.get("icc_profile") and im.getexif().get(271) == meta["make"]

    pno = export_image(NEF, str(tmp_path / "plain.jpg"), adj, "jpeg", resize=small,
                       copy_exif=False, embed_icc=False)
    with Image.open(pno) as im:
        assert not im.info.get("icc_profile") and 271 not in im.getexif()


@_needs_nef
def test_export_color_space_conversion(tmp_path):
    import io

    from PIL import Image, ImageCms
    from darkframe.engine import icc

    adj = A.default_adjustments()
    small = {"mode": "long_edge", "value": 320}
    ps = export_image(NEF, str(tmp_path / "s.png"), adj, "png", resize=small, color_space="srgb")
    pa = export_image(NEF, str(tmp_path / "a.png"), adj, "png", resize=small, color_space="adobe_rgb")
    with Image.open(ps) as a, Image.open(pa) as b:
        prof = ImageCms.ImageCmsProfile(io.BytesIO(b.info["icc_profile"]))
        assert "Adobe RGB" in ImageCms.getProfileDescription(prof)
        back = ImageCms.profileToProfile(b.convert("RGB"), prof, icc.open_profile("srgb"), outputMode="RGB")
        d = np.abs(np.asarray(back).astype(np.int16) - np.asarray(a.convert("RGB")).astype(np.int16))
        assert float(d.mean()) < 3.0
    # PNG 16-bit Adobe RGB also carries the generated profile
    p16 = export_image(NEF, str(tmp_path / "a16.png"), adj, "png", bit_depth=16, resize=small,
                       color_space="adobe_rgb")
    with Image.open(p16) as im:
        prof = ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"]))
        assert "Adobe RGB" in ImageCms.getProfileDescription(prof)
    # unknown colour space is rejected
    with pytest.raises(Exception):
        export_image(NEF, str(tmp_path / "bad.jpg"), adj, "jpeg", color_space="cmyk")


@_needs_nef
def test_filename_template():
    from darkframe.engine.export import render_filename_template

    n = render_filename_template("{name}_{date}_{seq:3}", NEF, 4)
    assert n.startswith("DSC_3497_20") and n.endswith("_005")
    assert "/" not in render_filename_template("a/b{name}", NEF)
    assert render_filename_template("{name}", NEF) == os.path.splitext(os.path.basename(NEF))[0]


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

@_needs_nef
def test_catalog_crud(tmp_path):
    cat = Catalog(str(tmp_path / "cat.db"))
    rec = FileRecord(path=str(tmp_path / "a.NEF"), folder=str(tmp_path), name="a.NEF", ext="nef",
                     size=123, mtime=1.0, is_raw=True, width=6000, height=4000,
                     camera="Nikon D5600", rating=2, label=1)
    cat.upsert_file(rec)
    got = cat.get(rec.path)
    assert got is not None and got.rating == 2 and got.is_raw
    cat.update_meta(rec.path, rating=5, protected=1, adjustments='{"x":1}')
    got = cat.get(rec.path)
    assert got.rating == 5 and got.protected
    assert [r.path for r in cat.list_folder(str(tmp_path))] == [rec.path]
    cat.set_favorite(str(tmp_path), True)
    assert str(tmp_path) in cat.favorites()
    cat.remove_missing(str(tmp_path), set())
    assert cat.get(rec.path) is None


# ---------------------------------------------------------------------------
# New 1:1 parity tests: MakerNote/D5600, engine bugfixes, ProPhoto, IPTC/Albums
# ---------------------------------------------------------------------------

D5600_DIR = r"C:\D5600"


@_needs_nef
@pytest.mark.skipif(not os.path.isdir(D5600_DIR), reason="C:\\D5600 reference NEFs not present")
def test_d5600_reference_nefs_decode_metadata_and_export(tmp_path):
    import glob
    nefs = sorted(glob.glob(os.path.join(D5600_DIR, "*.NEF")))
    assert len(nefs) >= 6
    for p in nefs:
        m = read_metadata(p)
        assert "D5600" in m["camera"].upper()
        assert max(m["width"], m["height"]) >= 6000  # SubIFD full dimensions, not 160x120
        assert "18-55mm" in m["lens"]
        assert m["pc_camera"] == "STANDARD"
        assert m["adl_camera"] == "Auto"
        assert m["shutter_count"] and m["shutter_count"] > 1000
        fb = m["focus_box"]
        assert fb is not None and len(fb) == 4
        assert all(0.0 <= v <= 1.0 for v in fb)

    # Portrait orientation NEF (DSC_3474.NEF has EXIF orientation=8, flip=5)
    portrait = os.path.join(D5600_DIR, "DSC_3474.NEF")
    if os.path.exists(portrait):
        im = load_image(portrait, max_side=480)
        assert im.full_size[0] < im.full_size[1]  # portrait full_size
        assert im.rgb.shape[0] > im.rgb.shape[1]  # portrait decoded array
        out = pipeline.develop(im, None)
        assert out.shape[0] > out.shape[1]

    # Export one reference NEF cleanly to tmp_path (never writing into C:\D5600)
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.25
    adj["picture_control"].update(name="landscape", clarity=20)
    adj["active_dlighting"] = "normal"
    out_jpg = export_image(nefs[0], str(tmp_path / "d5600_test.jpg"), adj, "jpeg",
                           quality=95, jpeg_subsampling=0, dpi=300,
                           output_sharpen="screen", resize={"mode": "long_edge", "value": 800})
    assert os.path.exists(out_jpg) and os.path.getsize(out_jpg) > 10000


def test_picture_control_shadows_signed_and_mono_filters():
    # Synthetic coloured test patch: dark grey + bright red + bright blue + bright green
    img = np.zeros((64, 64, 3), dtype=np.float32)
    img[:32, :32] = [0.18, 0.18, 0.18]   # shadow grey
    img[:32, 32:] = [0.85, 0.15, 0.15]   # red
    img[32:, :32] = [0.15, 0.75, 0.15]   # green
    img[32:, 32:] = [0.15, 0.20, 0.85]   # blue
    ctx = {"is_raw": False, "radius_scale": 1.0}

    pc_up = A.default_adjustments()["picture_control"]
    pc_up["shadow"] = 60.0
    pc_dn = A.default_adjustments()["picture_control"]
    pc_dn["shadow"] = -60.0
    up = ops.apply_picture_control(img, pc_up, ctx)
    dn = ops.apply_picture_control(img, pc_dn, ctx)
    assert up[:32, :32].mean() > img[:32, :32].mean() + 0.02
    assert dn[:32, :32].mean() < img[:32, :32].mean() - 0.02

    # Monochrome color filter MUST separate red vs green vs blue BEFORE greyscale conversion
    pc_red = A.default_adjustments()["picture_control"]
    pc_red.update(name="monochrome", filter="red", toning="bw")
    pc_grn = A.default_adjustments()["picture_control"]
    pc_grn.update(name="monochrome", filter="green", toning="bw")
    m_red = ops.apply_picture_control(img, pc_red, ctx)
    m_grn = ops.apply_picture_control(img, pc_grn, ctx)
    # Red filter makes red patch bright and green patch darker; Green filter does the reverse
    assert m_red[:32, 32:].mean() > m_grn[:32, 32:].mean() + 0.15
    assert m_grn[32:, :32].mean() > m_red[32:, :32].mean() + 0.15

    # Color modes produce distinct rendering
    pc_m1 = A.default_adjustments()["picture_control"]; pc_m1["color_mode"] = "mode1"
    pc_m2 = A.default_adjustments()["picture_control"]; pc_m2["color_mode"] = "mode2"
    pc_m3 = A.default_adjustments()["picture_control"]; pc_m3["color_mode"] = "mode3"
    r1 = ops.apply_picture_control(img, pc_m1, ctx)
    r2 = ops.apply_picture_control(img, pc_m2, ctx)
    r3 = ops.apply_picture_control(img, pc_m3, ctx)
    assert np.abs(r1 - r2).mean() > 1e-3 and np.abs(r1 - r3).mean() > 1e-3


def test_noise_reduction_methods_and_standalone_astro():
    rng = np.random.default_rng(7)
    dark = np.full((64, 64, 3), 0.05, dtype=np.float32)
    dark[20, 20] = [0.95, 0.95, 0.95]  # single hot pixel
    dark[40, 40] = [0.90, 0.20, 0.90]
    nr = A.default_adjustments()["noise_reduction"]
    nr["astro"] = 85.0  # luminance=0, edge=0!
    clean = ops.apply_noise_reduction(dark, nr, {"radius_scale": 1.0})
    assert clean[20, 20].mean() < 0.35, "Standalone Astro NR must suppress isolated hot pixels"

    noisy = np.clip(0.5 + rng.normal(0, 0.06, (64, 64, 3)), 0, 1).astype(np.float32)
    for method in ("faster", "camera_compatible", "better", "better2013"):
        nr2 = A.default_adjustments()["noise_reduction"]
        nr2.update(method=method, luminance=60.0, edge=25.0)
        res = ops.apply_noise_reduction(noisy, nr2, {"radius_scale": 1.0})
        assert np.isfinite(res).all() and res.std() < noisy.std()


def test_geometry_keystone_and_include_no_data():
    img = np.full((120, 160, 3), 0.5, dtype=np.float32)
    img[30:90, 40:120] = [0.8, 0.4, 0.2]
    g_crop = A.default_adjustments()["geometry"]
    g_crop.update(straighten=10.0, include_no_data=False)
    out_crop = ops.apply_geometry(img, g_crop, {})
    assert out_crop.shape == img.shape
    # Corners must have valid image data (>0.2), zero black triangles
    assert out_crop[0, 0].mean() > 0.2 and out_crop[-1, -1].mean() > 0.2

    g_inc = A.default_adjustments()["geometry"]
    g_inc.update(straighten=10.0, include_no_data=True)
    out_inc = ops.apply_geometry(img, g_inc, {})
    assert out_inc[0, 0].mean() < 0.01  # black corner when include_no_data=True

    # Horizontal and vertical keystone warps differ cleanly
    gh = A.default_adjustments()["geometry"]; gh["perspective_h"] = 40.0
    gv = A.default_adjustments()["geometry"]; gv["perspective_v"] = 40.0
    oh = ops.apply_geometry(img, gh, {})
    ov = ops.apply_geometry(img, gv, {})
    assert np.abs(oh - ov).mean() > 0.01


def test_lch_hue_range_lightness_and_dust_off():
    # Pure green patch (hue 120 deg)
    img = np.full((64, 64, 3), [0.2, 0.75, 0.2], dtype=np.float32)
    lch60 = A.default_adjustments()["lch"]
    lch60["hue_range"] = 60
    lch60["hue"] = {"greens": [[0.0, 0.5], [0.33, 0.9], [1.0, 0.5]]}
    lch180 = A.default_adjustments()["lch"]
    lch180["hue_range"] = 180
    lch180["hue"] = {"greens": [[0.0, 0.5], [0.33, 0.9], [1.0, 0.5]]}
    r60 = ops.apply_lch(img, lch60)
    r180 = ops.apply_lch(img, lch180)
    assert np.abs(r60 - img).mean() > 0.01
    assert np.abs(r180 - img).mean() > np.abs(r60 - img).mean()

    # Color Lightness band adjustment
    lch_l = A.default_adjustments()["lch"]
    lch_l["lightness"] = {"greens": [[0.0, 0.0], [0.5, 0.75], [1.0, 1.0]]}
    rl = ops.apply_lch(img, lch_l)
    assert rl.mean() > img.mean() + 0.05

    # Reference-frame dust off: white reference with a single dark sensor speck
    ref = np.full((96, 96, 3), 0.90, dtype=np.float32)
    ref[46:50, 46:50] = 0.45
    photo = np.full((96, 96, 3), 0.65, dtype=np.float32)
    photo[46:50, 46:50] = 0.20  # dust spot on sensor at (48, 48)
    photo[10:30, 10:30] = 0.10  # real dark object in scene (must NOT be erased!)
    fixed = ops.apply_dust_off(photo, {"ref": "dummy", "intensity": 60.0}, {"dust_ref": ref})
    assert fixed[48, 48].mean() > 0.55  # dust speck removed
    assert fixed[20, 20].mean() < 0.15  # real scene object untouched

    # Control point full mask
    m = ops.control_point_full_mask(photo, {"x": 0.5, "y": 0.5, "r": 0.25, "colour_gate": False})
    assert m.shape == (96, 96) and m[48, 48] > 0.9 and m[0, 0] < 0.05


@_needs_nef
def test_prophoto_rgb_and_advanced_export_and_16bit_load(tmp_path):
    import io
    import tifffile
    from PIL import Image, ImageCms
    from darkframe.engine import export as E
    from darkframe.engine import icc

    # ProPhoto RGB ICC profile matches LittleCMS
    prof = ImageCms.ImageCmsProfile(io.BytesIO(icc.profile_bytes("prophoto_rgb")))
    assert "ProPhoto" in ImageCms.getProfileDescription(prof)
    x = np.random.default_rng(11).random((20, 30, 3)).astype(np.float32)
    u8 = np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)
    ref = ImageCms.profileToProfile(Image.fromarray(u8), icc.open_profile("srgb"),
                                    icc.open_profile("prophoto_rgb"), outputMode="RGB")
    ref = np.asarray(ref).astype(np.float32) / 255.0
    ours = icc.convert(u8.astype(np.float32) / 255.0, "prophoto_rgb")
    assert float(np.abs(ref - ours).mean() * 255) < 1.5

    # Prepare a temp copy of NEF with IPTC & GPS sidecar so export embeds XMP + GPS
    src = tmp_path / "DSC_3497.NEF"
    shutil.copy(NEF, src)
    SC.write_sidecar(str(src), A.default_adjustments(), rating=5, label=5, protected=True,
                     iptc={"title": "Alpine Dawn", "keywords": ["nikon", "landscape"], "creator": "Test Photographer"},
                     gps={"lat": 35.6762, "lon": 139.6503, "alt": 42.0})

    # JPEG with XMP, GPS, ProPhoto, output sharpening, 4:4:4 subsampling, DPI
    jpg = export_image(str(src), str(tmp_path / "adv.jpg"), A.default_adjustments(), "jpeg",
                       quality=94, jpeg_subsampling=0, color_space="prophoto_rgb",
                       dpi=300, output_sharpen="print",
                       resize={"mode": "pixels", "w": 400, "h": 400, "keep_aspect": True})
    raw_jpg = open(jpg, "rb").read()
    assert b"Alpine Dawn" in raw_jpg and b"http://ns.adobe.com/xap/1.0/" in raw_jpg
    with Image.open(jpg) as im:
        assert max(im.size) == 400 and min(im.size) < 400  # kept 3:2 aspect inside 400x400
        ex = im.getexif()
        assert 34853 in ex  # GPS IFD present

    # Conflict resolution: rename and skip
    jpg2 = export_image(str(src), jpg, A.default_adjustments(), "jpeg",
                        resize={"mode": "short_edge", "value": 120}, conflict="rename")
    assert jpg2 != jpg and jpg2.endswith("_1.jpg") and os.path.exists(jpg2)
    mtime_before = os.path.getmtime(jpg)
    export_image(str(src), jpg, A.default_adjustments(), "jpeg", conflict="skip")
    assert os.path.getmtime(jpg) == mtime_before

    # 16-bit TIFF with XMP + zlib compression, and verify 16-bit raster load preserves bit depth
    t16 = export_image(str(src), str(tmp_path / "adv16.tif"), A.default_adjustments(), "tiff",
                       bit_depth=16, tiff_compression="zlib", resize={"mode": "long_edge", "value": 240})
    with tifffile.TiffFile(t16) as tf:
        assert 700 in tf.pages[0].tags  # XMP embedded in TIFF
    loaded_t16 = load_image(t16)
    assert not loaded_t16.is_raw and loaded_t16.rgb.shape[1] == 240

    # 16-bit PNG with XMP chunk and 16-bit decode
    p16 = export_image(str(src), str(tmp_path / "adv16.png"), A.default_adjustments(), "png",
                       bit_depth=16, resize={"mode": "long_edge", "value": 240})
    assert b"XML:com.adobe.xmp" in open(p16, "rb").read()
    loaded_p16 = load_image(p16)
    assert loaded_p16.rgb.shape[1] == 240

    # Subfolder & extended template tokens
    assert len(E.subfolder_for(str(src), "ymd_dash")) == 10
    assert "/" in E.subfolder_for(str(src), "ymd_slash").replace("\\", "/")
    tpl = E.render_filename_template("{name}_{camera}_{iso}_r{rating}_{seq:2}", str(src), 1)
    assert "DSC_3497" in tpl and "ISO" in tpl and "_r5_02" in tpl


@_needs_nef
def test_sidecar_xmp_attributes_iptc_gps_snapshots_and_albums(tmp_path):
    img = tmp_path / "pic.NEF"
    img.write_bytes(b"fake")
    # External tool XMP with attribute-only Rating & Label (no mdat block)
    (tmp_path / "pic.xmp").write_text(
        '<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/"><rdf:Description rdf:about="" '
        'xmp:Rating="3" xmp:Label="cyan"/></rdf:RDF>', encoding="utf-8")
    got = SC.read_sidecar(str(img))
    assert got["rating"] == 3 and got["label"] == 5

    # Full roundtrip with protected, iptc, gps, snapshots
    snaps = [{"name": "Warm", "timestamp": "2026-12-19 00:00", "adjustments": A.normalize({"exposure": {"ev": 0.5}})}]
    SC.write_sidecar(str(img), A.default_adjustments(), rating=4, label=6, protected=True,
                     iptc={"title": "Sunset", "keywords": ["sky", "dusk"], "city": "Tokyo"},
                     gps={"lat": 35.68, "lon": 139.76, "alt": 15.0}, snapshots=snaps)
    got2 = SC.read_sidecar(str(img))
    assert got2["protected"] is True and got2["label"] == 6
    assert got2["iptc"]["title"] == "Sunset" and got2["iptc"]["keywords"] == ["sky", "dusk"]
    assert got2["iptc"]["city"] == "Tokyo"
    assert abs(got2["gps"]["lat"] - 35.68) < 1e-4
    assert len(got2["snapshots"]) == 1 and got2["snapshots"][0]["name"] == "Warm"

    # Selective adjustment diff & merge
    a = A.default_adjustments()
    a["exposure"]["ev"] = 1.25
    a["active_dlighting"] = "high"
    mods = A.modified_sections(a)
    assert set(mods) == {"exposure", "active_dlighting"}
    merged = A.merge_selected_adjustments(A.default_adjustments(), a, ["exposure"])
    assert merged["exposure"]["ev"] == 1.25 and merged["active_dlighting"] == "off"

    # Catalog Albums CRUD
    cat = Catalog(str(tmp_path / "alb.db"))
    aid = cat.create_album("Favorites 2026")
    cat.add_to_album(aid, [str(img)])
    assert cat.album_paths(aid) == [str(img)]
    assert cat.albums_for_file(str(img)) == [aid]
    cat.rename_album(aid, "Best Shots")
    assert any(x["name"] == "Best Shots" and x["count"] == 1 for x in cat.list_albums())
    cat.remove_from_album(aid, [str(img)])
    assert cat.album_paths(aid) == []
    cat.delete_album(aid)
    assert cat.list_albums() == []


# ---------------------------------------------------------------------------
# Engine audit fixes & v0.3 complete offline 1:1 backend modules
# ---------------------------------------------------------------------------

def test_all_32_picture_controls_and_effect_level():
    assert len(A.STANDARD_PICTURE_CONTROLS) == 9
    assert len(A.MONOCHROME_CONTROLS) == 3
    assert len(A.CREATIVE_PICTURE_CONTROLS) == 20
    assert len(A.PICTURE_CONTROLS) == 32
    grouped = [name for _g, items in A.PICTURE_CONTROL_GROUPS for name in items]
    assert grouped == A.PICTURE_CONTROLS
    for name in A.PICTURE_CONTROLS:
        assert name in A.PICTURE_CONTROL_LABELS

    # Rich multi-colour gradient patch
    img = np.zeros((48, 64, 3), dtype=np.float32)
    img[:24, :32] = [0.82, 0.22, 0.18]   # warm red
    img[:24, 32:] = [0.20, 0.72, 0.24]   # foliage green
    img[24:, :32] = [0.22, 0.36, 0.84]   # sky blue
    img[24:, 32:] = [0.55, 0.48, 0.42]   # skin / warm midtone
    ctx = {"is_raw": False, "radius_scale": 1.0}

    for name in A.PICTURE_CONTROLS:
        pc = A.default_adjustments()["picture_control"]
        pc["name"] = name
        out = ops.apply_picture_control(img, pc, ctx)
        assert out.shape == img.shape and out.dtype == np.float32, name
        assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0, name
        if name != "camera":
            assert np.abs(out - img).mean() > 1e-4, f"Picture Control {name!r} had no effect"
        # Effect Level (apply=0 -> original, apply=50 -> intermediate)
        if name in ("vivid", "dramatic", "dream", "deep_tone_monochrome", "rich_tone_portrait"):
            pc0 = dict(pc, apply=0.0)
            pc50 = dict(pc, apply=50.0)
            out0 = ops.apply_picture_control(img, pc0, ctx)
            out50 = ops.apply_picture_control(img, pc50, ctx)
            assert np.allclose(out0, img, atol=1e-4), name
            d50 = float(np.abs(out50 - img).mean())
            d100 = float(np.abs(out - img).mean())
            assert 0.2 * d100 < d50 < 0.8 * d100, f"apply=50 not intermediate for {name}"

    # All 3 Monochrome controls must honour Filter Effect before B&W conversion
    for mono in A.MONOCHROME_CONTROLS:
        pc_bw = A.default_adjustments()["picture_control"]
        pc_bw.update(name=mono, filter="none", toning="bw")
        bw = ops.apply_picture_control(img, pc_bw, ctx)
        chroma = float(np.abs(bw[..., 0] - bw[..., 1]).mean() + np.abs(bw[..., 1] - bw[..., 2]).mean())
        assert chroma < 1e-3, f"{mono} B&W output must be neutral grey"

        pc_red = dict(pc_bw, filter="red")
        pc_grn = dict(pc_bw, filter="green")
        m_red = ops.apply_picture_control(img, pc_red, ctx)
        m_grn = ops.apply_picture_control(img, pc_grn, ctx)
        assert m_red[:24, :32].mean() > m_grn[:24, :32].mean() + 0.12, mono
        assert m_grn[:24, 32:].mean() > m_red[:24, 32:].mean() + 0.12, mono


def test_engine_audit_fixes_headroom_wb_rotation_and_defaults():
    from darkframe.engine.rawio import ImageData

    # 1. Highlight headroom >1.0 recovery through Picture Control AND Light & Color
    lin = np.full((32, 64, 3), 0.35, dtype=np.float32)
    lin[:, :32] = 1.15   # bright highlight
    lin[:, 32:] = 2.60   # super-bright highlight (>1.0 headroom)
    im = ImageData(rgb=lin, meta={}, is_raw=True)
    base = pipeline.develop(im, A.default_adjustments())
    assert abs(float(base[:, 32:].mean() - base[:, :32].mean())) < 0.01  # both clipped near 1.0

    adj_pc = A.default_adjustments()
    adj_pc["picture_control"]["highlight"] = -85.0
    rec_pc = pipeline.develop(im, adj_pc)
    assert float(rec_pc[:, 32:].mean() - rec_pc[:, :32].mean()) > 0.025, "PC highlight recovery lost >1.0 headroom"

    adj_lc = A.default_adjustments()
    adj_lc["light_color"]["highlight"] = 85.0
    rec_lc = pipeline.develop(im, adj_lc)
    assert float(rec_lc[:, 32:].mean() - rec_lc[:, :32].mean()) > 0.025, "Light&Color highlight recovery lost >1.0 headroom"

    # 2. White balance fine_temp sign (positive = warmer / higher R/B) & distinct fluorescent tints
    m_warm = ops.white_balance_multipliers({"mode": "camera", "fine_temp": 40.0}, 5500.0)
    m_cool = ops.white_balance_multipliers({"mode": "camera", "fine_temp": -40.0}, 5500.0)
    assert (m_warm[0] / m_warm[2]) > (m_cool[0] / m_cool[2])
    m_fl = ops.white_balance_multipliers({"mode": "fluorescent_day_white"}, 5500.0)
    m_hi = ops.white_balance_multipliers({"mode": "high_cri_5000"}, 5500.0)
    assert not np.allclose(m_fl, m_hi, atol=1e-3)

    # 3. Rotation direction: 90 is true 90 deg CLOCKWISE, 270 is 90 deg CCW
    marker = np.zeros((40, 60, 3), dtype=np.float32)
    marker[0:8, 0:8] = 1.0  # top-left corner
    r90 = ops.apply_geometry(marker, {"rotation": 90}, {})
    assert r90.shape == (60, 40, 3)
    assert r90[0:8, -8:].mean() > 0.9 and r90[-8:, 0:8].mean() < 0.1  # moved to top-right
    r270 = ops.apply_geometry(marker, {"rotation": 270}, {})
    assert r270.shape == (60, 40, 3)
    assert r270[-8:, 0:8].mean() > 0.9 and r270[0:8, -8:].mean() < 0.1  # moved to bottom-left

    # 4. Negative quick_sharp softens high-frequency detail
    cb = np.zeros((32, 32, 3), dtype=np.float32)
    cb[::2, ::2] = 0.85
    cb[1::2, 1::2] = 0.85
    cb[::2, 1::2] = 0.15
    cb[1::2, ::2] = 0.15
    pc_soft = A.default_adjustments()["picture_control"]
    pc_soft["quick_sharp"] = -80.0
    soft = ops.apply_picture_control(cb, pc_soft, {"is_raw": False, "radius_scale": 1.0})
    assert float(soft.std()) < float(cb.std()) - 0.02

    # 5. output_size respects enabled["geometry"] == False
    adj_g = A.default_adjustments()
    adj_g["geometry"]["crop"] = [0.0, 0.0, 0.5, 0.5]
    adj_g["enabled"]["geometry"] = False
    assert pipeline.output_size(adj_g, 6000, 4000) == (6000, 4000)

    # 6. is_default / modified_sections ignore UI-only keys and handle None sections
    adj_ui = A.default_adjustments()
    adj_ui["retouch"]["cp_colour_gate"] = True
    adj_ui["exposure"]["ui_expanded"] = True
    assert A.is_default(adj_ui)
    assert A.modified_sections(adj_ui) == []
    assert A.normalize({"exposure": None})["exposure"]["ev"] == 0.0


@_needs_nef
def test_fileops_copy_move_rename_batch_trash_and_voice_memo(tmp_path, monkeypatch):
    from darkframe.model import fileops

    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()

    p1 = src_dir / "IMG_001.NEF"
    p2 = src_dir / "IMG_002.NEF"
    p1.write_bytes(b"nef1")
    p2.write_bytes(b"nef2")
    SC.write_sidecar(str(p1), A.normalize({"exposure": {"ev": 0.5}}), rating=4, protected=False)
    SC.write_sidecar(str(p2), A.default_adjustments(), rating=5, protected=True)

    # Voice memo discovery
    assert fileops.find_voice_memo(str(p1)) is None
    wav1 = src_dir / "IMG_001.WAV"
    wav1.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    found_wav = fileops.find_voice_memo(str(p1))
    assert found_wav is not None and os.path.basename(found_wav) == "IMG_001.WAV"

    # copy_files preserves sidecar & auto-renames collisions
    copied1 = fileops.copy_files([str(p1)], str(dst_dir))
    assert len(copied1) == 1 and os.path.isfile(copied1[0][1])
    assert SC.read_sidecar(copied1[0][1])["rating"] == 4
    copied2 = fileops.copy_files([str(p1)], str(dst_dir))
    assert copied2[0][1].endswith("IMG_001_1.NEF")
    assert SC.read_sidecar(copied2[0][1])["adjustments"]["exposure"]["ev"] == 0.5

    # rename_file preserves extension + sidecar + handles collisions
    renamed = fileops.rename_file(copied2[0][1], "HolidayShot")
    assert renamed.endswith("HolidayShot.NEF") and os.path.isfile(renamed)
    assert SC.read_sidecar(renamed)["rating"] == 4

    # move_files relocates image + sidecar cleanly
    moved_dir = tmp_path / "moved"
    moved = fileops.move_files([renamed], str(moved_dir))
    assert len(moved) == 1 and not os.path.exists(renamed)
    assert os.path.isfile(moved[0][1]) and SC.read_sidecar(moved[0][1])["rating"] == 4

    # preview_batch_rename & batch_rename_files with overlapping names (two-phase safe)
    bdir = tmp_path / "batch"
    bdir.mkdir()
    ba = bdir / "shot_001.jpg"
    bb = bdir / "shot_002.jpg"
    ba.write_bytes(b"A")
    bb.write_bytes(b"B")
    SC.write_sidecar(str(ba), A.default_adjustments(), rating=1)
    SC.write_sidecar(str(bb), A.default_adjustments(), rating=2)
    # Reverse order into shot_001 / shot_002 -> guaranteed overlap swap!
    prev = fileops.preview_batch_rename([str(bb), str(ba)], "shot_{seq:3}", start_seq=1)
    assert prev == [("shot_002.jpg", "shot_001.jpg"), ("shot_001.jpg", "shot_002.jpg")]
    res = fileops.batch_rename_files([str(bb), str(ba)], "shot_{seq:3}", start_seq=1)
    assert len(res) == 2
    assert (bdir / "shot_001.jpg").read_bytes() == b"B"
    assert (bdir / "shot_002.jpg").read_bytes() == b"A"
    assert SC.read_sidecar(str(bdir / "shot_001.jpg"))["rating"] == 2
    assert SC.read_sidecar(str(bdir / "shot_002.jpg"))["rating"] == 1

    # trash_files: refuses protected (via arg AND via sidecar), recycles unprotected + sidecar
    recycled_calls: list[list[str]] = []

    def fake_recycle(targets: list[str]):
        recycled_calls.append(list(targets))
        for t in targets:
            if os.path.exists(t):
                os.remove(t)
        return True, ""

    monkeypatch.setattr(fileops, "_recycle_paths_win32", fake_recycle)
    p3 = src_dir / "IMG_003.NEF"
    p3.write_bytes(b"nef3")
    res_trash = fileops.trash_files(
        [str(p1), str(p2), str(p3), str(src_dir / "missing.NEF")],
        protected_paths=[str(p3)],
    )
    assert str(p1) in res_trash["deleted"]
    assert str(p2) in res_trash["skipped_protected"]  # sidecar protected=True
    assert str(p3) in res_trash["skipped_protected"]  # explicit protected_paths
    assert len(res_trash["errors"]) == 1              # missing.NEF
    assert os.path.exists(p2) and os.path.exists(p3)
    assert not os.path.exists(p1)
    assert not os.path.exists(wav1)
    assert len(recycled_calls) == 1 and len(recycled_calls[0]) == 3  # image + .xmp + .WAV


@_needs_nef
def test_multi_frame_merge_modes(tmp_path):
    import tifffile
    from PIL import Image
    from darkframe.engine import merge

    # Validation errors
    with pytest.raises(merge.MergeError):
        merge.merge_stack([NEF], str(tmp_path / "too_few.tif"))
    with pytest.raises(merge.MergeError):
        merge.merge_stack([NEF, NEF2], str(tmp_path / "bad_mode.tif"), mode="invalid")

    # Synthetic frames for fast deterministic tests of all 3 modes
    rng = np.random.default_rng(42)
    base = np.zeros((64, 96, 3), dtype=np.float32)
    base[:, :] = [0.45, 0.50, 0.55]
    base[16:48, 24:72] = [0.75, 0.35, 0.25]

    noisy_paths = []
    for i in range(3):
        arr = np.clip((base + rng.normal(0, 0.06, base.shape)) * 255.0, 0, 255).astype(np.uint8)
        fp = tmp_path / f"noisy_{i}.png"
        Image.fromarray(arr, "RGB").save(fp)
        noisy_paths.append(str(fp))

    # 1. Noise reduction stack -> 16-bit TIFF with reduced variance
    nr_out = tmp_path / "merged_nr.tif"
    merge.merge_stack(noisy_paths, str(nr_out), mode="noise_reduction")
    with tifffile.TiffFile(nr_out) as tf:
        pg = tf.pages[0]
        assert pg.dtype == np.uint16 and pg.shape == (64, 96, 3)
        assert "InterColorProfile" in pg.tags
        nr_arr = pg.asarray().astype(np.float32) / 65535.0
    single_err = float(np.abs(np.asarray(Image.open(noisy_paths[0])) / 255.0 - base).std())
    merged_err = float(np.abs(nr_arr - base).std())
    assert merged_err < single_err * 0.85

    # 2. 2x Super-Resolution -> 2x dimensions, 16-bit TIFF
    sr_out = tmp_path / "merged_sr.tif"
    merge.merge_stack(noisy_paths[:2], str(sr_out), mode="super_res")
    with tifffile.TiffFile(sr_out) as tf:
        pg = tf.pages[0]
        assert pg.dtype == np.uint16 and pg.shape == (128, 192, 3)

    # 3. HDR exposure fusion on dark / mid / bright brackets
    hdr_paths = []
    for i, scale in enumerate((0.25, 0.85, 1.8)):
        arr = np.clip(base * scale * 255.0, 0, 255).astype(np.uint8)
        fp = tmp_path / f"hdr_{i}.png"
        Image.fromarray(arr, "RGB").save(fp)
        hdr_paths.append(str(fp))
    hdr_out = tmp_path / "merged_hdr.tif"
    merge.merge_stack(hdr_paths, str(hdr_out), mode="hdr")
    with tifffile.TiffFile(hdr_out) as tf:
        pg = tf.pages[0]
        assert pg.dtype == np.uint16 and pg.shape == (64, 96, 3)
        hdr_arr = pg.asarray().astype(np.float32) / 65535.0
    assert np.isfinite(hdr_arr).all() and 0.15 < float(hdr_arr.mean()) < 0.85

    # 4. Real NEF merge smoke test (small max_side for speed)
    nef_out = tmp_path / "merged_nef.tif"
    progress_calls = []
    merge.merge_stack([NEF, NEF2], str(nef_out), mode="noise_reduction", max_side=240,
                      progress_cb=lambda c, t: progress_calls.append((c, t)))
    assert progress_calls and progress_calls[-1][0] == progress_calls[-1][1]
    with tifffile.TiffFile(nef_out) as tf:
        pg = tf.pages[0]
        assert pg.dtype == np.uint16 and "Make" in pg.tags and "InterColorProfile" in pg.tags


@_needs_nef
def test_gpx_parse_interpolate_and_geotag(tmp_path):
    import datetime as _dt
    from darkframe.engine import gpx

    # Copy sample NEF to temp dir so we never touch repo samples
    src = tmp_path / "DSC_3497.NEF"
    shutil.copy(NEF, src)
    meta = read_metadata(str(src))
    # Compute UTC timestamp corresponding to camera local time with +9h timezone offset
    ts_utc = gpx._parse_exif_dt(meta["datetime"], tz_offset_hours=9.0)
    assert ts_utc is not None
    t0 = _dt.datetime.fromtimestamp(ts_utc - 60, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1 = _dt.datetime.fromtimestamp(ts_utc + 60, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    gpx_file = tmp_path / "track.gpx"
    gpx_file.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="DarkframeTest" xmlns="http://www.topografix.com/GPX/1/1">\n'
        ' <trk><trkseg>\n'
        f'  <trkpt lat="35.6000" lon="139.6000"><ele>10.0</ele><time>{t0}</time></trkpt>\n'
        f'  <trkpt lat="35.7000" lon="139.8000"><ele>30.0</ele><time>{t1}</time></trkpt>\n'
        ' </trkseg></trk>\n'
        '</gpx>\n',
        encoding="utf-8",
    )

    pts = gpx.parse_gpx(str(gpx_file))
    assert len(pts) == 2 and pts[0]["alt"] == 10.0 and pts[1]["alt"] == 30.0

    # Midpoint interpolation & out-of-range gap rejection
    mid = gpx.interpolate_position(pts, ts_utc, max_gap_s=600)
    assert mid is not None
    assert abs(mid["lat"] - 35.65) < 1e-4 and abs(mid["lon"] - 139.70) < 1e-4 and abs(mid["alt"] - 20.0) < 0.2
    assert gpx.interpolate_position(pts, ts_utc + 5000, max_gap_s=600) is None

    # Antimeridian wraparound interpolation
    anti = [
        {"lat": 0.0, "lon": 179.9, "alt": 0.0, "ts": 100.0, "time": ""},
        {"lat": 0.0, "lon": -179.9, "alt": 0.0, "ts": 200.0, "time": ""},
    ]
    am = gpx.interpolate_position(anti, 150.0, max_gap_s=600)
    assert abs(abs(am["lon"]) - 180.0) < 1e-3

    # Full geotag_images -> writes sidecar + updates catalog
    cat = Catalog(str(tmp_path / "geo.db"))
    cat.upsert_file(FileRecord(path=str(src), folder=str(tmp_path), name=src.name, ext="nef", is_raw=True))
    res = gpx.geotag_images([str(src)], str(gpx_file), tz_offset_hours=9.0, max_gap_s=600, catalog=cat)
    assert res["trackpoint_count"] == 2 and str(src) in res["matched"] and not res["unmatched"] and not res["errors"]
    side = SC.read_sidecar(str(src))
    assert abs(side["gps"]["lat"] - 35.65) < 1e-4 and abs(side["gps"]["lon"] - 139.70) < 1e-4
    rec = cat.get(str(src))
    assert rec is not None and abs(rec.gps_lat - 35.65) < 1e-4 and abs(rec.gps_lon - 139.70) < 1e-4


@_needs_nef
def test_catalog_smartlists_and_webp_unicode_png16_tiff_gps_export(tmp_path):
    from PIL import Image
    from darkframe.engine.service import PreviewService

    # 1. Catalog Smart Lists CRUD + overwrite + persistence
    db = str(tmp_path / "smart.db")
    cat = Catalog(db)
    sid = cat.save_smartlist("5-Star RAWs", {"type": "raw", "rating": 5})
    assert sid > 0
    items = cat.list_smartlists()
    assert len(items) == 1 and items[0]["name"] == "5-Star RAWs" and items[0]["filter"]["rating"] == 5
    sid2 = cat.save_smartlist("5-Star RAWs", {"type": "raw", "rating": 4, "protected": True})
    assert sid2 == sid
    cat2 = Catalog(db)
    items2 = cat2.list_smartlists()
    assert len(items2) == 1 and items2[0]["filter"]["rating"] == 4 and items2[0]["filter"]["protected"] is True
    cat2.delete_smartlist(sid)
    assert cat2.list_smartlists() == []

    # Prepare temp NEF with IPTC + GPS sidecar
    src = tmp_path / "DSC_3497.NEF"
    shutil.copy(NEF, src)
    SC.write_sidecar(str(src), A.default_adjustments(), rating=5, label=2,
                     iptc={"title": "Harbor View", "keywords": ["sea", "dusk"]},
                     gps={"lat": 35.6762, "lon": 139.6503, "alt": 42.5})
    small = {"mode": "long_edge", "value": 320}

    # 2. WebP export: quality, ICC, EXIF readback, XMP
    wp_hi = export_image(str(src), str(tmp_path / "out_hi.webp"), A.default_adjustments(), "webp",
                         quality=92, resize=small)
    wp_lo = export_image(str(src), str(tmp_path / "out_lo.webp"), A.default_adjustments(), "webp",
                         quality=25, resize=small)
    assert os.path.getsize(wp_hi) > os.path.getsize(wp_lo) > 500
    with Image.open(wp_hi) as im:
        assert im.format == "WEBP" and max(im.size) == 320
        assert im.info.get("icc_profile")
        assert b"Harbor View" in (im.info.get("xmp") or b"")
    wmeta = read_metadata(wp_hi)
    assert "NIKON" in wmeta["camera"].upper() and abs(wmeta["gps_lat"] - 35.6762) < 1e-3

    # 3. 16-bit PNG export on Unicode Windows path + EXIF readback
    uni_png = str(tmp_path / "日本語_café_16bit.png")
    export_image(str(src), uni_png, A.default_adjustments(), "png", bit_depth=16, resize=small)
    assert os.path.isfile(uni_png) and os.path.getsize(uni_png) > 5000
    pmeta = read_metadata(uni_png)
    assert "NIKON" in pmeta["camera"].upper() and abs(pmeta["gps_lat"] - 35.6762) < 1e-3
    loaded_uni = load_image(uni_png)
    assert loaded_uni.rgb.shape[1] == 320

    # 4. 16-bit TIFF export carries patched GPS SubIFD readable by read_metadata
    tif_gps = export_image(str(src), str(tmp_path / "gps16.tif"), A.default_adjustments(), "tiff",
                           bit_depth=16, resize=small)
    tmeta = read_metadata(tif_gps)
    assert abs(tmeta["gps_lat"] - 35.6762) < 1e-3 and abs(tmeta["gps_lon"] - 139.6503) < 1e-3
    assert tmeta["gps_alt"] is not None and abs(tmeta["gps_alt"] - 42.5) < 0.5

    # 5. PreviewService bounded cache & clean shutdown
    svc = PreviewService(max_side=320)
    svc.invalidate(str(src))
    svc.shutdown()


@_needs_nef
def test_fast_large_sigma_blur_and_geometry_aligned_before(tmp_path):
    import time
    import cv2
    from darkframe.engine.service import PreviewService

    # 1. Downsampled large-sigma Gaussian blur accuracy vs direct OpenCV GaussianBlur
    rng = np.random.default_rng(123)
    img = np.zeros((320, 480, 3), dtype=np.float32)
    img[:, :] = [0.25, 0.45, 0.65]
    img[80:240, 120:360] = [0.85, 0.30, 0.20]
    img = np.clip(img + rng.normal(0, 0.02, img.shape), 0.0, 1.0).astype(np.float32)

    for sigma in (12.0, 36.0, 80.0):
        fast = ops.blur(img, sigma)
        ref = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
        assert fast.shape == img.shape and fast.dtype == np.float32
        assert float(np.abs(fast - ref).mean()) < 0.005
        assert float(np.abs(fast - ref).max()) < 0.02

    # Performance guard on 2400px image with ADL-scale sigma (~72px)
    big = np.full((1600, 2400, 3), 0.45, dtype=np.float32)
    big[400:1200, 600:1800] = 0.80
    t0 = time.perf_counter()
    out_big = ops.blur(big, 72.0)
    elapsed = time.perf_counter() - t0
    assert out_big.shape == big.shape
    assert elapsed < 0.8, f"Large-sigma blur took {elapsed:.2f}s (should be <0.8s)"

    # 2. PreviewService returns geometry-aligned Before matching rotated+cropped After
    src = tmp_path / "DSC_3497.NEF"
    shutil.copy(NEF, src)
    adj = A.default_adjustments()
    adj["exposure"]["ev"] = 0.6
    adj["geometry"]["rotation"] = 90
    adj["geometry"]["crop"] = [0.1, 0.1, 0.6, 0.7]
    svc = PreviewService(max_side=360)
    got = {}
    svc.developed.connect(lambda p, g, rgb, bef, meta: got.update(rgb=rgb, bef=bef))
    svc._gen = 1
    svc._work(1, svc._cache_epoch, svc.max_side, str(src), adj, True)
    assert "rgb" in got and got["bef"] is not None
    assert got["bef"].shape == got["rgb"].shape
    assert float(got["rgb"].mean()) > float(got["bef"].mean()) + 0.03
    assert any(isinstance(k, tuple) and k[0] == str(src) for k in svc._before_cache)
    svc.invalidate(str(src))
    assert not any((k == str(src) or (isinstance(k, tuple) and k[0] == str(src))) for k in svc._before_cache)
    svc.shutdown()


def test_smart_auto_edit_engine_scenes_wb_card_and_strength():
    import cv2
    from darkframe.engine import auto_edit as AE

    # 1. Synthetic warm card image with crisp printed text strokes inside a border
    card_u8 = np.full((360, 480, 3), [76, 64, 51], dtype=np.uint8)  # warm desk
    cv2.rectangle(card_u8, (110, 40), (370, 320), (209, 189, 143), -1)   # warm card body
    cv2.rectangle(card_u8, (110, 40), (370, 320), (20, 20, 20), 4)       # dark card border
    for row_y in range(180, 300, 22):
        cv2.putText(card_u8, "HP 110 ATTACK 60", (130, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)
    card = card_u8.astype(np.float32) / 255.0
    # Slightly soften to simulate slight out-of-focus shot
    card_soft = cv2.GaussianBlur(card, (5, 5), 1.0)

    prop = AE.propose_edits(card_soft, mode="auto", strength=100.0)
    assert prop.detected_scene == "card_document"
    assert prop.analysis.card_rect_found is True
    # Warm cast -> negative fine_temp to neutralize
    assert prop.adjustments["white_balance"]["fine_temp"] < 0.0
    # Card/Document boosts text clarity & USM sharpening
    assert prop.adjustments["picture_control"]["clarity"] > 10.0
    assert prop.adjustments["sharpness"]["mode"] == "unsharp"
    assert prop.adjustments["sharpness"]["amount"] > 15.0
    assert len(prop.findings) >= 1 and len(prop.changes_summary) >= 2

    # 2. Strength=0 yields no tonal changes and preserves user crop/rotation from base_adj
    base = A.default_adjustments()
    base["geometry"]["rotation"] = 90
    base["geometry"]["crop"] = [0.1, 0.1, 0.8, 0.8]
    prop0 = AE.propose_edits(card_soft, mode="card_document", strength=0.0, base_adj=base)
    assert prop0.adjustments["exposure"]["ev"] == 0.0
    assert prop0.adjustments["picture_control"]["clarity"] == 0.0
    assert prop0.adjustments["geometry"]["rotation"] == 90
    assert prop0.adjustments["geometry"]["crop"] == [0.1, 0.1, 0.8, 0.8]
    # Even with auto card-crop enabled, a manual base crop is preserved.
    prop_c = AE.propose_edits(card_soft, mode="card_document", strength=100.0,
                              base_adj=base, include_card_crop=True)
    assert prop_c.adjustments["geometry"]["crop"] == [0.1, 0.1, 0.8, 0.8]

    # 3. Cool dark noisy shot -> detected low_light, lifts exposure, warms WB, adds NR
    rng = np.random.default_rng(9)
    dark_cool = np.clip(
        np.full((240, 320, 3), [0.12, 0.16, 0.24], dtype=np.float32) + rng.normal(0, 0.04, (240, 320, 3)),
        0.0, 1.0,
    ).astype(np.float32)
    prop_ll = AE.propose_edits(dark_cool, mode="auto", strength=100.0, meta={"iso": 3200})
    assert prop_ll.detected_scene == "low_light"
    assert prop_ll.adjustments["exposure"]["ev"] > 0.1
    assert prop_ll.adjustments["white_balance"]["fine_temp"] > 0.0
    assert prop_ll.adjustments["noise_reduction"]["luminance"] > 10.0

    # 4. Every mode produces valid normalized adjustments that develop cleanly
    from darkframe.engine.rawio import ImageData
    im = ImageData(rgb=card_soft, meta={}, is_raw=False)
    for mode_key, _lbl in AE.AUTO_MODES:
        p_m = AE.propose_edits(card_soft, mode=mode_key, strength=80.0, include_straighten=True)
        out = pipeline.develop(im, p_m.adjustments)
        assert out.shape == card_soft.shape and np.isfinite(out).all()


def test_auto_edit_hardware_detection_slab_card_and_portrait():
    """Motherboards/GPUs must classify as Macro/Product/Hardware without card crop,
    bright slab-card photos as Card/Document, and real skin blobs still as Portrait."""
    import cv2
    from darkframe.engine import auto_edit as AE

    # 1. Synthetic motherboard: dark PCB on a colourful mat, dense slots/chips/fans.
    rng = np.random.default_rng(7)
    h, w = 480, 720
    mat = np.zeros((h, w, 3), np.uint8)
    mat[:] = (70, 120, 160)
    for i in range(0, h, 24):
        mat[i:i + 12, :] = (140, 70, 130)
    for i in range(0, w, 24):
        mat[:, i:i + 12] = np.maximum(mat[:, i:i + 12], (80, 150, 120))
    pts = np.array([[70, 40], [640, 30], [660, 430], [55, 440]], np.int32)
    cv2.fillPoly(mat, [pts], (28, 32, 38))
    cv2.polylines(mat, [pts], True, (200, 200, 205), 2)
    for i in range(12):
        x = 100 + i * 44
        cv2.rectangle(mat, (x, 70), (x + 14, 360), (15, 18, 22), -1)
        cv2.rectangle(mat, (x + 2, 74), (x + 12, 356), (190, 45, 40), -1)
    for _ in range(40):
        x = int(rng.integers(80, 610)); y = int(rng.integers(60, 390))
        bw = int(rng.integers(12, 40)); bh = int(rng.integers(8, 26))
        cv2.rectangle(mat, (x, y), (x + bw, y + bh), (45, 50, 58), -1)
        cv2.rectangle(mat, (x, y), (x + bw, y + bh), (160, 165, 170), 1)
    for _ in range(30):
        x = int(rng.integers(80, 640)); y = int(rng.integers(60, 400))
        cv2.line(mat, (x, y), (min(700, x + int(rng.integers(20, 90))),
                               y + int(rng.integers(-20, 20))), (150, 150, 145), 1)
    for cx, cy in ((230, 230), (520, 200)):
        cv2.circle(mat, (cx, cy), 48, (20, 20, 24), -1)
        cv2.circle(mat, (cx, cy), 42, (150, 150, 155), 2)
        for k in range(9):
            a = k * np.pi / 4.5
            cv2.line(mat, (cx, cy), (int(cx + 40 * np.cos(a)), int(cy + 40 * np.sin(a))),
                     (180, 180, 185), 2)
    mb = mat.astype(np.float32) / 255.0
    prop = AE.propose_edits(mb, mode="auto", strength=100.0,
                            include_straighten=True, include_card_crop=True)
    assert prop.detected_scene == "macro_product"
    assert prop.analysis.hardware_detected is True
    assert prop.analysis.card_rect_found is False
    assert prop.analysis.card_crop is None
    assert prop.adjustments["geometry"]["crop"] is None
    assert prop.adjustments["geometry"]["perspective_h"] == 0.0
    assert prop.adjustments["geometry"]["perspective_v"] == 0.0
    assert prop.adjustments["geometry"]["straighten"] == 0.0
    assert any("hardware" in f.lower() for f in prop.findings)
    # Colour-critical electronics: no WB chase, no saturation push, restrained
    # contrast/clarity/sharpening so PCB colours and fine traces stay natural.
    assert prop.adjustments["white_balance"]["fine_temp"] == 0.0
    assert prop.adjustments["white_balance"]["fine_tint"] == 0.0
    assert prop.adjustments["picture_control"]["saturation"] == 0.0
    assert prop.adjustments["picture_control"]["contrast"] <= 4.0
    assert prop.adjustments["picture_control"]["clarity"] <= 10.0
    assert prop.adjustments["sharpness"]["amount"] <= 20.0

    # 2. Bright graded-slab/card photo on a white wall + wooden desk (no crisp quad
    #    contour) still classifies as card/document, not portrait or hardware.
    sh, sw = 720, 480
    slab = np.full((sh, sw, 3), 236, np.uint8)
    slab[610:, :] = (150, 115, 82)
    cv2.rectangle(slab, (156, 70), (324, 590), (205, 205, 210), -1)
    cv2.rectangle(slab, (164, 78), (316, 582), (120, 80, 165), -1)
    for yy in range(90, 570, 26):
        for xx in range(174, 310, 26):
            col = (230, 225, 215) if ((xx // 26 + yy // 26) % 2 == 0) else (155, 115, 195)
            cv2.rectangle(slab, (xx, yy), (xx + 14, yy + 14), col, -1)
    cv2.rectangle(slab, (168, 86), (312, 210), (235, 235, 235), -1)
    for i in range(5):
        cv2.putText(slab, "CARD LABEL TEXT 2024", (174, 110 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (40, 40, 45), 1)
    cv2.ellipse(slab, (240, 370), (30, 45), 0, 0, 360, (235, 205, 185), -1)
    cv2.rectangle(slab, (208, 410), (272, 540), (220, 225, 228), -1)
    cv2.rectangle(slab, (208, 500), (272, 570), (55, 140, 135), -1)
    for i in range(6):
        cv2.putText(slab, "PARALLEL ART", (176, 300 + i * 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, (30, 25, 35), 1)
    slab_rgb = slab.astype(np.float32) / 255.0
    prop_slab = AE.propose_edits(slab_rgb, mode="auto", strength=100.0, include_card_crop=True)
    assert prop_slab.detected_scene == "card_document"
    assert prop_slab.analysis.hardware_detected is False

    # 3. Compact warm skin blob on a neutral background still detects as portrait.
    portrait = np.full((480, 360, 3), 0.45, np.float32)
    portrait[..., 0] *= 0.9
    portrait[..., 2] *= 0.9
    cv2.ellipse(portrait, (180, 170), (70, 95), 0, 0, 360, (0.80, 0.58, 0.46), -1)
    cv2.rectangle(portrait, (150, 250), (210, 360), (0.80, 0.58, 0.46), -1)
    prop_portrait = AE.propose_edits(portrait, mode="auto", strength=100.0)
    assert prop_portrait.detected_scene == "portrait"


@_needs_nef
@pytest.mark.skipif(not os.path.isdir(r"C:\D5600"), reason="local D5600 sample folder not present")
def test_auto_edit_d5600_hardware_and_card_scene_regression():
    from darkframe.engine import auto_edit as AE
    from darkframe.engine.rawio import extract_embedded_thumb

    cases = {
        "DSC_3108.NEF": "macro_product",   # liquid cooler / radiator
        "DSC_3471.NEF": "macro_product",   # PC interior with GPU + tubing
        "DSC_3538.NEF": "macro_product",   # EVGA motherboard on desk mat
        "DSC_3540.NEF": "macro_product",   # EVGA motherboard closer framing
        "DSC_3606.NEF": "macro_product",   # GPU on black box (was portrait)
        "DSC_3113.NEF": "card_document",   # Pokémon card in slab
    }
    for fn, expected in cases.items():
        path = os.path.join(r"C:\D5600", fn)
        if not os.path.isfile(path):
            continue
        thumb = extract_embedded_thumb(path, max_side=720)
        assert thumb is not None
        info = AE.analyze_image(thumb.astype(np.float32) / 255.0)
        assert info.detected_scene == expected, fn
        if expected == "macro_product":
            assert info.hardware_detected is True, fn
            assert info.card_rect_found is False, fn
            assert info.card_crop is None, fn
            prop = AE.propose_edits(thumb.astype(np.float32) / 255.0, mode="auto", strength=100.0)
            assert prop.used_mode == "macro_product", fn
            assert prop.adjustments["white_balance"]["fine_temp"] == 0.0, fn
            assert prop.adjustments["white_balance"]["fine_tint"] == 0.0, fn
            assert prop.adjustments["picture_control"]["saturation"] == 0.0, fn
            assert prop.adjustments["picture_control"]["contrast"] <= 4.0, fn
            assert prop.adjustments["exposure"]["ev"] <= 0.60, fn
            assert not any("color cast" in f.lower() for f in prop.findings), fn
        else:
            assert info.hardware_detected is False, fn


def test_auto_edit_outdoor_dense_foliage_and_cityscape_not_hardware():
    """Outdoor foliage/cityscapes must not be turned into hardware/macro/card.

    Dense hedge/leaf texture and rooftops with sky produce Canny/Hough edge
    counts similar to PCBs; the outdoor colour/structure cues (green foliage or
    sky + trees + dense architectural detail) must veto the hardware detector.
    """
    import cv2
    from darkframe.engine import auto_edit as AE

    # 1. Dense leafy hedge under blue sky with thousands of organic leaf edges
    #    and stems (foliage-dominated outdoor scene).
    h, w = 480, 720
    rng = np.random.default_rng(2)
    hedge = np.zeros((h, w, 3), np.float32)
    hedge[:] = np.array([0.25, 0.45, 0.80], np.float32)
    hedge[int(h * 0.22):] = [0.10, 0.25, 0.08]
    for _ in range(1400):
        cx = int(rng.integers(0, w)); cy = int(rng.integers(int(h * 0.18), h))
        rx = int(rng.integers(4, 16)); ry = int(rng.integers(3, 13))
        col = (rng.uniform(0.05, 0.5), rng.uniform(0.28, 0.85), rng.uniform(0.04, 0.35))
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(hedge, (cx, cy), (rx, ry), ang, 0, 360, col, -1)
    for _ in range(300):
        x0 = int(rng.integers(0, w)); y0 = int(rng.integers(int(h * 0.15), h))
        L = int(rng.integers(70, 240)); ang = float(rng.uniform(-1.35, 1.35))
        x1 = int(np.clip(x0 + L * np.cos(ang), 0, w - 1))
        y1 = int(np.clip(y0 + L * np.sin(ang), 0, h - 1))
        cv2.line(hedge, (x0, y0), (x1, y1),
                 (float(rng.uniform(0.05, 0.25)), float(rng.uniform(0.1, 0.35)), 0.04), 1)
    hedge = cv2.GaussianBlur(np.clip(hedge, 0, 1), (0, 0), 0.6).astype(np.float32)
    a_hedge = AE.analyze_image(hedge)
    assert a_hedge.foliage_fraction >= 0.18
    assert a_hedge.outdoor_detected is True
    assert a_hedge.hardware_detected is False
    assert a_hedge.detected_scene == "landscape"
    p_hedge = AE.propose_edits(hedge, mode="auto", strength=100.0)
    assert p_hedge.used_mode == "landscape"

    # 2. Hazy autumn lawn/trees scene with bright sky and high texture density
    #    but low-saturation paper-like highlights: must be landscape, not a card.
    autumn = np.zeros((h, w, 3), np.float32)
    autumn[: int(h * 0.30)] = np.array([0.78, 0.84, 0.90], np.float32)  # pale hazy sky
    autumn[int(h * 0.30): int(h * 0.55)] = np.array([0.42, 0.52, 0.22], np.float32)
    autumn[int(h * 0.55):] = np.array([0.36, 0.62, 0.20], np.float32)  # lawn
    for _ in range(240):
        cx = int(rng.integers(0, w)); cy = int(rng.integers(int(h * 0.28), int(h * 0.56)))
        rx = int(rng.integers(6, 22)); ry = int(rng.integers(5, 18))
        hue_pick = float(rng.random())
        col = ((0.75, 0.35, 0.12) if hue_pick < 0.45 else
               (0.78, 0.62, 0.15) if hue_pick < 0.8 else (0.25, 0.48, 0.15))
        cv2.ellipse(autumn, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, col, -1)
    autumn = cv2.GaussianBlur(np.clip(autumn, 0, 1), (0, 0), 0.7).astype(np.float32)
    a_autumn = AE.analyze_image(autumn)
    assert a_autumn.outdoor_detected is True
    assert a_autumn.detected_scene == "landscape"

    # 3. Cityscape / outdoor urban: blue sky band, densely windowed buildings and
    #    roadside trees.  Previously dense roofs/windows triggered hardware or the
    #    low-saturation macro fallback.
    city = np.zeros((h, w, 3), np.float32)
    yy = np.linspace(0, 1, h)[:, None, None]
    city[:] = np.array([0.25, 0.44, 0.80], np.float32) * (1 - 0.12 * yy)
    x = 0
    while x < w:
        bw = int(rng.integers(38, 78)); bh = int(rng.integers(170, 300)); top = h - bh
        base = float(rng.uniform(0.28, 0.62))
        city[top:, x:min(w, x + bw)] = (base * 0.95, base * 0.98, min(1.0, base * 1.04))
        for wy in range(top + 7, h - 8, 12):
            for wx in range(x + 5, min(w, x + bw) - 5, 10):
                lit = rng.random() < 0.25
                col = (0.75, 0.7, 0.55) if lit else (float(rng.uniform(0.03, 0.2)),) * 3
                city[wy:wy + 8, wx:wx + 6] = col
        city[top:top + 4, x:min(w, x + bw)] = [0.12, 0.12, 0.15]
        x += bw + int(rng.integers(0, 3))
    city[h - 30:, :] = [0.18, 0.19, 0.21]
    for i in range(0, w, 46):
        city[h - 18:h - 12, i:i + 26] = [0.82, 0.82, 0.78]
    for _ in range(18):
        cx = int(rng.integers(0, w)); cy = int(rng.integers(h - 85, h - 30))
        rx = int(rng.integers(16, 34)); ry = int(rng.integers(10, 20))
        col = (rng.uniform(0.1, 0.25), rng.uniform(0.35, 0.6), rng.uniform(0.08, 0.2))
        cv2.ellipse(city, (cx, cy), (rx, ry), 0, 0, 360, col, -1)
    city = cv2.GaussianBlur(np.clip(city, 0, 1), (0, 0), 0.5).astype(np.float32)
    a_city = AE.analyze_image(city)
    assert a_city.outdoor_detected is True
    assert a_city.hardware_detected is False
    assert a_city.detected_scene == "outdoor_urban"
    p_city = AE.propose_edits(city, mode="auto", strength=100.0)
    assert p_city.used_mode == "outdoor_urban"
    assert p_city.adjustments["white_balance"]["fine_temp"] >= -26.0
    assert p_city.adjustments["picture_control"]["saturation"] <= 3.0
    assert p_city.adjustments["picture_control"]["saturation"] >= 0.0


def test_auto_edit_he_outdoor_scene_corpus():
    """Local QA corpus of CC0 raw.pixls.us Nikon HE/HE* previews (outdoor scenes)."""
    from PIL import Image
    base = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "qa", "sample_images", "he_scenes")
    manifest = os.path.join(base, "expected.json")
    if not os.path.isfile(manifest):
        pytest.skip("local HE scene preview corpus not present")
    with open(manifest, "r", encoding="utf-8") as fh:
        expected = json.load(fh)
    from darkframe.engine import auto_edit as AE
    for fn, scene in expected.items():
        img = np.asarray(Image.open(os.path.join(base, fn)).convert("RGB"), dtype=np.float32) / 255.0
        prop = AE.propose_edits(img, mode="auto", strength=100.0)
        assert prop.detected_scene == scene, f"{fn}: got {prop.detected_scene}"
        assert prop.analysis.hardware_detected is False, fn
        assert prop.analysis.outdoor_detected is True, fn


def test_auto_edit_low_light_is_restrained():
    """Dark night scenes must not be blown out by EV + ADL + shadow-lift stacking."""
    import cv2
    from darkframe.engine import auto_edit as AE

    h, w = 480, 720
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lum = 0.02 + 0.07 * (yy / h) + 0.02 * np.sin(xx / 90.0) * np.cos(yy / 70.0)
    img = np.stack([lum * 0.82, lum * 0.92, lum * 1.18], axis=-1).astype(np.float32)
    for x, y, r, c in ((120, 330, 9, (1.0, 0.75, 0.35)),
                       (520, 300, 11, (1.0, 0.8, 0.45)),
                       (350, 360, 7, (0.9, 0.9, 1.0))):
        cv2.circle(img, (x, y), r, c, -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.0).clip(0, 1)

    prop = AE.propose_edits(img, mode="auto", strength=100.0, meta={"iso": 6400})
    assert prop.detected_scene == "low_light"
    adj = prop.adjustments
    assert 0.10 < adj["exposure"]["ev"] <= 0.50          # gentle lift, not +1.3 EV
    assert adj["active_dlighting"] == "off"              # no stacked ADL
    assert adj["light_color"]["shadow"] <= 4.0           # no heavy shadow fill
    assert adj["picture_control"]["contrast"] <= 4.0
    assert adj["picture_control"]["clarity"] <= 4.0
    assert adj["picture_control"]["saturation"] <= 3.5
    assert adj["picture_control"]["sharpening"] <= 1.5
    assert adj["noise_reduction"]["luminance"] >= 10.0   # instead, clean up noise
    assert all("Active D-Lighting" not in c for c in prop.changes_summary)


def test_auto_edit_analysis_tails_and_gray_edge_white_balance():
    """Auto Levels tails are monotonic; Gray-Edge WB sees textured casts and ignores tiny inputs."""
    import cv2
    import math
    from darkframe.engine import auto_edit as AE

    rng = np.random.default_rng(21)
    h, w = 240, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([0.35 + 0.25 * (xx / w), 0.38 + 0.18 * np.sin(yy / 30.0),
                     0.32 + 0.10 * np.cos(xx / 25.0)], -1).astype(np.float32)
    base += rng.normal(0, 0.03, base.shape).astype(np.float32)
    base = np.clip(cv2.GaussianBlur(base, (0, 0), 0.8), 0.0, 1.0)
    info = AE.analyze_image(base, {"iso": 400})
    assert info.p002 <= info.p01 <= info.p05 <= info.median_luma <= info.p95 <= info.p99 <= info.p998
    assert 0.15 < (info.p998 - info.p002) < 1.0

    lin = np.power(np.clip(base, 0.0, 1.0), np.float32(2.2))
    mx = base.max(axis=2); mn = base.min(axis=2)
    valid = (mx > 0.04) & (mx < 0.96)
    ge_rb, ge_gm, ge_ok = AE._gray_edge_cast(lin, valid)
    assert ge_ok is True
    assert math.isfinite(ge_rb) and math.isfinite(ge_gm)
    assert -1.5 <= ge_rb <= 1.5 and -0.8 <= ge_gm <= 0.8
    assert AE._gray_edge_cast(np.ones((2, 2, 3), np.float32), np.ones((2, 2), bool))[2] is False

    # Strong warm / cool casts on a textured neutral-ish scene yield the right signs.
    warm = np.clip(np.stack([base[..., 0] * 1.28, base[..., 1] * 1.02, base[..., 2] * 0.78], -1), 0, 1)
    cool = np.clip(np.stack([base[..., 0] * 0.80, base[..., 1] * 1.0, base[..., 2] * 1.26], -1), 0, 1)
    wrb, wgm, wconf = AE._estimate_wb_cast(warm)
    crb, cgm, cconf = AE._estimate_wb_cast(cool)
    assert wrb > 0.10 and crb < -0.10 and wconf >= 0.4 and cconf >= 0.4


def test_auto_edit_default_strength_and_anti_blowout_guards():
    """Auto-Edit must default to a gentle strength and protect existing exposure.

    Regression for over-bright Auto-Edit: balanced frames should not be lifted,
    dark frames with bright areas should not receive positive EV, white-point
    levels must not force a brightening stretch, and ADL must not be stacked.
    """
    import cv2
    from darkframe.engine import auto_edit as AE, pipeline
    from darkframe.engine.icc import srgb_to_linear
    from darkframe.engine.rawio import ImageData

    assert AE.DEFAULT_STRENGTH == 60.0
    h, w = 320, 480
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def develop_display(rgb):
        lin = np.clip(srgb_to_linear(np.clip(rgb, 0.0, 1.0)), 0.0, 50.0).astype(np.float32)
        return ImageData(rgb=lin, meta={}, is_raw=False)

    def luma_stats(rgb):
        l = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
        return float(l.mean()), float(np.percentile(l, 95)), float((rgb.max(axis=2) >= 0.985).mean())

    # 1. Default/non-numeric strength falls back to 60% and scales proposals down.
    rng = np.random.default_rng(4)
    card_img = np.full((300, 420, 3), [0.30, 0.26, 0.21], np.float32)
    card_img[30:270, 90:330] = [0.72, 0.64, 0.46]
    card_img[90:240:24, 110:310] = [0.08, 0.08, 0.08]
    card_img = cv2.GaussianBlur(card_img, (5, 5), 0.8)
    p_default = AE.propose_edits(card_img, mode="card_document")
    p_full = AE.propose_edits(card_img, mode="card_document", strength=100.0)
    assert p_default.strength == AE.DEFAULT_STRENGTH == 60.0
    assert AE.propose_edits(card_img, mode="card_document", strength="bogus").strength == AE.DEFAULT_STRENGTH
    assert 0.0 < p_default.adjustments["picture_control"]["clarity"] < p_full.adjustments["picture_control"]["clarity"]

    # 2. A normal-contrast balanced scene keeps its exposure and white point
    #    (no forced brightening).
    lum = 0.10 + 0.68 * (xx / w) + 0.05 * np.sin(xx / 40.0) * np.cos(yy / 50.0)
    balanced = np.stack([lum * 1.03, lum, lum * 0.93], -1).astype(np.float32)
    balanced += cv2.GaussianBlur(rng.normal(0, 0.015, balanced.shape).astype(np.float32), (0, 0), 1.0)
    balanced = np.clip(balanced, 0.0, 1.0)
    prop_b = AE.propose_edits(balanced, mode="general", strength=100.0)
    aj_b = prop_b.adjustments
    assert aj_b["exposure"]["ev"] == 0.0
    assert aj_b["active_dlighting"] == "off"
    assert aj_b["levels_curves"]["in_white"] >= 252.0
    base_b = pipeline.develop(develop_display(balanced), None)
    out_b = pipeline.develop(develop_display(balanced), aj_b)
    m0, p95_0, clip_0 = luma_stats(base_b)
    m1, p95_1, clip_1 = luma_stats(out_b)
    assert m1 <= m0 + 0.02 and p95_1 <= p95_0 + 0.02 and clip_1 <= clip_0 + 0.002

    # 3. Dark frame with a bright band: old code lifted EV and clipped; now no lift,
    #    no ADL, Highlight Protection handles the bright area instead.
    brightband = np.full((h, w, 3), 0.18, np.float32)
    brightband[:40] = [0.86, 0.88, 0.92]
    brightband[40:80] = [0.55, 0.58, 0.62]
    brightband = cv2.GaussianBlur(brightband, (0, 0), 1.0)
    prop_h = AE.propose_edits(brightband, mode="general", strength=100.0)
    aj_h = prop_h.adjustments
    assert aj_h["exposure"]["ev"] <= 0.05
    assert aj_h["active_dlighting"] == "off"
    assert aj_h["light_color"]["highlight"] >= 4.0
    assert aj_h["levels_curves"]["in_white"] >= 252.0
    base_h = pipeline.develop(develop_display(brightband), None)
    out_h = pipeline.develop(develop_display(brightband), aj_h)
    m0, p95_0, clip_0 = luma_stats(base_h)
    m1, p95_1, clip_1 = luma_stats(out_h)
    assert m1 <= m0 + 0.03 and clip_1 <= clip_0 + 0.002

    # 4. Dark hardware-like frame with p95 ~0.80 gets only a token/zero EV lift.
    img80 = np.full((h, w, 3), 0.19, np.float32)
    img80[:50] = 0.80
    img80 = cv2.GaussianBlur(img80, (0, 0), 1.0)
    prop_80 = AE.propose_edits(img80, mode="general", strength=100.0)
    assert prop_80.adjustments["exposure"]["ev"] <= 0.06
    assert prop_80.adjustments["active_dlighting"] == "off"

    # 4b. Low-contrast hazy frame: Auto Levels restores tonal separation with a
    #     bounded 1.30x gain + gamma compensation, keeping median/brightness stable.
    lum_h = 0.42 + 0.18 * (xx / w) + 0.08 * np.sin(xx / 60.0) * np.cos(yy / 40.0)
    hazy = np.stack([lum_h * 0.95, lum_h, lum_h * 1.08], -1).astype(np.float32)
    hazy[:100] = [0.55, 0.62, 0.72]
    hazy[100:160] = [0.40, 0.48, 0.34]
    hazy[160:] = np.stack([lum_h[160:] * 0.85, lum_h[160:] * 0.95,
                           lum_h[160:] * 0.72], -1)
    hazy = np.clip(cv2.GaussianBlur(hazy, (0, 0), 2.0), 0.0, 1.0)
    prop_l = AE.propose_edits(hazy, mode="landscape", strength=100.0)
    aj_l = prop_l.adjustments
    assert aj_l["exposure"]["ev"] == 0.0
    assert aj_l["active_dlighting"] == "off"
    assert aj_l["levels_curves"]["in_white"] < 250.0
    assert aj_l["levels_curves"]["in_black"] > 5.0
    base_l = pipeline.develop(develop_display(hazy), None)
    out_l = pipeline.develop(develop_display(hazy), aj_l)
    ll0 = base_l[..., 0] * 0.2126 + base_l[..., 1] * 0.7152 + base_l[..., 2] * 0.0722
    ll1 = out_l[..., 0] * 0.2126 + out_l[..., 1] * 0.7152 + out_l[..., 2] * 0.0722
    span0 = float(np.percentile(ll0, 99.0) - np.percentile(ll0, 1.0))
    span1 = float(np.percentile(ll1, 99.0) - np.percentile(ll1, 1.0))
    assert span1 > span0 * 1.25
    assert abs(float(np.median(ll1)) - float(np.median(ll0))) < 0.035
    assert abs(float(ll1.mean()) - float(ll0.mean())) < 0.03
    assert luma_stats(out_l)[2] <= luma_stats(base_l)[2] + 0.002

    # 4c. Backlit portrait/window: targeted Shadow Lift opens the dark subject
    #     without clipping the bright window, and black-point cleanup is skipped.
    backlit = np.full((h, w, 3), 0.14, np.float32)
    backlit[:, :130] = [0.85, 0.86, 0.80]
    backlit[80:280, 240:360] = [0.35, 0.25, 0.19]
    backlit[80:150, 280:330] = [0.28, 0.19, 0.14]
    backlit = np.clip(cv2.GaussianBlur(backlit, (0, 0), 4.0), 0.0, 1.0)
    prop_bl = AE.propose_edits(backlit, mode="portrait", strength=100.0)
    aj_bl = prop_bl.adjustments
    assert aj_bl["active_dlighting"] == "off"
    assert aj_bl["light_color"]["shadow"] >= 20.0
    assert aj_bl["levels_curves"]["in_black"] == 0.0
    base_bl = pipeline.develop(develop_display(backlit), None)
    out_bl = pipeline.develop(develop_display(backlit), aj_bl)
    lb0 = base_bl[..., 0] * 0.2126 + base_bl[..., 1] * 0.7152 + base_bl[..., 2] * 0.0722
    lb1 = out_bl[..., 0] * 0.2126 + out_bl[..., 1] * 0.7152 + out_bl[..., 2] * 0.0722
    face0 = float(lb0[90:140, 285:325].mean())
    face1 = float(lb1[90:140, 285:325].mean())
    assert face1 > face0 + 0.02
    assert luma_stats(out_bl)[2] <= luma_stats(base_bl)[2] + 0.002
    assert luma_stats(out_bl)[0] <= luma_stats(base_bl)[0] + 0.05

    # 5. High-key card: no ADL/white-point blowout; brightness and highlights stay put.
    card_hi = np.full((h, w, 3), 0.93, np.float32)
    card_hi[70:290, 140:380] = [0.62, 0.52, 0.38]
    card_u8 = np.clip(card_hi * 255.0, 0, 255).astype(np.uint8)
    for y in range(120, 260, 22):
        cv2.putText(card_u8, "HP 110 ATTACK", (155, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (13, 13, 13), 1)
    card_hi = cv2.GaussianBlur(card_u8.astype(np.float32) / 255.0, (0, 0), 0.6)
    prop_c = AE.propose_edits(card_hi, mode="card_document", strength=100.0)
    aj_c = prop_c.adjustments
    assert aj_c["active_dlighting"] == "off"
    assert aj_c["levels_curves"]["in_white"] >= 250.0
    assert aj_c["picture_control"]["contrast"] <= 8.0
    base_c = pipeline.develop(develop_display(card_hi), None)
    out_c = pipeline.develop(develop_display(card_hi), aj_c)
    m0, p95_0, clip_0 = luma_stats(base_c)
    m1, p95_1, clip_1 = luma_stats(out_c)
    assert m1 <= m0 + 0.02 and p95_1 <= p95_0 + 0.02 and clip_1 <= clip_0 + 0.002


@_needs_nef
def test_rawio_detects_nikon_nef_compression_and_he_message(tmp_path, monkeypatch):
    """Nikon MakerNote tag 0x0051 maps HE/HE*/lossless; missing ticoraw is explained."""
    import struct
    from darkframe.engine import rawio

    def mini_nef(code: int) -> bytes:
        # Minimal big-enough TIFF: IFD0 -> ExifIFD -> Nikon type-3 MakerNote -> tag 0x51
        exif_off = 8 + 2 + 12 + 4
        mn_off = exif_off + 2 + 12 + 4
        tiff = mn_off + 10
        mn_ifd = tiff + 8
        data_rel = (mn_ifd + 2 + 12 + 4) - tiff
        mn_data = bytearray(24)
        struct.pack_into("<H", mn_data, 10, code)
        b = bytearray()
        b += b"II*\x00" + struct.pack("<I", 8)
        b += struct.pack("<H", 1) + struct.pack("<HHI", 0x8769, 4, 1) + struct.pack("<I", exif_off) + struct.pack("<I", 0)
        b += struct.pack("<H", 1) + struct.pack("<HHI", 0x927c, 7, 10 + 8 + 18 + 24) + struct.pack("<I", mn_off) + struct.pack("<I", 0)
        b += b"Nikon\x00\x02\x11\x00\x00" + b"II*\x00" + struct.pack("<I", 8)
        b += struct.pack("<H", 1) + struct.pack("<HHI", 0x0051, 7, 24) + struct.pack("<I", data_rel) + struct.pack("<I", 0)
        b += mn_data
        return bytes(b)

    for code in (3, 13, 14, 15):
        p = tmp_path / f"fake_{code}.NEF"
        p.write_bytes(mini_nef(code))
        assert rawio._nef_compression_code(str(p)) == code
    junk = tmp_path / "junk.nef"
    junk.write_bytes(b"not a tiff at all" * 10)
    assert rawio._nef_compression_code(str(junk)) is None
    assert rawio._nef_compression_code(str(tmp_path / "x.jpg")) is None

    he = tmp_path / "fake_13.NEF"
    monkeypatch.setattr(rawio, "find_ticoraw", lambda: None)
    with pytest.raises(rawio.LoadError, match="High Efficiency"):
        rawio._ensure_ticoraw_dng(str(he))


def test_auto_edit_desert_rock_is_not_skin_or_card():
    """Warm textured landscape (FiveK a0001-type) must not classify as portrait/card."""
    import cv2
    from darkframe.engine import auto_edit as AE

    rng = np.random.default_rng(7)
    h, w = 480, 720
    img = np.zeros((h, w, 3), np.float32)
    img[: int(h * 0.30)] = np.array([0.28, 0.48, 0.86], np.float32)  # blue sky
    top = int(h * 0.30)
    rock = np.array([0.72, 0.48, 0.34], np.float32)  # warm skin-like orange
    noise = rng.normal(0, 0.06, (h - top, w, 1)).astype(np.float32)
    tex = (0.06 * np.sin(np.arange(w) / 9.0)[None, :]
           * np.sin(np.arange(h - top) / 7.0)[:, None]).astype(np.float32)
    band = rock[None, None, :] + noise + tex[..., None] * np.array([1.0, 0.4, 0.2], np.float32)
    img[top:] = np.clip(band, 0, 1)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    info = AE.analyze_image(img)
    assert info.skin_fraction > 0.5          # colour alone passes the old skin rule
    assert info.detected_scene == "landscape"
    assert info.hardware_detected is False
    assert info.tilt_deg == 0.0
    prop = AE.propose_edits(img, mode="auto", include_straighten=True)
    assert prop.used_mode == "landscape"
    assert abs(float(prop.adjustments["geometry"].get("straighten", 0.0))) < 1e-6


def test_v045_redeye_strokes_flip_wb_adl_clarity_and_heif(tmp_path):
    import cv2
    from darkframe.engine import rawio
    from darkframe.engine.rawio import ImageData

    # 1. Red-Eye ownership under Portrait + legacy sidecar migration + Portrait disable
    leg = A.normalize({"retouch": {"red_eye": {"auto": True, "regions": [{"x": 0.4, "y": 0.4, "r": 0.03}]}}})
    assert "red_eye" not in leg["retouch"]
    assert leg["portrait"]["red_eye"]["auto"] is True
    assert len(leg["portrait"]["red_eye"]["regions"]) == 1
    mods = A.modified_sections(leg)
    assert "portrait" in mods and "retouch" not in mods

    # 2. Auto + Manual Red-Eye coexistence, catchlight preservation, & background false-positive rejection
    face = np.full((160, 200, 3), [0.10, 0.35, 0.12], dtype=np.float32)  # green foliage backdrop
    face[35:125, 45:155] = [0.78, 0.58, 0.48]  # warm skin-tone face
    # Left eye (auto-detected) with bright white specular catchlight inside red pupil
    cv2.circle(face, (80, 75), 11, (0.14, 0.10, 0.08), -1)  # dark iris
    cv2.circle(face, (80, 75), 6, (0.88, 0.10, 0.10), -1)   # red-eye pupil
    face[73:75, 78:80] = [0.97, 0.97, 0.97]                 # specular catchlight!
    # Right eye (manually pinned)
    cv2.circle(face, (124, 75), 11, (0.14, 0.10, 0.08), -1)
    cv2.circle(face, (124, 75), 6, (0.88, 0.10, 0.10), -1)
    # Isolated red berry on green foliage outside face -> must NOT be falsely darkened by Auto!
    cv2.circle(face, (20, 20), 6, (0.88, 0.10, 0.10), -1)

    fixed_re = ops.apply_red_eye(face, {"auto": True, "regions": [{"x": 124 / 200.0, "y": 75 / 160.0, "r": 0.06}]})
    # Both auto left eye AND manual right eye fixed (redness dropped dramatically)
    assert float(fixed_re[77, 81, 0]) < 0.45, "Auto red-eye should coexist with manual regions"
    assert float(fixed_re[75, 124, 0]) < 0.45, "Manual red-eye region should be corrected"
    # Catchlight pixel preserved bright & neutral
    assert float(fixed_re[73, 78].mean()) > 0.75, "Specular eye catchlight must be preserved"
    # Isolated red berry on green background untouched
    assert float(fixed_re[20, 20, 0]) > 0.75, "Non-face red background object should not be falsely removed"

    # Disabling portrait section disables red-eye cleanly
    im_face = ImageData(rgb=face, meta={}, is_raw=False)
    adj_re = A.default_adjustments()
    adj_re["portrait"]["red_eye"]["regions"] = [{"x": 124 / 200.0, "y": 75 / 160.0, "r": 0.06}]
    adj_re["enabled"]["portrait"] = False
    out_dis = pipeline.develop(im_face, adj_re)
    adj_re["enabled"]["portrait"] = True
    out_en = pipeline.develop(im_face, adj_re)
    assert float(out_dis[75, 124, 0]) > float(out_en[75, 124, 0]) + 0.20

    # 3. Freehand Retouch Brush stroke removes scratch while preserving surrounding texture
    rng = np.random.default_rng(77)
    tex = np.clip(0.55 + rng.normal(0.0, 0.04, (128, 160, 3)), 0.0, 1.0).astype(np.float32)
    scratched = tex.copy()
    cv2.line(scratched, (32, 64), (128, 64), (0.98, 0.98, 0.98), 3)
    healed = ops.apply_spots(scratched, [{
        "x": 0.2, "y": 0.5, "r": 0.035,
        "points": [[0.2, 0.5], [0.5, 0.5], [0.8, 0.5]],
        "enabled": True,
    }])
    assert float(healed[64, 48:112].mean()) < 0.72, "Freehand stroke must remove bright scratch"
    assert float(healed[64, 48:112].std()) > 0.012, "Texture-preserving healing should keep natural grain"

    # 4. Flip Horizontal & Flip Vertical + _inv_geometry_point alignment
    marker = np.zeros((40, 60, 3), dtype=np.float32)
    marker[0:8, 0:8] = 1.0
    fh = ops.apply_geometry(marker, {"flip_h": True}, {})
    assert fh[0:8, -8:].mean() > 0.9 and fh[0:8, 0:8].mean() < 0.1
    fv = ops.apply_geometry(marker, {"flip_v": True}, {})
    assert fv[-8:, 0:8].mean() > 0.9 and fv[0:8, 0:8].mean() < 0.1
    ix, iy = pipeline._inv_geometry_point(0.9, 0.8, {"flip_h": True, "flip_v": True, "rotation": 0, "crop": None})
    assert abs(ix - 0.1) < 1e-4 and abs(iy - 0.2) < 1e-4

    # 5. CIE/Bradford WB smoothness + D65 neutrality + Natural Light Auto warmth preservation
    d65 = ops.temp_to_mult(6504.0)
    assert abs(float(d65[0]) - 1.0) < 0.03 and abs(float(d65[2]) - 1.0) < 0.03
    ratios = [float(ops.temp_to_mult(k)[0] / ops.temp_to_mult(k)[2]) for k in (2500, 3500, 5000, 6500, 9000)]
    assert all(ratios[i] > ratios[i + 1] for i in range(len(ratios) - 1))
    warm_scene = np.full((64, 64, 3), [0.65, 0.48, 0.30], dtype=np.float32)
    wb_auto = ops.apply_white_balance(warm_scene, {"mode": "auto"}, 5500.0)
    wb_nat = ops.apply_white_balance(warm_scene, {"mode": "natural_light_auto"}, 5500.0)
    # Auto neutralizes more strongly; Natural Light Auto keeps warmer golden feel
    assert (wb_nat[..., 0].mean() / wb_nat[..., 2].mean()) > (wb_auto[..., 0].mean() / wb_auto[..., 2].mean())

    # 6. Halo-free Guided-Filter ADL & Adaptive Auto ADL + Guided-Filter Clarity
    step_img = np.zeros((120, 160, 3), dtype=np.float32)
    step_img[:, :80] = 0.08
    step_img[:, 80:] = 0.85
    adl_out = ops.apply_adl(step_img, "high")
    assert float(adl_out[:, :70].mean()) > 0.14  # shadows lifted
    # Guided filter prevents bright overshoot halo along the bright side of the edge
    assert float(adl_out[:, 82:88].max()) <= 0.90
    flat_img = np.full((120, 160, 3), 0.48, dtype=np.float32)
    assert ops._adaptive_adl_strength(step_img) > ops._adaptive_adl_strength(flat_img) + 0.15
    cl_out = ops.clarity_color(tex, 45.0)
    assert cl_out.shape == tex.shape and np.isfinite(cl_out).all() and float(cl_out.std()) > float(tex.std())

    # 7. HEIF / .hif decoding & thumbnail extraction (when pillow-heif is available)
    if rawio._ensure_heif_registered():
        from PIL import Image
        from darkframe.engine import exifcopy
        hif_path = tmp_path / "sample_10bit.hif"
        arr = (np.clip(face, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        ex = b"Exif\x00\x00" + exifcopy.build_exif({"make": "Darkframe", "model": "HIF Test", "iso": 100}, 200, 160)
        Image.fromarray(arr, "RGB").save(str(hif_path), format="HEIF", exif=ex)
        im_hif = load_image(str(hif_path))
        assert not im_hif.is_raw and im_hif.full_size == (200, 160)
        assert im_hif.meta.get("iso") == 100
        th = rawio.extract_embedded_thumb(str(hif_path), max_side=120)
        assert th is not None and max(th.shape[:2]) == 120
