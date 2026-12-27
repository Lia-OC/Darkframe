"""Tests for bundled neural denoise models, Auto-Edit integration and fallbacks."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from darkframe.engine import auto_edit as AE
from darkframe.engine import neural_denoise as ND
from darkframe.engine import ops
from darkframe.model import adjustments as A


def _noisy_gradient(h=240, w=320, seed=3, sigma=0.07):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([0.08 + 0.55 * xx / w, 0.12 + 0.45 * yy / h,
                     0.16 + 0.3 * np.sin(xx / 35.0)], axis=-1)
    return np.clip(base + rng.normal(0, sigma, base.shape), 0.0, 1.0).astype(np.float32)


class _FakeBackend:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0
        self.shapes: list[tuple[int, ...]] = []

    def run(self, tile):
        self.calls += 1
        self.shapes.append(tuple(tile.shape))
        return self.fn(tile)


# ---------------------------------------------------------------------------
# Bundled model registry / files / runtime
# ---------------------------------------------------------------------------

def test_bundled_models_present_and_registry_metadata():
    assert ND.MODEL_CHOICES == [("nafnet", "NAFNet width-32 (MIT)"),
                                ("nind", "NIND UNet (GPL-3.0)")]
    for mid in ("nafnet", "nind"):
        p = ND.model_path(mid)
        assert p is not None and p.is_file() and p.stat().st_size > 1_000_000, mid
        info = ND.MODELS[mid]
        assert info["tile"] == 768 and info["overlap"] == 64
        assert info["license"] in ("MIT", "GPL-3.0")
        assert info["credit"]
        assert ND.valid_model_id(mid) == mid
    assert ND.valid_model_id("bogus") == ""
    assert ND.valid_model_id(None) == ""
    assert ND.model_path("bogus") is None
    assert ND.is_available("bogus") is False
    # The two bundled weights have distinct hashes and license texts.
    h1 = hashlib.sha256(ND.model_path("nafnet").read_bytes()).hexdigest()
    h2 = hashlib.sha256(ND.model_path("nind").read_bytes()).hexdigest()
    assert h1 != h2 and len(h1) == 64 and len(h2) == 64
    models_dir = ND.model_path("nafnet").parent
    assert (models_dir / "LICENSE-NAFNet.txt").is_file()
    assert (models_dir / "LICENSE-NIND-GPL-3.0.txt").is_file()
    assert "NAFNet" in (models_dir / "MODELS.md").read_text(encoding="utf-8")
    assert "NIND" in (models_dir / "MODELS.md").read_text(encoding="utf-8")
    notices = (Path(__file__).resolve().parent.parent / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "NAFNet" in notices and "NIND" in notices and "ONNX Runtime" in notices


def test_runtime_info_and_disable_override(monkeypatch):
    ND.reset_runtime_cache()
    monkeypatch.delenv("DARKFRAME_AI_DISABLE", raising=False)
    info = ND.runtime_info()
    assert info is not None
    assert info[0] in ("onnxruntime", "opencv")
    if info[0] == "onnxruntime":
        assert "CPUExecutionProvider" in info[1]
        assert ND.is_available("nafnet") and ND.is_available("nind")
    monkeypatch.setenv("DARKFRAME_AI_DISABLE", "1")
    ND.reset_runtime_cache()
    assert ND.runtime_info() is None
    assert ND.is_available("nafnet") is False
    assert ND.denoise_rgb(np.full((8, 8, 3), 0.5, np.float32), "nafnet") is None
    ND.reset_runtime_cache()


def test_models_dir_env_override(monkeypatch, tmp_path):
    fake = tmp_path / "nafnet_sidd_width32.onnx"
    fake.write_bytes(b"x" * 2048)
    monkeypatch.setenv("DARKFRAME_AI_MODELS_DIR", str(tmp_path))
    assert ND.model_path("nafnet") == fake
    # NIND file not present in the override dir but still found in bundled assets.
    assert ND.model_path("nind") is not None and ND.model_path("nind") != tmp_path / "nind_unet.onnx"


# ---------------------------------------------------------------------------
# Padding / tiling / blending (no inference needed)
# ---------------------------------------------------------------------------

def test_reflect_pad_handles_arbitrary_widths():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    p = ND.reflect_pad_hwc(a[..., None], 1, 1, 2, 2)[..., 0]
    assert p.shape == (5, 8)
    assert p[1, 2:6].tolist() == a[0].tolist()  # original top row preserved
    assert p[0, 2:6].tolist() == a[1].tolist()  # mirrored top neighbour
    # Pads wider than the source must not raise (tiny preview/test images).
    big = ND.reflect_pad_hwc(np.ones((2, 2, 3), np.float32), 64, 64, 64, 64)
    assert big.shape == (130, 130, 3)
    one = ND.reflect_pad_hwc(np.ones((1, 1, 3), np.float32), 5, 5, 5, 5)
    assert one.shape == (11, 11, 3)


def test_tile_origins_and_invalid_config():
    assert ND.tile_origins(100, 768, 64) == [0]
    assert ND.tile_origins(768, 768, 64) == [0]
    assert ND.tile_origins(769, 768, 64) == [0, 640]
    assert ND.tile_origins(1600, 768, 64) == [0, 640, 1280]
    assert ND.tile_origins(2000, 768, 64) == [0, 640, 1280, 1920]
    with pytest.raises(ValueError):
        ND.tile_origins(1000, 128, 64)
    with pytest.raises(ValueError):
        ND.tile_origins(1000, 768, 400)


def test_tiling_small_and_large_with_fake_backend():
    # Small image -> single padded 768 tile, crop back to original size.
    small = _noisy_gradient(80, 100)
    fb = _FakeBackend(lambda t: t * 0.5)
    out = ND.denoise_rgb(small, "nafnet", blend=1.0, backend=fb)
    assert fb.calls == 1 and fb.shapes[0] == (1, 3, 768, 768)
    assert out.shape == small.shape and out.dtype == np.float32
    assert np.max(np.abs(out - small * 0.5)) < 1e-5

    # Larger image -> 2x2 core grid with seamless coverage.
    big = _noisy_gradient(800, 900)
    fb2 = _FakeBackend(lambda t: t * 0.5)
    out2 = ND.denoise_rgb(big, "nind", blend=1.0, backend=fb2)
    assert fb2.calls == 4
    assert all(s == (1, 3, 768, 768) for s in fb2.shapes)
    assert out2.shape == big.shape
    assert np.max(np.abs(out2 - big * 0.5)) < 1e-5

    # Blend math and zero-blend short-circuit.
    fb3 = _FakeBackend(lambda t: t * 0.5)
    half = ND.denoise_rgb(small, "nafnet", blend=0.5, backend=fb3)
    assert np.max(np.abs(half - small * 0.75)) < 1e-5
    fb4 = _FakeBackend(lambda t: t)
    zero = ND.denoise_rgb(small, "nafnet", blend=0.0, backend=fb4)
    assert fb4.calls == 0 and np.array_equal(zero, small)
    assert ND.denoise_rgb(small, "bogus", backend=fb3) is None
    assert ND.denoise_rgb(np.zeros((1, 8, 3), np.float32), "nafnet", backend=fb3) is None


# ---------------------------------------------------------------------------
# ops integration + fallback
# ---------------------------------------------------------------------------

def test_ops_neural_path_and_classical_fallback(monkeypatch):
    img = _noisy_gradient(64, 80)
    calls = []

    def fake_neural(arr, model_id, blend=0.5):
        calls.append((model_id, blend, arr.shape))
        return (arr * 0.25).astype(np.float32)

    monkeypatch.setattr(ND, "denoise_rgb", fake_neural)
    nr = {"method": "camera_compatible", "luminance": 50.0, "color": 40.0, "edge": 20.0,
          "astro": 0.0, "moire": 0.0, "sharpness": 0.0,
          "ai_model": "nafnet", "ai_blend": 50.0}
    out = ops.apply_noise_reduction(img, nr, {"radius_scale": 1.0})
    assert calls == [("nafnet", 0.5, img.shape)]
    assert np.allclose(out, img * 0.25, atol=1e-5)

    # If the model/runtime fails at render time, classical NR still runs.
    monkeypatch.setattr(ND, "denoise_rgb", lambda *a, **k: None)
    fallback = ops.apply_noise_reduction(img, nr, {"radius_scale": 1.0})
    classic = ops.apply_noise_reduction(img, dict(nr, ai_model=""), {"radius_scale": 1.0})
    assert np.allclose(fallback, classic, atol=1e-6)
    assert not np.allclose(fallback, img, atol=1e-5)

    # ai_blend=0 ignores the model entirely (classical only).
    seen = []
    monkeypatch.setattr(ND, "denoise_rgb", lambda *a, **k: seen.append(1))
    out0 = ops.apply_noise_reduction(img, dict(nr, ai_blend=0.0), {"radius_scale": 1.0})
    assert not seen and np.allclose(out0, classic, atol=1e-6)


# ---------------------------------------------------------------------------
# Adjustment schema + Auto-Edit proposal
# ---------------------------------------------------------------------------

def test_adjustments_ai_fields_defaults_normalize_and_modified_sections():
    d = A.default_adjustments()["noise_reduction"]
    assert d["ai_model"] == "" and d["ai_blend"] == 50.0
    n = A.normalize({"noise_reduction": {"ai_model": "NAFNET", "ai_blend": 150}})
    assert n["noise_reduction"]["ai_model"] == "nafnet"
    assert n["noise_reduction"]["ai_blend"] == 100.0
    n2 = A.normalize({"noise_reduction": {"ai_model": "bad", "ai_blend": -5}})
    assert n2["noise_reduction"]["ai_model"] == ""
    assert n2["noise_reduction"]["ai_blend"] == 0.0
    n3 = A.normalize({"noise_reduction": {"ai_model": "nind", "ai_blend": "oops"}})
    assert n3["noise_reduction"]["ai_model"] == "nind"
    assert n3["noise_reduction"]["ai_blend"] == 50.0
    assert "noise_reduction" in A.modified_sections(n3)
    assert A.is_default(A.default_adjustments())


def test_propose_edits_ai_model_selection_strength_and_fallback(monkeypatch):
    h, w = 360, 520
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lum = 0.02 + 0.07 * (yy / h) + 0.02 * np.sin(xx / 90.0) * np.cos(yy / 70.0)
    img = np.stack([lum * 0.82, lum * 0.92, lum * 1.18], axis=-1).astype(np.float32)
    img = np.clip(img + np.random.default_rng(2).normal(0, 0.03, img.shape), 0, 1).astype(np.float32)

    monkeypatch.setattr(ND, "is_available", lambda mid: mid in ("nafnet", "nind"))
    p_nf = AE.propose_edits(img, mode="low_light", strength=100.0, meta={"iso": 6400},
                            ai_denoise=True, ai_model="nafnet")
    nr = p_nf.adjustments["noise_reduction"]
    assert nr["ai_model"] == "nafnet" and nr["ai_blend"] == 50.0
    assert nr["luminance"] > 10.0 and nr["method"] == "camera_compatible"
    assert any("AI Denoise: NAFNet width-32" in c for c in p_nf.changes_summary)
    assert not any("unavailable" in f for f in p_nf.findings)
    assert AE.propose_edits(img, mode="low_light", strength=50.0, meta={"iso": 6400},
                            ai_denoise=True, ai_model="nind").adjustments["noise_reduction"]["ai_blend"] == 25.0
    assert AE.propose_edits(img, mode="low_light", strength=100.0, meta={"iso": 6400},
                            ai_denoise=True, ai_model="bogus").adjustments["noise_reduction"]["ai_model"] == "nafnet"
    p_nind = AE.propose_edits(img, mode="low_light", strength=100.0, meta={"iso": 6400},
                              ai_denoise=True, ai_model="nind")
    assert p_nind.adjustments["noise_reduction"]["ai_model"] == "nind"
    assert any("AI Denoise: NIND UNet" in c for c in p_nind.changes_summary)

    # Off -> classical values and no ai_model.
    p_off = AE.propose_edits(img, mode="low_light", strength=100.0, meta={"iso": 6400},
                             ai_denoise=False, ai_model="nafnet")
    assert p_off.adjustments["noise_reduction"]["ai_model"] == ""
    assert any(c.startswith("Noise Reduction") for c in p_off.changes_summary)

    # Missing model/runtime -> classical fallback + diagnostic finding.
    monkeypatch.setattr(ND, "is_available", lambda mid: False)
    p_missing = AE.propose_edits(img, mode="low_light", strength=100.0, meta={"iso": 6400},
                                 ai_denoise=True, ai_model="nind")
    assert p_missing.adjustments["noise_reduction"]["ai_model"] == ""
    assert any("unavailable" in f for f in p_missing.findings)
    assert any(c.startswith("Noise Reduction") for c in p_missing.changes_summary)


def test_single_and_batch_auto_edit_workers_forward_ai_settings(tmp_path, monkeypatch):
    from darkframe.model import catalog as CAT
    from darkframe.model import sidecar as SC
    from darkframe.ui import workers as W

    monkeypatch.setattr(ND, "is_available", lambda mid: mid in ("nafnet", "nind"))
    src = tmp_path / "noisy.png"
    Image.fromarray((_noisy_gradient(240, 320) * 255).astype(np.uint8)).save(src)

    got = []
    w = W.SingleAutoEditWorker(5, str(src), A.default_adjustments(), {"iso": 6400},
                               mode="low_light", strength=100.0, max_side=320,
                               ai_denoise=True, ai_model="nind")
    w.ready.connect(lambda gen, path, prop, err: got.append((gen, path, prop, err)))
    w.run()
    assert len(got) == 1 and got[0][3] == "" and got[0][2] is not None
    assert got[0][2].adjustments["noise_reduction"]["ai_model"] == "nind"
    w.deleteLater()

    # Batch path writes the AI model selection into the XMP sidecar.
    cat_path = str(tmp_path / "catalog.db")
    cat = CAT.Catalog(cat_path)
    try:
        cat.upsert_files_batch([CAT.FileRecord(path=str(src), folder=str(tmp_path),
                                                name=src.name, ext="png")])
    finally:
        cat.close()
    done = []
    bw = W.BatchAutoEditWorker([str(src)], cat_path, mode="low_light", strength=100.0,
                               ai_denoise=True, ai_model="nafnet")
    bw.itemUpdated.connect(lambda p, adj, summary: done.append((p, adj, summary)))
    bw.doneOk.connect(lambda ok, errors: done.append((ok, errors)))
    bw.run()
    assert done[-1] == (1, [])
    assert done[0][1]["noise_reduction"]["ai_model"] == "nafnet"
    side = SC.read_sidecar(str(src))
    assert side is not None
    assert side["adjustments"]["noise_reduction"]["ai_model"] == "nafnet"
    bw.deleteLater()
