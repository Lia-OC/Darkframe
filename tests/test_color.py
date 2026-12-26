"""Colour-science regression tests: ICC conversions, white balance, CIEDE2000."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageCms

from darkframe.engine import icc, ops


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Display sRGB (0..1) -> CIELAB (D65)."""
    lin = icc.srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    xyz = lin @ icc.SRGB_TO_XYZ.T
    white = np.array([0.95047, 1.0, 1.08883])
    t = xyz / white
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def _ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference (Sharma, Wu & Dalal 2005), kL=kC=kH=1."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = (C1 + C2) / 2.0
    Cbar7 = Cbar ** 7
    G = 0.5 * (1.0 - np.sqrt(Cbar7 / (Cbar7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(C1p * C2p == 0, 0.0,
                   np.where(dhp > 180.0, dhp - 360.0, np.where(dhp < -180.0, dhp + 360.0, dhp)))
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2.0))
    Lbarp = (L1 + L2) / 2.0
    Cbarp = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    hdiff = np.abs(h1p - h2p)
    hbarp = np.where(C1p * C2p == 0, hsum,
                     np.where(hdiff <= 180.0, hsum / 2.0,
                              np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0)))
    T = (1.0 - 0.17 * np.cos(np.radians(hbarp - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hbarp))
         + 0.32 * np.cos(np.radians(3.0 * hbarp + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hbarp - 63.0)))
    dtheta = 30.0 * np.exp(-(((hbarp - 275.0) / 25.0) ** 2))
    Cbarp7 = Cbarp ** 7
    Rc = 2.0 * np.sqrt(Cbarp7 / (Cbarp7 + 25.0 ** 7))
    Sl = 1.0 + (0.015 * (Lbarp - 50.0) ** 2) / np.sqrt(20.0 + (Lbarp - 50.0) ** 2)
    Sc = 1.0 + 0.045 * Cbarp
    Sh = 1.0 + 0.015 * Cbarp * T
    Rt = -np.sin(np.radians(2.0 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                   + Rt * (dCp / Sc) * (dHp / Sh))


def test_ciede2000_reference_pairs_and_properties():
    # Reference pairs from Sharma, Wu & Dalal (2005) Table 1 (subset)
    pairs = [
        ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
        ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
        ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
        ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
    ]
    for lab1, lab2, expected in pairs:
        got = float(_ciede2000(np.array(lab1), np.array(lab2)))
        assert abs(got - expected) < 2e-4, (lab1, lab2, got, expected)
    # symmetry and identity
    a = np.array([40.0, 12.0, -22.0])
    b = np.array([55.0, -8.0, 14.0])
    assert abs(float(_ciede2000(a, b)) - float(_ciede2000(b, a))) < 1e-9
    assert float(_ciede2000(a, a)) < 1e-12
    # neutral gray patches have ~0 chroma; warm/cool differences are perceptible
    gray = _srgb_to_lab(np.array([0.5, 0.5, 0.5]))
    assert abs(float(gray[1])) < 0.5 and abs(float(gray[2])) < 0.5
    warm = _srgb_to_lab(np.array([0.6, 0.5, 0.4]))
    assert float(_ciede2000(warm, gray)) > 5.0


def test_icc_conversions_match_littlecms_and_roundtrip():
    patches = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0, 0, 0],
                        [0.5, 0.3, 0.2], [0.2, 0.6, 0.8], [0.9, 0.2, 0.5]],
                       dtype=np.float32)
    u8 = np.clip(patches[None, :, :] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    src = ImageCms.createProfile("sRGB")
    for space in ("adobe_rgb", "display_p3", "prophoto_rgb"):
        ours = icc.convert(patches, space)
        dst = ImageCms.ImageCmsProfile(io.BytesIO(icc.profile_bytes(space)))
        conv = ImageCms.profileToProfile(Image.fromarray(u8, "RGB"), src, dst, outputMode="RGB",
                                         renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        lcms = np.asarray(conv, dtype=np.float64)[0] / 255.0
        # LittleCMS output is 8-bit quantized; allow 1.5 code values of tolerance
        assert float(np.abs(ours - lcms).max()) <= 1.5 / 255.0, space
        # round-trip back to sRGB linear should recover the patch values
        back = icc.to_srgb_linear(icc.convert(patches, space), space)
        rt = icc.linear_to_srgb(back)
        assert float(np.abs(rt - np.clip(patches, 0, 1)).max()) < 0.002, space
        # white point maps to white (within rounding)
        assert float(np.abs(ours[3] - 1.0).max()) < 0.002, space
        # perceptual agreement with LittleCMS: ΔE2000 < 1 for every patch
        de = _ciede2000(_srgb_to_lab(lcms), _srgb_to_lab(ours))
        assert float(de.max()) < 1.0, (space, float(de.max()))


def test_white_balance_neutral_gray_and_auto_cast_correction():
    gray = np.full((24, 32, 3), 0.25, dtype=np.float32)
    cam = ops.apply_white_balance(gray, {"mode": "camera"}, 5500.0)
    assert np.allclose(cam, gray, atol=1e-6)
    # warm cast: R too high, B too low; auto WB should pull the cast back toward neutral
    cast = np.array([1.22, 1.0, 0.80], dtype=np.float32)
    img = gray * cast
    fixed = ops.apply_white_balance(img, {"mode": "auto"}, 5500.0)
    before = float(img[..., 0].mean() / img[..., 2].mean())
    after = float(fixed[..., 0].mean() / fixed[..., 2].mean())
    assert after < before - 0.05
    assert abs(after - 1.0) < 0.25
    # perceptual cast improves: chroma distance to the matching neutral gray drops
    neutral = _srgb_to_lab(np.array([0.25, 0.25, 0.25]))
    de_before = float(_ciede2000(_srgb_to_lab(np.clip(img[0, 0], 0, 1)), neutral))
    de_after = float(_ciede2000(_srgb_to_lab(np.clip(fixed[0, 0], 0, 1)), neutral))
    assert de_after < de_before


def test_temperature_slider_warmer_cools_and_preserves_luminance():
    gray = np.full((8, 8, 3), 0.4, dtype=np.float32)
    warm = ops.apply_white_balance(gray, {"mode": "color_temperature", "temp": 3500.0}, 5500.0)
    cool = ops.apply_white_balance(gray, {"mode": "color_temperature", "temp": 8500.0}, 5500.0)
    # lower Kelvin setting makes the rendered image warmer (higher R/B ratio)
    assert float(warm[..., 0].mean() / warm[..., 2].mean()) > float(cool[..., 0].mean() / cool[..., 2].mean())
    # luminance normalisation keeps grey level close to the original
    for out in (warm, cool):
        lum = float((out[0, 0] @ ops.LUMA))
        assert abs(lum - 0.4) < 0.06
