"""Colour-space conversion and ICC profile generation for export.

The develop pipeline renders display-encoded sRGB (float32, 0..1).  On export
the user can pick a wider colour space (Adobe RGB 1998, Display P3); pixels are
converted with exact 3x3 linear-light matrices and the file is tagged with a
generated matrix/TRC ICC profile so colour-managed viewers show them correctly.

All three spaces are D65 RGB matrix/TRC spaces:

============  ==========================================  ==================
key           primaries (R, G, B xy)                      transfer
============  ==========================================  ==================
``srgb``      (0.640,0.330) (0.300,0.600) (0.150,0.060)   sRGB piecewise
``adobe_rgb`` (0.640,0.330) (0.210,0.710) (0.150,0.060)   gamma 563/256
``display_p3``(0.680,0.320) (0.265,0.690) (0.150,0.060)   sRGB piecewise
============  ==========================================  ==================

* ``srgb`` uses LittleCMS' built-in sRGB IEC61966-2.1 profile.
* ``adobe_rgb`` and ``display_p3`` profiles are generated here as ICC v2
  matrix/TRC profiles (D50-adapted colorants via Bradford, PCS illuminant
  D50, sampled 1024-point TRC curves) — deterministic and standards-compliant.

Gamut: colours outside the chosen output space are clipped per channel when
converting from sRGB (soft proofing / gamut warnings are not modelled).
"""
from __future__ import annotations

import functools
import io
import struct
from datetime import datetime

import numpy as np

# D65 / D50 reference whites (xy) and the ICC PCS illuminant D50 (XYZ).
_WHITE_D65 = (0.3127, 0.3290)
_WHITE_D50 = (0.3457, 0.3585)
_PCS_D50 = (0.9642, 1.0000, 0.8249)

# Bradford chromatic adaptation matrix D65 -> D50 (as used by ICC/LCMS).
_BRADFORD_D65_TO_D50 = np.array(
    [
        [1.0478112, 0.0228866, -0.0501270],
        [0.0295424, 0.9904844, -0.0170491],
        [-0.0092345, 0.0150436, 0.7521316],
    ],
    dtype=np.float64,
)

_ADOBE_GAMMA = 563.0 / 256.0  # Adobe RGB (1998) gamma encoding
_PROPHOTO_GAMMA = 1.8         # ROMM / ProPhoto RGB gamma encoding

COLOR_SPACES: dict[str, dict] = {
    "srgb": {
        "label": "sRGB",
        "description": "sRGB IEC61966-2.1",
        "primaries": ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
        "white": _WHITE_D65,
        "is_d50": False,
        "transfer": "srgb",
    },
    "adobe_rgb": {
        "label": "Adobe RGB (1998)",
        "description": "Adobe RGB (1998) compatible (Darkframe generated)",
        "primaries": ((0.640, 0.330), (0.210, 0.710), (0.150, 0.060)),
        "white": _WHITE_D65,
        "is_d50": False,
        "transfer": "adobe",
    },
    "display_p3": {
        "label": "Display P3",
        "description": "Display P3 (Darkframe generated)",
        "primaries": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
        "white": _WHITE_D65,
        "is_d50": False,
        "transfer": "srgb",
    },
    "prophoto_rgb": {
        "label": "ProPhoto RGB (ROMM)",
        "description": "ProPhoto RGB / ROMM RGB (Darkframe generated)",
        "primaries": ((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001)),
        "white": _WHITE_D50,
        "is_d50": True,
        "transfer": "prophoto",
    },
}

DEFAULT_COLOR_SPACE = "srgb"

SOFT_PROOF_SPACES: list[tuple[str, str]] = [
    ("off", "Off (Working sRGB)"),
    ("srgb", "sRGB IEC61966-2.1"),
    ("adobe_rgb", "Adobe RGB (1998)"),
    ("display_p3", "Display P3"),
    ("prophoto_rgb", "ProPhoto RGB (ROMM)"),
    ("cmyk_coated", "Print CMYK (ISO Coated v2 Sim.)"),
    ("cmyk_matte", "Fine Art Matte Paper (Sim.)"),
]


# ---------------------------------------------------------------------------
# Linear algebra and transfer functions
# ---------------------------------------------------------------------------

def _xy_to_xyz(x: float, y: float) -> np.ndarray:
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def rgb_to_xyz_matrix(primaries, white_xy) -> np.ndarray:
    """3x3 matrix whose columns are the XYZ of R, G, B primaries scaled so R+G+B = white."""
    cols = np.stack([_xy_to_xyz(*p) for p in primaries], axis=1)  # 3x3
    white = _xy_to_xyz(*white_xy)
    scale = np.linalg.solve(cols, white)
    return cols * scale


SRGB_TO_XYZ = rgb_to_xyz_matrix(COLOR_SPACES["srgb"]["primaries"], _WHITE_D65)


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, np.power((np.clip(v, 0.0, None) + 0.055) / 1.055, 2.4))


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(np.clip(v, 0.0, None), 1.0 / 2.4) - 0.055)


def _decode(v: np.ndarray, transfer: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if transfer == "srgb":
        return srgb_to_linear(v)
    if transfer == "adobe":
        return np.power(np.clip(v, 0.0, None), _ADOBE_GAMMA)
    if transfer == "prophoto":
        et = 16.0 / 512.0
        return np.where(v < et, v / 16.0, np.power(np.clip(v, 0.0, None), _PROPHOTO_GAMMA))
    raise ValueError(f"unknown transfer {transfer!r}")


def _encode(v: np.ndarray, transfer: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if transfer == "srgb":
        return linear_to_srgb(v)
    if transfer == "adobe":
        return np.power(np.clip(v, 0.0, None), 1.0 / _ADOBE_GAMMA)
    if transfer == "prophoto":
        et = 1.0 / 512.0
        return np.where(v < et, v * 16.0, np.power(np.clip(v, 0.0, None), 1.0 / _PROPHOTO_GAMMA))
    raise ValueError(f"unknown transfer {transfer!r}")


@functools.lru_cache(maxsize=None)
def _lin_matrix(space: str) -> np.ndarray:
    """Linear-sRGB (D65) -> linear target-space matrix (with Bradford adaptation if D50)."""
    info = COLOR_SPACES[space]
    m_t = rgb_to_xyz_matrix(info["primaries"], info.get("white", _WHITE_D65))
    if info.get("is_d50"):
        return np.linalg.solve(m_t, _BRADFORD_D65_TO_D50 @ SRGB_TO_XYZ)
    return np.linalg.solve(m_t, SRGB_TO_XYZ)


def convert(rgb_srgb: np.ndarray, space: str) -> np.ndarray:
    """Convert display-encoded sRGB float pixels to display-encoded `space`."""
    if space in (None, "", "srgb"):
        return np.asarray(rgb_srgb, dtype=np.float32)
    if space not in COLOR_SPACES:
        raise ValueError(f"unknown colour space {space!r}")
    info = COLOR_SPACES[space]
    lin = srgb_to_linear(rgb_srgb)
    out_lin = lin @ _lin_matrix(space).T
    out = _encode(out_lin, info["transfer"])
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@functools.lru_cache(maxsize=None)
def _inv_lin_matrix(space: str) -> np.ndarray:
    """Linear target-space -> linear sRGB (D65) matrix."""
    return np.linalg.inv(_lin_matrix(space))


def to_srgb_linear(rgb_encoded: np.ndarray, source_space: str) -> np.ndarray:
    """Decode `rgb_encoded` from `source_space` into linear-light sRGB float32."""
    if source_space in (None, "", "srgb"):
        return srgb_to_linear(rgb_encoded).astype(np.float32)
    if source_space not in COLOR_SPACES:
        raise ValueError(f"unknown colour space {source_space!r}")
    info = COLOR_SPACES[source_space]
    src_lin = _decode(rgb_encoded, info["transfer"])
    srgb_lin = src_lin @ _inv_lin_matrix(source_space).T
    return np.clip(srgb_lin, 0.0, 4.0).astype(np.float32)


def _cmyk_roundtrip_srgb(rgb_srgb: np.ndarray, matte: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """CMYK ink gamut & paper-white simulation returning (proof_srgb, oog_mask)."""
    rgb = np.clip(np.asarray(rgb_srgb, dtype=np.float32), 0.0, 1.0)
    # Approximate CMYK subtractive gamut boundaries (high-chroma blues/cyans/greens/oranges clip first)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    chroma = mx - mn
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

    # Hue-dependent maximum printable chroma (ISO Coated v2 vs Matte Fine Art)
    # Deep blues/violets (b dominant) & bright electric greens/cyans clip most strongly in CMYK
    blue_excess = np.clip(b - np.maximum(r, g), 0.0, 1.0)
    green_excess = np.clip(g - np.maximum(r, b), 0.0, 1.0)
    cyan_excess = np.clip(np.minimum(g, b) - r, 0.0, 1.0)
    base_cap = 0.64 if matte else 0.76
    hue_cap = base_cap - 0.28 * blue_excess - 0.16 * green_excess - 0.14 * cyan_excess
    # Printable chroma tapers near paper white and deep black
    lum_env = np.clip(1.0 - np.abs(lum - 0.48) * 1.15, 0.22, 1.0)
    max_chroma = np.clip(hue_cap * (0.45 + 0.55 * lum_env), 0.18, 0.88)

    oog = chroma > (max_chroma + 0.02)
    scale = np.where(chroma > 1e-5, np.minimum(1.0, max_chroma / np.maximum(chroma, 1e-5)), 1.0)
    desat = lum[..., None] + (rgb - lum[..., None]) * scale[..., None]

    # Paper white & ink black-point simulation
    if matte:
        black = np.array([0.048, 0.046, 0.044], dtype=np.float32)
        white = np.array([0.972, 0.964, 0.942], dtype=np.float32)
    else:
        black = np.array([0.024, 0.024, 0.026], dtype=np.float32)
        white = np.array([0.978, 0.974, 0.962], dtype=np.float32)
    proof = black + np.clip(desat, 0.0, 1.0) * (white - black)
    return np.clip(proof, 0.0, 1.0).astype(np.float32), oog


def soft_proof(rgb_srgb: np.ndarray, target: str) -> np.ndarray:
    """Simulate how `rgb_srgb` renders in `target` space (or print simulation)."""
    if target in (None, "", "off", "srgb"):
        return np.clip(np.asarray(rgb_srgb, dtype=np.float32), 0.0, 1.0)
    if target == "cmyk_coated":
        proof, _ = _cmyk_roundtrip_srgb(rgb_srgb, matte=False)
        return proof
    if target == "cmyk_matte":
        proof, _ = _cmyk_roundtrip_srgb(rgb_srgb, matte=True)
        return proof
    if target not in COLOR_SPACES:
        raise ValueError(f"unknown soft-proof space {target!r}")
    # Round-trip through target gamut (clipping out-of-gamut channels) back to display sRGB
    encoded = convert(rgb_srgb, target)
    back_lin = to_srgb_linear(encoded, target)
    return np.clip(linear_to_srgb(back_lin), 0.0, 1.0).astype(np.float32)


def out_of_gamut_mask(rgb_srgb: np.ndarray, target: str = "cmyk_coated", tol: float = 0.015) -> np.ndarray:
    """Return boolean (H, W) mask of pixels outside `target`'s reproducible gamut."""
    rgb = np.asarray(rgb_srgb, dtype=np.float32)
    if target in (None, "", "off"):
        return np.zeros(rgb.shape[:2], dtype=bool)
    if target == "cmyk_coated":
        _, oog = _cmyk_roundtrip_srgb(rgb, matte=False)
        return oog
    if target == "cmyk_matte":
        _, oog = _cmyk_roundtrip_srgb(rgb, matte=True)
        return oog
    if target not in COLOR_SPACES:
        raise ValueError(f"unknown colour space {target!r}")
    if target == "srgb":
        return np.any((rgb < -tol) | (rgb > 1.0 + tol), axis=-1)
    lin = srgb_to_linear(rgb)
    out_lin = lin @ _lin_matrix(target).T
    return np.any((out_lin < -tol) | (out_lin > 1.0 + tol), axis=-1)


def linear_to_xyz(rgb_linear: np.ndarray) -> np.ndarray:
    """Linear sRGB -> XYZ (D65); helper for tests."""
    return np.asarray(rgb_linear, dtype=np.float64) @ SRGB_TO_XYZ.T


# ---------------------------------------------------------------------------
# ICC v2 matrix/TRC profile writer
# ---------------------------------------------------------------------------

def _s15f16(v: float) -> bytes:
    return struct.pack(">i", int(round(v * 65536.0)))


def _xyz_type(x: float, y: float, z: float) -> bytes:
    return b"XYZ " + b"\0\0\0\0" + _s15f16(x) + _s15f16(y) + _s15f16(z)


def _text_type(text: str) -> bytes:
    return b"text" + b"\0\0\0\0" + text.encode("ascii", "replace") + b"\0"


def _desc_type(text: str) -> bytes:
    """ICC v2 textDescriptionType (strict ICC.1:2001 layout; tag table aligns tags to 4 bytes)."""
    a = text.encode("ascii", "replace") + b"\0"
    out = b"desc" + b"\0\0\0\0" + struct.pack(">I", len(a)) + a
    out += struct.pack(">II", 0, 0)  # unicode language code, unicode count
    out += struct.pack(">H", 0)      # scriptcode code
    out += struct.pack(">B", 0)      # macintosh count
    out += b"\0" * 67                # macintosh description
    return out


def _curve_type(samples: np.ndarray) -> bytes:
    body = b"".join(struct.pack(">H", int(s)) for s in samples)
    return b"curv" + b"\0\0\0\0" + struct.pack(">I", len(samples)) + body


def _sf32_type(matrix3x3: np.ndarray) -> bytes:
    flat = [float(v) for row in matrix3x3 for v in row]
    return b"sf32" + b"\0\0\0\0" + b"".join(_s15f16(v) for v in flat)


def _trc_samples(transfer: str, n: int = 1024) -> np.ndarray:
    """ICC TRC curve: device (encoded) value -> linear light."""
    x = np.linspace(0.0, 1.0, n)
    y = _decode(x, transfer)
    return np.clip(np.round(y * 65535.0), 0, 65535).astype(np.uint16)


def _build_profile(description: str, primaries, transfer: str, copyright_text: str,
                   white=_WHITE_D65, is_d50: bool = False) -> bytes:
    """Build an ICC v2 display profile (matrix/TRC, D50 PCS)."""
    m_rgb = rgb_to_xyz_matrix(primaries, white)
    adapted = m_rgb if is_d50 else (_BRADFORD_D65_TO_D50 @ m_rgb)
    trc = _curve_type(_trc_samples(transfer))
    tags: list[tuple[bytes, bytes]] = [
        (b"desc", _desc_type(description)),
        (b"cprt", _text_type(copyright_text)),
        (b"wtpt", _xyz_type(*_PCS_D50)),
    ]
    if not is_d50:
        tags.append((b"chad", _sf32_type(_BRADFORD_D65_TO_D50)))
    tags.extend([
        (b"rXYZ", _xyz_type(*(float(v) for v in adapted[:, 0]))),
        (b"gXYZ", _xyz_type(*(float(v) for v in adapted[:, 1]))),
        (b"bXYZ", _xyz_type(*(float(v) for v in adapted[:, 2]))),
        (b"rTRC", trc),
        (b"gTRC", trc),
        (b"bTRC", trc),
    ])
    table_size = 4 + 12 * len(tags)
    header_size = 128
    offset = header_size + table_size
    entries = []
    blobs = bytearray()
    for sig, data in tags:
        pad = (-offset) % 4
        if pad:
            blobs.extend(b"\0" * pad)
            offset += pad
        entries.append((sig, offset, len(data)))
        blobs.extend(data)
        offset += len(data)
    total = header_size + table_size + len(blobs)

    now = datetime.now()
    header = bytearray(128)
    header[0:4] = struct.pack(">I", total)
    header[4:8] = b"none"  # preferred CMM
    header[8:12] = struct.pack(">I", 0x02100000)  # ICC version 2.1.0
    header[12:16] = b"mntr"  # device class: display
    header[16:20] = b"RGB "  # data colour space
    header[20:24] = b"XYZ "  # PCS
    header[24:36] = struct.pack(">6H", now.year, now.month, now.day, now.hour, now.minute, now.second)
    header[36:40] = b"acsp"
    header[40:44] = b"MSFT"  # primary platform
    header[68:80] = _s15f16(_PCS_D50[0]) + _s15f16(_PCS_D50[1]) + _s15f16(_PCS_D50[2])

    out = bytearray(header)
    out += struct.pack(">I", len(entries))
    for sig, off, size in entries:
        out += sig + struct.pack(">II", off, size)
    out += blobs
    assert len(out) == total
    return bytes(out)


@functools.lru_cache(maxsize=None)
def profile_bytes(space: str) -> bytes:
    """ICC profile bytes for `space` (cached)."""
    if space not in COLOR_SPACES:
        raise ValueError(f"unknown colour space {space!r}")
    if space == "srgb":
        from PIL import ImageCms

        return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    info = COLOR_SPACES[space]
    return _build_profile(
        info["description"],
        info["primaries"],
        info["transfer"],
        "Generated by Darkframe",
        white=info.get("white", _WHITE_D65),
        is_d50=bool(info.get("is_d50", False)),
    )


def open_profile(space: str):
    """Return a PIL.ImageCms profile object for `space`."""
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(io.BytesIO(profile_bytes(space)))


def profile_description(space: str) -> str:
    from PIL import ImageCms

    return ImageCms.getProfileDescription(open_profile(space)).strip()
