"""Image decoding: RAW formats via LibRaw (rawpy) and raster formats via
Pillow/OpenCV, plus EXIF metadata and thumbnail extraction.

All decoders return *linear-light* float32 RGB in [0, 1+] so the pipeline can
do white balance and exposure in linear space before tone work.
"""
from __future__ import annotations

import hashlib
import io
import math
import mmap
import os
import shutil
import struct
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from ..logging_setup import get_logger

_LOG = get_logger("engine.rawio")

RAW_EXTS = {".nef", ".nrw", ".cr2", ".cr3", ".arw", ".srf", ".sr2", ".dng", ".orf",
            ".rw2", ".raf", ".pef", ".srw", ".3fr", ".erf", ".kdc", ".mrw", ".x3f", ".iiq"}
HEIF_EXTS = {".heic", ".heif", ".hif"}
RASTER_EXTS = {
    ".jpg", ".jpeg", ".jpe", ".tif", ".tiff", ".png", ".bmp",
    ".webp", ".avif", ".gif", ".ppm", ".tga", ".psd",
} | HEIF_EXTS
IMAGE_EXTS = RAW_EXTS | RASTER_EXTS
VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv", ".mts", ".m2ts", ".3gp", ".wmv"}

_HEIF_REGISTERED = False

# LibRaw/rawpy decode state is not safe to enter concurrently from the preview
# worker and the thumbnail pool; concurrent imread/postprocess surfaced as an
# access violation inside raw.camera_whitebalance in the offscreen UI suite.
# Serialize rawpy handle creation + postprocess through one module lock.
_RAWPY_LOCK = threading.RLock()


@contextmanager
def _rawpy_open(rawpy_module, path: str):
    with _RAWPY_LOCK:
        with rawpy_module.imread(path) as raw:
            yield raw


def _ensure_heif_registered() -> bool:
    """Register optional pillow-heif opener for .heic/.heif/.hif files (100% offline)."""
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return True
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        _HEIF_REGISTERED = True
        return True
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("pillow-heif registration skipped: %s", exc)
        return False

SRGB_TO_LINEAR_LUT_SIZE = 65536


def _srgb_to_linear(x):
    """Vectorised sRGB EOTF for float arrays in [0,1]."""
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.0) + 0.055) / 1.055) ** 2.4).astype(np.float32)


_SRGB_U16_LUT: np.ndarray | None = None


def srgb_to_linear_u16(arr: np.ndarray) -> np.ndarray:
    """Convert uint16 sRGB-encoded array to float32 linear using a cached LUT."""
    global _SRGB_U16_LUT
    if _SRGB_U16_LUT is None:
        _SRGB_U16_LUT = _srgb_to_linear(np.linspace(0.0, 1.0, 65536, dtype=np.float32))
    return _SRGB_U16_LUT[arr]


_LINEAR_TO_SRGB_LUT: np.ndarray | None = None


def _get_linear_to_srgb_lut() -> np.ndarray:
    global _LINEAR_TO_SRGB_LUT
    if _LINEAR_TO_SRGB_LUT is None:
        g = np.linspace(0.0, 1.0, 16384, dtype=np.float32)
        _LINEAR_TO_SRGB_LUT = np.where(
            g <= np.float32(0.0031308),
            g * np.float32(12.92),
            np.float32(1.055) * np.power(g, np.float32(1.0 / 2.4)) - np.float32(0.055),
        ).astype(np.float32)
    return _LINEAR_TO_SRGB_LUT


def linear_to_srgb(x):
    x32 = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    lut = _get_linear_to_srgb_lut()
    idx = np.clip(x32, np.float32(0.0), np.float32(1.0))
    idx *= np.float32(len(lut) - 1)
    idx += np.float32(0.5)
    return lut[idx.astype(np.int32)]


def linear_to_srgb_extended(x):
    """sRGB OETF preserving highlight headroom above 1.0 smoothly (C1 continuous at x=1).

    Input is clamped to [0, 4.0] (2 stops of linear headroom) and evaluated in
    row blocks so large frames do not allocate full-size index temporaries.
    """
    x32 = np.asarray(x, dtype=np.float32)
    lut = _get_linear_to_srgb_lut()
    n = np.float32(len(lut) - 1)
    out = np.empty(x32.shape, dtype=np.float32)
    # Derivative of sRGB OETF at x=1 is 1.055 / 2.4 ~= 0.439583
    slope = np.float32(1.055 / 2.4)

    def _block(xb: np.ndarray, ob: np.ndarray) -> None:
        xb = np.nan_to_num(xb, nan=0.0, posinf=4.0, neginf=0.0)
        xc = np.clip(xb, np.float32(0.0), np.float32(4.0))
        pos = np.clip(xc, np.float32(0.0), np.float32(1.0))
        pos *= n
        pos += np.float32(0.5)
        ob[...] = lut[pos.astype(np.int32)]
        if xc.size and float(xc.max()) > 1.0:
            excess = xc - np.float32(1.0)
            np.maximum(excess, np.float32(0.0), out=excess)
            excess *= slope
            ob += excess

    if x32.size <= 4_000_000 or x32.ndim == 0:
        _block(x32, out)
    else:
        h = x32.shape[0]
        row_elems = max(1, int(x32.size // h))
        step = max(1, min(h, 4_000_000 // row_elems))
        for y in range(0, h, step):
            sl = (slice(y, min(h, y + step)),)
            _block(x32[sl], out[sl])
    return out


@dataclass
class ImageData:
    """Decoded image in linear light plus metadata."""
    rgb: np.ndarray                      # float32 HxWx3, linear light
    meta: dict = field(default_factory=dict)
    is_raw: bool = False
    camera_wb: tuple = (1.0, 1.0, 1.0, 1.0)
    daylight_wb: tuple = (1.0, 1.0, 1.0, 1.0)
    source_size: tuple = (0, 0)          # (w, h) of the decoded array
    full_size: tuple = (0, 0)            # (w, h) of the original file
    scaled: bool = False                 # decoded at reduced resolution
    cache_uid: int = 0                   # stable identity for stage-cache keys


# ---------------------------------------------------------------------------
# EXIF / TIFF / GPS / MakerNote reader (public tag parsing)
# ---------------------------------------------------------------------------

_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8),
          6: ("b", 1), 7: ("B", 1), 8: ("h", 2), 9: ("i", 4), 10: ("ii", 8),
          11: ("f", 4), 12: ("d", 8)}

_EXPOSURE_PROGRAMS = {
    0: "Not Defined", 1: "Manual", 2: "Program AE", 3: "Aperture Priority",
    4: "Shutter Priority", 5: "Creative", 6: "Action", 7: "Portrait", 8: "Landscape",
}

_METERING_MODES = {
    0: "Unknown", 1: "Average", 2: "Center-Weighted", 3: "Spot",
    4: "Multi-Spot", 5: "Matrix / Multi-Segment", 6: "Partial",
}

_NIKON_ADL_MAP = {
    0: "Off", 1: "Low", 3: "Normal", 5: "High", 7: "Extra High",
    8: "Extra High 1", 9: "Extra High 2", 10: "Extra High 3", 11: "Extra High 4",
    65535: "Auto",
}


def _read_ifd(data: bytes, off: int, endian: str):
    out = {}
    if off <= 0 or off + 2 > len(data):
        return out
    try:
        count = struct.unpack_from(endian + "H", data, off)[0]
    except struct.error:
        return out
    for i in range(count):
        try:
            tag, typ, cnt, val = struct.unpack_from(endian + "HHI4s", data, off + 2 + i * 12)
        except struct.error:
            break
        if typ not in _TYPES or cnt <= 0:
            continue
        _fmt, size = _TYPES[typ]
        total = size * cnt
        if total <= 4:
            raw = val[:total]
        else:
            (voff,) = struct.unpack(endian + "I", val)
            if voff + total > len(data):
                continue
            raw = data[voff:voff + total]
        try:
            if typ == 2:
                out[tag] = raw.split(b"\x00")[0].decode("utf-8", "replace").strip()
            elif typ == 3:
                vals = struct.unpack(endian + "H" * cnt, raw[:2 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 4:
                vals = struct.unpack(endian + "I" * cnt, raw[:4 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 5:
                vals = []
                for j in range(cnt):
                    n, d = struct.unpack_from(endian + "II", raw, j * 8)
                    vals.append(n / d if d else 0.0)
                out[tag] = vals[0] if cnt == 1 else vals
            elif typ == 8:
                vals = struct.unpack(endian + "h" * cnt, raw[:2 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 9:
                vals = struct.unpack(endian + "i" * cnt, raw[:4 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 10:
                vals = []
                for j in range(cnt):
                    n, d = struct.unpack_from(endian + "ii", raw, j * 8)
                    vals.append(n / d if d else 0.0)
                out[tag] = vals[0] if cnt == 1 else vals
            elif typ == 11:
                vals = struct.unpack(endian + "f" * cnt, raw[:4 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 12:
                vals = struct.unpack(endian + "d" * cnt, raw[:8 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            else:
                out[tag] = raw
        except struct.error:
            continue
    return out


def _parse_nikon_makernote(mn: bytes) -> dict:
    """Parse public Type-3 TIFF MakerNote tags (lens, Picture Control, ADL, AFInfo2)."""
    if not isinstance(mn, (bytes, bytearray)) or len(mn) < 20:
        return {}
    if not mn.startswith(b"Nikon\x00"):
        return {}
    sub = mn[10:]
    if sub[:2] == b"II":
        endian = "<"
    elif sub[:2] == b"MM":
        endian = ">"
    else:
        return {}
    try:
        magic, ifd_off = struct.unpack_from(endian + "HI", sub, 2)
    except struct.error:
        return {}
    if magic != 42:
        return {}
    tags = _read_ifd(sub, ifd_off, endian)
    out: dict = {}
    wb = tags.get(0x0005)
    if isinstance(wb, str) and wb:
        out["wb_camera"] = wb.strip()
    afm = tags.get(0x0007)
    if isinstance(afm, str) and afm:
        out["focus_mode"] = afm.strip()
    serial = tags.get(0x001D)
    if isinstance(serial, str) and serial:
        out["serial"] = serial.strip()
    cs = tags.get(0x001E)
    if isinstance(cs, int):
        out["color_space_camera"] = {1: "sRGB", 2: "Adobe RGB"}.get(cs, "")
    adl = tags.get(0x0022)
    if isinstance(adl, int):
        out["adl_camera"] = _NIKON_ADL_MAP.get(adl, "")
    pc = tags.get(0x0023)
    if isinstance(pc, (bytes, bytearray)) and len(pc) >= 24:
        name = pc[4:24].split(b"\x00")[0].decode("ascii", "replace").strip()
        if name:
            out["pc_camera"] = name
    sc = tags.get(0x00A7)
    if isinstance(sc, int) and sc > 0:
        out["shutter_count"] = sc
    lens_spec = tags.get(0x0084)
    lens_type_raw = tags.get(0x0083)
    lens_type = lens_type_raw[0] if isinstance(lens_type_raw, (bytes, bytearray)) and lens_type_raw else (
        int(lens_type_raw) if isinstance(lens_type_raw, int) else 0)
    if isinstance(lens_spec, list) and len(lens_spec) >= 4:
        try:
            vals = [float(v) for v in lens_spec[:4]]
        except (TypeError, ValueError, OverflowError):
            vals = []
        if len(vals) != 4 or not all(math.isfinite(v) for v in vals):
            vals = [0.0, 0.0, 0.0, 0.0]
        fl_min, fl_max, f_min, f_max = vals
        if fl_min > 0:
            out["lens_min_fl"] = fl_min
            out["lens_max_fl"] = fl_max if fl_max >= fl_min else fl_min
            out["lens_min_f"] = f_min
            fl_str = f"{fl_min:g}mm" if abs(fl_max - fl_min) < 0.5 else f"{fl_min:g}-{fl_max:g}mm"
            f_str = ""
            if f_min > 0:
                f_str = f" f/{f_min:g}" if abs(f_max - f_min) < 0.05 else f" f/{f_min:g}-{f_max:g}"
            flags = []
            if lens_type & 0x04:
                flags.append("G")
            elif lens_type & 0x02:
                flags.append("D")
            if lens_type & 0x40:
                flags.append("E")
            if lens_type & 0x08:
                flags.append("VR")
            suffix = (" " + " ".join(flags)) if flags else ""
            out["lens_makernote"] = f"{fl_str}{f_str}{suffix}".strip()
    # AFInfo2 (tag 0x00B7): version "0100" stores AFImageWidth/Height and AFArea center+size at bytes 16..28
    af2 = tags.get(0x00B7)
    if isinstance(af2, (bytes, bytearray)) and len(af2) >= 28:
        try:
            ver = af2[:4]
            if ver in (b"0100", b"0101"):
                iw, ih, ax, ay, aw, ah = struct.unpack_from(endian + "6H", af2, 16)
                if iw >= 100 and ih >= 100 and aw > 0 and ah > 0 and ax <= iw and ay <= ih:
                    out["focus_box_raw"] = (ax / iw, ay / ih, aw / iw, ah / ih)  # (cx, cy, bw, bh)
        except struct.error:
            pass
    return out


def _orient_focus_box(box: tuple[float, float, float, float], orientation: int) -> tuple[float, float, float, float]:
    """Convert raw sensor (cx, cy, bw, bh) focus box into oriented top-left (x, y, w, h)."""
    cx, cy, bw, bh = box
    if orientation == 2:    # Mirror horizontal
        cx = 1.0 - cx
    elif orientation == 3:  # 180
        cx, cy = 1.0 - cx, 1.0 - cy
    elif orientation == 4:  # Mirror vertical
        cy = 1.0 - cy
    elif orientation == 5:  # Transpose (mirror H + 90 CCW)
        cx, cy, bw, bh = cy, cx, bh, bw
    elif orientation == 6:  # 90 CW
        cx, cy, bw, bh = 1.0 - cy, cx, bh, bw
    elif orientation == 7:  # Transverse (mirror H + 90 CW)
        cx, cy, bw, bh = 1.0 - cy, 1.0 - cx, bh, bw
    elif orientation == 8:  # 90 CCW
        cx, cy, bw, bh = cy, 1.0 - cx, bh, bw
    x = max(0.0, min(1.0 - bw, cx - bw / 2.0))
    y = max(0.0, min(1.0 - bh, cy - bh / 2.0))
    return (round(x, 4), round(y, 4), round(min(1.0, bw), 4), round(min(1.0, bh), 4))


def _dms_to_deg(dms, ref: str) -> float | None:
    if not isinstance(dms, list) or len(dms) < 3:
        return None
    try:
        val = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val):
        return None
    if str(ref).upper() in ("S", "W"):
        val = -val
    return round(val, 6)


def read_tiff_exif(data: bytes) -> dict:
    """Parse TIFF/EXIF/SubIFD/GPS/MakerNote metadata from a TIFF-based file
    (NEF, TIFF, or a JPEG's APP1 payload starting at 'Exif\\0\\0')."""
    if data[:6] in (b"Exif\x00\x00",):
        data = data[6:]
    if data[:2] == b"II":
        endian = "<"
    elif data[:2] == b"MM":
        endian = ">"
    else:
        return {}
    try:
        magic, ifd0 = struct.unpack_from(endian + "HI", data, 2)
    except struct.error:
        return {}
    if magic != 42:
        return {}
    tags = _read_ifd(data, ifd0, endian)
    exif = {}
    if 34665 in tags and isinstance(tags[34665], int):
        exif = _read_ifd(data, int(tags[34665]), endian)
    # SubIFDs: locate the full-resolution image dimensions (IFD0 on NEF is 160x120 thumbnail)
    sub_offs = tags.get(330)
    if sub_offs is not None:
        if not isinstance(sub_offs, list):
            sub_offs = [sub_offs]
        best_area = 0
        best_dims = None
        for soff in sub_offs:
            if not isinstance(soff, int) or soff <= 0 or soff >= len(data) - 16:
                continue
            sub = _read_ifd(data, soff, endian)
            sw, sh = sub.get(256), sub.get(257)
            if isinstance(sw, int) and isinstance(sh, int) and sw > 0 and sh > 0:
                area = sw * sh
                # Prefer NewSubfileType == 0 (full-resolution image) or largest area
                if sub.get(254) == 0:
                    best_dims = (sw, sh)
                    break
                if area > best_area:
                    best_area = area
                    best_dims = (sw, sh)
        if best_dims:
            exif["_full_dims"] = best_dims
    # GPS IFD
    if 34853 in tags and isinstance(tags[34853], int):
        gps = _read_ifd(data, int(tags[34853]), endian)
        if gps:
            exif["_gps"] = gps
    # MakerNote
    if 37500 in exif:
        mn = _parse_nikon_makernote(exif[37500])
        if mn:
            exif["_nikon"] = mn
    exif["_ifd0"] = tags
    return exif


def _jpeg_exif(data: bytes) -> dict:
    if data[:2] != b"\xff\xd8":
        return {}
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        (size,) = struct.unpack_from(">H", data, i + 2)
        if marker == 0xE1 and data[i + 4:i + 10] == b"Exif\x00\x00":
            exif = read_tiff_exif(data[i + 10:i + 2 + size])
            if exif:
                return exif
        if marker == 0xDA:
            break
        i += 2 + size
    return {}


def _png_exif(path: str) -> dict:
    """Parse PNG eXIf chunk if present (scanning chunks cleanly without decoding IDAT)."""
    try:
        with open(path, "rb") as fh:
            if fh.read(8) != b"\x89PNG\r\n\x1a\n":
                return {}
            while True:
                hdr = fh.read(8)
                if len(hdr) < 8:
                    break
                ln, ctype = struct.unpack(">I4s", hdr)
                if ctype == b"eXIf" and 0 < ln <= 4 * 1024 * 1024:
                    payload = fh.read(ln)
                    return read_tiff_exif(payload)
                if ctype == b"IEND":
                    break
                fh.seek(ln + 4, os.SEEK_CUR)
    except OSError:
        pass
    return {}


def _webp_exif(path: str) -> dict:
    """Parse RIFF WebP EXIF chunk if present."""
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(12)
            if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WEBP":
                return {}
            while True:
                ch = fh.read(8)
                if len(ch) < 8:
                    break
                fourcc = ch[:4]
                ln = struct.unpack("<I", ch[4:8])[0]
                if fourcc == b"EXIF" and 0 < ln <= 4 * 1024 * 1024:
                    payload = fh.read(ln)
                    return read_tiff_exif(payload)
                fh.seek(ln + (ln & 1), os.SEEK_CUR)
    except OSError:
        pass
    return {}


def _read_ifd_from_file(fh, off: int, endian: str) -> dict:
    """Read any TIFF IFD directly from an open binary file handle (handles EOF IFDs on large TIFFs)."""
    out = {}
    if off <= 0:
        return out
    try:
        fh.seek(0, 2)
        fsize = fh.tell()
        if off + 2 > fsize:
            return out
        fh.seek(off)
        count = struct.unpack(endian + "H", fh.read(2))[0]
        raw_entries = fh.read(12 * count)
    except (OSError, struct.error):
        return out
    for i in range(count):
        if (i + 1) * 12 > len(raw_entries):
            break
        tag, typ, cnt, val = struct.unpack_from(endian + "HHI4s", raw_entries, i * 12)
        if typ not in _TYPES or cnt <= 0:
            continue
        _fmt, size = _TYPES[typ]
        total = size * cnt
        if total > 4 * 1024 * 1024:
            continue
        if total <= 4:
            raw = val[:total]
        else:
            (voff,) = struct.unpack(endian + "I", val)
            if voff + total > fsize:
                continue
            try:
                fh.seek(voff)
                raw = fh.read(total)
            except OSError:
                continue
            if len(raw) < total:
                continue
        try:
            if typ == 2:
                out[tag] = raw.split(b"\x00")[0].decode("utf-8", "replace").strip()
            elif typ == 3:
                vals = struct.unpack(endian + "H" * cnt, raw[:2 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 4:
                vals = struct.unpack(endian + "I" * cnt, raw[:4 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 5:
                vals = []
                for j in range(cnt):
                    n, d = struct.unpack_from(endian + "II", raw, j * 8)
                    vals.append(n / d if d else 0.0)
                out[tag] = vals[0] if cnt == 1 else vals
            elif typ == 8:
                vals = struct.unpack(endian + "h" * cnt, raw[:2 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 9:
                vals = struct.unpack(endian + "i" * cnt, raw[:4 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 10:
                vals = []
                for j in range(cnt):
                    n, d = struct.unpack_from(endian + "ii", raw, j * 8)
                    vals.append(n / d if d else 0.0)
                out[tag] = vals[0] if cnt == 1 else vals
            elif typ == 11:
                vals = struct.unpack(endian + "f" * cnt, raw[:4 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            elif typ == 12:
                vals = struct.unpack(endian + "d" * cnt, raw[:8 * cnt])
                out[tag] = vals[0] if cnt == 1 else list(vals)
            else:
                out[tag] = raw
        except struct.error:
            continue
    return out


def _read_tiff_file_exif(path: str, head: bytes) -> dict:
    """Parse TIFF/NEF EXIF, reading EOF IFD0 / EXIF / GPS IFDs when offset > len(head)."""
    exif = read_tiff_exif(head)
    if head[:2] == b"II":
        endian = "<"
    elif head[:2] == b"MM":
        endian = ">"
    else:
        return exif
    try:
        magic, ifd0_off = struct.unpack_from(endian + "HI", head, 2)
    except struct.error:
        return exif
    if magic != 42:
        return exif

    ifd0 = exif.get("_ifd0", {})
    need_seek = (
        (not ifd0 and ifd0_off >= len(head) - 16)
        or (34853 in ifd0 and isinstance(ifd0[34853], int)
            and int(ifd0[34853]) >= len(head) - 16 and "_gps" not in exif)
        or (34665 in ifd0 and isinstance(ifd0[34665], int)
            and int(ifd0[34665]) >= len(head) - 16)
    )
    if not need_seek:
        return exif
    try:
        with open(path, "rb") as fh:
            if not ifd0:
                ifd0 = _read_ifd_from_file(fh, ifd0_off, endian)
                if not ifd0:
                    return exif
                exif = {}
                if 34665 in ifd0 and isinstance(ifd0[34665], int):
                    exif = _read_ifd_from_file(fh, int(ifd0[34665]), endian)
                exif["_ifd0"] = ifd0
            elif 34665 in ifd0 and isinstance(ifd0[34665], int) and int(ifd0[34665]) >= len(head) - 16:
                sub_ex = _read_ifd_from_file(fh, int(ifd0[34665]), endian)
                exif.update(sub_ex)
            if 34853 in ifd0 and isinstance(ifd0[34853], int) and "_gps" not in exif:
                gps = _read_ifd_from_file(fh, int(ifd0[34853]), endian)
                if gps:
                    exif["_gps"] = gps
            if 37500 in exif and "_nikon" not in exif:
                mn = _parse_nikon_makernote(exif[37500])
                if mn:
                    exif["_nikon"] = mn
    except OSError:
        pass
    return exif


def _finite_float(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _meta_from_exif(exif: dict, path: str, is_raw: bool, w: int, h: int) -> dict:
    ifd0 = exif.get("_ifd0", {}) if isinstance(exif, dict) else {}
    if not isinstance(ifd0, dict):
        ifd0 = {}
    nikon = exif.get("_nikon", {}) if isinstance(exif, dict) else {}
    if not isinstance(nikon, dict):
        nikon = {}
    gps = exif.get("_gps", {}) if isinstance(exif, dict) else {}
    if not isinstance(gps, dict):
        gps = {}
    shutter = _finite_float(exif.get(33434))
    fnum = _finite_float(exif.get(33437))
    iso = exif.get(34855)
    if isinstance(iso, list):
        iso = iso[0] if iso else None
    iso_f = _finite_float(iso)
    iso = int(iso_f) if iso_f is not None and iso_f >= 0 else None
    focal = _finite_float(exif.get(37386))
    lens_raw = exif.get(42036)
    if isinstance(lens_raw, (bytes, bytearray)):
        lens = bytes(lens_raw).decode("utf-8", "replace").strip()
    elif isinstance(lens_raw, str):
        lens = lens_raw.strip()
    else:
        lens = ""
    if not lens:
        mn_lens = nikon.get("lens_makernote", "")
        lens = mn_lens.strip() if isinstance(mn_lens, str) else (str(mn_lens) if mn_lens else "")
    date_raw = exif.get(36867) or ifd0.get(306) or ""
    date = date_raw if isinstance(date_raw, str) else (str(date_raw) if date_raw else "")
    software_raw = ifd0.get(305, "")
    if isinstance(software_raw, (bytes, bytearray)):
        software = bytes(software_raw).decode("utf-8", "replace")
    else:
        software = software_raw if isinstance(software_raw, str) else (str(software_raw) if software_raw else "")
    flash_f = _finite_float(exif.get(37385))
    flash = int(flash_f) if flash_f is not None else None
    wb_f = _finite_float(exif.get(41987))
    wb = int(wb_f) if wb_f is not None else None
    orient_raw = ifd0.get(274)
    orient = int(orient_raw) if isinstance(orient_raw, int) and not isinstance(orient_raw, bool) and 1 <= orient_raw <= 8 else 1
    ev_raw = _finite_float(exif.get(37380))
    ev_bias = round(ev_raw, 2) if ev_raw is not None else None
    ep = exif.get(34850)
    exp_prog = _EXPOSURE_PROGRAMS.get(int(ep), "") if isinstance(ep, int) and not isinstance(ep, bool) else ""
    mm = exif.get(37383)
    metering = _METERING_MODES.get(int(mm), "") if isinstance(mm, int) and not isinstance(mm, bool) else ""
    f35_raw = _finite_float(exif.get(41989))
    focal_35 = int(f35_raw) if f35_raw is not None and 0 < f35_raw <= 1_000_000 else None
    make = str(ifd0.get(271) or "").strip()
    model = str(ifd0.get(272) or "").strip()
    artist = str(ifd0.get(315) or "").strip()
    copyright_str = str(ifd0.get(33432) or "").strip()
    gps_lat = _dms_to_deg(gps.get(2), gps.get(1, "N")) if gps else None
    gps_lon = _dms_to_deg(gps.get(4), gps.get(3, "E")) if gps else None
    gps_alt = None
    alt_raw = _finite_float(gps.get(6)) if gps else None
    if alt_raw is not None and abs(alt_raw) <= 1_000_000.0:
        alt_ref = gps.get(5)
        neg = (alt_ref == 1) or (isinstance(alt_ref, (bytes, bytearray)) and alt_ref and alt_ref[0] == 1)
        gps_alt = round(-alt_raw if neg else alt_raw, 1)
    focus_box = None
    if "focus_box_raw" in nikon:
        try:
            focus_box = _orient_focus_box(nikon["focus_box_raw"], orient)
        except Exception:
            focus_box = None
    meta = {
        "file": os.path.basename(path),
        "path": path,
        "camera": f"{make} {model}".strip(),
        "make": make, "model": model,
        "lens": lens, "iso": iso,
        "shutter": _fmt_shutter(shutter),
        "shutter_s": shutter if shutter is not None and shutter > 0 else None,
        "aperture": round(fnum, 1) if fnum is not None and fnum > 0 else None,
        "focal_mm": round(focal, 1) if focal is not None and focal > 0 else None,
        "focal_35mm": focal_35,
        "exposure_bias": ev_bias,
        "exposure_program": exp_prog,
        "metering_mode": metering,
        "datetime": date, "software": software,
        "artist": artist, "copyright": copyright_str,
        "orientation": orient,
        "flash": flash, "wb_mode": wb,
        "wb_camera": str(nikon.get("wb_camera", "") or ""),
        "pc_camera": str(nikon.get("pc_camera", "") or ""),
        "adl_camera": str(nikon.get("adl_camera", "") or ""),
        "focus_mode": str(nikon.get("focus_mode", "") or ""),
        "focus_box": focus_box,
        "shutter_count": nikon.get("shutter_count"),
        "color_space_camera": str(nikon.get("color_space_camera", "") or ""),
        "lens_min_fl": nikon.get("lens_min_fl"),
        "lens_max_fl": nikon.get("lens_max_fl"),
        "lens_min_f": nikon.get("lens_min_f"),
        "gps_lat": gps_lat, "gps_lon": gps_lon, "gps_alt": gps_alt,
        "image_size": f"{w}×{h}", "is_raw": is_raw,
        "ext": os.path.splitext(path)[1].lower().lstrip("."),
    }
    return meta


def _fmt_shutter(s):
    if isinstance(s, bool) or not isinstance(s, (int, float)):
        return ""
    try:
        s = float(s)
    except (TypeError, ValueError, OverflowError):
        return ""
    if not math.isfinite(s) or s <= 0:
        return ""
    if s >= 0.4:
        return f"{s:g} s"
    denom = int(round(1.0 / s))
    return f"1/{max(1, denom)} s"


def _heif_exif(path: str) -> dict:
    """Read EXIF metadata from a HEIF/HEIC/HIF container via pillow-heif."""
    if not _ensure_heif_registered():
        return {}
    try:
        from PIL import Image
        with Image.open(path) as im:
            ex = im.info.get("exif")
            if isinstance(ex, (bytes, bytearray)) and len(ex) >= 8:
                return read_tiff_exif(bytes(ex))
    except Exception:
        pass
    return {}


def read_metadata(path: str, width: int = 0, height: int = 0) -> dict:
    """Best-effort metadata for RAW and raster files."""
    ext = os.path.splitext(path)[1].lower()
    is_raw = ext in RAW_EXTS
    exif = {}
    try:
        if ext == ".png":
            exif = _png_exif(path)
        elif ext == ".webp":
            exif = _webp_exif(path)
        elif ext in HEIF_EXTS:
            exif = _heif_exif(path)
        else:
            with open(path, "rb") as f:
                head = f.read(512 * 1024)
            if ext in (".jpg", ".jpeg", ".jpe"):
                exif = _jpeg_exif(head)
            elif is_raw or ext in (".tif", ".tiff"):
                exif = _read_tiff_file_exif(path, head)
    except OSError:
        pass
    meta = _meta_from_exif(exif, path, is_raw, width, height)
    ifd0 = exif.get("_ifd0", {})
    orient = int(meta.get("orientation") or 1)
    if not width:
        if "_full_dims" in exif:
            w0, h0 = exif["_full_dims"]
        else:
            w0, h0 = ifd0.get(256), ifd0.get(257)
        if isinstance(w0, int) and isinstance(h0, int) and w0 > 0 and h0 > 0:
            if orient in (5, 6, 7, 8) and w0 > h0:
                width, height = h0, w0
            else:
                width, height = w0, h0
    if not width and ext not in RAW_EXTS:
        try:
            from PIL import Image, ImageOps
            with Image.open(path) as im:
                w0, h0 = im.size
                if orient in (5, 6, 7, 8):
                    width, height = h0, w0
                else:
                    width, height = w0, h0
        except Exception:
            pass
    if width:
        meta["image_size"] = f"{width}×{height}"
        meta["width"], meta["height"] = width, height
    if not meta["datetime"]:
        try:
            import datetime as _dt
            meta["datetime"] = _dt.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y:%m:%d %H:%M:%S")
            meta["datetime_from_mtime"] = True
        except (OSError, OverflowError, ValueError):
            pass
    size = os.path.getsize(path) if os.path.exists(path) else 0
    meta["bytes"] = size
    meta["mtime"] = os.path.getmtime(path) if os.path.exists(path) else 0
    return meta


# ---------------------------------------------------------------------------
# Thumbnails
# ---------------------------------------------------------------------------

def _apply_exif_orient_arr(arr: np.ndarray, orient: int) -> np.ndarray:
    """Apply EXIF orientation (1..8) to an HxWx3 numpy array."""
    if orient == 2:
        return np.ascontiguousarray(arr[:, ::-1])
    if orient == 3:
        return np.ascontiguousarray(np.rot90(arr, 2))
    if orient == 4:
        return np.ascontiguousarray(arr[::-1, :])
    if orient == 5:
        return np.ascontiguousarray(np.rot90(arr[:, ::-1], 1))
    if orient == 6:
        return np.ascontiguousarray(np.rot90(arr, 3))
    if orient == 7:
        return np.ascontiguousarray(np.rot90(arr[:, ::-1], 3))
    if orient == 8:
        return np.ascontiguousarray(np.rot90(arr, 1))
    return arr


def extract_embedded_thumb(path: str, max_side: int = 512) -> np.ndarray | None:
    """Fast thumbnail: use the embedded JPEG preview (RAW) or a draft decode.

    Returns an sRGB-encoded uint8 RGB array, or None on failure.
    """
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in RAW_EXTS:
            import rawpy
            jpeg_bytes = None
            bitmap = None
            fallback = None
            with _rawpy_open(rawpy, path) as raw:
                flip = int(getattr(raw.sizes, "flip", 0) or 0)
                try:
                    thumb = raw.extract_thumb()
                except Exception:
                    thumb = None
                if thumb is not None and thumb.format == rawpy.ThumbFormat.JPEG:
                    jpeg_bytes = bytes(thumb.data)
                elif thumb is not None and thumb.format == rawpy.ThumbFormat.BITMAP:
                    bm = np.array(thumb.data, dtype=np.uint8, copy=True)
                    if bm.ndim == 3 and bm.shape[2] >= 3:
                        bitmap = bm
                if jpeg_bytes is None and bitmap is None:
                    # Fallback: fast half-size RAW preview if no embedded thumbnail
                    fallback = raw.postprocess(
                        use_camera_wb=True, output_bps=8, half_size=True,
                        output_color=rawpy.ColorSpace.sRGB)
            if jpeg_bytes is not None:
                from PIL import Image, ImageOps
                with Image.open(io.BytesIO(jpeg_bytes)) as im0:
                    # Reduced DCT decoding for embedded full-res previews (NEF
                    # embeds a ~6000x4000 JPEG): fast and avoids cv2.imdecode,
                    # which is not safe to call concurrently from the thumbnail
                    # thread pool (heap corruption surfaced as access violations).
                    if max_side > 0:
                        tgt = (max_side, 1) if im0.size[0] >= im0.size[1] else (1, max_side)
                        im0.draft("RGB", tgt)
                    exif_orient = int(_jpeg_exif(jpeg_bytes).get("_ifd0", {}).get(274) or 0)
                    im = ImageOps.exif_transpose(im0) if exif_orient else im0
                    rgb = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
                if not exif_orient:
                    # If embedded JPEG lacks its own EXIF orientation tag, apply RAW flip
                    flip_to_orient = {3: 3, 5: 8, 6: 6}
                    rgb = _apply_exif_orient_arr(rgb, flip_to_orient.get(flip, 1))
                return _resize_u8(rgb, max_side)
            if bitmap is not None:
                flip_to_orient = {3: 3, 5: 8, 6: 6}
                rgb = _apply_exif_orient_arr(bitmap[..., :3], flip_to_orient.get(flip, 1))
                return _resize_u8(rgb, max_side)
            if fallback is not None:
                return _resize_u8(fallback, max_side)
            return None
        if ext in HEIF_EXTS:
            _ensure_heif_registered()
        from PIL import Image, ImageOps
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            if ext not in HEIF_EXTS and max_side:
                tgt = (max_side, 1) if im.size[0] >= im.size[1] else (1, max_side)
                try:
                    im.draft("RGB", tgt)
                except Exception:
                    pass
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side))
            return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


def _resize_u8(rgb: np.ndarray, max_side: int) -> np.ndarray:
    import cv2
    h, w = rgb.shape[:2]
    if max(h, w) <= max_side:
        return rgb
    s = max_side / max(h, w)
    return cv2.resize(rgb, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)


def load_embedded_preview(path: str, max_side: int | None = None) -> ImageData | None:
    """Load the camera's own embedded full-quality JPEG preview for a RAW file.

    This is the unedited, as-shot rendering stored in the selected file.  It is
    used for default viewing when no adjustments are active.  Returns None if the
    RAW has no usable embedded preview (caller then falls back to RAW develop).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in RAW_EXTS:
        return None
    decode_path = path
    if ext in (".nef", ".nrw"):
        try:
            code = _nef_compression_code(path)
            if code in HE_NEF_COMPRESSION_CODES:
                decode_path = _ensure_ticoraw_dng(path)
        except Exception:
            pass
    pinned_he = decode_path if decode_path != path else None
    try:
        import rawpy
    except ImportError:
        _release_he_pin(pinned_he)
        return None
    jpeg_bytes = None
    bitmap = None
    flip = 0
    full_w = full_h = 0
    iso = None
    try:
        with _rawpy_open(rawpy, decode_path) as raw:
            raw_w, raw_h = raw.sizes.width, raw.sizes.height
            flip = int(getattr(raw.sizes, "flip", 0) or 0)
            full_w, full_h = (raw_h, raw_w) if flip in (5, 6) else (raw_w, raw_h)
            iso = getattr(raw, "other", None)
            try:
                thumb = raw.extract_thumb()
            except Exception:
                thumb = None
            if thumb is not None and thumb.format == rawpy.ThumbFormat.JPEG:
                jpeg_bytes = bytes(thumb.data)
            elif thumb is not None and thumb.format == rawpy.ThumbFormat.BITMAP:
                bm = np.array(thumb.data, dtype=np.uint8, copy=True)
                if bm.ndim == 3 and bm.shape[2] >= 3:
                    bitmap = bm
    except Exception:
        _release_he_pin(pinned_he)
        return None
    _release_he_pin(pinned_he)
    if jpeg_bytes is None and bitmap is None:
        return None
    try:
        flip_to_orient = {3: 3, 5: 8, 6: 6}
        if jpeg_bytes is not None:
            from PIL import Image, ImageOps
            with Image.open(io.BytesIO(jpeg_bytes)) as im0:
                exif_orient = int(_jpeg_exif(jpeg_bytes).get("_ifd0", {}).get(274) or 0)
                icc_bytes = im0.info.get("icc_profile")
                if max_side and max(im0.size) > max_side:
                    tgt = (max_side, 1) if im0.size[0] >= im0.size[1] else (1, max_side)
                    try:
                        im0.draft("RGB", tgt)
                    except Exception:
                        pass
                im = ImageOps.exif_transpose(im0) if exif_orient else im0
                im = im.convert("RGB")
                if icc_bytes:
                    im, _icc_desc = _convert_pil_icc_to_srgb(im, icc_bytes)
                rgb_u8 = np.array(im, dtype=np.uint8, copy=True)
            if not exif_orient:
                rgb_u8 = _apply_exif_orient_arr(rgb_u8, flip_to_orient.get(flip, 1))
        else:
            rgb_u8 = _apply_exif_orient_arr(bitmap[..., :3], flip_to_orient.get(flip, 1))
        h, w = rgb_u8.shape[:2]
        before_resize = rgb_u8.shape[:2]
        if max_side:
            rgb_u8 = _resize_u8(rgb_u8, max_side)
        resized = rgb_u8.shape[:2] != before_resize
        h, w = rgb_u8.shape[:2]
        # Scaled when we actually downsampled OR the embedded preview is materially
        # smaller than the sensor frame (e.g. thumbnail-only embedded JPEGs).
        size_mismatch = bool(full_w and full_h and
                             (w < full_w - max(2, round(full_w * 0.02)) or
                              h < full_h - max(2, round(full_h * 0.02))))
        was_scaled = bool(resized or size_mismatch)
    except Exception:
        return None
    h, w = rgb_u8.shape[:2]
    rgb = rgb_u8.astype(np.float32) / np.float32(255.0)
    meta = read_metadata(path, full_w, full_h)
    for k, v in (iso or {}).items() if isinstance(iso, dict) else []:
        if isinstance(k, str):
            meta.setdefault(k.lower(), v)
    meta["original_preview"] = True
    # NOTE: rgb is display-referred sRGB (not linear light like other ImageData).
    # Current callers display it directly; never pass it to pipeline.develop.
    meta["display_referred_srgb"] = True
    out = ImageData(
        rgb=rgb, is_raw=False, camera_wb=(1.0, 1.0, 1.0, 1.0),
        daylight_wb=(1.0, 1.0, 1.0, 1.0),
        source_size=(w, h), full_size=(full_w, full_h),
        scaled=was_scaled, meta=meta,
    )
    return out


# ---------------------------------------------------------------------------
# Full / preview decoding
# ---------------------------------------------------------------------------

class LoadError(Exception):
    pass


#: RAW demosaic algorithms selectable for export (UI order shown in Export dialog).
#: rawpy/LibRaw default (AHD) is used when no explicit algorithm is requested.
RAW_DEMOSAIC_CHOICES = [
    ("default", "Default (fast; AHD at full size)"),
    ("ahd", "AHD — balanced (full decode)"),
    ("dcb", "DCB — max detail (slow)"),
    ("dht", "DHT — directional, sharp"),
    ("ppg", "PPG — fast (full decode)"),
    ("aahd", "AAHD — adaptive (slow)"),
    ("vng", "VNG — variable gradient (slow)"),
    ("linear", "Linear — fastest (low quality)"),
]

_DEMOSAIC_NAMES = {
    "default": None, "auto": None, "ahd": "AHD", "dcb": "DCB", "dht": "DHT",
    "ppg": "PPG", "aahd": "AAHD", "vng": "VNG", "linear": "LINEAR",
}


def resolve_demosaic(demosaic: str | None):
    """Map an option key to a rawpy DemosaicAlgorithm enum (None = LibRaw default AHD).

    Raises LoadError if the selected algorithm is not compiled into this LibRaw build.
    """
    key = str(demosaic or "default").strip().lower()
    if key not in _DEMOSAIC_NAMES:
        key = "default"
    name = _DEMOSAIC_NAMES[key]
    if name is None:
        return None
    import rawpy
    algo = getattr(rawpy.DemosaicAlgorithm, name, None)
    if algo is None:
        raise LoadError(f"Demosaic algorithm '{key}' is not available in this rawpy build")
    try:
        supported = getattr(algo, "isSupported", True)
    except Exception:
        supported = True
    if supported is False:
        raise LoadError(f"Demosaic algorithm '{key}' is not supported by this LibRaw build")
    return algo


HE_NEF_COMPRESSION_CODES = frozenset({13, 14, 15})   # HE, HE*, TicoRAW variant
_TICORAW_LOCK = threading.Lock()
_HE_INUSE: set[str] = set()   # cached DNG paths currently open/being decoded


def _nef_compression_code(path: str) -> int | None:
    """Read MakerNote tag 0x0051 (NEF compression info) → 16-bit code.

    Code 3 = lossless compressed, 13 = High Efficiency (HE), 14 = HE*,
    15 = another intoPIX TicoRAW variant. Returns None for non-NEFs / errors.
    """
    if os.path.splitext(path)[1].lower() not in (".nef", ".nrw"):
        return None
    try:
        with open(path, "rb") as f:
            if os.fstat(f.fileno()).st_size < 64:
                return None
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                bo = mm[:2]
                endian = "<" if bo == b"II" else (">" if bo == b"MM" else None)
                if endian is None:
                    return None
                size = len(mm)

                def ifd_entries(off: int, e: str) -> dict:
                    if off <= 0 or off + 2 > size:
                        return {}
                    n = struct.unpack_from(e + "H", mm, off)[0]
                    if n > 1000:
                        return {}
                    out = {}
                    for i in range(n):
                        p = off + 2 + i * 12
                        if p + 12 > size:
                            break
                        tag, typ, cnt = struct.unpack_from(e + "HHI", mm, p)
                        sz = ({1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4,
                               10: 8, 11: 4, 12: 8, 13: 4}.get(typ, 1)) * cnt
                        if sz <= 4:
                            out[tag] = (typ, cnt, sz, None, p + 8)
                        else:
                            vo = struct.unpack_from(e + "I", mm, p + 8)[0]
                            out[tag] = (typ, cnt, sz, vo, p + 8)
                    return out

                ifd0 = ifd_entries(struct.unpack_from(endian + "I", mm, 4)[0], endian)
                exif_p = ifd0.get(0x8769)
                if not exif_p:
                    return None
                exif_off = (exif_p[3] if exif_p[3] is not None
                            else struct.unpack_from(endian + "I", mm, exif_p[4])[0])
                exif = ifd_entries(exif_off, endian)
                mn = exif.get(0x927c)
                if not mn:
                    return None
                mn_off = (mn[3] if mn[3] is not None
                          else struct.unpack_from(endian + "I", mm, mn[4])[0])
                if mn_off <= 0 or mn_off + 18 > size or mm[mn_off:mn_off + 6] != b"Nikon\0":
                    return None
                tiff = mn_off + 10   # Type-3 MakerNote embeds a TIFF header here
                if mm[tiff:tiff + 2] not in (b"II", b"MM"):
                    return None
                me = "<" if mm[tiff:tiff + 2] == b"II" else ">"
                mn_ifd_off = struct.unpack_from(me + "I", mm, tiff + 4)[0]
                mentries = ifd_entries(tiff + mn_ifd_off, me)
                ent = mentries.get(0x0051)
                if not ent:
                    return None
                _typ, _cnt, sz, vo, inline = ent
                start = (inline if vo is None else tiff + vo)
                if sz < 12 or start + 12 > size:
                    return None
                return int(struct.unpack_from(me + "H", mm, start + 10)[0])
            finally:
                mm.close()
    except Exception:  # noqa: BLE001 - detection must never break ordinary loads
        return None


def find_ticoraw() -> str | None:
    """Locate the optional local `ticoraw` CLI used for HE/HE* NEFs.

    Only trusted absolute locations are searched. Never use ``shutil.which`` or
    relative paths: on Windows that search includes the current working directory,
    letting a planted ticoraw.exe execute when an HE NEF is opened.
    """
    names = ("ticoraw.exe",) if os.name == "nt" else ("ticoraw",)
    cands: list[str] = []
    env = os.environ.get("DARKFRAME_TICORAW", "").strip()
    if env and os.path.isabs(env):
        cands.append(env)
    bases: list[str] = []
    if getattr(sys, "frozen", False):
        bases.append(os.path.dirname(sys.executable))
        mp = getattr(sys, "_MEIPASS", "")
        if mp:
            bases.append(mp)
    bases.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for base in bases:
        for sub in ("", "tools", os.path.join("tools", "bin")):
            for n in names:
                cands.append(os.path.join(base, sub, n))
    home = os.path.expanduser("~")
    for n in names:
        cands.append(os.path.join(home, ".cargo", "bin", n))
    for c in cands:
        try:
            ap = os.path.abspath(c)
            if os.path.isfile(ap) and os.access(ap, os.X_OK):
                # Require exact trusted filename on Windows (.exe only)
                if os.name == "nt" and not ap.lower().endswith("ticoraw.exe"):
                    continue
                return ap
        except OSError:
            continue
    return None


def _he_cache_dir() -> str:
    from ..app_paths import app_data_root
    d = os.path.join(app_data_root(), "he_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _prune_he_cache(cache_dir: str, keep: str, max_files: int = 16, max_bytes: int = 1_500_000_000) -> None:
    try:
        entries = []
        for fn in os.listdir(cache_dir):
            if not fn.lower().endswith(".dng"):
                continue
            p = os.path.join(cache_dir, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, p))
        entries.sort(reverse=True)
        total = 0
        for i, (_m, sz, p) in enumerate(entries):
            total += sz
            if i >= max_files or total > max_bytes:
                ap = os.path.abspath(p)
                if ap != os.path.abspath(keep) and ap not in _HE_INUSE:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
    except Exception:  # noqa: BLE001
        pass


def _ensure_ticoraw_dng(path: str) -> str:
    """Decode a HE/HE* NEF to a cached DNG with the optional ticoraw CLI."""
    exe = find_ticoraw()
    if not exe:
        raise LoadError(
            f"{os.path.basename(path)} is a High Efficiency (HE/HE*) NEF. "
            "LibRaw 0.22 / rawpy cannot decode TicoRAW; install the optional decoder with "
            "'cargo install --locked ticoraw-cli' (or set DARKFRAME_TICORAW), then reopen."
        )
    try:
        st = os.stat(path)
        key = hashlib.sha1(
            f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
        ).hexdigest()[:16]
        cache = _he_cache_dir()
        stem = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(cache, f"{stem}-{key}.dng")
        with _TICORAW_LOCK:
            if os.path.isfile(out) and os.path.getsize(out) > 4096:
                _HE_INUSE.add(os.path.abspath(out))
                return out
            tmp = os.path.join(cache, f".{key}.{os.getpid()}.tmp.dng")
            try:
                args = [exe, "decode", path, "-o", tmp]
                if os.name == "nt":
                    res = subprocess.run(args, capture_output=True, text=True, timeout=240,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                else:
                    res = subprocess.run(args, capture_output=True, text=True, timeout=240)
                if res.returncode != 0 or not os.path.isfile(tmp) or os.path.getsize(tmp) <= 4096:
                    lines = [ln.strip() for ln in (res.stderr or res.stdout or "").splitlines() if ln.strip()]
                    detail = lines[-1] if lines else f"exit code {res.returncode}"
                    raise LoadError(f"ticoraw could not decode {os.path.basename(path)}: {detail}")
                os.replace(tmp, out)
            finally:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                # ticoraw writes its own .<output>.<pid>.tmp sibling; a timeout/kill
                # leaves it behind and _prune_he_cache ignores non-.dng names.
                try:
                    for fn in os.listdir(cache):
                        if fn.startswith(f".{key}.") and ".tmp" in fn:
                            try:
                                os.remove(os.path.join(cache, fn))
                            except OSError:
                                pass
                except OSError:
                    pass
            _prune_he_cache(cache, keep=out)
            _HE_INUSE.add(os.path.abspath(out))
            return out
    except LoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LoadError(f"Cannot decode HE/HE* NEF {os.path.basename(path)}: {exc}")


def load_image(path: str, max_side: int | None = None, raw_unpack_params=None,
               demosaic: str | None = None) -> ImageData:
    """Decode `path` to linear-light float32 RGB.

    max_side: if given, decode at reduced resolution (preview) for speed.
    demosaic: optional RAW demosaic choice key (see RAW_DEMOSAIC_CHOICES); ignored
              for non-RAW inputs.  Unknown keys fall back to the default (AHD).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in RAW_EXTS:
        return _load_raw(path, max_side, demosaic=demosaic)
    return _load_raster(path, max_side)


def _release_he_pin(path: str | None) -> None:
    if not path:
        return
    try:
        _HE_INUSE.discard(os.path.abspath(path))
    except Exception:
        pass


def _load_raw(path: str, max_side: int | None, demosaic: str | None = None,
              _he_retry: bool = False) -> ImageData:
    decode_path = path
    if os.path.splitext(path)[1].lower() in (".nef", ".nrw"):
        code = _nef_compression_code(path)
        if code in HE_NEF_COMPRESSION_CODES:
            decode_path = _ensure_ticoraw_dng(path)
    pinned_he = decode_path if decode_path != path else None
    try:
        import rawpy
    except ImportError as e:  # pragma: no cover
        _release_he_pin(pinned_he)
        raise LoadError(f"rawpy is not installed: {e}")
    try:
        with _rawpy_open(rawpy, decode_path) as raw:
            raw_w, raw_h = raw.sizes.width, raw.sizes.height
            flip = int(getattr(raw.sizes, "flip", 0) or 0)
            full_w, full_h = (raw_h, raw_w) if flip in (5, 6) else (raw_w, raw_h)
            half = bool(max_side and max(full_w, full_h) > max_side * 1.9)
            kwargs = dict(use_camera_wb=True, output_bps=16, no_auto_bright=True,
                          gamma=(1, 1), output_color=rawpy.ColorSpace.sRGB, half_size=half)

            def _safe_wb(vals) -> tuple[float, float, float, float]:
                out_wb: list[float] = []
                try:
                    seq = list(vals)[:3]
                except Exception:
                    seq = []
                for x in seq:
                    try:
                        f = float(x)
                    except (TypeError, ValueError, OverflowError):
                        f = 1.0
                    out_wb.append(f if math.isfinite(f) and f > 0.0 else 1.0)
                while len(out_wb) < 3:
                    out_wb.append(1.0)
                return (out_wb[0], out_wb[1], out_wb[2], 1.0)

            cam_wb = _safe_wb(getattr(raw, "camera_whitebalance", (1.0, 1.0, 1.0)))
            day_wb = _safe_wb(getattr(raw, "daylight_whitebalance", (1.0, 1.0, 1.0)))
            # LibRaw highlight reconstruction: recover clipped sensor channels from
            # unclipped neighbours instead of hard-clipping them (Reconstruct(3):
            # fast, low spread, favours neutral whites).  LibRaw preserves
            # headroom in this mode by scaling all channels by dmin/dmax of the
            # camera WB multipliers (see scale_colors() in LibRaw); restore the
            # clip-equivalent white point so non-clipped pixels are unchanged.
            hl_scale = 1.0
            hl_mode = None
            if all(v > 1e-4 for v in cam_wb[:3]) and max(cam_wb[:3]) > min(cam_wb[:3]):
                try:
                    hl_mode = rawpy.HighlightMode.Reconstruct(3)
                except Exception:
                    hl_mode = getattr(rawpy.HighlightMode, "ReconstructDefault", None)
            if hl_mode is not None:
                kwargs["highlight_mode"] = hl_mode
                hl_scale = max(cam_wb[:3]) / min(cam_wb[:3])
            demosaic_algo = resolve_demosaic(demosaic)
            if demosaic_algo is not None:
                # An explicitly chosen demosaic must actually be executed: LibRaw's
                # half_size path skips demosaicing (it is a fast preview downsample),
                # so full resolution is decoded and resized afterwards instead.
                half = False
                kwargs["half_size"] = False
                kwargs["demosaic_algorithm"] = demosaic_algo
            try:
                arr = raw.postprocess(**kwargs)
            except Exception:
                if "highlight_mode" in kwargs:
                    # Some exotic sensors/formats do not support reconstruction; fall back to clip.
                    kwargs.pop("highlight_mode", None)
                    hl_scale = 1.0
                    arr = raw.postprocess(**kwargs)
                else:
                    raise
            # Ensure full_size orientation matches postprocessed array aspect
            if (arr.shape[0] > arr.shape[1]) != (full_h > full_w):
                full_w, full_h = full_h, full_w
            iso = getattr(raw, "other", None)
    except Exception as e:
        _release_he_pin(pinned_he)
        if pinned_he and not _he_retry:
            # A cached DNG from an older/corrupt ticoraw build may be rejected by
            # rawpy; discard it and re-transcode once instead of staying stuck.
            try:
                os.remove(decode_path)
            except OSError:
                pass
            return _load_raw(path, max_side, demosaic, _he_retry=True)
        raise LoadError(f"Cannot decode RAW {os.path.basename(path)}: {e}")
    _release_he_pin(pinned_he)
    # rawpy with gamma=(1,1) returns linear light already (no tone curve),
    # so the values only need normalising, not an sRGB decode.
    rgb = arr.astype(np.float32)
    del arr
    rgb /= np.float32(65535.0)
    if hl_scale != 1.0:
        rgb *= np.float32(hl_scale)
    out = ImageData(rgb=rgb, is_raw=True, camera_wb=cam_wb, daylight_wb=day_wb,
                    source_size=(rgb.shape[1], rgb.shape[0]), full_size=(full_w, full_h),
                    scaled=half)
    if max_side and max(rgb.shape[:2]) > max_side:
        import cv2
        h, w = rgb.shape[:2]
        s = max_side / max(h, w)
        rgb = cv2.resize(rgb, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                         interpolation=cv2.INTER_AREA)
        out.rgb = rgb
        out.source_size = (rgb.shape[1], rgb.shape[0])
        out.scaled = True
    out.meta = read_metadata(path, full_w, full_h)
    # rawpy metadata enrichment
    for k, v in (iso or {}).items() if isinstance(iso, dict) else []:
        if isinstance(k, str):
            out.meta.setdefault(k.lower(), v)
    return out


def _identify_icc_space(icc_bytes: bytes | None) -> tuple[str | None, str]:
    """Return (known_space_key_or_None, profile_description) for an embedded ICC blob."""
    if not icc_bytes:
        return None, ""
    try:
        import io
        from PIL import ImageCms
        prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        desc = (ImageCms.getProfileDescription(prof) or "").strip()
    except Exception:
        return None, ""
    low = desc.lower()
    if "srgb" in low or "iec61966" in low:
        return "srgb", desc
    if "adobe rgb" in low or "adobergb" in low:
        return "adobe_rgb", desc
    if "display p3" in low or "dci-p3" in low or "apple p3" in low or "p3" in low:
        return "display_p3", desc
    if "prophoto" in low or "romm" in low:
        return "prophoto_rgb", desc
    return "custom", desc


def _convert_pil_icc_to_srgb(im, icc_bytes: bytes | None):
    """Convert a Pillow RGB image from its embedded ICC profile into sRGB via LittleCMS."""
    space, desc = _identify_icc_space(icc_bytes)
    if not icc_bytes or space in (None, "srgb"):
        return im, desc
    try:
        import io
        from PIL import ImageCms
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        dst = ImageCms.createProfile("sRGB")
        converted = ImageCms.profileToProfile(
            im, src, dst,
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            outputMode="RGB",
        )
        return (converted if converted is not None else im), desc
    except Exception:
        return im, desc


def _u16_to_srgb_linear_with_icc(arr_u16: np.ndarray, icc_bytes: bytes | None) -> tuple[np.ndarray, str]:
    """Convert 16-bit RGB array with optional embedded ICC profile to linear sRGB float32."""
    space, desc = _identify_icc_space(icc_bytes)
    if space in ("adobe_rgb", "display_p3", "prophoto_rgb"):
        from . import icc as icc_mod
        return icc_mod.to_srgb_linear(arr_u16.astype(np.float32) / 65535.0, space), desc
    if space == "custom" and icc_bytes:
        try:
            from PIL import Image
            # Fallback via 8-bit LCMS only for exotic LUT ICC profiles
            im8 = Image.fromarray((arr_u16 >> 8).astype(np.uint8), "RGB")
            im_srgb, desc = _convert_pil_icc_to_srgb(im8, icc_bytes)
            return _srgb_to_linear(np.asarray(im_srgb, dtype=np.float32) / 255.0), desc
        except Exception:
            pass
    return srgb_to_linear_u16(np.ascontiguousarray(arr_u16)), desc


def _load_raster(path: str, max_side: int | None) -> ImageData:
    ext = os.path.splitext(path)[1].lower()
    rgb = None
    full_w, full_h = 0, 0
    input_icc_desc = ""
    # Preserve 16-bit precision for TIFF and 16-bit PNG inputs (Pillow truncates 16-bit RGB to 8-bit)
    if ext in (".tif", ".tiff"):
        try:
            import tifffile
            with tifffile.TiffFile(path) as tf:
                pg = tf.pages[0]
                orient_tag = pg.tags.get("Orientation")
                orient = int(orient_tag.value) if orient_tag is not None else 1
                icc_tag = pg.tags.get("InterColorProfile") or pg.tags.get(34675)
                icc_bytes = bytes(icc_tag.value) if icc_tag is not None else None
                arr = pg.asarray()
            if arr.dtype == np.uint16:
                planar = getattr(pg, "planarconfig", None)
                planar = getattr(planar, "value", planar)
                if planar == 2 and arr.ndim == 3 and arr.shape[0] in (2, 3, 4):
                    arr = np.moveaxis(arr, 0, -1)
                elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] > 4:
                    arr = np.moveaxis(arr[:3], 0, -1)
                if arr.ndim == 2:
                    arr = np.repeat(arr[..., None], 3, axis=2)
                elif arr.ndim == 3 and arr.shape[2] == 2:
                    # 16-bit grayscale + alpha: use luminance, drop alpha.
                    arr = np.repeat(arr[..., :1], 3, axis=2)
                elif arr.ndim == 3 and arr.shape[2] >= 3:
                    arr = arr[..., :3]
                if arr.ndim == 3 and arr.shape[2] == 3:
                    arr = _apply_exif_orient_arr(arr, orient)
                    full_h, full_w = arr.shape[:2]
                    rgb, input_icc_desc = _u16_to_srgb_linear_with_icc(arr, icc_bytes)
        except Exception as e:
            _LOG.debug("16-bit TIFF fast decode fallback for %s: %s", path, e)
            rgb = None
    elif ext == ".png":
        try:
            import cv2
            # Use np.fromfile + imdecode so Unicode paths work reliably on Windows
            raw_bytes = np.fromfile(path, dtype=np.uint8)
            arr = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
            if arr is not None and arr.dtype == np.uint16:
                icc_bytes = None
                try:
                    from PIL import Image
                    with Image.open(path) as pim:
                        icc_bytes = pim.info.get("icc_profile")
                except Exception as e:
                    _LOG.debug("PNG ICC probe skipped for %s: %s", path, e)
                if arr.ndim == 2:
                    arr = np.repeat(arr[..., None], 3, axis=2)
                elif arr.ndim == 3 and arr.shape[2] == 2:
                    arr = np.repeat(arr[..., :1], 3, axis=2)
                elif arr.ndim == 3 and arr.shape[2] >= 3:
                    arr = arr[..., 2::-1]  # BGR(A) -> RGB
                orient = int(_png_exif(path).get("_ifd0", {}).get(274) or 1)
                arr = _apply_exif_orient_arr(arr, orient)
                full_h, full_w = arr.shape[:2]
                rgb, input_icc_desc = _u16_to_srgb_linear_with_icc(arr, icc_bytes)
        except Exception as e:
            _LOG.debug("16-bit PNG fast decode fallback for %s: %s", path, e)
            rgb = None

    if rgb is None:
        if ext in HEIF_EXTS:
            _ensure_heif_registered()
        from PIL import Image, ImageOps
        Image.MAX_IMAGE_PIXELS = None
        try:
            with Image.open(path) as im:
                icc_bytes = im.info.get("icc_profile")
                # Capture true full pixel dimensions BEFORE im.draft() mutates im.size!
                raw_w, raw_h = im.size
                orient = 1
                try:
                    ex = im.getexif()
                    if ex:
                        orient = int(ex.get(274, 1) or 1)
                except Exception:
                    orient = 1
                full_w, full_h = (raw_h, raw_w) if orient in (5, 6, 7, 8) else (raw_w, raw_h)
                # JPEG draft: target only the long edge so Pillow chooses the
                # reduced DCT scale (targeting (2*max_side, 2*max_side) refused
                # 1/2-size 3000x2000 for a 1600 px preview and decoded all 24 MP).
                if max_side and max(im.size) > max_side and ext not in HEIF_EXTS:
                    target = (max_side, 1) if raw_w >= raw_h else (1, max_side)
                    try:
                        im.draft("RGB", target)
                    except Exception:
                        pass
                im = ImageOps.exif_transpose(im)
                mode = im.mode
                if mode in ("I;16", "I;16B", "I;16L"):
                    arr16 = np.asarray(im, dtype=np.float32)
                    rgb = np.repeat((arr16 / 65535.0)[..., None], 3, axis=2)
                    rgb = _srgb_to_linear(rgb)
                elif mode == "I":
                    arr16 = np.asarray(im, dtype=np.float32)
                    mx = 65535.0 if arr16.max() > 255 else 255.0
                    rgb = np.repeat((arr16 / mx)[..., None], 3, axis=2)
                    rgb = _srgb_to_linear(rgb)
                elif mode == "F":
                    arr_f = np.asarray(im, dtype=np.float32)
                    arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=4.0, neginf=0.0)
                    rgb = np.repeat(arr_f[..., None], 3, axis=2)
                else:
                    # Downsample 8-bit previews before ICC/EOTF so 24 MP JPEGs
                    # don't pay a full-frame float32 sRGB-to-linear conversion.
                    if max_side and max(im.size) > max_side:
                        im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
                    im = im.convert("RGB")
                    if icc_bytes:
                        im, input_icc_desc = _convert_pil_icc_to_srgb(im, icc_bytes)
                    rgb = _srgb_to_linear(np.asarray(im, dtype=np.float32) / 255.0)
        except Exception as e:
            raise LoadError(f"Cannot decode {os.path.basename(path)}: {e}")

    if max_side and max(rgb.shape[:2]) > max_side:
        import cv2
        h, w = rgb.shape[:2]
        s = max_side / max(h, w)
        rgb = cv2.resize(rgb, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                         interpolation=cv2.INTER_AREA)
    out = ImageData(rgb=np.ascontiguousarray(rgb, dtype=np.float32), is_raw=False,
                    source_size=(rgb.shape[1], rgb.shape[0]), full_size=(full_w, full_h),
                    scaled=bool(max_side and max(full_w, full_h) > max_side))
    out.meta = read_metadata(path, full_w, full_h)
    if input_icc_desc:
        out.meta["input_icc"] = input_icc_desc
    return out
