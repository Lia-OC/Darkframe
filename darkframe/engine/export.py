"""Rendering to files: JPEG / TIFF / PNG export and 'Save a Copy'.

Exports can be colour-converted to sRGB / Adobe RGB (1998) / Display P3 with an
embedded ICC profile, carry a rebuilt EXIF block (camera, lens, exposure,
dimensions) taken from the source file, and are written with the chosen
resolution / bit depth.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import threading
import zlib
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from ..model import adjustments as A
from ..model import sidecar as SC
from . import exifcopy, icc, ops, pipeline
from .rawio import LoadError, RAW_DEMOSAIC_CHOICES, load_image, read_metadata

EXPORT_FORMATS = {
    "jpeg": {"label": "JPEG", "ext": ".jpg", "depth": [8], "lossy": True},
    "tiff": {"label": "TIFF", "ext": ".tif", "depth": [8, 16], "lossy": False},
    "png": {"label": "PNG", "ext": ".png", "depth": [8, 16], "lossy": False},
    "webp": {"label": "WebP", "ext": ".webp", "depth": [8], "lossy": True},
}

OUTPUT_SHARPEN_MODES = [
    ("none", "None"),
    ("screen", "For Screen (Web)"),
    ("print", "For Print"),
]

SUBFOLDER_MODES = [
    ("none", "No subfolder"),
    ("ymd_slash", "Date (YYYY/MM/DD)"),
    ("ymd_dash", "Date (YYYY-MM-DD)"),
    ("ym_slash", "Month (YYYY/MM)"),
]

CONFLICT_POLICIES = [
    ("rename", "Auto-rename (append _1, _2)"),
    ("overwrite", "Overwrite existing"),
    ("skip", "Skip existing"),
]


class ExportError(Exception):
    pass


_MAX_EXPORT_PIXELS = 120_000_000   # hard ceiling for resize output (~1.4 GB float32)
_MAX_EXPORT_SIDE = 20_000


def _sanitize_resize(resize: dict | None) -> dict | None:
    """Validate a resize spec so malformed/stale presets cannot crash or OOM export."""
    if not isinstance(resize, dict):
        return None
    mode = resize.get("mode", "none")
    if mode in ("long_edge", "short_edge"):
        try:
            v = int(resize.get("value"))
        except (TypeError, ValueError, OverflowError):
            return None
        if v <= 0:
            return None
        return {"mode": mode, "value": max(16, min(_MAX_EXPORT_SIDE, v))}
    if mode == "percent":
        try:
            pct = float(resize.get("percent"))
        except (TypeError, ValueError, OverflowError):
            return None
        if not (pct > 0):
            return None
        return {"mode": "percent", "percent": max(1.0, min(400.0, pct))}
    if mode == "pixels":
        try:
            w = int(resize.get("w")); h = int(resize.get("h"))
        except (TypeError, ValueError, OverflowError):
            return None
        if w <= 0 or h <= 0:
            return None
        return {"mode": "pixels", "w": max(1, min(_MAX_EXPORT_SIDE, w)),
                "h": max(1, min(_MAX_EXPORT_SIDE, h)),
                "keep_aspect": bool(resize.get("keep_aspect", False))}
    return None


def _apply_resize(rgb: np.ndarray, resize: dict | None) -> np.ndarray:
    """resize = {"mode": "none"|"long_edge"|"short_edge"|"percent"|"pixels", ...}"""
    resize = _sanitize_resize(resize)
    if not resize:
        return rgb
    mode = resize.get("mode", "none")
    h, w = rgb.shape[:2]
    tw, th = w, h
    if mode == "long_edge":
        v = int(resize["value"])
        s = v / max(w, h)
        tw, th = max(1, round(w * s)), max(1, round(h * s))
    elif mode == "short_edge":
        v = int(resize["value"])
        s = v / min(w, h)
        tw, th = max(1, round(w * s)), max(1, round(h * s))
    elif mode == "percent":
        s = float(resize["percent"]) / 100.0
        tw, th = max(1, round(w * s)), max(1, round(h * s))
    elif mode == "pixels":
        rw, rh = int(resize["w"]), int(resize["h"])
        if resize.get("keep_aspect", False):
            s = min(rw / w, rh / h)
            tw, th = max(1, round(w * s)), max(1, round(h * s))
        else:
            tw, th = rw, rh
    if (tw, th) == (w, h):
        return rgb
    if int(tw) * int(th) > _MAX_EXPORT_PIXELS:
        raise ExportError(
            f"Requested export size {int(tw)}×{int(th)} exceeds the "
            f"{_MAX_EXPORT_PIXELS // 1_000_000} MP safety limit."
        )
    interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_CUBIC
    return cv2.resize(rgb, (int(tw), int(th)), interpolation=interp)


def _apply_output_sharpen(rgb: np.ndarray, mode: str) -> np.ndarray:
    if mode == "screen":
        return ops.luma_usm(rgb, 0.38, 0.65, 2.0)
    if mode == "print":
        return ops.luma_usm(rgb, 0.68, 1.15, 2.0)
    return rgb


def render_full(image_path: str, adj: dict, resize: dict | None = None,
                dust_ref_path: str | None = None,
                output_sharpen: str = "none",
                demosaic: str = "default") -> np.ndarray:
    """Decode + develop an image at export resolution; returns float32 display RGB.

    demosaic selects the LibRaw RAW demosaic algorithm (see RAW_DEMOSAIC_CHOICES);
    DCB trades ~2.5x decode time for cleaner fine detail / less false colour.
    Ignored for non-RAW inputs.
    """
    max_side = None
    norm_adj = A.normalize(adj)
    resize = _sanitize_resize(resize)
    if resize and resize.get("mode") in ("long_edge", "pixels"):
        if resize["mode"] == "long_edge":
            L = int(resize["value"])
        else:
            L = max(int(resize["w"]), int(resize["h"]))
        # Decode large enough that even narrow/tall crops or straighten/keystone zoom
        # never under-decode and upscale to reach the target output long edge.
        en_geom = bool(norm_adj.get("enabled", {}).get("geometry", True))
        geom = norm_adj["geometry"] if en_geom else {}
        crop = geom.get("crop")
        frac = min(float(crop[2]), float(crop[3])) if crop else 1.0
        warp_active = (
            (abs(float(geom.get("straighten", 0.0))) > 1e-4
             or abs(float(geom.get("perspective_h", 0.0))) > 1e-4
             or abs(float(geom.get("perspective_v", 0.0))) > 1e-4)
            and not bool(geom.get("include_no_data", False))
        )
        warp_boost = 1.35 if warp_active else 1.0
        max_side = max(256, int(round((L * warp_boost) / max(0.05, frac))))
    img = load_image(image_path, max_side=max_side, demosaic=demosaic)
    dust = None
    if dust_ref_path:
        try:
            ref = load_image(dust_ref_path, max_side=max(img.source_size))
            dust = pipeline.develop(ref, A.default_adjustments())
            if dust.shape[:2] != img.rgb.shape[:2]:
                dust = cv2.resize(dust, (img.rgb.shape[1], img.rgb.shape[0]))
        except LoadError:
            dust = None
    out = pipeline.develop(img, adj, dust_ref=dust)
    out = _apply_resize(out, resize)
    if output_sharpen and output_sharpen != "none":
        out = _apply_output_sharpen(out, output_sharpen)
    return out


def _png_add_chunks(path: str, icc_bytes: bytes | None = None,
                    exif_bytes: bytes | None = None,
                    xmp_bytes: bytes | None = None,
                    dpi: int | None = None) -> None:
    """Insert iCCP / eXIf / iTXt(XMP) / pHYs chunks right after IHDR of a PNG file."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 33:
        return
    ln, typ = struct.unpack(">I4s", data[8:16])
    if typ != b"IHDR":
        return
    pos = 8 + 12 + ln
    out = bytearray(data[:pos])

    def chunk(t: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + t + payload + struct.pack(">I", zlib.crc32(t + payload) & 0xFFFFFFFF)

    if icc_bytes:
        out += chunk(b"iCCP", b"Darkframe\x00\x00" + zlib.compress(icc_bytes, 9))
    if dpi and dpi > 0:
        ppm = int(round(dpi / 0.0254))
        out += chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
    if exif_bytes:
        out += chunk(b"eXIf", exif_bytes)
    if xmp_bytes:
        # PNG iTXt: keyword\0 compression_flag(0) compression_method(0) lang\0 translated\0 text
        out += chunk(b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + xmp_bytes)
    out += data[pos:]
    with open(path, "wb") as fh:
        fh.write(bytes(out))


def _jpeg_insert_xmp(path: str, xmp_bytes: bytes) -> None:
    """Insert an APP1 XMP segment after APP0(JFIF) and APP1(Exif) for spec compliance."""
    if not xmp_bytes:
        return
    header = b"http://ns.adobe.com/xap/1.0/\x00"
    payload = header + xmp_bytes
    if len(payload) + 2 > 65535:
        raise ExportError(
            "XMP/IPTC metadata is too large for a JPEG APP1 segment; "
            "use PNG or TIFF, or shorten the metadata"
        )
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:2] != b"\xff\xd8":
        return
    # Walk past leading APP0 (JFIF) and APP1 (Exif) segments so JFIF/EXIF stay first
    insert_pos = 2
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF:
        mk = data[pos + 1]
        if mk in (0xD8, 0x01) or 0xD0 <= mk <= 0xD7:
            pos += 2
            continue
        if mk == 0xDA:
            break
        ln = struct.unpack_from(">H", data, pos + 2)[0]
        if mk == 0xE0 or (mk == 0xE1 and data[pos + 4:pos + 10] == b"Exif\x00\x00"):
            pos += 2 + ln
            insert_pos = pos
        else:
            break
    seg = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    with open(path, "wb") as fh:
        fh.write(data[:insert_pos] + seg + data[insert_pos:])


_DEST_LOCK = threading.Lock()
_IN_FLIGHT_DESTS: set[str] = set()


def _norm_dest(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def resolve_conflict(dest_path: str, policy: str = "overwrite",
                     reserved: set[str] | None = None) -> str | None:
    """Resolve an existing destination file according to policy ('overwrite'|'rename'|'skip').

    Checks both on-disk existence and optional `reserved` normalized paths so
    parallel batch exports never collide on the same output filename.
    Returns the path to write, or None when skipping.
    """
    res = reserved or set()
    exists = os.path.exists(dest_path) or (_norm_dest(dest_path) in res)
    if not exists or policy == "overwrite":
        return dest_path
    if policy == "skip":
        return None
    base, ext = os.path.splitext(dest_path)
    n = 1
    while True:
        cand = f"{base}_{n}{ext}"
        if not os.path.exists(cand) and _norm_dest(cand) not in res:
            return cand
        n += 1


def _acquire_dest(dest_path: str, policy: str) -> tuple[str | None, str | None]:
    """Thread-safely resolve and reserve an output path until writing completes."""
    with _DEST_LOCK:
        resolved = resolve_conflict(dest_path, policy, reserved=_IN_FLIGHT_DESTS)
        if resolved is None:
            return None, None
        key = _norm_dest(resolved)
        # Even for overwrite policy, if another worker is mid-write on the same path,
        # disambiguate instead of racing on the same open file handle.
        if key in _IN_FLIGHT_DESTS:
            resolved = resolve_conflict(dest_path, "rename", reserved=_IN_FLIGHT_DESTS)
            if resolved is None:
                return None, None
            key = _norm_dest(resolved)
        _IN_FLIGHT_DESTS.add(key)
        return resolved, key


def _release_dest(key: str | None) -> None:
    if key is None:
        return
    with _DEST_LOCK:
        _IN_FLIGHT_DESTS.discard(key)


def export_image(image_path: str, dest_path: str, adj: dict | None = None, fmt: str | None = None,
                 quality: int = 92, bit_depth: int = 8, resize: dict | None = None,
                 apply_adjustments: bool = True, dust_ref_path: str | None = None,
                 color_space: str = "srgb", embed_icc: bool = True,
                 copy_exif: bool = True, copy_gps: bool = True, copy_iptc: bool = True,
                 output_sharpen: str = "none", dpi: int = 300,
                 jpeg_subsampling: int = 1, tiff_compression: str = "lzw",
                 conflict: str = "overwrite", demosaic: str = "default") -> str | None:
    """Render and write `dest_path`.  Returns the written path, or None if skipped by conflict policy.

    color_space: "srgb" | "adobe_rgb" | "display_p3" | "prophoto_rgb"
    embed_icc:   embed the matching ICC profile in the exported file
    copy_exif:   rebuild and embed an EXIF block from the source metadata
    copy_gps:    include GPS tags in EXIF/XMP (when copy_exif/copy_iptc enabled)
    copy_iptc:   embed XMP/IPTC metadata (title, keywords, creator, copyright, rating/label)
    """
    fmt_raw = fmt
    fmt = (fmt or os.path.splitext(dest_path)[1].lstrip(".") or "jpeg").lower()
    fmt = {"jpg": "jpeg", "jpeg": "jpeg", "tif": "tiff", "tiff": "tiff",
           "png": "png", "webp": "webp"}.get(fmt)
    if fmt not in EXPORT_FORMATS:
        raise ExportError(f"Unsupported export format: {fmt_raw}")
    if color_space not in icc.COLOR_SPACES:
        raise ExportError(f"Unsupported colour space: {color_space}")
    # Clamp/sanitise export parameters so hand-edited presets or stale settings
    # can never produce unreadable files or encoder errors.
    try:
        quality = max(1, min(100, int(quality)))
    except (TypeError, ValueError, OverflowError):
        quality = 92
    try:
        dpi = max(72, min(1200, int(dpi)))
    except (TypeError, ValueError, OverflowError):
        dpi = 300
    try:
        bit_depth = 16 if int(bit_depth or 8) >= 16 else 8
    except (TypeError, ValueError, OverflowError):
        bit_depth = 8
    resize = _sanitize_resize(resize)
    if jpeg_subsampling not in (0, 1, 2):
        jpeg_subsampling = 1
    if conflict not in ("rename", "overwrite", "skip"):
        conflict = "rename"
    # Accept the current UI choices (RAW_DEMOSAIC_CHOICES / OUTPUT_SHARPEN_MODES)
    # plus legacy aliases from older presets; reject anything unknown.
    if demosaic == "lin":
        demosaic = "linear"
    if demosaic not in {key for key, _label in RAW_DEMOSAIC_CHOICES}:
        demosaic = "default"
    _sharpen_alias = {"low": "screen", "standard": "screen", "high": "print"}
    output_sharpen = _sharpen_alias.get(output_sharpen, output_sharpen)
    if output_sharpen not in {key for key, _label in OUTPUT_SHARPEN_MODES}:
        output_sharpen = "none"
    src_norm = _norm_dest(image_path)
    if _norm_dest(dest_path) == src_norm:
        raise ExportError("Refusing to overwrite the source image; choose another filename.")
    # Reconcile the destination suffix with the explicit format so PNG bytes are
    # never written into a .jpg name (or an extension-less file).  The UI's
    # dest_for() always produces a matching suffix; this protects API callers.
    allowed_ext = {
        "jpeg": {".jpg", ".jpeg"}, "tiff": {".tif", ".tiff"},
        "png": {".png"}, "webp": {".webp"},
    }[fmt]
    _stem, _ext = os.path.splitext(dest_path)
    if not _ext:
        dest_path = dest_path + EXPORT_FORMATS[fmt]["ext"]
    elif _ext.lower() not in allowed_ext:
        raise ExportError(
            f"Destination extension {_ext!r} does not match format {fmt!r}; "
            f"use {EXPORT_FORMATS[fmt]['ext']!r} or omit the extension."
        )
    resolved, dest_key = _acquire_dest(dest_path, conflict)
    if resolved is None:
        return None
    dest_path = resolved
    if _norm_dest(dest_path) == src_norm:
        _release_dest(dest_key)
        raise ExportError("Refusing to overwrite the source image; choose another filename.")
    # Write to a sibling temp file and atomically replace on success, so a
    # failed/aborted encode never truncates or corrupts an existing destination.
    dest_dir = os.path.dirname(os.path.abspath(dest_path)) or "."
    tmp_path = os.path.join(
        dest_dir,
        f".{os.path.basename(dest_path)}.{os.getpid()}.{threading.get_ident()}.tmp",
    )
    try:
        os.makedirs(dest_dir, exist_ok=True)
        _export_image_reserved(
            image_path, tmp_path, adj=adj, fmt=fmt, quality=quality, bit_depth=bit_depth,
            resize=resize, apply_adjustments=apply_adjustments, dust_ref_path=dust_ref_path,
            color_space=color_space, embed_icc=embed_icc, copy_exif=copy_exif,
            copy_gps=copy_gps, copy_iptc=copy_iptc, output_sharpen=output_sharpen,
            dpi=dpi, jpeg_subsampling=jpeg_subsampling, tiff_compression=tiff_compression,
            demosaic=demosaic,
        )
        os.replace(tmp_path, dest_path)
        return dest_path
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    finally:
        _release_dest(dest_key)


def _export_image_reserved(
    image_path: str, dest_path: str, *, adj: dict | None, fmt: str,
    quality: int, bit_depth: int, resize: dict | None, apply_adjustments: bool,
    dust_ref_path: str | None, color_space: str, embed_icc: bool, copy_exif: bool,
    copy_gps: bool, copy_iptc: bool, output_sharpen: str, dpi: int,
    jpeg_subsampling: int, tiff_compression: str, demosaic: str = "default",
) -> str:
    adj = A.normalize(adj) if apply_adjustments else A.default_adjustments()
    try:
        out = render_full(image_path, adj, resize=resize, dust_ref_path=dust_ref_path,
                          output_sharpen=output_sharpen, demosaic=demosaic)
    except LoadError as e:
        raise ExportError(str(e))
    if color_space != "srgb":
        out = icc.convert(out, color_space)
    prof = icc.profile_bytes(color_space) if embed_icc else None

    h, w = out.shape[:2]
    meta: dict | None = None
    exif_b: bytes | None = None
    xmp_b: bytes | None = None
    side = SC.read_sidecar(image_path) if (copy_iptc or copy_exif) else None
    iptc_data = (side or {}).get("iptc") if copy_iptc else None
    gps_side = (side or {}).get("gps") if copy_gps else None

    if not copy_exif and copy_gps and copy_iptc:
        try:
            meta = read_metadata(image_path, w, h)
        except Exception:  # noqa: BLE001
            meta = None

    if copy_exif:
        try:
            meta = read_metadata(image_path, w, h)
            if gps_side and gps_side.get("lat") is not None and gps_side.get("lon") is not None:
                meta["gps_lat"] = gps_side["lat"]
                meta["gps_lon"] = gps_side["lon"]
                if gps_side.get("alt") is not None:
                    meta["gps_alt"] = gps_side["alt"]
            exif_b = exifcopy.build_exif(meta, w, h, color_space, copy_gps=copy_gps,
                                         dpi=dpi, iptc=iptc_data)
        except Exception:  # noqa: BLE001 - metadata must never fail an export
            meta, exif_b = None, None

    if copy_iptc:
        try:
            gps_for_xmp = gps_side if copy_gps else None
            if gps_for_xmp is None and copy_gps and meta and meta.get("gps_lat") is not None:
                gps_for_xmp = {"lat": meta["gps_lat"], "lon": meta["gps_lon"], "alt": meta.get("gps_alt")}
            xmp_b = exifcopy.build_xmp_packet(
                iptc=iptc_data,
                rating=(side or {}).get("rating"),
                label=(side or {}).get("label"),
                gps=gps_for_xmp,
            )
        except Exception:  # noqa: BLE001
            xmp_b = None

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)) or ".", exist_ok=True)
    dpi_val = max(1, int(dpi or 300))
    qual = max(1, min(100, int(quality)))

    if fmt == "jpeg":
        u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
        kw: dict = {"dpi": (dpi_val, dpi_val)}
        if prof:
            kw["icc_profile"] = prof
        if exif_b:
            kw["exif"] = b"Exif\x00\x00" + exif_b  # Pillow wants the APP1 prefix for JPEG
        sub = int(jpeg_subsampling) if int(jpeg_subsampling) in (0, 1, 2) else 1
        Image.fromarray(u8, "RGB").save(dest_path, "JPEG", quality=qual, subsampling=sub,
                                        optimize=True, progressive=True, **kw)
        if xmp_b:
            _jpeg_insert_xmp(dest_path, xmp_b)
    elif fmt == "webp":
        u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
        kw = {"quality": qual, "method": 4}
        if prof:
            kw["icc_profile"] = prof
        if exif_b:
            kw["exif"] = exif_b
        if xmp_b:
            kw["xmp"] = xmp_b
        Image.fromarray(u8, "RGB").save(dest_path, "WEBP", **kw)
    elif fmt == "png":
        if int(bit_depth) == 16:
            u16 = np.clip(out * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(u16, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not ok:
                raise ExportError("Failed to encode 16-bit PNG")
            with open(dest_path, "wb") as fh:
                fh.write(buf.tobytes())
            if prof or exif_b or xmp_b or dpi_val:
                _png_add_chunks(dest_path, prof, exif_b, xmp_b, dpi=dpi_val)
        else:
            u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
            kw = {"compress_level": 3, "dpi": (dpi_val, dpi_val)}
            if prof:
                kw["icc_profile"] = prof
            if exif_b:
                kw["exif"] = exif_b
            Image.fromarray(u8, "RGB").save(dest_path, "PNG", **kw)
            if xmp_b:
                _png_add_chunks(dest_path, xmp_bytes=xmp_b)
    elif fmt == "tiff":
        if int(bit_depth) == 16:
            arr = np.clip(out * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
        else:
            arr = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
        has_meta = bool(exif_b and meta is not None)
        comp = tiff_compression if tiff_compression in ("lzw", "zlib", "deflate") else None
        extra = exifcopy.tiff_extratags(meta, w, h, color_space, copy_gps=copy_gps,
                                        dpi=dpi_val, iptc=iptc_data, xmp_bytes=xmp_b,
                                        include_exif=False) if has_meta else (
            [(700, "B", len(xmp_b), xmp_b, True)] if xmp_b else None)
        tifffile.imwrite(
            dest_path, arr, photometric="rgb", compression=comp, metadata=None,
            iccprofile=prof,
            resolution=(dpi_val, dpi_val),
            resolutionunit="INCH",
            software=exifcopy.software_string() if has_meta else None,
            datetime=(exifcopy.exif_datetime(meta) if has_meta else None),
            extratags=extra,
        )
        if has_meta:
            try:
                exifcopy.tiff_patch_exif_ifd(dest_path, meta, w, h, color_space, dpi=dpi_val)
            except Exception:  # noqa: BLE001
                pass
            if copy_gps:
                try:
                    exifcopy.tiff_patch_gps_ifd(dest_path, meta)
                except Exception:  # noqa: BLE001
                    pass
    return dest_path


def default_export_name(image_path: str, fmt: str = "jpeg") -> str:
    base = os.path.splitext(os.path.basename(image_path))[0]
    return f"{base}_edited{EXPORT_FORMATS.get(fmt, EXPORT_FORMATS['jpeg'])['ext']}"


def _image_date_parts(image_path: str, meta: dict | None = None) -> tuple[str, str, str]:
    m = meta if meta is not None else read_metadata(image_path)
    if not isinstance(m, dict):
        m = {}
    dt = str(m.get("datetime") or "")
    mm = re.match(r"^(\d{4}):(\d{2}):(\d{2})", dt)
    if mm:
        return mm.group(1), mm.group(2), mm.group(3)
    if m.get("mtime"):
        import datetime as _dt
        try:
            mt = float(m["mtime"])
            if math.isfinite(mt):
                d = _dt.datetime.fromtimestamp(mt)
                return d.strftime("%Y"), d.strftime("%m"), d.strftime("%d")
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    return "0000", "00", "00"


def subfolder_for(image_path: str, mode: str = "none") -> str:
    """Return relative subfolder path for a date hierarchy mode, or ''."""
    if not mode or mode == "none":
        return ""
    y, mo, d = _image_date_parts(image_path)
    if mode == "ymd_slash":
        return os.path.join(y, mo, d)
    if mode == "ymd_dash":
        return f"{y}-{mo}-{d}"
    if mode == "ym_slash":
        return os.path.join(y, mo)
    return ""


def render_filename_template(template: str, image_path: str, index: int = 0) -> str:
    """Expand export filename template tokens (without extension).

    Tokens: ``{name}``, ``{date}`` (YYYYMMDD), ``{year}``, ``{month}``, ``{day}``,
    ``{camera}``, ``{lens}``, ``{iso}``, ``{rating}``, ``{seq}`` / ``{seq:N}``.
    Unknown tokens are dropped and path separators are replaced by ``_``.
    """
    template = template if isinstance(template, str) else ""
    base = os.path.splitext(os.path.basename(image_path))[0]
    m = {}
    try:
        m = read_metadata(image_path)
    except Exception:  # noqa: BLE001
        pass
    y, mo, d = _image_date_parts(image_path, m)
    date = f"{y}{mo}{d}"
    side = None
    if "{rating}" in (template or ""):
        side = SC.read_sidecar(image_path)

    def repl(mo_re: re.Match) -> str:
        key, arg = mo_re.group(1), mo_re.group(2)
        if key == "name":
            return base
        if key == "date":
            return date
        if key == "year":
            return y
        if key == "month":
            return mo
        if key == "day":
            return d
        if key == "camera":
            return str(m.get("model") or m.get("camera") or "").strip().replace(" ", "_")
        if key == "lens":
            return str(m.get("lens") or "").strip().replace(" ", "_")
        if key == "iso":
            return f"ISO{m['iso']}" if m.get("iso") else ""
        if key == "rating":
            return str((side or {}).get("rating") or 0)
        if key == "seq":
            n = index + 1
            # Bound the requested zero-pad width: '{seq:999999999}' used to build
            # a ~1 GB string and freeze the export dialog on every keystroke.
            width = 0
            if arg:
                try:
                    width = max(0, min(int(arg), 12))
                except ValueError:
                    width = 0
            return f"{n:0{width}d}" if width > 0 else str(n)
        return ""

    out = re.sub(r"\{(name|date|year|month|day|camera|lens|iso|rating|seq)(?::(\d+))?\}", repl, template or "")
    out = re.sub(r"\{[^{}]*\}", "", out)
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", out).strip().rstrip(" .") or base


# ---------------------------------------------------------------------------
# Export presets
# ---------------------------------------------------------------------------

def export_presets_dir() -> Path:
    from ..app_paths import app_data_root
    p = Path(app_data_root()) / "ExportPresets"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def list_export_presets() -> list[dict]:
    out = []
    try:
        d = export_presets_dir()
        files = sorted(d.glob("*.json"))
    except OSError:
        return []
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                continue
            st = d.get("settings")
            if not isinstance(st, dict):
                st = {}
            nm = d.get("name")
            if not isinstance(nm, str) or not nm.strip():
                nm = f.stem
            out.append({"name": nm.strip(), "path": str(f), "settings": st})
        except Exception:
            continue
    return out


def save_export_preset(name: str, settings: dict) -> Path:
    import threading
    name = str(name or "Export Preset").strip()[:160] or "Export Preset"
    if not isinstance(settings, dict):
        settings = {}
    safe = "".join(c if c.isalnum() or c in " -_()" else "_" for c in name).strip()[:100] or "Export Preset"
    f = export_presets_dir() / f"{safe}.json"
    if f.exists():
        try:
            existing = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and str(existing.get("name", "")).strip() != name:
                raise FileExistsError(
                    f"A different export preset already uses the filename '{f.name}'; choose another name."
                )
        except FileExistsError:
            raise
        except Exception:
            pass
    clean = {k: v for k, v in settings.items() if k != "dest_dir"}
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = json.dumps({"name": name, "settings": clean}, indent=1)
    try:
        tmp.write_text(data, encoding="utf-8")
        os.replace(tmp, f)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return f


def delete_export_preset(path: str) -> None:
    try:
        Path(path).unlink()
    except OSError:
        pass
