"""Minimal EXIF writer for exported files.

Builds a compact, standards-compliant EXIF block from the metadata dict that
:func:`darkframe.engine.rawio.read_metadata` returns (camera, lens, exposure,
dimensions…).  We deliberately write our own tags instead of copying the
source file's raw EXIF blob: it works identically for NEF/TIFF/JPEG/PNG sources,
drops maker notes and thumbnails, and never carries stale orientation / pixel
dimension values.

* :func:`build_exif` returns TIFF-format EXIF bytes (``II*\\0`` …) suitable for
  Pillow's ``exif=`` argument on JPEG and PNG.
* :func:`tiff_extratags` returns the same fields as tifffile ``extratags`` so
  TIFF exports carry them in IFD0.
"""
from __future__ import annotations

import math
import re
import struct
from fractions import Fraction
from xml.sax.saxutils import escape

from .. import APP_NAME, __version__
from ..model import sidecar as SC

_SOFTWARE = f"{APP_NAME} {__version__}"
_DT_RE = re.compile(r"^\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}$")

_EXP_PROG_REV = {
    "Not Defined": 0, "Manual": 1, "Program AE": 2, "Aperture Priority": 3,
    "Shutter Priority": 4, "Creative": 5, "Action": 6, "Portrait": 7, "Landscape": 8,
}
_METERING_REV = {
    "Unknown": 0, "Average": 1, "Center-Weighted": 2, "Spot": 3,
    "Multi-Spot": 4, "Matrix / Multi-Segment": 5, "Partial": 6,
}

# TIFF field type sizes
_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}


def _ascii(s: str) -> bytes:
    b = s.encode("ascii", "replace").replace(b"\0", b"")
    return b + b"\0"


def _short(v: int) -> bytes:
    return struct.pack("<H", max(0, min(65535, int(v))))


def _finite_float(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _long(v: int) -> bytes:
    return struct.pack("<I", int(v) & 0xFFFFFFFF)


def _rational(x: float, max_den: int = 100000) -> tuple[int, int, bytes] | None:
    try:
        f = Fraction(float(x)).limit_denominator(max_den)
    except (ValueError, OverflowError):
        return None
    if f.numerator < 0 or f.denominator <= 0 or f.numerator > 0xFFFFFFFF or f.denominator > 0xFFFFFFFF:
        return None
    return f.numerator, f.denominator, struct.pack("<II", f.numerator, f.denominator)


def _srational(x: float, max_den: int = 1000) -> tuple[int, int, bytes] | None:
    try:
        f = Fraction(float(x)).limit_denominator(max_den)
    except (ValueError, OverflowError):
        return None
    if abs(f.numerator) > 0x7FFFFFFF or f.denominator <= 0 or f.denominator > 0x7FFFFFFF:
        return None
    return f.numerator, f.denominator, struct.pack("<ii", f.numerator, f.denominator)


def _deg_to_dms_payload(deg: float) -> bytes:
    v = abs(float(deg))
    d = int(v)
    rem = (v - d) * 60.0
    m = int(rem)
    s = (rem - m) * 60.0
    s_num = int(round(s * 10000))
    if s_num >= 600000:
        s_num = 0
        m += 1
        if m >= 60:
            m = 0
            d += 1
    return struct.pack("<IIIIII", d, 1, m, 1, s_num, 10000)


def _fields(meta: dict, width: int, height: int, color_space: str, *,
            copy_gps: bool = True, dpi: int = 300,
            iptc: dict | None = None) -> tuple[list, list, list]:
    """Return (ifd0_entries, exif_entries, gps_entries); entry = (tag, type, count, payload)."""
    meta = meta if isinstance(meta, dict) else {}
    ip = SC.normalize_iptc(iptc) if SC.has_iptc(iptc) else None
    ifd0: list[tuple[int, int, int, bytes]] = []
    exif: list[tuple[int, int, int, bytes]] = []
    gps: list[tuple[int, int, int, bytes]] = []

    desc = (ip["description"] or ip["title"]) if ip else ""
    if desc:
        b = _ascii(desc[:2000])
        ifd0.append((270, 2, len(b), b))
    make = str(meta.get("make") or "").strip()
    model = str(meta.get("model") or "").strip()
    if make:
        b = _ascii(make[:256])
        ifd0.append((271, 2, len(b), b))
    if model:
        b = _ascii(model[:256])
        ifd0.append((272, 2, len(b), b))
    ifd0.append((274, 3, 1, _short(1)))  # Orientation: top-left
    dpi_val = max(1, int(dpi or 300))
    ifd0.append((282, 5, 1, struct.pack("<II", dpi_val, 1)))  # XResolution
    ifd0.append((283, 5, 1, struct.pack("<II", dpi_val, 1)))  # YResolution
    ifd0.append((296, 3, 1, _short(2)))                       # ResolutionUnit = inches
    b = _ascii(_SOFTWARE)
    ifd0.append((305, 2, len(b), b))
    dt = str(meta.get("datetime") or "").strip()
    if _DT_RE.match(dt):
        b = _ascii(dt)
        ifd0.append((306, 2, len(b), b))
        exif.append((36867, 2, len(b), b))  # DateTimeOriginal
        exif.append((36868, 2, len(b), b))  # DateTimeDigitized
    artist = (ip["creator"] if ip and ip["creator"] else str(meta.get("artist") or "").strip())
    if artist:
        b = _ascii(artist[:512])
        ifd0.append((315, 2, len(b), b))
    cprt = (ip["copyright"] if ip and ip["copyright"] else str(meta.get("copyright") or "").strip())
    if cprt:
        b = _ascii(cprt[:512])
        ifd0.append((33432, 2, len(b), b))

    shutter = _finite_float(meta.get("shutter_s"))
    if shutter is not None and shutter > 0:
        r = _rational(shutter)
        if r:
            exif.append((33434, 5, 1, r[2]))
    aperture = _finite_float(meta.get("aperture"))
    if aperture is not None and aperture > 0:
        r = _rational(aperture, 1000)
        if r:
            exif.append((33437, 5, 1, r[2]))
    ep = meta.get("exposure_program")
    if isinstance(ep, str) and ep in _EXP_PROG_REV:
        exif.append((34850, 3, 1, _short(_EXP_PROG_REV[ep])))
    iso = _finite_float(meta.get("iso"))
    if iso is not None and iso > 0:
        iso_i = int(iso)
        exif.append((34855, 3, 1, _short(iso_i)))
        if iso_i > 65535:
            exif.append((34867, 4, 1, _long(iso_i)))  # RecommendedExposureIndex
    exif.append((36864, 7, 4, b"0232"))  # ExifVersion 2.32
    ev_bias = _finite_float(meta.get("exposure_bias"))
    if ev_bias is not None:
        sr = _srational(ev_bias, 100)
        if sr:
            exif.append((37380, 10, 1, sr[2]))
    mm = meta.get("metering_mode")
    if isinstance(mm, str) and mm in _METERING_REV:
        exif.append((37383, 3, 1, _short(_METERING_REV[mm])))
    flash = _finite_float(meta.get("flash"))
    if flash is not None:
        exif.append((37385, 3, 1, _short(int(flash))))
    focal = _finite_float(meta.get("focal_mm"))
    if focal is not None and focal > 0:
        r = _rational(focal, 1000)
        if r:
            exif.append((37386, 5, 1, r[2]))
    # EXIF ColorSpace: 1 = sRGB, 65535 = uncalibrated (ICC profile says the rest)
    exif.append((40961, 3, 1, _short(1 if color_space in (None, "", "srgb") else 65535)))
    if width > 0 and height > 0:
        exif.append((40962, 4, 1, _long(width)))
        exif.append((40963, 4, 1, _long(height)))
    wb = _finite_float(meta.get("wb_mode"))
    if wb is not None:
        exif.append((41987, 3, 1, _short(int(wb))))
    f35 = _finite_float(meta.get("focal_35mm"))
    if f35 is not None and f35 > 0:
        exif.append((41989, 3, 1, _short(int(f35))))
    lens = str(meta.get("lens") or "").strip()
    if lens:
        b = _ascii(lens[:256])
        exif.append((42036, 2, len(b), b))

    if copy_gps:
        lat = _finite_float(meta.get("gps_lat"))
        lon = _finite_float(meta.get("gps_lon"))
        alt_f = _finite_float(meta.get("gps_alt"))
        if lat is not None and lon is not None:
            lat_f, lon_f = lat, lon
            if not (math.isfinite(lat_f) and math.isfinite(lon_f)
                    and -90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
                return ifd0, exif, gps
            gps.append((0, 1, 4, b"\x02\x03\x00\x00"))
            gps.append((1, 2, 2, b"N\0" if lat_f >= 0 else b"S\0"))
            gps.append((2, 5, 3, _deg_to_dms_payload(lat_f)))
            gps.append((3, 2, 2, b"E\0" if lon_f >= 0 else b"W\0"))
            gps.append((4, 5, 3, _deg_to_dms_payload(lon_f)))
            if alt_f is not None:
                gps.append((5, 1, 1, b"\x01" if alt_f < 0 else b"\x00"))
                r = _rational(abs(alt_f), 100)
                if r:
                    gps.append((6, 5, 1, r[2]))
    return ifd0, exif, gps


def build_exif(meta: dict, width: int = 0, height: int = 0, color_space: str = "srgb", *,
               copy_gps: bool = True, dpi: int = 300, iptc: dict | None = None) -> bytes:
    """Return a TIFF-format EXIF block (little endian) for the given metadata."""
    ifd0, exif, gps = _fields(meta, width, height, color_space, copy_gps=copy_gps, dpi=dpi, iptc=iptc)
    extra0 = 1 + (1 if gps else 0)
    n0 = len(ifd0) + extra0
    n1 = len(exif)
    n2 = len(gps)
    ifd0_off = 8
    ifd0_size = 2 + 12 * n0 + 4
    exif_off = ifd0_off + ifd0_size
    exif_size = 2 + 12 * n1 + 4
    gps_off = exif_off + exif_size
    gps_size = (2 + 12 * n2 + 4) if gps else 0
    data_off = gps_off + gps_size
    data = bytearray()

    def pack_ifd(entries: list, extras: list[tuple] | None = None) -> bytes:
        out = bytearray()
        all_entries = sorted(entries + list(extras or []), key=lambda e: e[0])
        out += struct.pack("<H", len(all_entries))
        for tag, typ, count, payload in all_entries:
            if len(payload) <= 4:
                out += struct.pack("<HHI", tag, typ, count) + payload + b"\0" * (4 - len(payload))
            else:
                if len(data) % 2:
                    data.append(0)
                off = data_off + len(data)
                data.extend(payload)
                if len(payload) % 2:
                    data.append(0)
                out += struct.pack("<HHII", tag, typ, count, off)
        out += struct.pack("<I", 0)  # next IFD
        return bytes(out)

    ptrs = [(34665, 4, 1, struct.pack("<I", exif_off))]
    if gps:
        ptrs.append((34853, 4, 1, struct.pack("<I", gps_off)))
    b0 = pack_ifd(ifd0, ptrs)
    b1 = pack_ifd(exif)
    b2 = pack_ifd(gps) if gps else b""
    return b"II*\0" + struct.pack("<I", ifd0_off) + b0 + b1 + b2 + bytes(data)


def tiff_extratags(meta: dict, width: int = 0, height: int = 0, color_space: str = "srgb", *,
                   copy_gps: bool = True, dpi: int = 300, iptc: dict | None = None,
                   xmp_bytes: bytes | None = None, include_exif: bool = True) -> list[tuple]:
    """Same fields as tifffile ``extratags`` (IFD0), for TIFF export.

    Software (305), DateTime (306), and resolution tags (282/283/296) are written
    by tifffile's dedicated arguments instead, so they are omitted here.
    When ``include_exif=False`` only IFD0 tags are returned and the Exif fields
    must be attached as a proper Exif SubIFD with :func:`tiff_patch_exif_ifd`.
    When GPS data is present and `copy_gps=True`, a placeholder GPS IFD pointer
    (tag 34853) is reserved for :func:`tiff_patch_gps_ifd`.
    """
    ifd0, exif, gps = _fields(meta, width, height, color_space, copy_gps=copy_gps, dpi=dpi, iptc=iptc)
    tags: list[tuple] = []
    fields = ifd0 + (exif if include_exif else [])
    for tag, typ, count, payload in sorted(fields, key=lambda e: e[0]):
        if tag in (282, 283, 296, 305, 306, 36864):
            continue
        if typ == 2:  # ASCII
            tags.append((tag, "s", 0, payload.rstrip(b"\0").decode("ascii", "replace"), False))
        elif typ == 3:  # SHORT
            tags.append((tag, "H", 1, struct.unpack("<H", payload)[0], False))
        elif typ == 4:  # LONG
            tags.append((tag, "I", 1, struct.unpack("<I", payload)[0], False))
        elif typ == 5:  # RATIONAL
            num, den = struct.unpack("<II", payload)
            tags.append((tag, "2I", 1, (num, den), False))
        elif typ == 10:  # SRATIONAL
            num, den = struct.unpack("<ii", payload)
            tags.append((tag, "2i", 1, (num, den), False))
    if xmp_bytes:
        tags.append((700, "B", len(xmp_bytes), xmp_bytes, True))
    return tags


def _tiff_patch_subifd(tiff_path: str, sub_tag: int, sub_entries: list) -> bool:
    """Append a TIFF SubIFD (Exif IFD or GPS IFD) and link it in relocated IFD0.

    TIFF 6.0 relocation: appends the sub-IFD followed by a fresh IFD0 containing
    the existing raw entries plus the sorted sub-IFD pointer, then updates the
    header's IFD0 offset. Existing tags and image data are preserved byte-for-byte.
    """
    if not sub_entries:
        return False
    with open(tiff_path, "r+b") as fh:
        hdr = fh.read(8)
        if len(hdr) < 8:
            return False
        if hdr[:2] == b"II":
            endian = "<"
        elif hdr[:2] == b"MM":
            endian = ">"
        else:
            return False
        magic, ifd0_off = struct.unpack(endian + "HI", hdr[2:8])
        if magic != 42:
            return False
        fh.seek(ifd0_off)
        cnt_b = fh.read(2)
        if len(cnt_b) < 2:
            return False
        (count,) = struct.unpack(endian + "H", cnt_b)
        raw_entries: list[tuple[int, bytes]] = []
        for _ in range(count):
            entry = fh.read(12)
            if len(entry) < 12:
                return False
            (tag,) = struct.unpack_from(endian + "H", entry, 0)
            if tag != sub_tag:
                raw_entries.append((tag, entry))
        next_ifd = fh.read(4)
        if len(next_ifd) < 4:
            next_ifd = struct.pack(endian + "I", 0)

        # Append the SubIFD at EOF (2-byte aligned)
        fh.seek(0, 2)
        end_pos = fh.tell()
        if end_pos % 2:
            fh.write(b"\0")
            end_pos += 1
        sub_ifd_off = end_pos
        entries = sorted(sub_entries, key=lambda e: e[0])
        ifd_size = 2 + 12 * len(entries) + 4
        data_start = sub_ifd_off + ifd_size
        sub_buf = bytearray(struct.pack(endian + "H", len(entries)))
        data_buf = bytearray()
        for tag, typ, cnt, payload in entries:
            p = payload
            if endian == ">":
                try:
                    if typ == 3:
                        vals = struct.unpack("<" + "H" * cnt, payload)
                        p = struct.pack(">" + "H" * cnt, *vals)
                    elif typ == 4:
                        vals = struct.unpack("<" + "I" * cnt, payload)
                        p = struct.pack(">" + "I" * cnt, *vals)
                    elif typ == 5:
                        vals = struct.unpack("<" + "I" * (2 * cnt), payload)
                        p = struct.pack(">" + "I" * (2 * cnt), *vals)
                    elif typ == 10:
                        vals = struct.unpack("<" + "i" * (2 * cnt), payload)
                        p = struct.pack(">" + "i" * (2 * cnt), *vals)
                except struct.error:
                    return False
            if len(p) <= 4:
                sub_buf += struct.pack(endian + "HHI", tag, typ, cnt) + p + b"\0" * (4 - len(p))
            else:
                if len(data_buf) % 2:
                    data_buf.append(0)
                val_off = data_start + len(data_buf)
                data_buf.extend(p)
                if len(p) % 2:
                    data_buf.append(0)
                sub_buf += struct.pack(endian + "HHII", tag, typ, cnt, val_off)
        sub_buf += struct.pack(endian + "I", 0)
        sub_blob = bytes(sub_buf + data_buf)
        if len(sub_blob) % 2:
            sub_blob += b"\0"
        fh.write(sub_blob)

        # Write relocated IFD0 (with the SubIFD pointer sorted in place)
        new_ifd0_off = fh.tell()
        ptr_entry = struct.pack(endian + "HHII", sub_tag, 4, 1, sub_ifd_off)
        raw_entries.append((sub_tag, ptr_entry))
        raw_entries.sort(key=lambda item: item[0])
        new_ifd0 = bytearray(struct.pack(endian + "H", len(raw_entries)))
        for _tag, entry in raw_entries:
            new_ifd0 += entry
        new_ifd0 += next_ifd
        fh.write(new_ifd0)

        # Point TIFF header IFD0 offset to new_ifd0_off
        fh.seek(4)
        fh.write(struct.pack(endian + "I", new_ifd0_off))
    return True


def tiff_patch_exif_ifd(tiff_path: str, meta: dict | None, width: int = 0, height: int = 0,
                        color_space: str = "srgb", *, dpi: int = 300) -> bool:
    """Append a standards-compliant Exif SubIFD and link it via IFD0 tag 34665."""
    if not meta:
        return False
    _ifd0, exif, _gps = _fields(meta, width, height, color_space, copy_gps=False, dpi=dpi)
    # Drop tags tifffile wrote itself via dedicated arguments or that belong in IFD0.
    entries = [e for e in exif if e[0] not in (282, 283, 296, 305, 306)]
    if not entries:
        return False
    return _tiff_patch_subifd(tiff_path, 34665, entries)


def tiff_patch_gps_ifd(tiff_path: str, meta: dict | None) -> bool:
    """Append a standards-compliant GPS SubIFD to a TIFF and link it via IFD0 tag 34853.

    Rewrites IFD0 at EOF with tag 34853 inserted in sorted tag order (standard TIFF 6.0
    relocation; preserves all existing tags and image data byte-for-byte without any
    tifffile extratag warnings).  Returns True when a GPS SubIFD was written and linked.
    """
    if not meta:
        return False
    _ifd0, _exif, gps = _fields(meta, 0, 0, "srgb", copy_gps=True)
    if not gps:
        return False
    return _tiff_patch_subifd(tiff_path, 34853, gps)


def build_xmp_packet(iptc: dict | None = None, rating: int | None = None,
                     label: int | None = None, gps: dict | None = None) -> bytes | None:
    """Build a compact standards-compliant XMP packet for embedding in JPEG/PNG/TIFF."""
    ip = SC.normalize_iptc(iptc) if SC.has_iptc(iptc) else None
    has_r = isinstance(rating, int) and rating > 0
    has_l = isinstance(label, int) and 1 <= label <= len(SC.LABEL_NAMES)
    has_g = isinstance(gps, dict) and gps.get("lat") is not None and gps.get("lon") is not None
    if not (ip or has_r or has_l or has_g):
        return None
    attrs = []
    if has_r:
        attrs.append(f'xmp:Rating="{int(rating)}"')
    if has_l:
        attrs.append(f'xmp:Label="{escape(SC.LABEL_NAMES[int(label) - 1])}"')
    attr_str = (" " + " ".join(attrs)) if attrs else ""
    lines = [
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>',
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">',
        f' <rdf:RDF xmlns:rdf="{SC.NS_RDF}" xmlns:xmp="{SC.NS_XMP}" '
        f'xmlns:dc="{SC.NS_DC}" xmlns:photoshop="{SC.NS_PHOTOSHOP}" xmlns:exif="{SC.NS_EXIF}">',
        f'  <rdf:Description rdf:about=""{attr_str}>',
        f'   <xmp:CreatorTool>{escape(_SOFTWARE)}</xmp:CreatorTool>',
    ]
    if ip:
        if ip["title"]:
            lines.append(f'   <dc:title><rdf:Alt><rdf:li xml:lang="x-default">{escape(ip["title"])}</rdf:li></rdf:Alt></dc:title>')
        if ip["description"]:
            lines.append(f'   <dc:description><rdf:Alt><rdf:li xml:lang="x-default">{escape(ip["description"])}</rdf:li></rdf:Alt></dc:description>')
        if ip["keywords"]:
            lis = "".join(f"<rdf:li>{escape(k)}</rdf:li>" for k in ip["keywords"])
            lines.append(f'   <dc:subject><rdf:Bag>{lis}</rdf:Bag></dc:subject>')
        if ip["creator"]:
            lines.append(f'   <dc:creator><rdf:Seq><rdf:li>{escape(ip["creator"])}</rdf:li></rdf:Seq></dc:creator>')
        if ip["copyright"]:
            lines.append(f'   <dc:rights><rdf:Alt><rdf:li xml:lang="x-default">{escape(ip["copyright"])}</rdf:li></rdf:Alt></dc:rights>')
        for field, tag in (("headline", "Headline"), ("credit", "Credit"),
                           ("city", "City"), ("state", "State"), ("country", "Country")):
            if ip[field]:
                lines.append(f'   <photoshop:{tag}>{escape(ip[field])}</photoshop:{tag}>')
    if has_g:
        lines.append(f'   <exif:GPSLatitude>{SC._format_xmp_gps_coord(float(gps["lat"]), True)}</exif:GPSLatitude>')
        lines.append(f'   <exif:GPSLongitude>{SC._format_xmp_gps_coord(float(gps["lon"]), False)}</exif:GPSLongitude>')
        if gps.get("alt") is not None:
            alt_rat, alt_ref = SC._format_xmp_gps_alt(float(gps["alt"]))
            lines.append(f'   <exif:GPSAltitude>{alt_rat}</exif:GPSAltitude>')
            lines.append(f'   <exif:GPSAltitudeRef>{alt_ref}</exif:GPSAltitudeRef>')
    lines += ['  </rdf:Description>', ' </rdf:RDF>', '</x:xmpmeta>', '<?xpacket end="w"?>']
    return "\n".join(lines).encode("utf-8")


def exif_datetime(meta: dict) -> str | None:
    """Validated EXIF datetime string for tifffile's datetime= argument, else None."""
    dt = str((meta or {}).get("datetime") or "").strip()
    return dt if _DT_RE.match(dt) else None


def software_string() -> str:
    return _SOFTWARE
