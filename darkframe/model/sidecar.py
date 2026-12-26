"""XMP sidecar read/write.

Adjustments are kept next to the image in an `.xmp` sidecar.  We read the
interoperable parts (rating, label, orientation) from standard XMP and
compatible metadata namespaces (including Nikon `mdat`), and store the full
adjustment tree in a clean `darkframe` namespace so nothing is lost.

Sidecar lookup order for `photo.NEF`:
    1. photo.xmp          (what we write)
    2. photo.NEF.xmp      (also accepted when reading)
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

from .. import __version__ as _PKG_VERSION
from ..logging_setup import get_logger
from .adjustments import default_adjustments, normalize

_LOG = get_logger("model.sidecar")

NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_XMP = "http://ns.adobe.com/xap/1.0/"
NS_DC = "http://purl.org/dc/elements/1.1/"
NS_PHOTOSHOP = "http://ns.adobe.com/photoshop/1.0/"
NS_EXIF = "http://ns.adobe.com/exif/1.0/"
NS_NIKON_SDC = "http://ns.nikon.com/sdc/1.0/"
NS_NIKON_MDAT = "http://ns.nikon.com/mdat/1.0/"
NS_DARKFRAME = "http://darkframe.local/ns/1.0/"

DARKFRAME_APP_VERSION = _PKG_VERSION
SIDECAR_TEMPLATE_VERSION = "1.1.0"

_MIME_BY_EXT = {
    ".nef": "image/x-nikon-nef",
    ".nrw": "image/x-nikon-nrw",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".jpe": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".png": "image/png",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".hif": "image/heif",
    ".bmp": "image/bmp",
    ".dng": "image/x-adobe-dng",
    ".cr2": "image/x-canon-cr2",
    ".cr3": "image/x-canon-cr3",
    ".arw": "image/x-sony-arw",
    ".raf": "image/x-fuji-raf",
    ".orf": "image/x-olympus-orf",
    ".rw2": "image/x-panasonic-rw2",
}

IPTC_FIELDS = (
    "title", "headline", "description", "keywords", "creator",
    "copyright", "credit", "city", "state", "country",
)


def empty_iptc() -> dict:
    return {
        "title": "",
        "headline": "",
        "description": "",
        "keywords": [],
        "creator": "",
        "copyright": "",
        "credit": "",
        "city": "",
        "state": "",
        "country": "",
    }


def normalize_iptc(d: dict | None) -> dict:
    out = empty_iptc()
    if not isinstance(d, dict):
        return out
    for k in IPTC_FIELDS:
        if k == "keywords":
            kw = d.get("keywords")
            if isinstance(kw, str):
                out["keywords"] = [x.strip() for x in kw.split(",") if x.strip()]
            elif isinstance(kw, list):
                out["keywords"] = [str(x).strip() for x in kw if x is not None and str(x).strip()]
        else:
            val = d.get(k)
            if val is not None:
                out[k] = str(val).strip()
    return out


def has_iptc(d: dict | None) -> bool:
    if not isinstance(d, dict):
        return False
    n = normalize_iptc(d)
    return bool(n["keywords"]) or any(bool(n[k]) for k in IPTC_FIELDS if k != "keywords")


def sidecar_path(image_path: str) -> str:
    """Canonical sidecar location we write to."""
    base, _ = os.path.splitext(image_path)
    return base + ".xmp"


def find_sidecar(image_path: str) -> str | None:
    # Prefer a sidecar dedicated to this exact file over a shared <stem>.xmp
    # so a NEF never silently inherits/deletes a sibling JPEG's metadata.
    for cand in (image_path + ".xmp", image_path + ".XMP", sidecar_path(image_path)):
        if os.path.exists(cand):
            return cand
    base, _ = os.path.splitext(image_path)
    for ext in (".XMP", ".xmp"):
        if os.path.exists(base + ext):
            return base + ext
    return None


def _target_sidecar_path(image_path: str) -> str:
    for cand in (image_path + ".xmp", image_path + ".XMP"):
        if os.path.exists(cand):
            return cand
    return sidecar_path(image_path)


def _read_sidecar_text(path: str) -> str:
    """Read XMP bytes honoring UTF-8/UTF-16/UTF-32 BOMs and NUL patterns."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw.startswith(b"\xff\xfe\x00\x00") or raw.startswith(b"\x00\x00\xfe\xff"):
        return raw.decode("utf-32", errors="replace")
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    # BOM-less UTF-16 heuristic: XML begins with '<' encoded with NULs.
    if len(raw) >= 4 and (raw[:2] in (b"<\x00", b"\x00<")):
        try:
            return raw.decode("utf-16", errors="replace")
        except Exception:
            pass
    return raw.decode("utf-8", errors="replace")


def _xml_safe_text(v) -> str:
    """Remove XML-1.0-illegal control characters and lone surrogates."""
    t = "" if v is None else str(v)
    t = "".join(ch for ch in t if ord(ch) >= 0x20 or ch in "\t\n\r")
    # Drop lone surrogate code points (invalid in XML/UTF-8)
    return "".join(ch for ch in t if not (0xD800 <= ord(ch) <= 0xDFFF))


def _parse_limited_int(txt, lo: int, hi: int) -> int | None:
    s = str(txt or "").strip()
    if not s or len(s.lstrip("-")) > 4:
        return None
    try:
        v = int(s)
    except (TypeError, ValueError):
        return None
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _find_text(root, local_name: str):
    for el in root.iter():
        if _local(el.tag) == local_name:
            return (el.text or "").strip()
    return None


def _first_rdf_li(el) -> str:
    for child in el.iter():
        if _local(child.tag) == "li" and (child.text or "").strip():
            return (child.text or "").strip()
    return (el.text or "").strip()


def _all_rdf_li(el) -> list[str]:
    vals = [(c.text or "").strip() for c in el.iter() if _local(c.tag) == "li" and (c.text or "").strip()]
    if vals:
        return vals
    txt = (el.text or "").strip()
    return [x.strip() for x in txt.split(",") if x.strip()] if txt else []


def _label_name_to_idx(name: str) -> int | None:
    low = name.strip().lower()
    if low in LABEL_NAMES:
        return LABEL_NAMES.index(low) + 1
    # Legacy alias support ("pink" -> magenta)
    if low == "pink":
        return 8
    return None


def _parse_xmp_gps_coord(txt: str) -> float | None:
    """Parse decimal ('35.6762') or XMP DMS ('35,40.572N' / '35,40,34.32N') GPS coord."""
    s = (txt or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    sign = 1.0
    if s[-1].upper() in ("S", "W"):
        sign = -1.0
        s = s[:-1].strip()
    elif s[-1].upper() in ("N", "E"):
        s = s[:-1].strip()
    parts = [p.strip() for p in s.split(",") if p.strip()]
    try:
        if len(parts) == 2:
            deg, mins = float(parts[0]), float(parts[1])
            return round(sign * (abs(deg) + mins / 60.0), 6)
        if len(parts) == 3:
            deg, mins, secs = float(parts[0]), float(parts[1]), float(parts[2])
            return round(sign * (abs(deg) + mins / 60.0 + secs / 3600.0), 6)
    except ValueError:
        pass
    return None


def _format_xmp_gps_coord(val: float, is_lat: bool) -> str:
    """Format decimal degrees to standard XMP EXIF DMS ('DD,MM.MMMMMMN')."""
    hem = ("N" if val >= 0.0 else "S") if is_lat else ("E" if val >= 0.0 else "W")
    av = abs(float(val))
    deg = int(av)
    mins = (av - deg) * 60.0
    if mins >= 60.0 - 1e-9:
        deg += 1
        mins = 0.0
    return f"{deg},{mins:.6f}{hem}"


def _format_xmp_gps_alt(val: float) -> tuple[str, str]:
    """Return (rational_str, ref_str) for XMP exif:GPSAltitude / GPSAltitudeRef."""
    try:
        v = float(val)
    except (TypeError, ValueError, OverflowError):
        return "0/10", "0"
    if not math.isfinite(v):
        return "0/10", "0"
    ref = "1" if v < 0.0 else "0"
    try:
        num = int(round(abs(v) * 10.0))
    except (ValueError, OverflowError):
        num = 0
    return f"{num}/10", ref


def _parse_xmp_gps_alt(txt: str) -> float | None:
    s = (txt or "").strip()
    if not s:
        return None
    try:
        if "/" in s:
            n, d = s.split("/", 1)
            dn = float(d)
            return round(float(n) / dn, 1) if dn else None
        return round(float(s), 1)
    except ValueError:
        return None


def _parse_rating(val) -> int | None:
    """Parse XMP Rating (integer or Real, e.g. "4.0" / "4.5") to 0..5; None if invalid."""
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        f = float(s)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f):
        return None
    r = int(round(f))
    return max(0, min(5, r))


def read_sidecar(image_path: str) -> dict | None:
    """Return dict with rating, label, protected, adjustments, iptc, gps, snapshots, version, path or None."""
    sp = find_sidecar(image_path)
    if not sp:
        return None
    try:
        text = _read_sidecar_text(sp)
    except OSError:
        return None
    out: dict = {
        "rating": None, "label": None, "protected": None,
        "adjustments": None, "iptc": None, "gps": None, "snapshots": None,
        "version": None, "orientation": None, "path": sp,
    }
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        # Tolerate slightly malformed files enough to recover rating/adjustments,
        # but flag the result as partial so writes never silently discard fields.
        out["partial"] = True
        m = re.search(r"xmp:Rating[=>\"\s]+([0-9]+(?:\.[0-9]+)?)", text)
        if m:
            rv = _parse_rating(m.group(1))
            if rv is not None:
                out["rating"] = rv
        m = re.search(r"<darkframe:Adjustments[^>]*>(.*?)</darkframe:Adjustments>", text, re.S)
        if m:
            try:
                out["adjustments"] = normalize(json.loads(_unescape(m.group(1))))
            except Exception:
                pass
        return out

    iptc = empty_iptc()
    got_iptc = False
    gps_lat = gps_lon = gps_alt = None
    gps_alt_ref = None

    for el in root.iter():
        name = _local(el.tag)
        txt = (el.text or "").strip()
        # Check XML attributes on rdf:Description (standard XMP writes xmp:Rating="4" as attribute!)
        for ak, av in el.attrib.items():
            aname = _local(ak)
            av = (av or "").strip()
            if aname == "Rating":
                rv = _parse_rating(av)
                if rv is not None:
                    out["rating"] = rv
            elif aname == "Label" and av:
                idx = _label_name_to_idx(av)
                if idx is not None:
                    out["label"] = idx
                else:
                    out["foreign_label"] = av
            elif aname == "Headline" and av:
                iptc["headline"] = av; got_iptc = True
            elif aname == "Credit" and av:
                iptc["credit"] = av; got_iptc = True
            elif aname == "City" and av:
                iptc["city"] = av; got_iptc = True
            elif aname == "State" and av:
                iptc["state"] = av; got_iptc = True
            elif aname == "Country" and av:
                iptc["country"] = av; got_iptc = True

        if name == "Rating":
            rv = _parse_rating(txt)
            if rv is not None:
                out["rating"] = rv
        elif name == "rating" and out["rating"] is None:
            rv = _parse_rating(txt)
            if rv is not None:
                out["rating"] = rv
        elif name == "Label" and txt:
            idx = _label_name_to_idx(txt)
            if idx is not None:
                out["label"] = idx
            else:
                out["foreign_label"] = txt
        elif name == "label" and out["label"] is None:
            lv = _parse_limited_int(txt, 0, len(LABEL_NAMES))
            if lv is not None:
                out["label"] = lv
        elif name == "Protected" and txt:
            out["protected"] = txt.lower() in ("1", "true", "yes")
        elif name == "Version" and txt:
            out["version"] = txt
        elif name == "orientation" and txt:
            ov = _parse_limited_int(txt, 0, 360)
            if ov is not None:
                out["orientation"] = ov
        elif name == "Adjustments" and txt:
            try:
                # ElementTree already decoded XML entities; do NOT unescape twice
                # (would corrupt literal '&amp;' / '&lt;' text inside strings).
                out["adjustments"] = normalize(json.loads(txt))
            except Exception as e:
                _LOG.debug("Malformed darkframe:Adjustments in %s: %s", sp, e)
        elif name == "Snapshots" and txt:
            try:
                snaps = json.loads(txt)
                if isinstance(snaps, list):
                    out["snapshots"] = snaps
            except Exception as e:
                _LOG.debug("Malformed darkframe:Snapshots in %s: %s", sp, e)
        elif name == "GPS" and txt:
            try:
                g = json.loads(txt)
                if isinstance(g, dict):
                    out["gps"] = g
            except Exception as e:
                _LOG.debug("Malformed darkframe:GPS in %s: %s", sp, e)
        elif name == "title":
            v = _first_rdf_li(el)
            if v:
                iptc["title"] = v; got_iptc = True
        elif name == "description":
            v = _first_rdf_li(el)
            if v:
                iptc["description"] = v; got_iptc = True
        elif name == "subject":
            kws = _all_rdf_li(el)
            if kws:
                iptc["keywords"] = kws; got_iptc = True
        elif name == "creator":
            v = _first_rdf_li(el)
            if v:
                iptc["creator"] = v; got_iptc = True
        elif name == "rights":
            v = _first_rdf_li(el)
            if v:
                iptc["copyright"] = v; got_iptc = True
        elif name == "Headline" and txt:
            iptc["headline"] = txt; got_iptc = True
        elif name == "Credit" and txt:
            iptc["credit"] = txt; got_iptc = True
        elif name == "City" and txt:
            iptc["city"] = txt; got_iptc = True
        elif name == "State" and txt:
            iptc["state"] = txt; got_iptc = True
        elif name == "Country" and txt:
            iptc["country"] = txt; got_iptc = True
        elif name == "GPSLatitude" and txt:
            val = _parse_xmp_gps_coord(txt)
            if val is not None:
                gps_lat = val
        elif name == "GPSLongitude" and txt:
            val = _parse_xmp_gps_coord(txt)
            if val is not None:
                gps_lon = val
        elif name == "GPSAltitude" and txt:
            val = _parse_xmp_gps_alt(txt)
            if val is not None:
                gps_alt = val
        elif name == "GPSAltitudeRef" and txt:
            gps_alt_ref = txt.strip()

    if got_iptc:
        out["iptc"] = iptc
    if gps_alt is not None and gps_alt_ref == "1" and gps_alt > 0:
        gps_alt = -gps_alt
    if out["gps"] is None and gps_lat is not None and gps_lon is not None:
        out["gps"] = {"lat": gps_lat, "lon": gps_lon, "alt": gps_alt}
    # Sanitize values that later reach UI formatting / model roles: a corrupt or
    # hand-edited sidecar must never crash selection (float("abc") / snap.get).
    if out["gps"] is not None:
        out["gps"] = _sanitize_gps_dict(out["gps"])
    if out["snapshots"] is not None:
        clean_snaps = []
        for snap in out["snapshots"]:
            if (isinstance(snap, dict) and isinstance(snap.get("adjustments"), dict)):
                item = dict(snap)
                item["name"] = str(item.get("name") or "Snapshot")
                item["timestamp"] = str(item.get("timestamp") or "")
                clean_snaps.append(item)
        out["snapshots"] = clean_snaps
    if out["rating"] is not None:
        try:
            out["rating"] = max(0, min(5, int(out["rating"])))
        except (TypeError, ValueError):
            out["rating"] = None
    if out["label"] is not None:
        try:
            out["label"] = max(0, min(9, int(out["label"])))
        except (TypeError, ValueError):
            out["label"] = None
    return out


def _sanitize_gps_dict(g: object) -> dict | None:
    """Return {lat, lon, alt} with validated finite coordinates, else None."""
    if not isinstance(g, dict):
        return None
    try:
        lat = float(g.get("lat"))
        lon = float(g.get("lon"))
    except (TypeError, ValueError, OverflowError):
        return None
    if (not math.isfinite(lat) or not math.isfinite(lon)
            or not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0)):
        return None
    alt = None
    if g.get("alt") is not None:
        try:
            alt_f = float(g["alt"])
            if math.isfinite(alt_f) and abs(alt_f) <= 1_000_000.0:
                alt = alt_f
        except (TypeError, ValueError, OverflowError):
            alt = None
    return {"lat": lat, "lon": lon, "alt": alt}


def _unescape(s: str) -> str:
    return (s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
             .replace("&apos;", "'").replace("&amp;", "&"))


#: Label palette: 0 = none, 1..9 = colours (aligned with LABEL_DISPLAY & LABEL_COLORS).
LABEL_NAMES = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta", "gray"]
LABEL_DISPLAY = ["—", "Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Magenta", "Gray"]
LABEL_COLORS = ["#00000000", "#e5484d", "#f76b15", "#f5d90a", "#46a758", "#00a2c7",
                "#3e63dd", "#8e4ec6", "#d6409f", "#8b8d98"]


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

_CORE_NS = {
    NS_RDF: "rdf",
    NS_XMP: "xmp",
    NS_DC: "dc",
    NS_PHOTOSHOP: "photoshop",
    NS_EXIF: "exif",
    NS_NIKON_SDC: "sdc",
    NS_NIKON_MDAT: "mdat",
    NS_DARKFRAME: "darkframe",
}

_OWNED_ABOUTS = {
    "core-nine-tags/1.0",
    "core-sidear-tags/1.0",
    "darkframe-adjustments/1.0",
}

_OWNED_ROOT_ATTRS = {
    (NS_RDF, "about"),
    (NS_XMP, "Rating"),
    (NS_XMP, "Label"),
    (NS_PHOTOSHOP, "Headline"),
    (NS_PHOTOSHOP, "Credit"),
    (NS_PHOTOSHOP, "City"),
    (NS_PHOTOSHOP, "State"),
    (NS_PHOTOSHOP, "Country"),
}

_OWNED_ROOT_TAGS = {
    (NS_DC, "format"),
    (NS_XMP, "CreatorTool"),
    (NS_XMP, "Rating"),
    (NS_XMP, "Label"),
    (NS_DC, "title"),
    (NS_DC, "description"),
    (NS_DC, "subject"),
    (NS_DC, "creator"),
    (NS_DC, "rights"),
    (NS_PHOTOSHOP, "Headline"),
    (NS_PHOTOSHOP, "Credit"),
    (NS_PHOTOSHOP, "City"),
    (NS_PHOTOSHOP, "State"),
    (NS_PHOTOSHOP, "Country"),
    (NS_EXIF, "GPSLatitude"),
    (NS_EXIF, "GPSLongitude"),
    (NS_EXIF, "GPSAltitude"),
    (NS_EXIF, "GPSAltitudeRef"),
}


def _split_clark(name: str) -> tuple[str, str]:
    if name.startswith("{") and "}" in name:
        uri, local = name[1:].split("}", 1)
        return uri, local
    return "", name


def _serialize_elem(el: ET.Element, uri_to_prefix: dict[str, str], indent: str = "  ") -> str:
    """Serialize an ElementTree subtree using clean namespace prefixes."""
    def qname(raw: str) -> str:
        uri, local = _split_clark(raw)
        if not uri:
            return local
        if uri == "http://www.w3.org/XML/1998/namespace":
            return f"xml:{local}"
        pref = uri_to_prefix.get(uri)
        if pref:
            return f"{pref}:{local}"
        return local

    tag = qname(el.tag)
    attrs = "".join(f" {qname(k)}={quoteattr(v)}" for k, v in el.attrib.items())
    children = list(el)
    txt = el.text or ""
    if not children and not txt:
        return f"{indent}<{tag}{attrs}/>"
    if not children:
        return f"{indent}<{tag}{attrs}>{escape(txt)}</{tag}>"
    lines = [f"{indent}<{tag}{attrs}>"]
    if txt.strip():
        lines.append(f"{indent}  {escape(txt.strip())}")
    for child in children:
        lines.append(_serialize_elem(child, uri_to_prefix, indent + "  "))
    lines.append(f"{indent}</{tag}>")
    return "\n".join(lines)


def _extract_foreign_xmp(existing_text: str) -> tuple[dict[str, str], list[str]]:
    """Preserve third-party RDF descriptions & foreign XMP tags (e.g. Lightroom crs:*, Nikon ast:*)."""
    if not existing_text:
        return {}, []
    try:
        root = ET.fromstring(existing_text)
    except ET.ParseError:
        return {}, []

    uri_to_prefix = dict(_CORE_NS)
    extra_ns: dict[str, str] = {}
    used_prefixes = set(_CORE_NS.values())
    for pref, uri in re.findall(r'xmlns:([A-Za-z0-9_.-]+)\s*=\s*["\']([^"\']+)["\']', existing_text):
        if uri not in uri_to_prefix:
            p = pref
            idx = 1
            while p in used_prefixes:
                p = f"{pref}{idx}"
                idx += 1
            uri_to_prefix[uri] = p
            extra_ns[p] = uri
            used_prefixes.add(p)

    # Ensure every URI referenced in preserved elements has a prefix
    def _ensure_ns(uri: str):
        if not uri or uri == "http://www.w3.org/XML/1998/namespace" or uri in uri_to_prefix:
            return
        idx = 1
        while f"ext{idx}" in used_prefixes:
            idx += 1
        p = f"ext{idx}"
        uri_to_prefix[uri] = p
        extra_ns[p] = uri
        used_prefixes.add(p)

    preserved_blocks: list[str] = []
    used_extra_uris: set[str] = set()

    def _collect_uris(elem: ET.Element):
        u, _ = _split_clark(elem.tag)
        if u:
            _ensure_ns(u)
            if u not in _CORE_NS and u != "http://www.w3.org/XML/1998/namespace":
                used_extra_uris.add(u)
        for ak in elem.attrib:
            au, _ = _split_clark(ak)
            if au:
                _ensure_ns(au)
                if au not in _CORE_NS and au != "http://www.w3.org/XML/1998/namespace":
                    used_extra_uris.add(au)
        for ch in elem:
            _collect_uris(ch)

    for desc in root.iter():
        if _split_clark(desc.tag) != (NS_RDF, "Description"):
            continue
        about = desc.attrib.get(f"{{{NS_RDF}}}about", "")
        if about in _OWNED_ABOUTS:
            continue
        if about != "":
            _collect_uris(desc)
            preserved_blocks.append(_serialize_elem(desc, uri_to_prefix, indent="  "))
            continue
        # rdf:about="" — preserve any foreign attributes or child elements we don't own
        foreign_attrs = {
            k: v for k, v in desc.attrib.items()
            if _split_clark(k) not in _OWNED_ROOT_ATTRS
        }
        foreign_children = [
            ch for ch in list(desc)
            if _split_clark(ch.tag) not in _OWNED_ROOT_TAGS
        ]
        if foreign_attrs or foreign_children:
            wrapper = ET.Element(f"{{{NS_RDF}}}Description", {f"{{{NS_RDF}}}about": ""})
            for k, v in foreign_attrs.items():
                wrapper.set(k, v)
            for ch in foreign_children:
                wrapper.append(ch)
            _collect_uris(wrapper)
            preserved_blocks.append(_serialize_elem(wrapper, uri_to_prefix, indent="  "))

    needed_ns = {p: u for p, u in extra_ns.items() if u in used_extra_uris}
    return needed_ns, preserved_blocks


def _xml_json(obj) -> str:
    return escape(json.dumps(obj, separators=(",", ":"), sort_keys=True))


_SIDECAR_WRITE_LOCK = threading.RLock()


def write_sidecar(image_path: str, adjustments: dict | None = None,
                  rating: int | None = None, label: int | None = None,
                  orientation: int | None = None, *,
                  protected: bool | None = None,
                  iptc: dict | None = None,
                  gps: dict | None = None,
                  snapshots: list[dict] | None = None) -> str:
    """Write (or update) the XMP sidecar next to `image_path`.  Returns its path.

    Optional keyword fields (`protected`, `iptc`, `gps`, `snapshots`) preserve any
    previously stored values from an existing sidecar when left as ``None``; pass
    explicit values (or ``{}`` / ``[]``) to overwrite or clear them.

    Unknown third-party RDF descriptions and foreign XMP properties (such as
    Lightroom ``crs:*`` or Nikon ``ast:*`` blocks) present in an existing sidecar
    are preserved verbatim.  Serialized per process so concurrent UI autosave /
    batch auto-edit writes cannot lose each other's rating/label/adjustments.
    """
    sp = _target_sidecar_path(image_path)
    with _SIDECAR_WRITE_LOCK:
        with _sidecar_file_lock(sp):
            return _write_sidecar_locked(
                image_path, adjustments, rating, label, orientation,
                protected=protected, iptc=iptc, gps=gps, snapshots=snapshots,
            )


class _sidecar_file_lock:
    """Best-effort cross-process lock for a sidecar write (atomic lock file).

    In-process writes are serialized by _SIDECAR_WRITE_LOCK; batch exports and a
    second app instance can still race on the same file.  A short-lived sibling
    `.lock` file guards read-modify-write and is removed in a finally block;
    locks older than 30 s are treated as stale after a crash.
    """

    def __init__(self, sp: str, timeout: float = 10.0, stale_after: float = 30.0):
        self.lock_path = sp + ".lock"
        self.timeout = timeout
        self.stale_after = stale_after
        self.fd = None

    def __enter__(self):
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                try:
                    os.write(fd, str(os.getpid()).encode("ascii"))
                except OSError:
                    pass
                self.fd = fd
                return self
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.lock_path) > self.stale_after:
                        os.remove(self.lock_path)
                        continue
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise OSError(f"Timed out waiting for sidecar write lock: {self.lock_path}")
                time.sleep(0.02)
            except OSError:
                # Read-only directories etc.: let the atomic replace fail normally.
                return self

    def __exit__(self, exc_type, exc, tb):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None
            try:
                os.remove(self.lock_path)
            except OSError:
                pass
        return False


def _write_sidecar_locked(image_path: str, adjustments: dict | None,
                          rating: int | None, label: int | None,
                          orientation: int | None, *,
                          protected: bool | None,
                          iptc: dict | None,
                          gps: dict | None,
                          snapshots: list[dict] | None) -> str:
    sp = _target_sidecar_path(image_path)
    existing_sp = find_sidecar(image_path)
    existing_text = ""
    if existing_sp:
        try:
            existing_text = _read_sidecar_text(existing_sp)
        except OSError:
            existing_text = ""
    extra_ns, foreign_blocks = _extract_foreign_xmp(existing_text)
    prev = read_sidecar(image_path) if existing_sp else None
    if existing_sp and prev is not None and prev.get("partial"):
        # Never silently rewrite a malformed hand-edited/third-party sidecar
        # into a lossy clean copy. Preserve the original bytes alongside it first.
        try:
            with open(existing_sp, "rb") as fh:
                raw_bad = fh.read()
            with open(existing_sp + ".bad", "wb") as fh:
                fh.write(raw_bad)
        except OSError:
            pass
        raise OSError(
            f"XMP sidecar is not well-formed XML; refusing to overwrite it "
            f"(backup saved as {os.path.basename(existing_sp)}.bad)"
        )
    if adjustments is None and prev is not None and prev.get("adjustments") is not None:
        adjustments = prev.get("adjustments")
    if rating is None and prev is not None and prev.get("rating") is not None:
        rating = prev.get("rating")
    if label is None and prev is not None and prev.get("label") is not None:
        label = prev.get("label")
    if protected is None and prev is not None:
        protected = prev.get("protected")
    if iptc is None and prev is not None:
        iptc = prev.get("iptc")
    if gps is None and prev is not None:
        gps = prev.get("gps")
    if snapshots is None and prev is not None:
        snapshots = prev.get("snapshots")
    foreign_label = None
    if prev is not None:
        foreign_label = prev.get("foreign_label")
    if foreign_label is None and existing_text:
        m_lbl = re.search(r"xmp:Label=[\"']([^\"']+)[\"']", existing_text)
        if m_lbl and _label_name_to_idx(m_lbl.group(1)) is None:
            foreign_label = m_lbl.group(1)
    if orientation is None:
        orientation = prev.get("orientation") if prev is not None else None
    if gps is not None:
        gps = _sanitize_gps_dict(gps)
    if iptc is not None:
        try:
            _ip = normalize_iptc(iptc)
            _ip = {k: ([_xml_safe_text(x) for x in v] if isinstance(v, list)
                       else _xml_safe_text(v)) for k, v in _ip.items()}
            iptc = _ip
        except Exception:
            iptc = _xml_safe_text(iptc)

    adj = normalize(adjustments) if adjustments is not None else None
    try:
        rating = 0 if rating is None else max(0, min(5, int(rating)))
    except (TypeError, ValueError):
        rating = 0
    try:
        label = 0 if label is None else max(0, min(len(LABEL_NAMES), int(label)))
    except (TypeError, ValueError):
        label = 0
    if orientation is None:
        orientation = 0
    try:
        orientation = int(orientation)
    except (TypeError, ValueError):
        orientation = 0
    if snapshots is not None and not isinstance(snapshots, list):
        snapshots = []
    if snapshots:
        snapshots = [s for s in snapshots if isinstance(s, dict)][:100]
    label_name = LABEL_NAMES[label - 1] if 1 <= label <= len(LABEL_NAMES) else ""
    if not label_name and label in (None, 0) and foreign_label:
        label_name = _xml_safe_text(foreign_label)
    mime = _MIME_BY_EXT.get(os.path.splitext(image_path)[1].lower(), "image/x-nikon-nef")
    ns_extra_str = "".join(f' xmlns:{p}={quoteattr(u)}' for p, u in sorted(extra_ns.items()))
    parts = []
    parts.append('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>')
    parts.append('<rdf:RDF xmlns:rdf="%s" xmlns:xmp="%s" xmlns:dc="%s" '
                 'xmlns:photoshop="%s" xmlns:exif="%s" '
                 'xmlns:sdc="%s" xmlns:mdat="%s" xmlns:darkframe="%s"%s>'
                 % (NS_RDF, NS_XMP, NS_DC, NS_PHOTOSHOP, NS_EXIF,
                    NS_NIKON_SDC, NS_NIKON_MDAT, NS_DARKFRAME, ns_extra_str))
    # --- standard XMP (readable by Lightroom, digiKam, exiftool...)
    parts.append('  <rdf:Description rdf:about="" xmp:Rating="%d"%s>'
                 % (rating, (' xmp:Label="%s"' % escape(_xml_safe_text(label_name))) if label_name else ""))
    parts.append('    <dc:format>%s</dc:format>' % mime)
    parts.append('    <xmp:CreatorTool>%s %s</xmp:CreatorTool>' % ("Darkframe", DARKFRAME_APP_VERSION))
    if has_iptc(iptc):
        ip = normalize_iptc(iptc)
        if ip["title"]:
            parts.append('    <dc:title><rdf:Alt><rdf:li xml:lang="x-default">%s</rdf:li></rdf:Alt></dc:title>'
                         % escape(ip["title"]))
        if ip["description"]:
            parts.append('    <dc:description><rdf:Alt><rdf:li xml:lang="x-default">%s</rdf:li></rdf:Alt></dc:description>'
                         % escape(ip["description"]))
        if ip["keywords"]:
            lis = "".join(f"<rdf:li>{escape(k)}</rdf:li>" for k in ip["keywords"])
            parts.append(f'    <dc:subject><rdf:Bag>{lis}</rdf:Bag></dc:subject>')
        if ip["creator"]:
            parts.append('    <dc:creator><rdf:Seq><rdf:li>%s</rdf:li></rdf:Seq></dc:creator>'
                         % escape(ip["creator"]))
        if ip["copyright"]:
            parts.append('    <dc:rights><rdf:Alt><rdf:li xml:lang="x-default">%s</rdf:li></rdf:Alt></dc:rights>'
                         % escape(ip["copyright"]))
        for field, tag in (("headline", "Headline"), ("credit", "Credit"),
                           ("city", "City"), ("state", "State"), ("country", "Country")):
            if ip[field]:
                parts.append(f'    <photoshop:{tag}>{escape(ip[field])}</photoshop:{tag}>')
    if isinstance(gps, dict) and gps.get("lat") is not None and gps.get("lon") is not None:
        parts.append('    <exif:GPSLatitude>%s</exif:GPSLatitude>' % _format_xmp_gps_coord(float(gps["lat"]), True))
        parts.append('    <exif:GPSLongitude>%s</exif:GPSLongitude>' % _format_xmp_gps_coord(float(gps["lon"]), False))
        if gps.get("alt") is not None:
            alt_rat, alt_ref = _format_xmp_gps_alt(float(gps["alt"]))
            parts.append('    <exif:GPSAltitude>%s</exif:GPSAltitude>' % alt_rat)
            parts.append('    <exif:GPSAltitudeRef>%s</exif:GPSAltitudeRef>' % alt_ref)
    parts.append('  </rdf:Description>')
    # --- preserved third-party RDF descriptions / foreign XMP metadata
    for block in foreign_blocks:
        parts.append(block)
    # --- Nikon mdat interoperability (rating/label/orientation)
    parts.append('  <rdf:Description rdf:about="core-nine-tags/1.0">')
    parts.append('    <mdat:label>%d</mdat:label>' % label)
    parts.append('    <mdat:rating>%d</mdat:rating>' % rating)
    parts.append('    <mdat:orientation>%d</mdat:orientation>' % int(orientation))
    parts.append('  </rdf:Description>')
    # --- interoperability header
    parts.append('  <rdf:Description rdf:about="core-sidear-tags/1.0">')
    parts.append('    <sdc:about>nikon sidecar/1.0</sdc:about>')
    parts.append('    <sdc:version>%s</sdc:version>' % SIDECAR_TEMPLATE_VERSION)
    parts.append('    <sdc:appname>Darkframe</sdc:appname>')
    parts.append('    <sdc:appversion>%s</sdc:appversion>' % DARKFRAME_APP_VERSION)
    parts.append('  </rdf:Description>')
    # --- our payload
    parts.append('  <rdf:Description rdf:about="darkframe-adjustments/1.0">')
    parts.append('    <darkframe:version>%d</darkframe:version>' % 2)
    if protected is not None:
        parts.append('    <darkframe:Protected>%s</darkframe:Protected>' % ("true" if protected else "false"))
    if adj is not None:
        parts.append('    <darkframe:Adjustments xml:space="preserve">%s</darkframe:Adjustments>'
                     % _xml_json(adj))
    if isinstance(gps, dict) and gps.get("lat") is not None and gps.get("lon") is not None:
        parts.append('    <darkframe:GPS xml:space="preserve">%s</darkframe:GPS>' % _xml_json(gps))
    if snapshots:
        parts.append('    <darkframe:Snapshots xml:space="preserve">%s</darkframe:Snapshots>'
                     % _xml_json(snapshots))
    parts.append('  </rdf:Description>')
    parts.append('</rdf:RDF>')
    data = "\n".join(parts) + "\n"
    tmp = f"{sp}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(data)
        os.replace(tmp, sp)
        # Only remove legacy alternates when writing the canonical <stem>.xmp.
        # Never delete a dedicated <file>.xmp (it is the preferred target above)
        # or a shared canonical sidecar when writing a dedicated file's sidecar.
        base, _ext = os.path.splitext(image_path)
        canonical_key = os.path.normcase(os.path.abspath(sidecar_path(image_path)))
        target_key = os.path.normcase(os.path.abspath(sp))
        if target_key == canonical_key:
            for alt in (image_path + ".xmp", image_path + ".XMP"):
                try:
                    if os.path.normcase(os.path.abspath(alt)) != target_key and os.path.exists(alt):
                        os.remove(alt)
                except OSError:
                    pass
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    return sp


# ---------------------------------------------------------------------------
# IPTC / XMP Metadata Presets
# ---------------------------------------------------------------------------

def iptc_presets_dir():
    from pathlib import Path
    from ..app_paths import app_data_root
    p = Path(app_data_root()) / "IptcPresets"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def list_iptc_presets() -> list[dict]:
    out = []
    try:
        files = sorted(iptc_presets_dir().glob("*.json"))
    except OSError:
        return []
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                continue
            nm = d.get("name")
            if not isinstance(nm, str) or not nm.strip():
                nm = f.stem
            out.append({"name": nm.strip(), "path": str(f)})
        except Exception:
            continue
    return out


def save_iptc_preset(name: str, iptc: dict):
    name = str(name or "IPTC Preset").strip()[:160] or "IPTC Preset"
    safe = "".join(c if c.isalnum() or c in " -_()" else "_" for c in name).strip()[:100] or "IPTC Preset"
    f = iptc_presets_dir() / f"{safe}.json"
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = json.dumps({"name": name, "iptc": normalize_iptc(iptc)}, indent=1)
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


def load_iptc_preset(path: str) -> dict:
    from pathlib import Path
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(d, dict):
        return normalize_iptc(d.get("iptc", d))
    return empty_iptc()


def delete_iptc_preset(path: str) -> None:
    from pathlib import Path
    try:
        Path(path).unlink()
    except OSError:
        pass


def delete_sidecar(image_path: str) -> bool:
    base, _ = os.path.splitext(image_path)
    candidates = [
        sidecar_path(image_path), image_path + ".xmp", image_path + ".XMP",
        base + ".xmp", base + ".XMP",
    ]
    seen: set[str] = set()
    removed = False
    for sp in candidates:
        key = os.path.normcase(os.path.abspath(sp))
        if key in seen:
            continue
        seen.add(key)
        if os.path.exists(sp):
            try:
                os.remove(sp)
                removed = True
            except OSError:
                pass
    return removed


# ---------------------------------------------------------------------------
# Adjustment exchange files
# ---------------------------------------------------------------------------

def save_adjustment_file(path: str, adj: dict) -> None:
    payload = {"format": "darkframe-adjustments", "version": 1,
               "app": "Darkframe", "adjustments": normalize(adj)}
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def load_adjustment_file(path: str) -> dict:
    d = json.loads(open(path, "r", encoding="utf-8").read())
    if isinstance(d, dict) and "adjustments" in d:
        return normalize(d["adjustments"])
    return normalize(d)
