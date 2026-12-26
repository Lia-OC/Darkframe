"""Offline GPX track log parser and EXIF timestamp auto-geotagger.

100% stdlib XML parsing; zero network imports and zero URLs.
"""
from __future__ import annotations

import bisect
import datetime as dt
import math
import os
import re
import xml.etree.ElementTree as ET
from typing import Iterable

from ..model import sidecar as SC
from .rawio import read_metadata

_EXIF_DT_RE = re.compile(r"^(\d{4}):(\d{2}):(\d{2})\s+(\d{2}):(\d{2}):(\d{2})$")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _parse_iso_utc(text: str) -> float | None:
    """Parse an ISO-8601 GPX timestamp into a UTC POSIX timestamp."""
    s = (text or "").strip()
    if not s:
        return None
    if s.endswith("Z") or s.endswith("z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
    except ValueError:
        # Handle fractional seconds with >6 digits
        m = re.match(r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d+))?(.*)$", s)
        if not m:
            return None
        frac = ("." + m.group(2)[:6]) if m.group(2) else ""
        tz = m.group(3) or "+00:00"
        try:
            parsed = dt.datetime.fromisoformat(m.group(1) + frac + tz)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    try:
        return parsed.astimezone(dt.timezone.utc).timestamp()
    except (OverflowError, OSError, ValueError):
        return None


def _parse_exif_dt(text: str, tz_offset_hours: float = 0.0) -> float | None:
    """Convert EXIF 'YYYY:MM:DD HH:MM:SS' camera local time to UTC POSIX timestamp."""
    m = _EXIF_DT_RE.match((text or "").strip())
    if not m:
        return None
    y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
    try:
        tz = dt.timezone(dt.timedelta(hours=float(tz_offset_hours)))
        stamp = dt.datetime(y, mo, d, hh, mm, ss, tzinfo=tz)
        return stamp.astimezone(dt.timezone.utc).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def parse_gpx(gpx_path: str) -> list[dict]:
    """Parse a local `.gpx` file into chronologically sorted trackpoints.

    Each entry is ``{"lat": float, "lon": float, "alt": float | None, "ts": float, "time": str}``.
    Reads ``<trkpt>`` elements first, falling back to ``<rtept>`` or ``<wpt>`` if none exist.
    """
    tree = ET.parse(gpx_path)
    root = tree.getroot()

    def collect(point_tag: str) -> list[dict]:
        pts: list[dict] = []
        for el in root.iter():
            if _local(el.tag) != point_tag:
                continue
            lat_s = el.attrib.get("lat")
            lon_s = el.attrib.get("lon")
            if lat_s is None or lon_s is None:
                continue
            try:
                lat = float(lat_s)
                lon = float(lon_s)
            except ValueError:
                continue
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                continue
            alt = None
            t_str = ""
            for child in el:
                cname = _local(child.tag)
                if cname == "ele" and (child.text or "").strip():
                    try:
                        ele = float(child.text.strip())
                        if math.isfinite(ele):
                            alt = round(ele, 1)
                    except (TypeError, ValueError, OverflowError):
                        pass
                elif cname == "time" and (child.text or "").strip():
                    t_str = child.text.strip()
            ts = _parse_iso_utc(t_str)
            if ts is None:
                continue
            pts.append({"lat": round(lat, 6), "lon": round(lon, 6), "alt": alt, "ts": ts, "time": t_str})
        return pts

    pts = collect("trkpt")
    if not pts:
        pts = collect("rtept") or collect("wpt")
    pts.sort(key=lambda p: p["ts"])
    return pts


def interpolate_position(trackpoints: list[dict], timestamp: float, max_gap_s: float = 1800.0) -> dict | None:
    """Find or linearly interpolate GPS position for UTC `timestamp` from sorted `trackpoints`.

    Returns ``{"lat": float, "lon": float, "alt": float | None}`` or ``None`` if outside `max_gap_s`.
    """
    if not trackpoints:
        return None
    ts_list = [p["ts"] for p in trackpoints]
    idx = bisect.bisect_left(ts_list, timestamp)
    gap_lim = max(0.0, float(max_gap_s))

    if idx == 0:
        p = trackpoints[0]
        if abs(p["ts"] - timestamp) <= gap_lim:
            return {"lat": p["lat"], "lon": p["lon"], "alt": p["alt"]}
        return None
    if idx >= len(trackpoints):
        p = trackpoints[-1]
        if abs(timestamp - p["ts"]) <= gap_lim:
            return {"lat": p["lat"], "lon": p["lon"], "alt": p["alt"]}
        return None

    p0 = trackpoints[idx - 1]
    p1 = trackpoints[idx]
    span = p1["ts"] - p0["ts"]
    if span <= 1e-6:
        return {"lat": p0["lat"], "lon": p0["lon"], "alt": p0["alt"]}
    # If the track itself has a huge gap, allow snapping only if close to one endpoint
    if span > gap_lim * 2.0:
        d0 = abs(timestamp - p0["ts"])
        d1 = abs(p1["ts"] - timestamp)
        if min(d0, d1) > gap_lim:
            return None
        nearest = p0 if d0 <= d1 else p1
        return {"lat": nearest["lat"], "lon": nearest["lon"], "alt": nearest["alt"]}

    t = (timestamp - p0["ts"]) / span
    lat = p0["lat"] + (p1["lat"] - p0["lat"]) * t
    # Handle antimeridian wraparound cleanly
    dlon = p1["lon"] - p0["lon"]
    if dlon > 180.0:
        dlon -= 360.0
    elif dlon < -180.0:
        dlon += 360.0
    lon = p0["lon"] + dlon * t
    if lon > 180.0:
        lon -= 360.0
    elif lon < -180.0:
        lon += 360.0
    if p0["alt"] is not None and p1["alt"] is not None:
        alt = round(p0["alt"] + (p1["alt"] - p0["alt"]) * t, 1)
    else:
        alt = p0["alt"] if t < 0.5 else p1["alt"]
    return {"lat": round(lat, 6), "lon": round(lon, 6), "alt": alt}


def geotag_images(paths: Iterable[str], gpx_path: str, tz_offset_hours: float = 0.0,
                  max_gap_s: float = 1800.0, catalog=None, write_sidecars: bool = True) -> dict:
    """Match image EXIF timestamps to a GPX track log and persist GPS coordinates.

    Writes matched GPS coordinates to each image's XMP sidecar (when `write_sidecars=True`)
    and updates `catalog` (when provided).

    Returns::

        {
            "matched": {path: {"lat": ..., "lon": ..., "alt": ...}, ...},
            "unmatched": [path, ...],
            "trackpoint_count": int,
            "errors": [str, ...],
        }
    """
    pts = parse_gpx(gpx_path)
    matched: dict[str, dict] = {}
    unmatched: list[str] = []
    errors: list[str] = []

    for raw_path in paths:
        p = str(raw_path)
        if not os.path.isfile(p):
            errors.append(f"{p}: file does not exist")
            continue
        try:
            meta = read_metadata(p)
            if meta.get("datetime_from_mtime"):
                # File mtime is a UTC epoch timestamp, not camera-local EXIF time;
                # don't apply the camera timezone offset to it.
                try:
                    ts = os.path.getmtime(p)
                except OSError:
                    ts = None
            else:
                ts = _parse_exif_dt(meta.get("datetime", ""), tz_offset_hours=tz_offset_hours)
            if ts is None:
                unmatched.append(p)
                continue
            pos = interpolate_position(pts, ts, max_gap_s=max_gap_s)
            if pos is None:
                unmatched.append(p)
                continue
            if write_sidecars:
                SC.write_sidecar(p, gps=pos)
            if catalog is not None:
                catalog.update_meta(p, gps_lat=pos["lat"], gps_lon=pos["lon"], gps_alt=pos.get("alt"))
            matched[p] = pos
        except Exception as e:  # noqa: BLE001
            errors.append(f"{p}: {e}")

    return {
        "matched": matched,
        "unmatched": unmatched,
        "trackpoint_count": len(pts),
        "errors": errors,
    }
