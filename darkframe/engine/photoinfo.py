"""Export file metadata ("Photo Info") as CSV or tab-separated text."""
from __future__ import annotations

import csv
import os

from ..model import sidecar as SC
from .rawio import read_metadata

INFO_COLUMNS: list[tuple[str, str]] = [
    ("File", "file"),
    ("Camera", "camera"),
    ("Lens", "lens"),
    ("Date Shot", "datetime"),
    ("Shutter", "shutter"),
    ("Aperture", "aperture"),
    ("ISO", "iso"),
    ("Focal (mm)", "focal_mm"),
    ("Exposure Program", "exposure_program"),
    ("Metering", "metering_mode"),
    ("Exposure Bias (EV)", "exposure_bias"),
    ("Picture Control", "pc_camera"),
    ("Active D-Lighting", "adl_camera"),
    ("Rating", "rating"),
    ("Label", "label_name"),
    ("Title", "iptc_title"),
    ("Keywords", "iptc_keywords"),
    ("Creator", "iptc_creator"),
    ("GPS Lat", "gps_lat"),
    ("GPS Lon", "gps_lon"),
    ("Dimensions", "image_size"),
    ("Bytes", "bytes"),
]


def photo_info_rows(paths: list[str]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        try:
            m = read_metadata(p)
        except Exception:  # noqa: BLE001 - one bad file must not stop the list
            m = {"file": os.path.basename(p)}
        try:
            side = SC.read_sidecar(p) or {}
        except Exception:  # noqa: BLE001
            side = {}
        m["rating"] = side.get("rating") or 0
        try:
            lbl = int(side.get("label") or 0)
        except (TypeError, ValueError, OverflowError):
            lbl = 0
        m["label_name"] = SC.LABEL_DISPLAY[lbl] if 1 <= lbl < len(SC.LABEL_DISPLAY) else ""
        ip = SC.normalize_iptc(side.get("iptc"))
        m["iptc_title"] = ip["title"]
        m["iptc_keywords"] = "; ".join(ip["keywords"])
        m["iptc_creator"] = ip["creator"] or m.get("artist", "")
        gps = side.get("gps")
        if isinstance(gps, dict) and gps.get("lat") is not None and gps.get("lon") is not None:
            m["gps_lat"] = gps["lat"]
            m["gps_lon"] = gps["lon"]
        rows.append({k: m.get(k, "") for _, k in INFO_COLUMNS})
    return rows


def write_photo_info(paths: list[str], dest_path: str) -> str:
    """Write CSV when dest_path ends with .csv, else tab-separated text."""
    rows = photo_info_rows(paths)
    as_csv = dest_path.lower().endswith(".csv")
    delim = "," if as_csv else "\t"
    dest_abs = os.path.normcase(os.path.abspath(dest_path))
    for src in paths:
        try:
            if os.path.normcase(os.path.abspath(str(src))) == dest_abs:
                raise ValueError("Photo Info destination must not be one of the source images")
        except OSError:
            pass
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)) or ".", exist_ok=True)
    tmp = dest_path + f".{os.getpid()}.tmp"
    try:
        with open(tmp, "w", newline="", encoding="utf-8-sig" if as_csv else "utf-8") as fh:
            w = csv.writer(fh, delimiter=delim)
            w.writerow([title for title, _ in INFO_COLUMNS])
            for r in rows:
                vals = []
                for _, k in INFO_COLUMNS:
                    v = r.get(k)
                    if v is None:
                        vals.append("")
                    elif isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
                        # Neutralize spreadsheet formula injection from metadata text.
                        vals.append("'" + v)
                    else:
                        vals.append(v)
                w.writerow(vals)
        os.replace(tmp, dest_path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    return dest_path
