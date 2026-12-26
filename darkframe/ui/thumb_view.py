"""Thumbnail grid & list: model with background loading, stacking, burst grouping,
filter/sort, and thumbnail card/row delegates.
"""
from __future__ import annotations

from collections import OrderedDict
import datetime as _dt
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import (QAbstractListModel, QMimeData, QModelIndex, QRect, QRectF,
                            QSize, Qt, QTimer, QUrl, Signal, Slot)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import QAbstractItemView, QListView, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from ..engine.thumbs import get_thumbnail
from ..logging_setup import get_logger
from ..model import adjustments as A
from ..model.catalog import FileRecord
from ..model.sidecar import LABEL_COLORS
from .theme import ACCENT_AMBER, BG_BASE, BG_CANVAS, TEXT_MUTED, current_theme, draw_glyph

_LOG = get_logger("ui.thumb_view")

ROLE_RECORD = Qt.UserRole + 1
ROLE_RATING = Qt.UserRole + 2
ROLE_LABEL = Qt.UserRole + 3
ROLE_PROTECTED = Qt.UserRole + 4
ROLE_IS_RAW = Qt.UserRole + 5
ROLE_PATH = Qt.UserRole + 6
ROLE_STACK_COUNT = Qt.UserRole + 7
ROLE_EDITED = Qt.UserRole + 8
ROLE_BURST_COUNT = Qt.UserRole + 9
ROLE_VOICE_MEMO = Qt.UserRole + 10
ROLE_ROTATION = Qt.UserRole + 11
ROLE_FLIP_H = Qt.UserRole + 12
ROLE_FLIP_V = Qt.UserRole + 13

MIME_DARKFRAME_PATHS = "application/x-darkframe-paths"

SORT_KEYS = {
    "Name": lambda r: (r.name.lower(), ""),
    "Date Shot": lambda r: (r.shot_time or "", r.name.lower()),
    "Date Modified": lambda r: (r.mtime, r.name.lower()),
    "File Size": lambda r: (r.size, r.name.lower()),
    "Rating": lambda r: (r.rating, r.name.lower()),
    "Label": lambda r: (r.label, r.name.lower()),
    "File Type": lambda r: (r.ext, r.name.lower()),
    "Camera Name": lambda r: (r.model or "", r.name.lower()),
    "ISO Sensitivity": lambda r: (r.iso or 0, r.name.lower()),
    "Shutter Speed": lambda r: (r.shutter_s or 0.0, r.name.lower()),
    "Aperture": lambda r: (r.aperture or 0, r.name.lower()),
    "Focal Length": lambda r: (r.focal or 0, r.name.lower()),
    "Lens": lambda r: (r.lens or "", r.name.lower()),
}


def _find_voice_memo_path(image_path: str) -> str | None:
    try:
        from ..model import fileops
        if hasattr(fileops, "find_voice_memo"):
            return fileops.find_voice_memo(image_path)
    except Exception:
        pass
    base, _ = os.path.splitext(image_path)
    for ext in (".wav", ".WAV"):
        cand = base + ext
        if os.path.isfile(cand):
            return cand
    return None


def _record_timestamp(r: FileRecord) -> float:
    st = (r.shot_time or "").strip()
    if st:
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                return _dt.datetime.strptime(st[:19], fmt).timestamp()
            except (ValueError, OSError, OverflowError):
                continue
    try:
        return float(r.mtime or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _compute_edited_and_geom(r: FileRecord) -> tuple[bool, int, bool, bool]:
    raw = r.adjustments
    if not raw:
        return False, 0, False, False
    try:
        adj = A.adjustments_from_json(raw)
        edited = bool(A.modified_sections(adj))
        rot = 0
        fh = False
        fv = False
        if bool((adj.get("enabled") or {}).get("geometry", True)):
            g = adj.get("geometry") or {}
            rot = int(g.get("rotation", 0)) % 360
            fh = bool(g.get("flip_h", False))
            fv = bool(g.get("flip_v", False))
        return edited, rot, fh, fv
    except Exception:
        return False, 0, False, False


def _transform_pixmap(pm: QPixmap, deg: int, flip_h: bool = False, flip_v: bool = False) -> QPixmap:
    deg = int(deg) % 360
    if (deg == 0 and not flip_h and not flip_v) or pm.isNull():
        return pm
    tf = QTransform()
    if deg:
        tf.rotate(deg)
    if flip_h or flip_v:
        tf = tf * QTransform.fromScale(-1.0 if flip_h else 1.0, -1.0 if flip_v else 1.0)
    return pm.transformed(tf, Qt.SmoothTransformation)


class ThumbListModel(QAbstractListModel):
    thumbLoaded = Signal(int, str, object)  # epoch, path, rgb_u8_or_none
    thumbReady = Signal(int)                # row index updated (for guaranteed viewport repaint)
    selectionChanged = Signal()

    _MAX_PIXMAPS = 800

    def __init__(self, parent=None):
        super().__init__(parent)
        self._all: list[FileRecord] = []
        self._rows: list[FileRecord] = []
        self._pixmaps: OrderedDict[str, QPixmap] = OrderedDict()
        self._pending: set[tuple[int, str]] = set()
        self._failed: set[str] = set()
        self._epoch: int = 0
        self._edited_cache: dict[str, bool] = {}
        self._rot_cache: dict[str, int] = {}
        self._flip_h_cache: dict[str, bool] = {}
        self._flip_v_cache: dict[str, bool] = {}
        self._voice_cache: dict[str, str | None] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="thumbs")
        self._thumb_size = 160
        self._placeholder = self._make_placeholder()
        self.sort_key = "Name"
        self.sort_desc = False
        self.stack_mode = "off"          # "off" | "raw_jpeg"
        self.group_bursts = False
        self.burst_interval_s = 5.0
        self._stack_counts: dict[str, int] = {}
        self._stack_members: dict[str, list[str]] = {}
        self._burst_counts: dict[str, int] = {}
        self._burst_members: dict[str, list[str]] = {}
        self.filter_state = {"type": "all", "rating": None, "label": None,
                             "protect": None, "text": ""}
        self.thumbLoaded.connect(self._on_thumb_loaded, Qt.QueuedConnection)

    def _make_placeholder(self):
        t = current_theme()
        pm = QPixmap(self._thumb_size, self._thumb_size)
        pm.fill(QColor(t["bg_card"]))
        p = QPainter(pm)
        p.setPen(QColor(t["border_subtle"]))
        p.drawRect(0, 0, pm.width() - 1, pm.height() - 1)
        p.end()
        return pm

    def refresh_theme(self):
        self._placeholder = self._make_placeholder()
        if self._rows:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self._rows) - 1, 0), [Qt.DecorationRole])

    def _populate_caches(self):
        self._edited_cache.clear()
        self._rot_cache.clear()
        self._flip_h_cache.clear()
        self._flip_v_cache.clear()
        self._voice_cache.clear()
        self._failed.clear()
        for r in self._all:
            ed, rot, fh, fv = _compute_edited_and_geom(r)
            self._edited_cache[r.path] = ed
            self._rot_cache[r.path] = rot
            self._flip_h_cache[r.path] = fh
            self._flip_v_cache[r.path] = fv
            self._voice_cache[r.path] = _find_voice_memo_path(r.path)

    def set_records(self, records: list[FileRecord]):
        self.beginResetModel()
        self._epoch += 1
        self._pending.clear()
        self._all = list(records)
        self._populate_caches()
        self._apply()
        self.endResetModel()

    def set_records_and_filter(self, records: list[FileRecord], filter_state: dict):
        """Atomic single-reset update of records + filter (prevents double QListView reset)."""
        self.beginResetModel()
        self._epoch += 1
        self._pending.clear()
        self._all = list(records)
        self.filter_state.update(filter_state)
        self._populate_caches()
        self._apply()
        self.endResetModel()

    def set_edited(self, path: str, is_edited: bool):
        self._edited_cache[path] = bool(is_edited)
        row = self.row_for_path(path)
        if row >= 0:
            idx = self.index(row)
            self.dataChanged.emit(idx, idx, [ROLE_EDITED])
            self.thumbReady.emit(row)

    def append_records(self, records: list[FileRecord]) -> bool:
        """Append a streamed batch of records during incremental folder scanning.

        Uses incremental ``beginInsertRows`` when appending in ascending Name order
        without stacking/burst-grouping so QListView scroll position & selection
        stay completely intact while scanning large folders.

        Returns ``True`` if a full model reset occurred, ``False`` otherwise.
        """
        if not records:
            return False
        existing = {r.path for r in self._all}
        fresh: list[FileRecord] = []
        for r in records:
            if r.path in existing:
                continue
            existing.add(r.path)
            fresh.append(r)
        if not fresh:
            return False

        can_fast_append = (
            self.stack_mode == "off"
            and not self.group_bursts
            and self.sort_key == "Name"
            and not self.sort_desc
        )
        if can_fast_append:
            new_rows: list[FileRecord] = []
            for r in fresh:
                self._all.append(r)
                ed, rot, fh, fv = _compute_edited_and_geom(r)
                self._edited_cache[r.path] = ed
                self._rot_cache[r.path] = rot
                self._flip_h_cache[r.path] = fh
                self._flip_v_cache[r.path] = fv
                self._voice_cache[r.path] = _find_voice_memo_path(r.path)
                if self._matches(r):
                    new_rows.append(r)
            if not new_rows:
                return False
            new_rows.sort(key=lambda r: r.name.lower())
            last_name = self._rows[-1].name.lower() if self._rows else ""
            if not self._rows or new_rows[0].name.lower() >= last_name:
                start = len(self._rows)
                self.beginInsertRows(QModelIndex(), start, start + len(new_rows) - 1)
                self._rows.extend(new_rows)
                self.endInsertRows()
                return False
            # Batch wasn't in tail order — fall through to full resort
            self.beginResetModel()
            self._apply()
            self.endResetModel()
            return True

        self.beginResetModel()
        for r in fresh:
            self._all.append(r)
            ed, rot, fh, fv = _compute_edited_and_geom(r)
            self._edited_cache[r.path] = ed
            self._rot_cache[r.path] = rot
            self._flip_h_cache[r.path] = fh
            self._flip_v_cache[r.path] = fv
            self._voice_cache[r.path] = _find_voice_memo_path(r.path)
        self._apply()
        self.endResetModel()
        return True

    def set_rotation(self, path: str, deg: int):
        self._rot_cache[path] = int(deg) % 360
        row = self.row_for_path(path)
        if row >= 0:
            idx = self.index(row)
            self.dataChanged.emit(idx, idx, [ROLE_ROTATION, Qt.DecorationRole])
            self.thumbReady.emit(row)

    def set_flip(self, path: str, flip_h: bool, flip_v: bool):
        self._flip_h_cache[path] = bool(flip_h)
        self._flip_v_cache[path] = bool(flip_v)
        row = self.row_for_path(path)
        if row >= 0:
            idx = self.index(row)
            self.dataChanged.emit(idx, idx, [ROLE_FLIP_H, ROLE_FLIP_V, Qt.DecorationRole])
            self.thumbReady.emit(row)

    def rotation_for(self, path: str) -> int:
        return int(self._rot_cache.get(path, 0))

    def flip_for(self, path: str) -> tuple[bool, bool]:
        return bool(self._flip_h_cache.get(path, False)), bool(self._flip_v_cache.get(path, False))

    def voice_memo_for(self, path: str) -> str | None:
        if path in self._voice_cache:
            return self._voice_cache[path]
        memo = _find_voice_memo_path(path)
        self._voice_cache[path] = memo
        return memo

    def set_filter(self, **kw):
        self.beginResetModel()
        self.filter_state.update(kw)
        self._apply()
        self.endResetModel()

    def clear_filter(self):
        self.set_filter(type="all", rating=None, label=None, protect=None, text="")

    def set_sort(self, key: str, desc: bool = False):
        if key not in SORT_KEYS:
            key = "Name"
        self.beginResetModel()
        self.sort_key, self.sort_desc = key, desc
        self._apply()
        self.endResetModel()

    def set_stack(self, mode: str):
        """Grouping mode: 'off' or 'raw_jpeg' (RAW + JPEG shots with the same stem as one row)."""
        mode = "raw_jpeg" if mode == "raw_jpeg" else "off"
        if mode == self.stack_mode:
            return
        self.beginResetModel()
        self.stack_mode = mode
        self._apply()
        self.endResetModel()

    def set_group_bursts(self, on: bool, interval_s: float | None = None):
        """Group consecutive burst shots captured within `interval_s` seconds."""
        on = bool(on)
        iv = float(interval_s) if interval_s is not None else self.burst_interval_s
        if on == self.group_bursts and abs(iv - self.burst_interval_s) < 1e-6:
            return
        self.beginResetModel()
        self.group_bursts = on
        self.burst_interval_s = max(0.5, iv)
        self._apply()
        self.endResetModel()

    def stack_members(self, path: str) -> list[str]:
        return list(self._stack_members.get(path, [path]))

    def stack_count(self, path: str) -> int:
        return int(self._stack_counts.get(path, 1))

    def burst_members(self, path: str) -> list[str]:
        return list(self._burst_members.get(path, [path]))

    def burst_count(self, path: str) -> int:
        return int(self._burst_counts.get(path, 1))

    def _matches(self, r: FileRecord) -> bool:
        f = self.filter_state
        if f["type"] != "all":
            if f["type"] == "raw" and not r.is_raw:
                return False
            if f["type"] == "jpeg" and r.ext not in ("jpg", "jpeg", "jpe"):
                return False
            if f["type"] == "tiff" and r.ext not in ("tif", "tiff"):
                return False
            if f["type"] == "png" and r.ext != "png":
                return False
            if f["type"] == "heif" and r.ext not in ("heic", "heif", "hif"):
                return False
            if f["type"] == "webp" and r.ext != "webp":
                return False
            if f["type"] == "avif" and r.ext != "avif":
                return False
            if f["type"] == "image" and not r.is_raw and r.ext not in (
                "jpg", "jpeg", "jpe", "tif", "tiff", "png", "bmp", "webp", "avif", "heic", "heif", "hif"
            ):
                return False
        if f["rating"] is not None:
            rf = int(f["rating"])
            cur_r = int(r.rating or 0)
            if rf == 0:
                if cur_r != 0:
                    return False
            elif cur_r < rf:
                return False
        if f["label"] is not None and int(r.label or 0) != int(f["label"]):
            return False
        if f["protect"] is not None and bool(r.protected) != bool(f["protect"]):
            return False
        if f["text"]:
            q = f["text"].lower()
            hay = " ".join(str(x or "") for x in (r.name, r.camera, r.lens, r.iptc)).lower()
            if q not in hay:
                return False
        return True

    def _apply(self):
        rows = [r for r in self._all if self._matches(r)]
        key = SORT_KEYS.get(self.sort_key, SORT_KEYS["Name"])
        try:
            rows.sort(key=key, reverse=self.sort_desc)
        except TypeError:
            rows.sort(key=lambda r: r.name.lower(), reverse=self.sort_desc)

        self._stack_counts = {}
        self._stack_members = {}
        if self.stack_mode == "raw_jpeg":
            groups: dict[tuple, list[FileRecord]] = {}
            for r in rows:
                gk = ((r.folder or os.path.dirname(r.path)).lower(),
                      os.path.splitext(r.name)[0].lower())
                groups.setdefault(gk, []).append(r)
            out: list[FileRecord] = []
            seen: set[tuple] = set()
            for r in rows:
                gk = ((r.folder or os.path.dirname(r.path)).lower(),
                      os.path.splitext(r.name)[0].lower())
                if gk in seen:
                    continue
                seen.add(gk)
                members = groups[gk]
                if len(members) > 1:
                    rep = next((m for m in members if m.is_raw), members[0])
                    out.append(rep)
                    self._stack_counts[rep.path] = len(members)
                    self._stack_members[rep.path] = [m.path for m in members]
                else:
                    out.append(r)
            rows = out

        self._burst_counts = {}
        self._burst_members = {}
        if self.group_bursts and len(rows) > 1:
            # Group bursts chronologically within burst_interval_s, preserving row order of first rep
            by_time = sorted(rows, key=_record_timestamp)
            burst_rep_for: dict[str, str] = {}
            cur_group: list[FileRecord] = [by_time[0]]
            last_ts = _record_timestamp(by_time[0])
            groups_b: list[list[FileRecord]] = []
            for r in by_time[1:]:
                ts = _record_timestamp(r)
                if abs(ts - last_ts) <= self.burst_interval_s:
                    cur_group.append(r)
                else:
                    groups_b.append(cur_group)
                    cur_group = [r]
                last_ts = ts
            groups_b.append(cur_group)

            for grp in groups_b:
                if len(grp) > 1:
                    rep = grp[0]
                    self._burst_counts[rep.path] = len(grp)
                    self._burst_members[rep.path] = [m.path for m in grp]
                    for m in grp:
                        burst_rep_for[m.path] = rep.path
            out_b: list[FileRecord] = []
            seen_b: set[str] = set()
            for r in rows:
                rep_path = burst_rep_for.get(r.path, r.path)
                if rep_path in seen_b:
                    continue
                seen_b.add(rep_path)
                if rep_path == r.path:
                    out_b.append(r)
                else:
                    rep_rec = next((x for x in rows if x.path == rep_path), r)
                    out_b.append(rep_rec)
            rows = out_b

        self._rows = rows

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._rows)

    def record(self, row: int) -> FileRecord | None:
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None

    def row_for_path(self, path: str) -> int:
        for i, r in enumerate(self._rows):
            if r.path == path:
                return i
        if path:
            import os as _os
            key = _os.path.normcase(_os.path.normpath(path))
            for i, r in enumerate(self._rows):
                if _os.path.normcase(_os.path.normpath(r.path)) == key:
                    return i
        return -1

    def set_thumb_size(self, px: int):
        px = int(px)
        if px == self._thumb_size:
            return
        self.beginResetModel()
        self._epoch += 1
        self._thumb_size = px
        self._pixmaps.clear()
        self._pending.clear()
        self._failed.clear()
        self._placeholder = self._make_placeholder()
        self.endResetModel()

    def thumb_size(self) -> int:
        return self._thumb_size

    def refresh_meta(self, path: str):
        """Update badges (rating/label/protected/edited/rotation/flip) without dropping cached pixmap."""
        row = self.row_for_path(path)
        if row >= 0:
            rec = self._rows[row]
            ed, rot, fh, fv = _compute_edited_and_geom(rec)
            self._edited_cache[path] = ed
            self._rot_cache[path] = rot
            self._flip_h_cache[path] = fh
            self._flip_v_cache[path] = fv
            idx = self.index(row)
            self.dataChanged.emit(idx, idx, [ROLE_RATING, ROLE_LABEL, ROLE_PROTECTED,
                                            ROLE_EDITED, ROLE_ROTATION, ROLE_FLIP_H, ROLE_FLIP_V])
            self.thumbReady.emit(row)

    def invalidate(self, path: str):
        self._pixmaps.pop(path, None)
        self._failed.discard(path)
        self._pending.discard((self._epoch, path))
        row = self.row_for_path(path)
        if row >= 0:
            rec = self._rows[row]
            ed, rot, fh, fv = _compute_edited_and_geom(rec)
            self._edited_cache[path] = ed
            self._rot_cache[path] = rot
            self._flip_h_cache[path] = fh
            self._flip_v_cache[path] = fv
            idx = self.index(row)
            self.dataChanged.emit(idx, idx)
            self.thumbReady.emit(row)

    def request_thumbnail(self, rec: FileRecord | None) -> QPixmap | None:
        """Return cached pixmap or enqueue background load for `rec`."""
        if rec is None:
            return None
        pm = self._pixmaps.get(rec.path)
        if pm is not None:
            self._pixmaps.move_to_end(rec.path)
            return pm
        key = (self._epoch, rec.path)
        if key not in self._pending and rec.path not in self._failed:
            # Bound queued work so scrolling/prefetch bursts cannot starve the
            # few thumbnails that are actually on screen.
            if len(self._pending) >= 64:
                return None
            self._pending.add(key)
            try:
                self._pool.submit(self._load_thumb, self._epoch, rec.path, rec.mtime, rec.size, self._thumb_size)
            except RuntimeError:
                self._pending.discard(key)
        return None

    def prefetch(self, limit: int = 36, start: int = 0):
        """Proactively warm thumbnails for initial/filmstrip rows even before Grid paints."""
        end = min(len(self._rows), max(0, start) + max(1, int(limit)))
        for row in range(max(0, start), end):
            self.request_thumbnail(self._rows[row])

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None
        r = self._rows[index.row()]
        if role == Qt.DisplayRole:
            return r.name
        if role == ROLE_RECORD:
            return r
        if role == ROLE_RATING:
            return r.rating
        if role == ROLE_LABEL:
            return r.label
        if role == ROLE_PROTECTED:
            return r.protected
        if role == ROLE_IS_RAW:
            return r.is_raw
        if role == ROLE_PATH:
            return r.path
        if role == ROLE_STACK_COUNT:
            return int(self._stack_counts.get(r.path, 1))
        if role == ROLE_BURST_COUNT:
            return int(self._burst_counts.get(r.path, 1))
        if role == ROLE_EDITED:
            if r.path not in self._edited_cache:
                ed, rot, fh, fv = _compute_edited_and_geom(r)
                self._edited_cache[r.path] = ed
                self._rot_cache[r.path] = rot
                self._flip_h_cache[r.path] = fh
                self._flip_v_cache[r.path] = fv
            return bool(self._edited_cache[r.path])
        if role == ROLE_VOICE_MEMO:
            return bool(self._voice_cache.get(r.path))
        if role == ROLE_ROTATION:
            if r.path not in self._rot_cache:
                ed, rot, fh, fv = _compute_edited_and_geom(r)
                self._edited_cache[r.path] = ed
                self._rot_cache[r.path] = rot
                self._flip_h_cache[r.path] = fh
                self._flip_v_cache[r.path] = fv
            return int(self._rot_cache.get(r.path, 0))
        if role == ROLE_FLIP_H:
            if r.path not in self._flip_h_cache:
                ed, rot, fh, fv = _compute_edited_and_geom(r)
                self._edited_cache[r.path] = ed
                self._rot_cache[r.path] = rot
                self._flip_h_cache[r.path] = fh
                self._flip_v_cache[r.path] = fv
            return bool(self._flip_h_cache.get(r.path, False))
        if role == ROLE_FLIP_V:
            if r.path not in self._flip_v_cache:
                ed, rot, fh, fv = _compute_edited_and_geom(r)
                self._edited_cache[r.path] = ed
                self._rot_cache[r.path] = rot
                self._flip_h_cache[r.path] = fh
                self._flip_v_cache[r.path] = fv
            return bool(self._flip_v_cache.get(r.path, False))
        if role == Qt.DecorationRole:
            pm = self.request_thumbnail(r)
            return pm if pm is not None else self._placeholder
        if role == Qt.ToolTipRole:
            parts = [r.name]
            if r.camera:
                parts.append(r.camera)
            if r.shutter:
                parts.append(f"{r.shutter}  f/{r.aperture}  ISO {r.iso}  {r.focal} mm")
            parts.append(f"{r.width}×{r.height}  {r.size / 1e6:.1f} MB")
            return "\n".join(parts)
        return None

    def flags(self, index: QModelIndex):
        base = super().flags(index)
        if index.isValid():
            return base | Qt.ItemIsDragEnabled
        return base

    def mimeTypes(self) -> list[str]:
        return ["text/uri-list", MIME_DARKFRAME_PATHS]

    def mimeData(self, indexes) -> QMimeData:
        md = QMimeData()
        seen: set[str] = set()
        paths: list[str] = []
        urls: list[QUrl] = []
        for idx in indexes:
            if not idx.isValid():
                continue
            p = idx.data(ROLE_PATH)
            if p and p not in seen:
                seen.add(p)
                paths.append(p)
                urls.append(QUrl.fromLocalFile(p))
        if urls:
            md.setUrls(urls)
            md.setData(MIME_DARKFRAME_PATHS, json.dumps(paths).encode("utf-8"))
        return md

    def shutdown(self, wait: bool = True):
        """Cancel pending thumbnail jobs and cleanly join worker threads before destruction."""
        self._epoch += 1
        self._pending.clear()
        try:
            self._pool.shutdown(wait=wait, cancel_futures=True)
        except Exception as e:
            _LOG.debug("Thumb pool shutdown ignored: %s", e)

    def _load_thumb(self, epoch: int, path: str, mtime: float, size: int, max_side: int):
        if epoch != self._epoch:
            return
        try:
            arr = get_thumbnail(path, mtime, size, max_side=max_side)
        except Exception as e:
            _LOG.debug("Thumbnail decode failed for %s: %s", path, e)
            arr = None
        if epoch != self._epoch:
            return
        try:
            self.thumbLoaded.emit(epoch, path, arr)
        except RuntimeError:
            pass

    @Slot(int, str, object)
    def _on_thumb_loaded(self, epoch: int, path: str, arr):
        self._pending.discard((epoch, path))
        if epoch != self._epoch:
            return
        if arr is None or getattr(arr, "size", 0) == 0:
            self._failed.add(path)
            return
        arr = np.ascontiguousarray(arr[..., :3] if arr.ndim == 3 else np.repeat(arr[..., None], 3, axis=2),
                                   dtype=np.uint8)
        h, w = arr.shape[:2]
        img = QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pm = QPixmap.fromImage(img)
        if pm.isNull():
            self._failed.add(path)
            return
        self._pixmaps[path] = pm
        self._pixmaps.move_to_end(path)
        while len(self._pixmaps) > self._MAX_PIXMAPS:
            self._pixmaps.popitem(last=False)
        row = self.row_for_path(path)
        if row >= 0:
            idx = self.index(row)
            # Empty roles list ensures QListView IconMode + custom delegate always repaints
            self.dataChanged.emit(idx, idx)
            self.thumbReady.emit(row)


def _draw_pill_badge(p: QPainter, x: float, y: float, w: float, h: float,
                     bg: QColor, border: QColor | None = None) -> QRectF:
    r = QRectF(x, y, w, h)
    p.setBrush(bg)
    p.setPen(QPen(border, 0.9) if border else Qt.NoPen)
    p.drawRoundedRect(r, 2.5, 2.5)
    return r


class ThumbDelegate(QStyledItemDelegate):
    """Dark matte thumbnail card with non-overlapping footer and crisp vector badges."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thumb_size = 160

    def sizeHint(self, option, index) -> QSize:
        s = self.thumb_size
        return QSize(s + 16, s + 46)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = option.rect
        record = index.data(ROLE_RECORD)
        thumb = index.data(Qt.DecorationRole)
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)

        card = QRectF(rect.adjusted(3, 3, -3, -3))
        t = current_theme()
        if selected:
            painter.setBrush(QColor(t["bg_selected"]))
            painter.setPen(QPen(QColor(t["accent"]), 1.5))
        elif hover:
            painter.setBrush(QColor(t["bg_card_hover"]))
            painter.setPen(QPen(QColor(t["border_focus"]), 1.0))
        else:
            painter.setBrush(QColor(t["bg_card"]))
            painter.setPen(QPen(QColor(t["border_subtle"]), 1.0))
        painter.drawRoundedRect(card, 4.0, 4.0)

        s = self.thumb_size
        well_w = card.width() - 10.0
        well_h = max(40.0, card.height() - 38.0)
        well = QRectF(card.left() + 5.0, card.top() + 5.0, well_w, well_h)
        painter.setBrush(QColor(t["bg_canvas"]))
        painter.setPen(QPen(QColor(t["border_hairline"]), 1.0))
        painter.drawRoundedRect(well, 2.5, 2.5)

        iw = int(well.width() - 4)
        ih = int(well.height() - 4)
        if isinstance(thumb, QPixmap) and not thumb.isNull() and iw > 4 and ih > 4:
            rot = int(index.data(ROLE_ROTATION) or 0)
            fh = bool(index.data(ROLE_FLIP_H))
            fv = bool(index.data(ROLE_FLIP_V))
            src_pm = _transform_pixmap(thumb, rot, fh, fv) if (rot or fh or fv) else thumb
            pm = src_pm.scaled(iw, ih, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            px = well.left() + (well.width() - pm.width()) / 2.0
            py = well.top() + (well.height() - pm.height()) / 2.0
            painter.drawPixmap(int(round(px)), int(round(py)), pm)

        if record is not None:
            # Top-left format pill
            badge = record.ext.upper()[:4]
            f_badge = QFont(painter.font())
            f_badge.setPointSize(7)
            f_badge.setBold(True)
            painter.setFont(f_badge)
            fm_b = QFontMetrics(f_badge)
            bw = fm_b.horizontalAdvance(badge) + 8.0
            if record.is_raw:
                br = _draw_pill_badge(painter, well.left() + 4.0, well.top() + 4.0, bw, 14.0,
                                      QColor(34, 30, 16, 220), QColor(120, 98, 28, 200))
                painter.setPen(QColor(ACCENT_AMBER))
            else:
                br = _draw_pill_badge(painter, well.left() + 4.0, well.top() + 4.0, bw, 14.0,
                                      QColor(18, 19, 22, 195), QColor(70, 74, 82, 160))
                painter.setPen(QColor("#d8dce2"))
            painter.drawText(br, Qt.AlignCenter, badge)

            # Top-right stacked horizontal badge strip (right-to-left)
            rx = well.right() - 4.0
            by = well.top() + 4.0

            n_stack = int(index.data(ROLE_STACK_COUNT) or 1)
            if n_stack > 1:
                lbl = f"×{n_stack}"
                tw2 = fm_b.horizontalAdvance(lbl) + 8.0
                rx -= tw2
                br2 = _draw_pill_badge(painter, rx, by, tw2, 14.0,
                                       QColor(18, 19, 22, 210), QColor(120, 98, 28, 200))
                painter.setPen(QColor(ACCENT_AMBER))
                painter.drawText(br2, Qt.AlignCenter, lbl)
                rx -= 3.0

            n_burst = int(index.data(ROLE_BURST_COUNT) or 1)
            if n_burst > 1:
                lbl = f"SEQ×{n_burst}"
                tw3 = fm_b.horizontalAdvance(lbl) + 8.0
                rx -= tw3
                br3 = _draw_pill_badge(painter, rx, by, tw3, 14.0,
                                       QColor(18, 24, 34, 215), QColor(78, 140, 255, 190))
                painter.setPen(QColor("#7cc4ff"))
                painter.drawText(br3, Qt.AlignCenter, lbl)
                rx -= 3.0

            if bool(index.data(ROLE_EDITED)):
                rx -= 16.0
                eb = _draw_pill_badge(painter, rx, by, 16.0, 14.0,
                                      QColor(18, 19, 22, 210), QColor(120, 98, 28, 180))
                draw_glyph(painter, "edited_badge", eb.adjusted(2.0, 1.0, -2.0, -1.0),
                           QColor(ACCENT_AMBER))
                rx -= 3.0

            if record.protected:
                rx -= 16.0
                pb = _draw_pill_badge(painter, rx, by, 16.0, 14.0,
                                      QColor(18, 19, 22, 210), QColor(80, 84, 94, 180))
                draw_glyph(painter, "protect_key", pb.adjusted(2.0, 1.0, -2.0, -1.0),
                           QColor("#e4e6e9"))
                rx -= 3.0

            if bool(index.data(ROLE_VOICE_MEMO)):
                rx -= 16.0
                vb = _draw_pill_badge(painter, rx, by, 16.0, 14.0,
                                      QColor(18, 24, 30, 210), QColor(76, 175, 225, 180))
                draw_glyph(painter, "voice_memo", vb.adjusted(2.0, 1.0, -2.0, -1.0),
                           QColor("#7dd3fc"))

            # Footer Row 1: elided filename (never overlaps photo)
            f_name = QFont(painter.font())
            f_name.setPointSize(8)
            f_name.setBold(selected)
            painter.setFont(f_name)
            painter.setPen(QColor(t["sel_text"] if selected else t["text_primary"]))
            fm_n = QFontMetrics(f_name)
            name = fm_n.elidedText(record.name, Qt.ElideMiddle, int(card.width() - 12))
            name_rect = QRectF(card.left() + 6.0, well.bottom() + 2.0, card.width() - 12.0, 15.0)
            painter.drawText(name_rect, Qt.AlignHCenter | Qt.AlignVCenter, name)

            # Footer Row 2: crisp vector stars (left) + color label dot (right)
            meta_y = name_rect.bottom() + 1.0
            rating = int(record.rating or 0)
            if rating > 0:
                for st_i in range(min(5, rating)):
                    sr = QRectF(card.left() + 7.0 + st_i * 11.5, meta_y + 1.0, 10.5, 10.5)
                    draw_glyph(painter, "star_filled", sr, QColor(t["accent"]))

            if record.label:
                lidx = int(record.label)
                color = QColor(LABEL_COLORS[lidx]) if 0 <= lidx < len(LABEL_COLORS) else QColor("#ffffff")
                painter.setBrush(color)
                painter.setPen(QPen(QColor("#111214"), 1.0))
                painter.drawEllipse(QRectF(card.right() - 18.0, meta_y + 1.5, 10.0, 10.0))

        painter.restore()


class ThumbRowDelegate(QStyledItemDelegate):
    """List-mode row: framed 46px thumb, badges, EXIF metadata, stars & color dot."""

    ROW_H = 56

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thumb_size = 46

    def sizeHint(self, option, index) -> QSize:
        return QSize(260, self.ROW_H)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex):
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = option.rect
        record = index.data(ROLE_RECORD)
        thumb = index.data(Qt.DecorationRole)
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)

        t = current_theme()
        bg = (QColor(t["bg_selected"]) if selected else
              QColor(t["bg_hover"]) if hover else
              (QColor(t["bg_base"]) if index.row() % 2 == 0 else QColor(t["bg_card"])))
        painter.fillRect(rect, bg)
        if selected:
            painter.fillRect(QRectF(rect.left(), rect.top(), 2.5, rect.height()), QColor(t["accent"]))
        painter.setPen(QColor(t["border_hairline"]))
        painter.drawLine(rect.left(), rect.bottom(), rect.right(), rect.bottom())

        s = 44
        well = QRectF(rect.left() + 8.0, rect.top() + (rect.height() - s) / 2.0, s, s)
        painter.setBrush(QColor(t["bg_canvas"]))
        painter.setPen(QPen(QColor(t["border_subtle"]), 1.0))
        painter.drawRoundedRect(well, 2.5, 2.5)
        if isinstance(thumb, QPixmap) and not thumb.isNull():
            rot = int(index.data(ROLE_ROTATION) or 0)
            fh = bool(index.data(ROLE_FLIP_H))
            fv = bool(index.data(ROLE_FLIP_V))
            src_pm = _transform_pixmap(thumb, rot, fh, fv) if (rot or fh or fv) else thumb
            pm = src_pm.scaled(s - 4, s - 4, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            painter.drawPixmap(int(round(well.left() + (s - pm.width()) / 2.0)),
                               int(round(well.top() + (s - pm.height()) / 2.0)), pm)

        right_pad = 128
        tx = int(well.right()) + 12
        tw = max(60, rect.right() - tx - right_pad)

        if record is not None:
            f = QFont(painter.font())
            f.setPointSize(9)
            f.setBold(True)
            painter.setFont(f)
            fm = QFontMetrics(f)
            painter.setPen(QColor(t["sel_text"] if selected else t["text_primary"]))
            name_w = min(tw, fm.horizontalAdvance(record.name) + 6)
            elided_name = fm.elidedText(record.name, Qt.ElideMiddle, max(40, tw - 90))
            painter.drawText(QRect(tx, rect.top() + 7, name_w, 18), Qt.AlignVCenter | Qt.AlignLeft, elided_name)

            # Inline pills right after filename
            bx = tx + min(name_w, fm.horizontalAdvance(elided_name)) + 8
            by = rect.top() + 9
            f_b = QFont(painter.font())
            f_b.setPointSize(7)
            f_b.setBold(True)
            painter.setFont(f_b)
            fm_b = QFontMetrics(f_b)

            ext_tag = record.ext.upper()[:4]
            ew = fm_b.horizontalAdvance(ext_tag) + 8
            if bx + ew < rect.right() - right_pad:
                br = _draw_pill_badge(painter, bx, by, ew, 14,
                                      QColor("#2c2716") if record.is_raw else QColor("#2a2d33"),
                                      QColor("#6e5b20") if record.is_raw else QColor("#3e424a"))
                painter.setPen(QColor(ACCENT_AMBER if record.is_raw else "#cfd4dc"))
                painter.drawText(br, Qt.AlignCenter, ext_tag)
                bx += ew + 4

            n_stack = int(index.data(ROLE_STACK_COUNT) or 1)
            if n_stack > 1 and bx + 26 < rect.right() - right_pad:
                st_lbl = f"×{n_stack}"
                sw = fm_b.horizontalAdvance(st_lbl) + 8
                br2 = _draw_pill_badge(painter, bx, by, sw, 14, QColor("#25272c"), QColor("#6e5b20"))
                painter.setPen(QColor(ACCENT_AMBER))
                painter.drawText(br2, Qt.AlignCenter, st_lbl)
                bx += sw + 4

            n_burst = int(index.data(ROLE_BURST_COUNT) or 1)
            if n_burst > 1 and bx + 42 < rect.right() - right_pad:
                bl = f"SEQ×{n_burst}"
                bw2 = fm_b.horizontalAdvance(bl) + 8
                br3 = _draw_pill_badge(painter, bx, by, bw2, 14, QColor("#1b2535"), QColor("#4e8cff"))
                painter.setPen(QColor("#7cc4ff"))
                painter.drawText(br3, Qt.AlignCenter, bl)
                bx += bw2 + 4

            if bool(index.data(ROLE_EDITED)) and bx + 16 < rect.right() - right_pad:
                draw_glyph(painter, "edited_badge", QRectF(bx, by + 0.5, 13, 13), QColor(ACCENT_AMBER))
                bx += 17
            if record.protected and bx + 16 < rect.right() - right_pad:
                draw_glyph(painter, "protect_key", QRectF(bx, by + 0.5, 13, 13), QColor("#d8dce2"))
                bx += 17
            if bool(index.data(ROLE_VOICE_MEMO)) and bx + 16 < rect.right() - right_pad:
                draw_glyph(painter, "voice_memo", QRectF(bx, by + 0.5, 13, 13), QColor("#7dd3fc"))

            # Line 2: metadata summary
            f2 = QFont(painter.font())
            f2.setPointSize(8)
            f2.setBold(False)
            painter.setFont(f2)
            painter.setPen(QColor(t["text_muted"]))
            parts = []
            if record.width and record.height:
                parts.append(f"{record.width}×{record.height}")
            if record.camera:
                parts.append(record.camera)
            if record.shutter:
                parts.append(f"{record.shutter}  f/{record.aperture}  ISO {record.iso}")
            if record.focal:
                parts.append(f"{record.focal:g} mm")
            if record.size:
                parts.append(f"{record.size / 1e6:.1f} MB")
            sub = "  ·  ".join(str(p) for p in parts if p)
            fm2 = QFontMetrics(f2)
            painter.drawText(QRect(tx, rect.top() + 30, tw, 16), Qt.AlignVCenter | Qt.AlignLeft,
                             fm2.elidedText(sub, Qt.ElideRight, tw))

            # Right column: stars + color label swatch
            rating = int(record.rating or 0)
            if rating > 0:
                sx_start = rect.right() - 102
                sy = rect.top() + (rect.height() - 12) / 2.0
                for st_i in range(min(5, rating)):
                    draw_glyph(painter, "star_filled",
                               QRectF(sx_start + st_i * 13.0, sy, 12.0, 12.0),
                               QColor(t["accent"]))

            if record.label:
                lidx = int(record.label)
                color = QColor(LABEL_COLORS[lidx]) if 0 <= lidx < len(LABEL_COLORS) else QColor("#ffffff")
                painter.setBrush(color)
                painter.setPen(QPen(QColor("#101113"), 1.0))
                painter.drawEllipse(QRectF(rect.right() - 26, rect.top() + (rect.height() - 11) / 2.0, 11, 11))

        painter.restore()


class ThumbListView(QListView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.IconMode)
        self.setFlow(QListView.LeftToRight)
        self.setWrapping(True)
        self.setMovement(QListView.Static)
        self.setResizeMode(QListView.Adjust)
        self.setUniformItemSizes(True)
        self.setSpacing(4)
        self.setSelectionMode(QListView.ExtendedSelection)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListView.ScrollPerPixel)
        self._delegate = ThumbDelegate(self)
        self._row_delegate = ThumbRowDelegate(self)
        self._list_mode = False
        self.setItemDelegate(self._delegate)
        self.setGridSize(QSize(160 + 18, 160 + 48))
        self.setIconSize(QSize(160, 160))
        self.refresh_theme()

    def refresh_theme(self):
        t = current_theme()
        pad = "0px" if self._list_mode else "4px"
        self.setStyleSheet(f"QListView {{ background: {t['bg_base']}; border: none; padding: {pad}; }}")
        self.viewport().update()

    def setModel(self, model):
        old = self.model()
        if old is not None and hasattr(old, "thumbReady"):
            try:
                old.thumbReady.disconnect(self.on_thumb_ready)
            except Exception:
                pass
        super().setModel(model)
        if model is not None and hasattr(model, "thumbReady"):
            model.thumbReady.connect(self.on_thumb_ready)

    @Slot(int)
    def on_thumb_ready(self, row: int):
        """Force immediate repaint of the updated thumbnail card (fixes Qt6 IconMode stale cells)."""
        m = self.model()
        if m is None or row < 0 or row >= m.rowCount():
            return
        idx = m.index(row, 0)
        rect = self.visualRect(idx)
        if rect.isValid() and not rect.isEmpty():
            self.viewport().update(rect.adjusted(-2, -2, 2, 2))
        else:
            if self.isVisible() and self.viewport().width() > 20:
                self.doItemsLayout()
            self.viewport().update()

    def refresh_layout(self):
        """Force fresh IconMode/ListMode item layout & viewport repaint."""
        if not self._list_mode:
            px = self._delegate.thumb_size
            self.setGridSize(QSize(px + 18, px + 48))
            self.setIconSize(QSize(px, px))
        self.scheduleDelayedItemsLayout()
        self.doItemsLayout()
        self.viewport().update()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self, self.refresh_layout)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._list_mode:
            self.scheduleDelayedItemsLayout()
            self.viewport().update()

    def is_list_mode(self) -> bool:
        return self._list_mode

    def set_list_mode(self, on: bool):
        on = bool(on)
        if on == self._list_mode:
            self.refresh_layout()
            return
        self._list_mode = on
        if on:
            self.setViewMode(QListView.ListMode)
            self.setFlow(QListView.TopToBottom)
            self.setWrapping(False)
            self.setSpacing(0)
            self.setGridSize(QSize())
            self.setIconSize(QSize(46, 46))
            self.setItemDelegate(self._row_delegate)
            self.refresh_theme()
        else:
            self.setViewMode(QListView.IconMode)
            self.setFlow(QListView.LeftToRight)
            self.setWrapping(True)
            self.setMovement(QListView.Static)
            self.setResizeMode(QListView.Adjust)
            self.setSpacing(4)
            self.setItemDelegate(self._delegate)
            self.refresh_theme()
            self.set_thumb_size(self._delegate.thumb_size)
        self.refresh_layout()

    def set_thumb_size(self, px: int):
        self._delegate.thumb_size = px
        if not self._list_mode:
            self.setGridSize(QSize(px + 18, px + 48))
            self.setIconSize(QSize(px, px))
        self.refresh_layout()
