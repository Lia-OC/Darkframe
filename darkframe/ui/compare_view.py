"""2-up / 4-up comparison viewer page with synchronized cursor-anchored zoom/pan,
rating/label badges, and native drag-and-drop onto any pane."""
from __future__ import annotations

import json
import os

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from ..engine.rawio import IMAGE_EXTS
from ..model.sidecar import LABEL_COLORS
from .theme import ACCENT_AMBER, BG_CANVAS, TEXT_MUTED, current_theme, draw_glyph, make_icon
from .thumb_view import MIME_DARKFRAME_PATHS
from .widgets import TickCheckBox


def _extract_image_paths_from_mime(mime) -> list[str]:
    paths: list[str] = []
    if mime.hasFormat(MIME_DARKFRAME_PATHS):
        try:
            raw = bytes(mime.data(MIME_DARKFRAME_PATHS)).decode("utf-8", "replace")
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                paths.extend(str(p) for p in parsed if isinstance(p, str))
        except Exception:
            pass
    if not paths and mime.hasUrls():
        for u in mime.urls():
            if u.isLocalFile():
                paths.append(u.toLocalFile())
    norm = [os.path.normpath(os.path.abspath(p)) if p else p for p in paths]
    return [
        p for p in norm
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in IMAGE_EXTS
    ]


class ComparePane(QWidget):
    """One image pane: cursor-anchored zoom/pan, star/label badges, and drag-and-drop."""

    activated = Signal(str)
    selected = Signal(int)
    zoomPanChanged = Signal(float, float, float)
    fileDropped = Signal(int, str)

    def __init__(self, index: int = 0, parent=None):
        super().__init__(parent)
        self._index = index
        self.setMinimumSize(160, 120)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.path: str | None = None
        self._name = ""
        self._sub = ""
        self._rating = 0
        self._label = 0
        self._qimg: QImage | None = None
        self._buf: np.ndarray | None = None
        self._status = "No image"
        self._active = (index == 0)
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._dragging = False
        self._drag_last = QPointF()
        self._drop_hover = False

    def set_active(self, on: bool):
        if self._active != bool(on):
            self._active = bool(on)
            self.update()

    def set_image(self, path: str, rgb, caption: str = "", sub: str = "",
                  rating: int = 0, label: int = 0):
        self.path = path
        self._name = caption or (path or "")
        self._sub = sub
        self._rating = int(rating or 0)
        self._label = int(label or 0)
        self._status = ""
        if rgb is None:
            self._qimg, self._buf = None, None
        else:
            u8 = np.ascontiguousarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8))
            h, w = u8.shape[:2]
            self._qimg = QImage(u8.data, w, h, 3 * w, QImage.Format_RGB888)
            self._buf = u8
        self.update()

    def set_meta(self, rating: int, label: int):
        self._rating = int(rating or 0)
        self._label = int(label or 0)
        self.update()

    def set_zoom_pan(self, zoom: float, pan_x: float, pan_y: float):
        try:
            z = float(zoom)
        except (TypeError, ValueError):
            z = 1.0
        if not math.isfinite(z):
            z = 1.0
        self._zoom = max(1.0, min(8.0, z))
        if self._zoom <= 1.001:
            self._pan = QPointF(0.0, 0.0)
        else:
            try:
                px = float(pan_x)
            except (TypeError, ValueError):
                px = 0.0
            try:
                py = float(pan_y)
            except (TypeError, ValueError):
                py = 0.0
            if not math.isfinite(px):
                px = 0.0
            if not math.isfinite(py):
                py = 0.0
            self._pan = QPointF(max(-0.5, min(0.5, px)), max(-0.5, min(0.5, py)))
        self.update()

    def set_placeholder(self, text: str = "No image"):
        self.path = None
        self._qimg = None
        self._buf = None
        self._name = ""
        self._sub = ""
        self._rating = 0
        self._label = 0
        self._status = text
        self.update()

    def set_status(self, text: str):
        self._status = text
        self.update()

    def has_image(self) -> bool:
        return self._qimg is not None

    def _image_draw_rect(self) -> tuple[QRectF, float, float, float, float]:
        bar_h = 26
        img_rect = QRectF(self.rect().adjusted(1, 1, -1, -bar_h))
        if self._qimg is None or self._qimg.isNull():
            return img_rect, img_rect.left(), img_rect.top(), 1.0, 1.0
        iw, ih = self._qimg.width(), self._qimg.height()
        base_s = min(max(1.0, img_rect.width() - 12.0) / iw, max(1.0, img_rect.height() - 12.0) / ih)
        s = base_s * self._zoom
        tw, th = iw * s, ih * s
        x = img_rect.left() + (img_rect.width() - tw) / 2.0 + self._pan.x() * tw
        y = img_rect.top() + (img_rect.height() - th) / 2.0 + self._pan.y() * th
        return img_rect, x, y, tw, th

    def wheelEvent(self, event):
        if not self.has_image():
            return
        delta = event.angleDelta().y()
        if not delta:
            return
        factor = 1.2 if delta > 0 else 1.0 / 1.2
        old_z = self._zoom
        new_z = max(1.0, min(8.0, old_z * factor))
        if new_z <= 1.001:
            self.set_zoom_pan(1.0, 0.0, 0.0)
        else:
            # Cursor-anchored zoom: keep normalized image coordinate under cursor fixed
            img_rect, x0, y0, tw0, th0 = self._image_draw_rect()
            pos = event.position()
            u = (pos.x() - x0) / max(1.0, tw0) - 0.5
            v = (pos.y() - y0) / max(1.0, th0) - 0.5
            tw1 = tw0 * (new_z / max(1e-6, old_z))
            th1 = th0 * (new_z / max(1e-6, old_z))
            cx = img_rect.left() + img_rect.width() / 2.0
            cy = img_rect.top() + img_rect.height() / 2.0
            px = (pos.x() - cx) / max(1.0, tw1) - u
            py = (pos.y() - cy) / max(1.0, th1) - v
            self.set_zoom_pan(new_z, px, py)
        self.zoomPanChanged.emit(self._zoom, self._pan.x(), self._pan.y())

    def mousePressEvent(self, event):
        self.selected.emit(self._index)
        if event.button() == Qt.LeftButton and self._zoom > 1.001:
            self._dragging = True
            self._drag_last = event.position()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() == Qt.RightButton:
            self.set_zoom_pan(1.0, 0.0, 0.0)
            self.zoomPanChanged.emit(1.0, 0.0, 0.0)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging:
            pos = event.position()
            _img_rect, _x, _y, tw, th = self._image_draw_rect()
            dx = (pos.x() - self._drag_last.x()) / max(1.0, tw)
            dy = (pos.y() - self._drag_last.y()) / max(1.0, th)
            self._drag_last = pos
            self.set_zoom_pan(self._zoom, self._pan.x() + dx, self._pan.y() + dy)
            self.zoomPanChanged.emit(self._zoom, self._pan.x(), self._pan.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging:
            self._dragging = False
            self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.path:
            self.activated.emit(self.path)
        super().mouseDoubleClickEvent(event)

    def dragEnterEvent(self, event):
        if _extract_image_paths_from_mime(event.mimeData()):
            self._drop_hover = True
            event.acceptProposedAction()
            self.update()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        if self._drop_hover:
            self._drop_hover = False
            self.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._drop_hover = False
        paths = _extract_image_paths_from_mime(event.mimeData())
        self.update()
        if paths:
            event.acceptProposedAction()
            self.selected.emit(self._index)
            self.fileDropped.emit(self._index, paths[0])
        else:
            event.ignore()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = current_theme()
        r = self.rect()
        p.fillRect(r, QColor(t["bg_canvas"]))
        bar_h = 26
        img_rect = r.adjusted(1, 1, -1, -bar_h)

        if self._qimg is not None and not self._qimg.isNull():
            _, x, y, tw, th = self._image_draw_rect()
            p.save()
            p.setClipRect(img_rect)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.drawImage(QRectF(x, y, tw, th), self._qimg)
            p.restore()
        else:
            p.setPen(QColor(t["text_muted"]))
            p.drawText(img_rect, Qt.AlignCenter, self._status or "Drop photo here or select in Browser")

        # Bottom caption bar with elided metadata + right-aligned label, stars & zoom badge
        bar = r.adjusted(1, r.height() - bar_h, -1, -1)
        p.fillRect(bar, QColor(t["bg_elevated"]))
        p.setPen(QPen(QColor(t["border_subtle"]), 1))
        p.drawLine(bar.left(), bar.top(), bar.right(), bar.top())

        right_used = 6.0
        if self._zoom > 1.01:
            ztxt = f"{self._zoom * 100:.0f}%"
            zf = QFont(self.font())
            zf.setPointSize(8)
            zf.setBold(True)
            p.setFont(zf)
            zw = QFontMetrics(zf).horizontalAdvance(ztxt) + 12.0
            zrect = QRectF(bar.right() - right_used - zw, bar.top() + 4, zw, bar_h - 8)
            p.setBrush(QColor(t["bg_surface"]))
            p.setPen(QPen(QColor(t["accent"]), 1))
            p.drawRoundedRect(zrect, 3.0, 3.0)
            p.setPen(QColor(t["accent"]))
            p.drawText(zrect, Qt.AlignCenter, ztxt)
            right_used += zw + 6.0

        if 1 <= self._label < len(LABEL_COLORS):
            dot = 10.0
            dx = bar.right() - right_used - dot
            dy = bar.top() + (bar_h - dot) / 2.0
            p.setBrush(QColor(LABEL_COLORS[self._label]))
            p.setPen(QPen(QColor("#111214"), 1.0))
            p.drawEllipse(QRectF(dx, dy, dot, dot))
            right_used += dot + 6.0

        if self._rating > 0:
            n_stars = min(5, self._rating)
            star_w = n_stars * 11.5
            sx = bar.right() - right_used - star_w
            sy = bar.top() + (bar_h - 10.5) / 2.0
            for st_i in range(n_stars):
                draw_glyph(p, "star_filled", QRectF(sx + st_i * 11.5, sy, 10.5, 10.5), QColor(t["accent"]))
            right_used += star_w + 6.0

        avail = max(40, int(bar.width() - 14 - right_used))
        if self._name:
            fn = QFont(self.font())
            fn.setPointSize(8)
            fn.setBold(True)
            p.setFont(fn)
            fmn = QFontMetrics(fn)
            name_w = min(avail, fmn.horizontalAdvance(self._name) + 6)
            p.setPen(QColor(t["text_primary"]))
            p.drawText(QRectF(bar.left() + 8, bar.top(), name_w, bar_h),
                       Qt.AlignVCenter | Qt.AlignLeft,
                       fmn.elidedText(self._name, Qt.ElideMiddle, name_w))
            rem = avail - name_w - 8
            if self._sub and rem > 36:
                fs = QFont(self.font())
                fs.setPointSize(8)
                fs.setBold(False)
                p.setFont(fs)
                fms = QFontMetrics(fs)
                p.setPen(QColor(t["text_muted"]))
                p.drawText(QRectF(bar.left() + 8 + name_w + 6, bar.top(), rem, bar_h),
                           Qt.AlignVCenter | Qt.AlignLeft,
                           fms.elidedText(self._sub, Qt.ElideRight, rem))

        # Pane border (accent on active pane or drag-drop hover)
        p.setBrush(Qt.NoBrush)
        if self._drop_hover:
            p.setPen(QPen(QColor(t["accent"]), 2.5, Qt.DashLine))
            p.drawRect(QRectF(2.0, 2.0, self.width() - 4.0, self.height() - 4.0))
        else:
            p.setPen(QPen(QColor(t["accent"] if self._active else t["border_subtle"]), 1.4 if self._active else 1.0))
            p.drawRect(QRectF(0.7, 0.7, self.width() - 1.4, self.height() - 1.4))
        p.end()


class CompareView(QWidget):
    """Page holding 2 (1x2) or 4 (2x2) comparison panes with synchronized zoom/pan & header bar."""

    activated = Signal(str)
    modeRequested = Signal(int)
    activePathChanged = Signal(str)
    paneFileDropped = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("compareArea")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Compact compare header strip
        hdr = QWidget()
        hdr.setObjectName("compareBar")
        hdr.setAttribute(Qt.WA_StyledBackground, True)
        hdr.setFixedHeight(30)
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(8, 2, 8, 2)
        hl.setSpacing(6)

        self._btn_2up = QToolButton()
        self._btn_2up.setIcon(make_icon("view_compare2", 16))
        self._btn_2up.setText("2-Up")
        self._btn_2up.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._btn_2up.setCheckable(True)
        self._btn_2up.setChecked(True)
        self._btn_2up.clicked.connect(lambda: self._request_mode(2))

        self._btn_4up = QToolButton()
        self._btn_4up.setIcon(make_icon("view_compare4", 16))
        self._btn_4up.setText("4-Up")
        self._btn_4up.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._btn_4up.setCheckable(True)
        self._btn_4up.clicked.connect(lambda: self._request_mode(4))

        self._sync_chk = TickCheckBox("Sync Zoom & Pan")
        self._sync_chk.setChecked(True)

        self._btn_reset = QToolButton()
        self._btn_reset.setIcon(make_icon("zoom_fit", 15))
        self._btn_reset.setText("Reset Zoom")
        self._btn_reset.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._btn_reset.clicked.connect(self.reset_zoom)

        hint = QLabel("Scroll to zoom · Drag to pan · Drop photo onto any pane · Right-click to reset")
        hint.setObjectName("dimLabel")

        hl.addWidget(self._btn_2up)
        hl.addWidget(self._btn_4up)
        hl.addSpacing(8)
        hl.addWidget(self._sync_chk)
        hl.addWidget(self._btn_reset)
        hl.addStretch(1)
        hl.addWidget(hint)
        root.addWidget(hdr)

        grid_host = QWidget()
        self._grid = QGridLayout(grid_host)
        self._grid.setContentsMargins(4, 4, 4, 4)
        self._grid.setSpacing(4)
        root.addWidget(grid_host, 1)

        self._mode = 2
        self._panes: list[ComparePane] = []
        self._syncing = False
        self._active_index = 0
        self._build(2)

    def refresh_theme(self):
        self._btn_2up.setIcon(make_icon("view_compare2", 16))
        self._btn_4up.setIcon(make_icon("view_compare4", 16))
        self._btn_reset.setIcon(make_icon("zoom_fit", 15))
        self._sync_chk.update()
        for pane in self._panes:
            pane.update()

    def _request_mode(self, n: int):
        self.set_mode(n)
        self.modeRequested.emit(n)

    def _build(self, n: int):
        while self._grid.count():
            w = self._grid.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._panes = []
        cols = 2
        for i in range(n):
            pane = ComparePane(i, self)
            pane.activated.connect(self.activated)
            pane.selected.connect(self._on_pane_selected)
            pane.zoomPanChanged.connect(self._sync_zoom_pan)
            pane.fileDropped.connect(self.paneFileDropped)
            self._grid.addWidget(pane, i // cols, i % cols)
            self._panes.append(pane)
        self._mode = n
        self._active_index = 0
        self._btn_2up.setChecked(n == 2)
        self._btn_4up.setChecked(n == 4)

    def _on_pane_selected(self, idx: int):
        self._active_index = idx
        for i, p in enumerate(self._panes):
            p.set_active(i == idx)
        if 0 <= idx < len(self._panes) and self._panes[idx].path:
            self.activePathChanged.emit(self._panes[idx].path)

    def _sync_zoom_pan(self, zoom: float, pan_x: float, pan_y: float):
        if self._syncing or not self._sync_chk.isChecked():
            return
        self._syncing = True
        for p in self._panes:
            p.set_zoom_pan(zoom, pan_x, pan_y)
        self._syncing = False

    def reset_zoom(self):
        self._syncing = True
        for p in self._panes:
            p.set_zoom_pan(1.0, 0.0, 0.0)
        self._syncing = False

    def mode(self) -> int:
        return self._mode

    def pane_count(self) -> int:
        return len(self._panes)

    def pane(self, i: int) -> ComparePane:
        return self._panes[i]

    def panes(self) -> list[ComparePane]:
        return list(self._panes)

    def set_mode(self, n: int):
        n = 4 if int(n) == 4 else 2
        if n != self._mode or not self._panes:
            self._build(n)
        else:
            self._btn_2up.setChecked(n == 2)
            self._btn_4up.setChecked(n == 4)

    def set_pane_image(self, i: int, path: str, rgb, caption: str = "", sub: str = "",
                       rating: int = 0, label: int = 0):
        if 0 <= i < len(self._panes):
            self._panes[i].set_image(path, rgb, caption, sub, rating=rating, label=label)

    def update_pane_meta(self, path: str, rating: int, label: int):
        for p in self._panes:
            if p.path == path:
                p.set_meta(rating, label)

    def set_pane_placeholder(self, i: int, text: str = "No image"):
        if 0 <= i < len(self._panes):
            self._panes[i].set_placeholder(text)

    def clear(self):
        for p in self._panes:
            p.set_placeholder()
