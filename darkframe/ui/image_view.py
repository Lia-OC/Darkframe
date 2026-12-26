"""The image viewer widget: zoom/pan, aligned before-after split, overlays, tools, slideshow HUD."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..engine import icc as _icc
from .theme import ACCENT_AMBER, BG_CANVAS, FOCUS_RED, TEXT_MUTED, current_theme, draw_glyph

ZOOM_STEPS = [0.13, 0.25, 0.33, 0.5, 0.6667, 1.0, 2.0, 3.0, 4.0]


def _to_qimage(rgb: np.ndarray) -> tuple[QImage, np.ndarray]:
    """float RGB [0,1] -> uint8 buffer + QImage (caller keeps the buffer)."""
    u8 = np.ascontiguousarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8))
    h, w = u8.shape[:2]
    img = QImage(u8.data, w, h, 3 * w, QImage.Format_RGB888)
    return img, u8


class ImageViewer(QWidget):
    imageClicked = Signal(float, float)
    strokeAdded = Signal(list)
    pointMoved = Signal(int, float, float)
    pointRemoved = Signal(int)
    cropChanged = Signal(list)
    zoomChanged = Signal(float)
    cropCommitted = Signal()
    cropCancelled = Signal()
    dividerMoved = Signal(float)
    viewportChanged = Signal(object)
    straightenAngleComputed = Signal(float)
    pixelHovered = Signal(int, int, float, float, float)
    brushScaleRequested = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("viewerArea")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)

        self._rgb: np.ndarray | None = None
        self._qimg: QImage | None = None
        self._buf: np.ndarray | None = None
        self._size = (0, 0)
        self._full_size: tuple[int, int] | None = None
        self._before_rgb: np.ndarray | None = None
        self._before_q: QImage | None = None
        self._before_buf: np.ndarray | None = None

        self._zoom = 1.0
        self._fit = True
        self._fit_short_edge = False
        self._offset = QPointF(0, 0)
        self._dragging_pan = False
        self._drag_start = QPoint()

        # display options
        self.show_grid = False
        self.show_highlights = False
        self.show_shadows = False
        self.show_focus_box = False
        self.before_after = False
        self.before_after_side_by_side = False
        self.show_original = False
        self.split_fraction = 0.5
        self._dragging_divider = False
        self._hi_mask: np.ndarray | None = None
        self._lo_mask: np.ndarray | None = None
        self.soft_proof_space: str = "off"
        self.show_gamut_warning: bool = False
        self._proof_q: QImage | None = None
        self._proof_buf: np.ndarray | None = None
        self._gamut_mask: np.ndarray | None = None
        self._focus_rect: tuple[float, float, float, float] | None = None
        self._cp_mask: np.ndarray | None = None
        self.slideshow_overlay_text: str | None = None
        self._space_pan = False

        # tool state
        self.tool: str | None = None
        self.tool_points: list[dict] = []
        self.active_point_index: int = -1
        self.tool_point_key = "r"
        self.brush_radius = 0.02
        self.redeye_radius = 0.02
        self.crop: list[float] | None = None
        self.crop_aspect: float | None = None
        self._crop_drag = None
        self._move_point = -1
        self._straighten_line: tuple[QPointF, QPointF] | None = None
        self._active_stroke: list[tuple[float, float]] | None = None
        self._stroke_start_pos: QPointF | None = None
        self._hover_pos: QPointF | None = None

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    def _rebuild_soft_proof(self):
        self._proof_q = None
        self._proof_buf = None
        self._gamut_mask = None
        if self._rgb is None:
            return
        if self.soft_proof_space and self.soft_proof_space != "off":
            try:
                proof = _icc.soft_proof(self._rgb, self.soft_proof_space)
                self._proof_q, self._proof_buf = _to_qimage(proof)
            except (MemoryError, ValueError, OSError):
                self._proof_q = None
                self._proof_buf = None
        if self.show_gamut_warning:
            target = self.soft_proof_space if (self.soft_proof_space and self.soft_proof_space != "off") else "cmyk_coated"
            step = max(1, self._rgb.shape[0] // 900)
            self._gamut_mask = _icc.out_of_gamut_mask(self._rgb[::step, ::step], target)

    def set_soft_proof(self, space: str):
        sp = str(space or "off")
        if sp == self.soft_proof_space:
            return
        self.soft_proof_space = sp
        self._rebuild_soft_proof()
        self.update()

    def set_gamut_warning(self, on: bool):
        on = bool(on)
        if on == self.show_gamut_warning:
            return
        self.show_gamut_warning = on
        self._rebuild_soft_proof()
        self.update()

    def set_image(self, rgb: np.ndarray | None, *, preserve_view: bool = False,
                  target_zoom: float | None = None):
        old_size = self._size
        old_zoom = self._zoom
        cx_norm = cy_norm = None
        if preserve_view and not self._fit and old_size[0] > 0 and old_size[1] > 0 and rgb is not None:
            cx_norm = (self.width() / 2.0 - self._offset.x()) / max(1e-6, old_size[0] * old_zoom)
            cy_norm = (self.height() / 2.0 - self._offset.y()) / max(1e-6, old_size[1] * old_zoom)

        self._rgb = rgb
        if rgb is not None:
            self._qimg, self._buf = _to_qimage(rgb)
            self._size = (rgb.shape[1], rgb.shape[0])
            step = max(1, rgb.shape[0] // 900)
            sub = rgb[::step, ::step]
            self._hi_mask = sub.max(axis=2) >= 0.995
            self._lo_mask = sub.max(axis=2) <= 0.004
            self._rebuild_soft_proof()
        else:
            self._qimg = None
            self._buf = None
            self._size = (0, 0)
            self._full_size = None
            self._hi_mask = self._lo_mask = None
            self._proof_q = self._proof_buf = None
            self._gamut_mask = None
            self._cp_mask = None
        if self._fit:
            self._recalc_fit()
            if self._size[0]:
                self.zoomChanged.emit(self._zoom * 100.0)
        elif cx_norm is not None and self._size[0] > 0:
            if target_zoom is not None:
                self._zoom = float(target_zoom)
            elif old_size[0] != self._size[0]:
                self._zoom = max(0.03, min(16.0, old_zoom * (old_size[0] / float(self._size[0]))))
            self._offset = QPointF(
                self.width() / 2.0 - cx_norm * self._size[0] * self._zoom,
                self.height() / 2.0 - cy_norm * self._size[1] * self._zoom,
            )
            self.zoomChanged.emit(self._zoom * 100.0)
        self._emit_viewport()
        self.update()

    def set_full_size(self, size: tuple[int, int] | None):
        self._full_size = size

    def set_focus_rect(self, rect: tuple[float, float, float, float] | None):
        self._focus_rect = rect
        self.update()

    def set_cp_mask(self, mask: np.ndarray | None):
        if mask is None:
            self._cp_mask = None
        else:
            try:
                arr = np.asarray(mask)
                if arr.ndim == 3 and arr.shape[0] > 0 and arr.shape[1] > 0:
                    arr = arr[..., 0]
                self._cp_mask = arr if arr.ndim == 2 else None
            except Exception:
                self._cp_mask = None
        self.update()

    def set_active_point_index(self, idx: int):
        self.active_point_index = int(idx)
        self.update()

    def set_slideshow_overlay(self, text: str | None):
        self.slideshow_overlay_text = text
        self.update()

    def set_before_image(self, rgb: np.ndarray | None):
        self._before_rgb = rgb
        if rgb is not None:
            self._before_q, self._before_buf = _to_qimage(rgb)
        else:
            self._before_q = None
        self.update()

    def has_image(self) -> bool:
        return self._rgb is not None

    def image_size(self) -> tuple[int, int]:
        return self._size

    # ------------------------------------------------------------------
    # Zoom / pan
    # ------------------------------------------------------------------
    def _emit_viewport(self):
        if not self._size[0] or self._zoom <= 0:
            self.viewportChanged.emit(None)
            return
        w, h = float(self._size[0]), float(self._size[1])
        vx = (-self._offset.x()) / (w * self._zoom)
        vy = (-self._offset.y()) / (h * self._zoom)
        vw = self.width() / (w * self._zoom)
        vh = self.height() / (h * self._zoom)
        self.viewportChanged.emit((max(0.0, vx), max(0.0, vy), min(1.0, vw), min(1.0, vh)))

    def _recalc_fit(self):
        if not self._size[0]:
            return
        w, h = self._size
        sw, sh = max(1, self.width() - 16), max(1, self.height() - 16)
        self._zoom = max(self.width() / w, self.height() / h) if self._fit_short_edge else min(sw / w, sh / h)
        self._offset = QPointF((self.width() - w * self._zoom) / 2.0,
                               (self.height() - h * self._zoom) / 2.0)

    def fit_to_screen(self):
        self._fit = True
        self._fit_short_edge = False
        self._recalc_fit()
        self.zoomChanged.emit(self._zoom * 100.0)
        self._emit_viewport()
        self.update()

    def fit_short_edge(self):
        self._fit = True
        self._fit_short_edge = True
        self._recalc_fit()
        self.zoomChanged.emit(self._zoom * 100.0)
        self._emit_viewport()
        self.update()

    def center_on(self, nx: float, ny: float):
        if not self._size[0]:
            return
        try:
            fx, fy = float(nx), float(ny)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return
        self._fit = False
        self._fit_short_edge = False
        ix = fx * self._size[0]
        iy = fy * self._size[1]
        self._offset = QPointF(self.width() / 2.0 - ix * self._zoom,
                               self.height() / 2.0 - iy * self._zoom)
        self._emit_viewport()
        self.update()

    def set_zoom(self, zoom: float | None, anchor: QPointF | None = None):
        if not self._size[0]:
            return
        if zoom is None:
            self.fit_to_screen()
            return
        try:
            z = float(zoom)
        except (TypeError, ValueError):
            return
        if not math.isfinite(z) or z <= 0.0:
            return
        z = max(0.03, min(16.0, z))
        self._fit = False
        self._fit_short_edge = False
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        cur_z = self._zoom if (math.isfinite(self._zoom) and self._zoom > 1e-6) else 1.0
        ix = (anchor.x() - self._offset.x()) / cur_z
        iy = (anchor.y() - self._offset.y()) / cur_z
        self._zoom = z
        self._offset = QPointF(anchor.x() - ix * self._zoom, anchor.y() - iy * self._zoom)
        self.zoomChanged.emit(self._zoom * 100.0)
        self._emit_viewport()
        self.update()

    def zoom_in(self):
        z = self._zoom
        for s in ZOOM_STEPS:
            if s > z * 1.01:
                self.set_zoom(s)
                return
        self.set_zoom(min(4.0, z * 1.25))

    def zoom_out(self):
        z = self._zoom
        for s in reversed(ZOOM_STEPS):
            if s < z * 0.99:
                self.set_zoom(s)
                return
        self.set_zoom(max(0.05, z / 1.25))

    def zoom_percent(self) -> float:
        return self._zoom * 100.0

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------
    def _img_to_widget(self, x, y) -> QPointF:
        return QPointF(self._offset.x() + x * self._zoom, self._offset.y() + y * self._zoom)

    def _widget_to_norm(self, pos) -> tuple[float, float] | None:
        if not self._size[0]:
            return None
        ix = (pos.x() - self._offset.x()) / self._zoom
        iy = (pos.y() - self._offset.y()) / self._zoom
        return ix / self._size[0], iy / self._size[1]

    def _rect_widget(self) -> QRectF:
        return QRectF(self._offset.x(), self._offset.y(),
                      self._size[0] * self._zoom, self._size[1] * self._zoom)

    def _split_x(self) -> float:
        if self._size[0]:
            rect = self._rect_widget()
            return rect.left() + rect.width() * self.split_fraction
        return self.width() * self.split_fraction

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    def set_tool(self, tool: str | None, points: list[dict] | None = None,
                 crop: list[float] | None = None, point_key: str = "r"):
        self.tool = tool
        self.tool_points = points if points is not None else []
        self.tool_point_key = point_key
        self._active_stroke = None
        self._stroke_start_pos = None
        if crop is not None:
            self.crop = list(crop)
        self.update()

    def set_brush_radius(self, r: float):
        self.brush_radius = max(0.002, min(0.25, float(r)))
        if self.tool == "spots":
            self.update()

    def set_redeye_radius(self, r: float):
        self.redeye_radius = max(0.004, min(0.15, float(r)))
        if self.tool == "redeye":
            self.update()

    def set_tool_points(self, points: list[dict]):
        self.tool_points = points
        self.update()

    def set_crop(self, crop: list[float] | None):
        self.crop = list(crop) if crop else None
        self.update()

    def set_crop_aspect(self, ratio: float | None):
        self.crop_aspect = float(ratio) if (ratio is not None and ratio > 0) else None
        if self.tool != "crop":
            return
        if self.crop_aspect and self.crop and self._size[0] and self._size[1]:
            self.crop = self._enforce_aspect_centered(self.crop, self.crop_aspect)
            self.cropChanged.emit(list(self.crop))
            self.update()

    def _norm_aspect(self, px_aspect: float) -> float:
        iw, ih = max(1, self._size[0]), max(1, self._size[1])
        return float(px_aspect) * (ih / iw)

    def _enforce_aspect_centered(self, crop: list[float], px_aspect: float) -> list[float]:
        x, y, cw, ch = crop
        cx, cy = x + cw / 2.0, y + ch / 2.0
        na = self._norm_aspect(px_aspect)
        if cw / max(ch, 1e-6) > na:
            cw = ch * na
        else:
            ch = cw / max(na, 1e-6)
        if cw > 1.0:
            cw = 1.0
            ch = min(1.0, cw / max(na, 1e-6))
        if ch > 1.0:
            ch = 1.0
            cw = min(1.0, ch * na)
        x = max(0.0, min(1.0 - cw, cx - cw / 2.0))
        y = max(0.0, min(1.0 - ch, cy - ch / 2.0))
        return [x, y, cw, ch]

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def resizeEvent(self, event):
        if self._fit:
            self._recalc_fit()
            if self._size[0]:
                self.zoomChanged.emit(self._zoom * 100.0)
        self._emit_viewport()
        super().resizeEvent(event)

    def wheelEvent(self, event):
        if not self._size[0]:
            return
        delta = event.angleDelta().y()
        if not delta:
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        new_zoom = max(0.03, min(16.0, self._zoom * factor))
        self.set_zoom(new_zoom, anchor=event.position())

    @staticmethod
    def _safe_xyr(pt) -> tuple[float, float, float] | None:
        if not isinstance(pt, dict):
            return None
        try:
            x = float(pt.get("x", 0.0))
            y = float(pt.get("y", 0.0))
            r = float(pt.get("r", 0.02))
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(r)) or r <= 0.0:
            return None
        return x, y, r

    @staticmethod
    def _safe_rect4(vals) -> tuple[float, float, float, float] | None:
        if not isinstance(vals, (list, tuple)) or len(vals) != 4:
            return None
        try:
            a, b, c, d = (float(v) for v in vals)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c) and math.isfinite(d)):
            return None
        return a, b, c, d

    def _crop_handle_hit(self, norm, pos) -> str | None:
        if self.tool != "crop" or not self.crop:
            return None
        rect4 = self._safe_rect4(self.crop)
        if rect4 is None:
            return None
        x, y, w, h = rect4
        pts = {
            "tl": (x, y), "tr": (x + w, y), "bl": (x, y + h), "br": (x + w, y + h),
            "t": (x + w / 2, y), "b": (x + w / 2, y + h),
            "l": (x, y + h / 2), "r": (x + w, y + h / 2),
        }
        for name, (nx, ny) in pts.items():
            p = self._img_to_widget(nx * self._size[0], ny * self._size[1])
            if abs(p.x() - pos.x()) <= 10 and abs(p.y() - pos.y()) <= 10:
                return name
        if x <= norm[0] <= x + w and y <= norm[1] <= y + h:
            return "move"
        return None

    def mousePressEvent(self, event):
        pos = event.position()
        if not self._size[0]:
            return
        norm = self._widget_to_norm(pos)
        if norm is None:
            return
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and self._space_pan):
            self._dragging_pan = True
            self._drag_start = event.position().toPoint() - self._offset.toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() == Qt.LeftButton:
            if (self.before_after and not self.before_after_side_by_side
                    and not self.show_original and abs(pos.x() - self._split_x()) <= 12):
                self._dragging_divider = True
                return
            if self.tool == "straighten":
                self._straighten_line = (pos, pos)
                self.update()
                return
            if self.tool == "crop":
                hit = self._crop_handle_hit(norm, pos)
                if hit:
                    self._crop_drag = (hit, norm, list(self.crop) if self.crop else [0, 0, 1, 1])
                    return
                elif norm[0] > 1 or norm[1] > 1 or norm[0] < 0 or norm[1] < 0:
                    return
                else:
                    self._crop_drag = ("new", norm, [norm[0], norm[1], 0.0, 0.0])
                    return
            if self.tool in ("control_points", "spots", "redeye"):
                for i, pt in enumerate(self.tool_points):
                    if not isinstance(pt, dict):
                        continue
                    if self.tool == "spots" and isinstance(pt.get("points"), list) and len(pt["points"]) >= 2:
                        continue  # freehand strokes are deleted via right-click, not pin-dragged
                    xyr = self._safe_xyr(pt)
                    if xyr is None:
                        continue
                    px = self._img_to_widget(xyr[0] * self._size[0], xyr[1] * self._size[1])
                    r = max(8.0, xyr[2] * max(self._size) * self._zoom)
                    if (px.x() - pos.x()) ** 2 + (px.y() - pos.y()) ** 2 <= r * r:
                        self._move_point = i
                        return
            if self.tool in ("gray_point", "pick_black", "pick_gray", "pick_white", "sample_curve", "sample_lch"):
                if 0 <= norm[0] <= 1 and 0 <= norm[1] <= 1:
                    self.imageClicked.emit(norm[0], norm[1])
                return
            if self.tool == "spots" and 0 <= norm[0] <= 1 and 0 <= norm[1] <= 1:
                self._active_stroke = [(norm[0], norm[1])]
                self._stroke_start_pos = pos
                self.update()
                return
            if self.tool in ("control_points", "redeye") and 0 <= norm[0] <= 1 and 0 <= norm[1] <= 1:
                self.imageClicked.emit(norm[0], norm[1])
                return
            self._dragging_pan = True
            self._drag_start = event.position().toPoint() - self._offset.toPoint()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() == Qt.RightButton and self.tool in ("control_points", "spots", "redeye"):
            for i, pt in enumerate(self.tool_points):
                xyr = self._safe_xyr(pt)
                if xyr is None:
                    continue
                r = max(8.0, xyr[2] * max(self._size) * self._zoom)
                pts_list = pt.get("points")
                if self.tool == "spots" and isinstance(pts_list, list) and len(pts_list) >= 2:
                    for item in pts_list:
                        if not isinstance(item, (list, tuple)) or len(item) < 2:
                            continue
                        try:
                            spx, spy = float(item[0]), float(item[1])
                        except (TypeError, ValueError):
                            continue
                        if not (math.isfinite(spx) and math.isfinite(spy)):
                            continue
                        wp = self._img_to_widget(spx * self._size[0], spy * self._size[1])
                        if (wp.x() - pos.x()) ** 2 + (wp.y() - pos.y()) ** 2 <= r * r:
                            self.pointRemoved.emit(i)
                            return
                else:
                    px = self._img_to_widget(xyr[0] * self._size[0], xyr[1] * self._size[1])
                    if (px.x() - pos.x()) ** 2 + (px.y() - pos.y()) ** 2 <= r * r:
                        self.pointRemoved.emit(i)
                        return

    def leaveEvent(self, event):
        if self._hover_pos is not None:
            self._hover_pos = None
            if self.tool in ("spots", "redeye"):
                self.update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position()
        self._hover_pos = pos
        if self._dragging_divider:
            rect = self._rect_widget()
            frac = (pos.x() - rect.left()) / max(1.0, rect.width())
            self.split_fraction = float(max(0.02, min(0.98, frac)))
            self.dividerMoved.emit(self.split_fraction)
            self.update()
            return
        if self._dragging_pan:
            self._fit = False
            self._fit_short_edge = False
            self._offset = QPointF((event.position().toPoint() - self._drag_start).x(),
                                   (event.position().toPoint() - self._drag_start).y())
            self._emit_viewport()
            self.update()
            return
        if self.tool == "straighten" and self._straighten_line is not None:
            self._straighten_line = (self._straighten_line[0], pos)
            self.update()
            return
        norm = self._widget_to_norm(pos)
        if norm is None:
            return
        if self._rgb is not None and 0.0 <= norm[0] < 1.0 and 0.0 <= norm[1] < 1.0:
            ix = int(norm[0] * self._size[0])
            iy = int(norm[1] * self._size[1])
            if 0 <= iy < self._rgb.shape[0] and 0 <= ix < self._rgb.shape[1]:
                px_val = self._rgb[iy, ix]
                self.pixelHovered.emit(ix, iy, float(px_val[0] * 255.0),
                                       float(px_val[1] * 255.0), float(px_val[2] * 255.0))
        if self.tool == "crop" and self._crop_drag:
            mode, start, orig = self._crop_drag
            nx, ny = norm[0], norm[1]
            na = self._norm_aspect(self.crop_aspect) if self.crop_aspect else None
            if mode == "new":
                x0, y0 = max(0.0, min(1.0, start[0])), max(0.0, min(1.0, start[1]))
                x1, y1 = max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))
                dx, dy = x1 - x0, y1 - y0
                if na is not None:
                    w = abs(dx)
                    h = w / max(na, 1e-6)
                    if abs(dy) > h:
                        h = abs(dy)
                        w = h * na
                    x1 = x0 + (w if dx >= 0 else -w)
                    y1 = y0 + (h if dy >= 0 else -h)
                    x1 = max(0.0, min(1.0, x1))
                    y1 = max(0.0, min(1.0, y1))
                    w = min(abs(x1 - x0), abs(y1 - y0) * na)
                    h = w / max(na, 1e-6)
                    x1 = x0 + (w if dx >= 0 else -w)
                    y1 = y0 + (h if dy >= 0 else -h)
                self.crop = [min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)]
            elif mode == "move":
                dx, dy = nx - start[0], ny - start[1]
                x = min(1.0 - orig[2], max(0.0, orig[0] + dx))
                y = min(1.0 - orig[3], max(0.0, orig[1] + dy))
                self.crop = [x, y, orig[2], orig[3]]
            else:
                x0, y0, w, h = orig
                x1, y1 = x0 + w, y0 + h
                if "l" in mode:
                    x0 = min(max(0.0, nx), x1 - 0.02)
                if "r" in mode:
                    x1 = max(min(1.0, nx), x0 + 0.02)
                if "t" in mode:
                    y0 = min(max(0.0, ny), y1 - 0.02)
                if "b" in mode:
                    y1 = max(min(1.0, ny), y0 + 0.02)
                cw, ch = x1 - x0, y1 - y0
                if na is not None:
                    if mode in ("t", "b"):
                        cw = min(1.0, ch * na)
                        cx = (x0 + x1) / 2.0
                        x0 = max(0.0, min(1.0 - cw, cx - cw / 2.0))
                        x1 = x0 + cw
                    else:
                        ch = cw / max(na, 1e-6)
                        if "t" in mode:
                            y0 = max(0.0, y1 - ch)
                            ch = y1 - y0
                            cw = ch * na
                            if "l" in mode:
                                x0 = max(0.0, x1 - cw)
                            else:
                                x1 = min(1.0, x0 + cw)
                        else:
                            y1 = min(1.0, y0 + ch)
                            ch = y1 - y0
                            cw = ch * na
                            if "l" in mode:
                                x0 = max(0.0, x1 - cw)
                            else:
                                x1 = min(1.0, x0 + cw)
                self.crop = [x0, y0, x1 - x0, y1 - y0]
            self.update()
            return
        if self.tool == "spots" and self._active_stroke is not None:
            cx_n = float(max(0.0, min(1.0, norm[0])))
            cy_n = float(max(0.0, min(1.0, norm[1])))
            last_x, last_y = self._active_stroke[-1]
            lp = self._img_to_widget(last_x * self._size[0], last_y * self._size[1])
            if math.hypot(pos.x() - lp.x(), pos.y() - lp.y()) >= 3.0:
                self._active_stroke.append((cx_n, cy_n))
            self.update()
            return
        if self._move_point >= 0 and 0 <= norm[0] <= 1 and 0 <= norm[1] <= 1:
            self.pointMoved.emit(self._move_point, norm[0], norm[1])
            return
        if self.tool in ("spots", "redeye"):
            self.update()
        if (self.before_after and not self.before_after_side_by_side
                and not self.show_original and abs(pos.x() - self._split_x()) <= 10):
            self.setCursor(Qt.SplitHCursor)
        elif self.tool == "crop":
            hit = self._crop_handle_hit(norm, pos)
            if hit in ("tl", "br"):
                self.setCursor(Qt.SizeFDiagCursor)
            elif hit in ("tr", "bl"):
                self.setCursor(Qt.SizeBDiagCursor)
            elif hit in ("t", "b"):
                self.setCursor(Qt.SizeVerCursor)
            elif hit in ("l", "r"):
                self.setCursor(Qt.SizeHorCursor)
            elif hit == "move":
                self.setCursor(Qt.SizeAllCursor)
            else:
                self.setCursor(Qt.CrossCursor)
        elif self.tool:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.OpenHandCursor if not self._dragging_pan else Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        if self._dragging_pan:
            self._dragging_pan = False
            self.setCursor(Qt.OpenHandCursor if (self._space_pan or not self.tool) else Qt.CrossCursor)
        if self.before_after:
            self._dragging_divider = False
        if self.tool == "straighten" and self._straighten_line is not None:
            p0, p1 = self._straighten_line
            self._straighten_line = None
            dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
            if math.hypot(dx, dy) >= 12.0:
                ang = math.degrees(math.atan2(dy, dx))
                while ang > 45.0:
                    ang -= 90.0
                while ang < -45.0:
                    ang += 90.0
                self.straightenAngleComputed.emit(round(-ang, 2))
            self.update()
        if self.tool == "crop" and self._crop_drag:
            self._crop_drag = None
            if self.crop:
                _x, _y, w, h = self.crop
                if w < 0.02 or h < 0.02:
                    self.crop = [0.0, 0.0, 1.0, 1.0]
                self.cropChanged.emit(list(self.crop))
        if self.tool == "spots" and self._active_stroke is not None:
            pts = self._active_stroke
            start_pos = self._stroke_start_pos
            self._active_stroke = None
            self._stroke_start_pos = None
            dist_px = math.hypot(event.position().x() - start_pos.x(),
                                 event.position().y() - start_pos.y()) if start_pos is not None else 0.0
            if len(pts) >= 2 and dist_px >= 6.0:
                self.strokeAdded.emit([[round(x, 4), round(y, 4)] for x, y in pts])
            elif pts:
                self.imageClicked.emit(pts[0][0], pts[0][1])
            self.update()
        if self._move_point >= 0:
            self._move_point = -1

    def mouseDoubleClickEvent(self, event):
        if self.tool == "crop":
            self.cropCommitted.emit()
        elif self.tool is None and event.button() == Qt.LeftButton and self._size[0]:
            # Double-click: toggle Fit <-> 100% centered on click
            if self._fit or abs(self._zoom - 1.0) > 0.05:
                self.set_zoom(1.0, anchor=event.position())
            else:
                self.fit_to_screen()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_Space and not event.isAutoRepeat() and self.tool:
            self._space_pan = True
            self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        if key == Qt.Key_BracketLeft and self.tool in ("spots", "redeye", "control_points"):
            self.brushScaleRequested.emit(0.85)
            event.accept()
            return
        if key == Qt.Key_BracketRight and self.tool in ("spots", "redeye", "control_points"):
            self.brushScaleRequested.emit(1.18)
            event.accept()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter) and self.tool == "crop":
            self.cropCommitted.emit()
        elif key == Qt.Key_Escape and self.tool == "crop":
            self.cropCancelled.emit()
        elif key in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_in()
        elif key == Qt.Key_Minus:
            self.zoom_out()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat() and self._space_pan:
            self._space_pan = False
            if not self._dragging_pan:
                self.setCursor(Qt.CrossCursor if self.tool else Qt.OpenHandCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def _draw_pill_text(self, p: QPainter, x: float, y: float, text: str,
                        fg: QColor = QColor("#eef0f3"), align_right: bool = False):
        f = QFont(self.font())
        f.setPointSize(8)
        f.setBold(True)
        p.setFont(f)
        fm = QFontMetrics(f)
        tw = fm.horizontalAdvance(text) + 14.0
        th = 20.0
        rx = x - tw if align_right else x
        box = QRectF(rx, y, tw, th)
        p.setBrush(QColor(16, 17, 20, 210))
        p.setPen(QPen(QColor("#3d414a"), 1.0))
        p.drawRoundedRect(box, 4.0, 4.0)
        p.setPen(fg)
        p.drawText(box, Qt.AlignCenter, text)

    def paintEvent(self, event):
        p = QPainter(self)
        t = current_theme()
        p.fillRect(self.rect(), QColor(t["bg_canvas"]))
        if self._rgb is None or self._qimg is None:
            cx, cy = self.width() / 2.0, self.height() / 2.0
            draw_glyph(p, "view_single", QRectF(cx - 22.0, cy - 42.0, 44.0, 44.0), QColor(t["border_subtle"]))
            p.setPen(QColor(t["text_muted"]))
            f = QFont(self.font())
            f.setPointSize(10)
            p.setFont(f)
            p.drawText(QRectF(0, cy + 10.0, self.width(), 28.0), Qt.AlignCenter,
                       "Select an image in the Browser to view it here")
            p.end()
            return

        rect = self._rect_widget()
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.Antialiasing, True)
        target = QRectF(rect)

        display_q = self._proof_q if (self._proof_q is not None and self.soft_proof_space != "off") else self._qimg

        if self.show_original and self._before_q is not None:
            p.drawImage(target, self._before_q)
            self._draw_pill_text(p, max(8.0, rect.left() + 10.0), max(8.0, rect.top() + 10.0),
                                 "Original", fg=QColor(ACCENT_AMBER))
        elif self.before_after and self._before_q is not None and self.before_after_side_by_side:
            # Side-by-side Before | After comparison (synchronized zoom/pan)
            gap = 4.0
            hw = max(10.0, (self.width() - gap) / 2.0)
            pane_l = QRectF(0.0, 0.0, hw, float(self.height()))
            pane_r = QRectF(hw + gap, 0.0, hw, float(self.height()))
            iw, ih = self._size
            sw_p, sh_p = max(1.0, hw - 12.0), max(1.0, self.height() - 12.0)
            if self._fit:
                sc = max(hw / iw, self.height() / ih) if self._fit_short_edge else min(sw_p / iw, sh_p / ih)
                dw, dh = iw * sc, ih * sc
                ox_rel = (hw - dw) / 2.0
                oy_rel = (self.height() - dh) / 2.0
            else:
                dw, dh = iw * self._zoom, ih * self._zoom
                cx_norm = (self.width() / 2.0 - self._offset.x()) / max(1.0, dw)
                cy_norm = (self.height() / 2.0 - self._offset.y()) / max(1.0, dh)
                ox_rel = hw / 2.0 - cx_norm * dw
                oy_rel = self.height() / 2.0 - cy_norm * dh
            p.save()
            p.setClipRect(pane_l)
            p.drawImage(QRectF(pane_l.left() + ox_rel, oy_rel, dw, dh), self._before_q)
            p.restore()
            p.save()
            p.setClipRect(pane_r)
            p.drawImage(QRectF(pane_r.left() + ox_rel, oy_rel, dw, dh), display_q)
            p.restore()
            p.fillRect(QRectF(hw, 0.0, gap, float(self.height())), QColor("#2a2d34"))
            self._draw_pill_text(p, 10.0, 10.0, "Before")
            self._draw_pill_text(p, pane_r.left() + 10.0, 10.0, "After", fg=QColor(ACCENT_AMBER))
        elif self.before_after and self._before_q is not None:
            left = QRectF(rect.left(), rect.top(), rect.width() * self.split_fraction, rect.height())
            right = QRectF(rect.left() + rect.width() * self.split_fraction, rect.top(),
                           rect.width() * (1.0 - self.split_fraction), rect.height())
            sx_l = self._before_q.width() * self.split_fraction
            p.drawImage(left, self._before_q, QRectF(0, 0, sx_l, self._before_q.height()))
            src_r = QRectF(display_q.width() * self.split_fraction, 0,
                           display_q.width() * (1.0 - self.split_fraction), display_q.height())
            p.drawImage(right, display_q, src_r)

            # Aligned divider line + draggable center handle
            sx = self._split_x()
            p.setPen(QPen(QColor(0, 0, 0, 150), 3.0))
            p.drawLine(QPointF(sx, rect.top()), QPointF(sx, rect.bottom()))
            p.setPen(QPen(QColor("#f2f4f7"), 1.4))
            p.drawLine(QPointF(sx, rect.top()), QPointF(sx, rect.bottom()))

            cy = rect.center().y()
            p.setBrush(QColor(24, 26, 30, 230))
            p.setPen(QPen(QColor(ACCENT_AMBER), 1.4))
            p.drawEllipse(QPointF(sx, cy), 12.0, 12.0)
            # Tiny left/right carets inside handle
            p.setPen(QPen(QColor("#eef0f3"), 1.3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolyline(QPolygonF([QPointF(sx - 3.5, cy - 3.5), QPointF(sx - 6.8, cy), QPointF(sx - 3.5, cy + 3.5)]))
            p.drawPolyline(QPolygonF([QPointF(sx + 3.5, cy - 3.5), QPointF(sx + 6.8, cy), QPointF(sx + 3.5, cy + 3.5)]))

            self._draw_pill_text(p, max(8.0, rect.left() + 10.0), max(8.0, rect.top() + 10.0), "Before")
            self._draw_pill_text(p, min(self.width() - 8.0, rect.right() - 10.0),
                                 max(8.0, rect.top() + 10.0), "After",
                                 fg=QColor(ACCENT_AMBER), align_right=True)
        else:
            p.drawImage(target, display_q)

        if self._cp_mask is not None and self.tool == "control_points":
            self._paint_cp_mask(p, self._cp_mask, rect)
        if self.show_gamut_warning and self._gamut_mask is not None:
            self._paint_mask(p, self._gamut_mask, rect, QColor(235, 48, 220, 175))
        if self.show_highlights and self._hi_mask is not None:
            self._paint_mask(p, self._hi_mask, rect, QColor(255, 65, 65, 165))
        if self.show_shadows and self._lo_mask is not None:
            self._paint_mask(p, self._lo_mask, rect, QColor(72, 130, 255, 145))
        if (self.soft_proof_space != "off" or self.show_gamut_warning) and not self.before_after and not self.show_original:
            sp_lbl = dict(_icc.SOFT_PROOF_SPACES).get(self.soft_proof_space, self.soft_proof_space)
            pill = f"Soft Proof: {sp_lbl}" if self.soft_proof_space != "off" else "Gamut Warning (CMYK)"
            if self.soft_proof_space != "off" and self.show_gamut_warning:
                pill += " · Gamut"
            self._draw_pill_text(p, max(8.0, rect.left() + 10.0), max(8.0, rect.top() + 10.0),
                                 pill, fg=QColor("#f08cff" if self.show_gamut_warning else ACCENT_AMBER))
        if self.show_focus_box and self._focus_rect is not None:
            self._paint_focus_box(p, rect)
        if self.show_grid:
            p.setPen(QPen(QColor(255, 255, 255, 115), 1.0))
            for i in (1, 2):
                x = rect.left() + rect.width() * i / 3.0
                y = rect.top() + rect.height() * i / 3.0
                p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        if self.tool == "crop" and self.crop:
            self._paint_crop(p, rect)
        if self.tool == "straighten" and self._straighten_line is not None:
            self._paint_straighten_line(p)
        if self.tool in ("control_points", "spots", "redeye"):
            self._paint_tool_points(p)
        if self.tool == "spots" and self._active_stroke and len(self._active_stroke) >= 2:
            self._paint_active_stroke(p)
        if self.tool in ("spots", "redeye") and self._hover_pos is not None:
            self._paint_brush_cursor(p)
        if self.slideshow_overlay_text:
            self._paint_slideshow_hud(p)
        p.end()

    def _paint_slideshow_hud(self, p: QPainter):
        txt = self.slideshow_overlay_text or ""
        f = QFont(self.font())
        f.setPointSize(9)
        p.setFont(f)
        fm = QFontMetrics(f)
        tw = min(self.width() - 180, fm.horizontalAdvance(txt) + 22)
        box = QRectF(14.0, self.height() - 40.0, tw, 26.0)
        p.setBrush(QColor(14, 15, 18, 205))
        p.setPen(QPen(QColor("#3c4048"), 1.0))
        p.drawRoundedRect(box, 5.0, 5.0)
        p.setPen(QColor("#eef0f3"))
        p.drawText(box.adjusted(10, 0, -10, 0), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(txt, Qt.ElideRight, int(tw - 20)))

        hint = "Esc: Stop Slideshow"
        hw = fm.horizontalAdvance(hint) + 20
        hbox = QRectF(self.width() - hw - 14.0, self.height() - 40.0, hw, 26.0)
        p.setBrush(QColor(14, 15, 18, 195))
        p.setPen(QPen(QColor("#3c4048"), 1.0))
        p.drawRoundedRect(hbox, 5.0, 5.0)
        p.setPen(QColor(ACCENT_AMBER))
        p.drawText(hbox, Qt.AlignCenter, hint)

    def _paint_cp_mask(self, p: QPainter, mask: np.ndarray, rect: QRectF):
        if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.size == 0:
            return
        step = max(1, mask.shape[0] // 800)
        sub = np.clip(mask[::step, ::step] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        h, w = sub.shape
        rgb_m = np.ascontiguousarray(np.repeat(sub[..., None], 3, axis=2))
        qimg = QImage(rgb_m.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        p.drawImage(rect, qimg)

    def _paint_focus_box(self, p: QPainter, rect: QRectF):
        frect = self._safe_rect4(self._focus_rect)
        if frect is None:
            return
        fx, fy, fw, fh = frect
        fr = QRectF(rect.left() + fx * rect.width(), rect.top() + fy * rect.height(),
                    fw * rect.width(), fh * rect.height())
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(10, 11, 13, 220), 3.4))
        p.drawRect(fr)
        p.setPen(QPen(QColor(FOCUS_RED), 1.8))
        p.drawRect(fr)
        # Corner ticks + subtle center cross
        arm = min(8.0, fr.width() * 0.25, fr.height() * 0.25)
        p.setPen(QPen(QColor("#ff6b63"), 2.2))
        for cx0, cy0, dx, dy in (
            (fr.left(), fr.top(), 1, 1), (fr.right(), fr.top(), -1, 1),
            (fr.left(), fr.bottom(), 1, -1), (fr.right(), fr.bottom(), -1, -1),
        ):
            p.drawLine(QPointF(cx0, cy0), QPointF(cx0 + dx * arm, cy0))
            p.drawLine(QPointF(cx0, cy0), QPointF(cx0, cy0 + dy * arm))
        cx, cy = fr.center().x(), fr.center().y()
        p.setPen(QPen(QColor(FOCUS_RED), 1.4))
        p.drawLine(QPointF(cx - 5, cy), QPointF(cx + 5, cy))
        p.drawLine(QPointF(cx, cy - 5), QPointF(cx, cy + 5))

    def _paint_straighten_line(self, p: QPainter):
        p0, p1 = self._straighten_line
        p.setPen(QPen(QColor(12, 13, 15, 220), 3.4))
        p.drawLine(p0, p1)
        p.setPen(QPen(QColor(ACCENT_AMBER), 1.8))
        p.drawLine(p0, p1)
        p.setBrush(QColor(ACCENT_AMBER))
        p.setPen(QPen(QColor("#101113"), 1.0))
        p.drawEllipse(p0, 3.5, 3.5)
        p.drawEllipse(p1, 3.5, 3.5)
        dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
        if math.hypot(dx, dy) >= 8.0:
            ang = math.degrees(math.atan2(dy, dx))
            while ang > 45.0:
                ang -= 90.0
            while ang < -45.0:
                ang += 90.0
            self._draw_pill_text(p, p1.x() + 12.0, p1.y() - 24.0, f"{-ang:+.2f}°", fg=QColor(ACCENT_AMBER))

    def _paint_mask(self, p: QPainter, mask: np.ndarray, rect: QRectF, color: QColor):
        if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.size == 0:
            return
        h, w = mask.shape
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[mask] = (color.blue(), color.green(), color.red(), color.alpha())
        img = QImage(arr.data, w, h, 4 * w, QImage.Format_ARGB32).copy()
        p.setOpacity(0.92)
        p.drawImage(rect, img)
        p.setOpacity(1.0)

    def _paint_crop(self, p: QPainter, rect: QRectF):
        crect = self._safe_rect4(self.crop)
        if crect is None:
            return
        x, y, w, h = crect
        c = QRectF(rect.left() + x * rect.width(), rect.top() + y * rect.height(),
                   w * rect.width(), h * rect.height())
        shade = QColor(0, 0, 0, 158)
        p.fillRect(QRectF(rect.left(), rect.top(), rect.width(), max(0.0, c.top() - rect.top())), shade)
        p.fillRect(QRectF(rect.left(), c.bottom(), rect.width(), max(0.0, rect.bottom() - c.bottom())), shade)
        p.fillRect(QRectF(rect.left(), c.top(), max(0.0, c.left() - rect.left()), c.height()), shade)
        p.fillRect(QRectF(c.right(), c.top(), max(0.0, rect.right() - c.right()), c.height()), shade)

        # Rule-of-thirds grid inside crop
        p.setPen(QPen(QColor(255, 255, 255, 105), 1.0))
        for i in (1, 2):
            p.drawLine(QPointF(c.left() + c.width() * i / 3.0, c.top()),
                       QPointF(c.left() + c.width() * i / 3.0, c.bottom()))
            p.drawLine(QPointF(c.left(), c.top() + c.height() * i / 3.0),
                       QPointF(c.right(), c.top() + c.height() * i / 3.0))

        # Main crisp border
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#ffffff"), 1.3))
        p.drawRect(c)

        # corner L-brackets
        leg = min(14.0, c.width() * 0.2, c.height() * 0.2)
        for cx0, cy0, dx, dy in (
            (c.left(), c.top(), 1, 1), (c.right(), c.top(), -1, 1),
            (c.left(), c.bottom(), 1, -1), (c.right(), c.bottom(), -1, -1),
        ):
            p.setPen(QPen(QColor(12, 13, 15, 200), 4.2, Qt.SolidLine, Qt.SquareCap))
            p.drawLine(QPointF(cx0, cy0), QPointF(cx0 + dx * leg, cy0))
            p.drawLine(QPointF(cx0, cy0), QPointF(cx0, cy0 + dy * leg))
            p.setPen(QPen(QColor(ACCENT_AMBER), 2.4, Qt.SolidLine, Qt.SquareCap))
            p.drawLine(QPointF(cx0, cy0), QPointF(cx0 + dx * leg, cy0))
            p.drawLine(QPointF(cx0, cy0), QPointF(cx0, cy0 + dy * leg))

        # 4 Edge midpoint ticks (matching _crop_handle_hit t/b/l/r)
        p.setPen(QPen(QColor("#ffffff"), 2.4, Qt.SolidLine, Qt.RoundCap))
        mx, my = c.center().x(), c.center().y()
        if c.width() > 48:
            p.drawLine(QPointF(mx - 7, c.top()), QPointF(mx + 7, c.top()))
            p.drawLine(QPointF(mx - 7, c.bottom()), QPointF(mx + 7, c.bottom()))
        if c.height() > 48:
            p.drawLine(QPointF(c.left(), my - 7), QPointF(c.left(), my + 7))
            p.drawLine(QPointF(c.right(), my - 7), QPointF(c.right(), my + 7))

        # Live crop pixel dimensions badge
        fw, fh = self._full_size if self._full_size else self._size
        if fw > 0 and fh > 0 and c.width() > 90 and c.height() > 36:
            pw = max(1, int(round(w * fw)))
            ph = max(1, int(round(h * fh)))
            self._draw_pill_text(p, c.right() - 8.0, c.bottom() - 26.0,
                                 f"{pw} × {ph} px", fg=QColor(ACCENT_AMBER), align_right=True)

    def _paint_active_stroke(self, p: QPainter):
        pts = [self._img_to_widget(x * self._size[0], y * self._size[1]) for x, y in self._active_stroke]
        r_px = max(4.0, self.brush_radius * max(self._size) * self._zoom)
        poly = QPolygonF(pts)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(76, 201, 240, 85), r_px * 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(poly)
        p.setPen(QPen(QColor("#4cc9f0"), 1.6, Qt.DashLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(poly)

    def _paint_brush_cursor(self, p: QPainter):
        rad_norm = self.brush_radius if self.tool == "spots" else self.redeye_radius
        r_px = max(5.0, rad_norm * max(self._size) * self._zoom)
        col = QColor("#4cc9f0" if self.tool == "spots" else "#ff6b6b")
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(12, 13, 16, 190), 2.6))
        p.drawEllipse(self._hover_pos, r_px, r_px)
        p.setPen(QPen(col, 1.3, Qt.DashLine))
        p.drawEllipse(self._hover_pos, r_px, r_px)

    def _paint_tool_points(self, p: QPainter):
        f = QFont(self.font())
        f.setPointSize(8)
        f.setBold(True)
        p.setFont(f)
        for i, pt in enumerate(self.tool_points):
            xyr = self._safe_xyr(pt)
            if xyr is None:
                continue
            cx, cy = xyr[0] * self._size[0], xyr[1] * self._size[1]
            r = max(6.0, xyr[2] * max(self._size)) * self._zoom
            wp = self._img_to_widget(cx, cy)
            enabled = pt.get("enabled", True)
            is_active = (self.tool == "control_points" and i == self.active_point_index)

            if self.tool == "control_points":
                col = QColor(ACCENT_AMBER if is_active else "#e0e4eb")
            elif self.tool == "redeye":
                col = QColor("#ff6b6b")
            else:
                col = QColor("#4cc9f0")
            col.setAlpha(255 if enabled else 110)

            stroke_pts = pt.get("points") if self.tool == "spots" else None
            wpts: list[QPointF] = []
            if isinstance(stroke_pts, list) and len(stroke_pts) >= 2:
                for item in stroke_pts:
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        continue
                    try:
                        sx, sy = float(item[0]), float(item[1])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(sx) and math.isfinite(sy):
                        wpts.append(self._img_to_widget(sx * self._size[0], sy * self._size[1]))
            if len(wpts) >= 2:
                poly = QPolygonF(wpts)
                p.setBrush(Qt.NoBrush)
                band = QColor(col)
                band.setAlpha(60 if enabled else 28)
                p.setPen(QPen(band, max(4.0, r * 2.0), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolyline(poly)
                p.setPen(QPen(QColor(12, 13, 16, 200), 2.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolyline(poly)
                p.setPen(QPen(col, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolyline(poly)
                wp = wpts[0]
            else:
                # Outer radius ring (dashed for control-point influence zone)
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(12, 13, 16, 200), 2.8))
                p.drawEllipse(wp, r, r)
                style = Qt.DashLine if self.tool == "control_points" else Qt.SolidLine
                p.setPen(QPen(col, 1.5, style))
                p.drawEllipse(wp, r, r)

            # Center pin target
            p.setPen(QPen(QColor("#101113"), 2.2))
            p.drawLine(QPointF(wp.x() - 6, wp.y()), QPointF(wp.x() + 6, wp.y()))
            p.drawLine(QPointF(wp.x(), wp.y() - 6), QPointF(wp.x(), wp.y() + 6))
            p.setPen(QPen(col, 1.3))
            p.drawLine(QPointF(wp.x() - 5, wp.y()), QPointF(wp.x() + 5, wp.y()))
            p.drawLine(QPointF(wp.x(), wp.y() - 5), QPointF(wp.x(), wp.y() + 5))
            p.setBrush(col)
            p.setPen(QPen(QColor("#101113"), 1.0))
            p.drawEllipse(wp, 3.0, 3.0)

            # Numbered dark pill badge (always readable over any background)
            tag = str(i + 1)
            bx = wp.x() + min(r, 42.0) * 0.72 + 4.0
            by = wp.y() - min(r, 42.0) * 0.72 - 14.0
            badge = QRectF(bx, by, 18.0, 16.0)
            p.setBrush(QColor(18, 19, 22, 225))
            p.setPen(QPen(col, 1.1))
            p.drawRoundedRect(badge, 4.0, 4.0)
            p.setPen(col)
            p.drawText(badge, Qt.AlignCenter, tag)
