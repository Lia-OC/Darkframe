"""Reusable Qt widgets: pro sliders, tick checkboxes, collapsible sections,
histogram with clipping indicators, curve editor, navigator, star/label bars.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QImage, QLinearGradient, QPainter,
                           QPainterPath, QPen, QPolygonF)
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                               QSizePolicy, QSlider, QSpinBox, QVBoxLayout, QWidget)

from ..model.sidecar import LABEL_COLORS, LABEL_DISPLAY
from .theme import (ACCENT_AMBER, ACCENT_BLUE, ACCENT_SLIDER, BG_CANVAS, BORDER_SUBTLE,
                    CLIP_HIGHLIGHT, CLIP_SHADOW, TEXT_DISABLED, TEXT_MUTED, TEXT_PRIMARY,
                    TEXT_SECONDARY, current_theme, draw_glyph)


def _normalize_histogram(hist) -> dict | None:
    """Coerce a possibly partial/malformed histogram dict into 256-sample channels."""
    if not isinstance(hist, dict):
        return None

    def norm(arr):
        if arr is None:
            return None
        try:
            seq = list(arr)[:256]
        except TypeError:
            return None
        out: list[float] = []
        for v in seq:
            try:
                f = float(v)
            except (TypeError, ValueError):
                f = 0.0
            if not math.isfinite(f):
                f = 0.0
            out.append(max(0.0, min(1.0, f)))
        if len(out) < 256:
            out.extend([0.0] * (256 - len(out)))
        return out

    channels = {ch: norm(hist.get(ch)) for ch in ("r", "g", "b")}
    luma = norm(hist.get("luma"))
    available = [arr for arr in channels.values() if arr is not None]
    if luma is None:
        if not available:
            return None
        luma = [max(vals) for vals in zip(*available)]
    for ch in ("r", "g", "b"):
        if channels[ch] is None:
            channels[ch] = list(luma)
    return {"r": channels["r"], "g": channels["g"], "b": channels["b"], "luma": luma}


class TickCheckBox(QCheckBox):
    """QCheckBox with crisp antialiased QPainter checkmark."""

    def __init__(self, text: str = "", muted: bool = False, parent=None):
        super().__init__(text, parent)
        self._muted = bool(muted)
        self._hover = False
        self.setAttribute(Qt.WA_Hover, True)
        if not text:
            self.setFixedSize(16, 16)

    def sizeHint(self) -> QSize:
        if not self.text():
            return QSize(16, 16)
        fm = QFontMetrics(self.font())
        return QSize(20 + fm.horizontalAdvance(self.text()) + 4, max(18, fm.height() + 4))

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        box_s = 13.0
        bx = 1.5
        by = (self.height() - box_s) / 2.0
        box = QRectF(bx, by, box_s, box_s)

        enabled = self.isEnabled()
        checked = self.isChecked()
        t = current_theme()
        if not enabled:
            fill = QColor(t["bg_base"]) if not checked else QColor(t["border_subtle"])
            border = QColor(t["border_subtle"])
            tick = QColor(t["text_disabled"])
        elif checked:
            if self._muted:
                fill = QColor(t["cb_muted_border"] if self._hover else t["cb_muted_fill"])
                border = QColor(t["cb_muted_border"])
                tick = QColor("#ffffff")
            else:
                fill = QColor(t["accent_slider"] if self._hover else t["accent_blue"])
                border = QColor(t["accent_slider"])
                tick = QColor("#ffffff")
        else:
            fill = QColor(t["bg_hover"] if self._hover else t["cb_fill_off"])
            border = QColor(t["accent"] if self._hover else t["cb_border_off"])
            tick = QColor("#ffffff")

        p.setPen(QPen(border, 1.0))
        p.setBrush(fill)
        p.drawRoundedRect(box, 2.4, 2.4)

        if checked:
            tpen = QPen(tick, 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            p.setPen(tpen)
            p.drawPolyline(QPolygonF([
                QPointF(bx + 3.0, by + 6.7),
                QPointF(bx + 5.6, by + 9.4),
                QPointF(bx + 10.2, by + 3.7),
            ]))

        txt = self.text()
        if txt:
            p.setPen(QColor(t["text_primary"] if enabled else t["text_disabled"]))
            p.setFont(self.font())
            trect = QRectF(bx + box_s + 6.0, 0.0, max(0.0, self.width() - (bx + box_s + 6.0)), float(self.height()))
            p.drawText(trect, Qt.AlignVCenter | Qt.AlignLeft, txt)
        p.end()


class ProSlider(QSlider):
    """Studio horizontal slider with bipolar center zero-tick and zero-origin fill."""

    doubleClicked = Signal()

    def __init__(self, orientation=Qt.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self._hover = False
        self._default_int: int | None = None
        self.setFixedHeight(20)
        self.setMouseTracking(True)

    def set_default_int(self, v: int):
        self._default_int = int(v)
        self.update()

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        cy = h / 2.0
        pad = 6.5
        span = max(1.0, w - 2.0 * pad)

        lo, hi = self.minimum(), self.maximum()
        rng = max(1, hi - lo)
        val = self.value()
        enabled = self.isEnabled()

        def x_for(v: float) -> float:
            frac = max(0.0, min(1.0, (v - lo) / rng))
            return pad + frac * span

        hx = x_for(val)
        bipolar = (lo < 0 < hi)

        # Track groove
        t = current_theme()
        groove_col = QColor(t["slider_groove"]) if enabled else QColor(t["border_hairline"])
        p.setPen(Qt.NoPen)
        p.setBrush(groove_col)
        p.drawRoundedRect(QRectF(pad, cy - 1.5, span, 3.0), 1.5, 1.5)

        # Bipolar center zero-tick mark
        if bipolar:
            zx = x_for(0.0)
            p.setPen(QPen(QColor(t["text_muted"]) if enabled else QColor(t["border_subtle"]), 1.0))
            p.drawLine(QPointF(zx, cy - 4.8), QPointF(zx, cy + 4.8))
            fill_l = min(zx, hx)
            fill_w = abs(hx - zx)
        else:
            fill_l = pad
            fill_w = max(0.0, hx - pad)

        # Active fill bar
        if fill_w > 0.5:
            fill_col = QColor(t["accent_slider"]) if enabled else QColor(t["border_subtle"])
            p.setPen(Qt.NoPen)
            p.setBrush(fill_col)
            p.drawRoundedRect(QRectF(fill_l, cy - 1.5, fill_w, 3.0), 1.5, 1.5)

        # Handle thumb
        r = 5.2 if (self._hover or self.isSliderDown()) and enabled else 4.7
        if not enabled:
            h_fill = QColor(t["text_disabled"])
            h_border = QColor(t["border_subtle"])
        elif self.isSliderDown():
            h_fill = QColor(t["accent"])
            h_border = QColor(t["slider_thumb_border"])
        elif self._hover:
            h_fill = QColor("#ffffff")
            h_border = QColor(t["accent"])
        else:
            h_fill = QColor(t["slider_thumb"])
            h_border = QColor(t["slider_thumb_border"])

        p.setPen(QPen(h_border, 1.1))
        p.setBrush(h_fill)
        p.drawEllipse(QPointF(hx, cy), r, r)

        # Subtle accent pinpoint on modified handle
        if enabled and self._default_int is not None and val != self._default_int and not self.isSliderDown():
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t["accent"]))
            p.drawEllipse(QPointF(hx, cy), 1.5, 1.5)
        p.end()


class SliderRow(QWidget):
    """Label + bipolar studio slider + right-aligned numeric field (double-click to reset)."""

    valueChanged = Signal(float)

    def __init__(self, label: str, minimum: float, maximum: float, value: float = 0.0,
                 step: float = 1.0, decimals: int = 0, suffix: str = "", default: float | None = None,
                 parent=None, tip: str = ""):
        super().__init__(parent)
        self._min = minimum
        self._max = maximum
        self._step = step
        self._decimals = decimals
        self._default = value if default is None else default
        self._scale = 1.0 / step if step < 1 else 1.0
        self._updating = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 1, 2, 1)
        lay.setSpacing(6)

        self.name_label = QLabel(label)
        self.name_label.setObjectName("sliderName")
        self.name_label.setMinimumWidth(104)
        self.name_label.setToolTip(tip or "Double-click to reset")
        lay.addWidget(self.name_label)

        self.slider = ProSlider(Qt.Horizontal)
        self.slider.setMinimum(int(round(minimum * self._scale)))
        self.slider.setMaximum(int(round(maximum * self._scale)))
        self.slider.setSingleStep(1)
        self.slider.setPageStep(max(1, int(round((maximum - minimum) * self._scale / 10))))
        self.slider.set_default_int(int(round(self._default * self._scale)))
        self.slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.slider.setToolTip(tip or "Double-click to reset")
        lay.addWidget(self.slider, 1)

        self.spin = QDoubleSpinBox() if decimals > 0 else QSpinBox()
        self.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.spin.setRange(minimum, maximum)
        if decimals > 0:
            self.spin.setDecimals(decimals)
            self.spin.setSingleStep(step)
        else:
            self.spin.setSingleStep(max(1, int(step)))
        if suffix:
            self.spin.setSuffix(suffix)
        spin_w = 68 if suffix else (58 if decimals else 52)
        self.spin.setFixedWidth(spin_w)
        self.spin.setKeyboardTracking(False)
        lay.addWidget(self.spin)

        self.slider.valueChanged.connect(self._on_slider)
        self.slider.doubleClicked.connect(lambda: self._on_reset(None))
        self.spin.valueChanged.connect(self._on_spin)
        self.name_label.mouseDoubleClickEvent = self._on_reset  # type: ignore
        self.set_value(value)

    def _update_modified_style(self, v: float):
        is_mod = abs(float(v) - float(self._default)) > max(1e-5, self._step * 0.1)
        target = "sliderNameModified" if is_mod else "sliderName"
        if self.name_label.objectName() != target:
            self.name_label.setObjectName(target)
            self.name_label.style().unpolish(self.name_label)
            self.name_label.style().polish(self.name_label)

    def _on_slider(self, iv: int):
        if self._updating:
            return
        v = iv / self._scale
        self._set_spin(v)
        self._update_modified_style(v)
        self.valueChanged.emit(float(v))

    def _on_spin(self, v):
        if self._updating:
            return
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(float(v) * self._scale)))
        self.slider.blockSignals(False)
        self._update_modified_style(float(v))
        self.valueChanged.emit(float(v))

    def _on_reset(self, _event):
        if not self.isEnabled():
            return
        self.set_value(self._default)
        self.valueChanged.emit(float(self._default))

    def _set_spin(self, v: float):
        self._updating = True
        self.spin.blockSignals(True)
        if self._decimals > 0:
            self.spin.setValue(v)
        else:
            self.spin.setValue(int(round(v)))
        self.spin.blockSignals(False)
        self._updating = False

    def value(self) -> float:
        return float(self.spin.value())

    def set_value(self, v: float, emit: bool = False):
        try:
            fv = float(v)
        except (TypeError, ValueError):
            fv = float(self._default)
        if not math.isfinite(fv):
            fv = float(self._default)
        v = float(max(self._min, min(self._max, fv)))
        self._updating = True
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(v * self._scale)))
        self.slider.blockSignals(False)
        self._updating = False
        self._set_spin(v)
        self._update_modified_style(v)
        if emit:
            self.valueChanged.emit(v)

    def set_enabled_state(self, enabled: bool):
        self.setEnabled(enabled)


class _GlyphWidget(QWidget):
    """Tiny vector glyph painted via theme.draw_glyph (chevron, section icon, modified dot)."""

    def __init__(self, glyph: str | None = None, size: int = 14, color: str = TEXT_SECONDARY,
                 parent=None):
        super().__init__(parent)
        self._glyph = glyph
        self._color = QColor(color)
        self._dot_mode = False
        self._dot_on = False
        self.setFixedSize(size, size)

    def set_glyph(self, glyph: str, color: str | None = None):
        self._dot_mode = False
        self._glyph = glyph
        if color is not None:
            self._color = QColor(color)
        self.update()

    def set_color(self, color: str):
        self._color = QColor(color)
        self.update()

    def set_dot(self, on: bool):
        self._dot_mode = True
        self._dot_on = bool(on)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = current_theme()
        if self._dot_mode:
            if self._dot_on:
                # Subtle accent glow halo + crisp core dot
                glow = QColor(t["accent"])
                glow.setAlpha(75)
                p.setPen(Qt.NoPen)
                p.setBrush(glow)
                cx, cy = self.width() / 2.0, self.height() / 2.0
                p.drawEllipse(QPointF(cx, cy), 4.0, 4.0)
                p.setBrush(QColor(t["accent"]))
                p.drawEllipse(QPointF(cx, cy), 2.6, 2.6)
        elif self._glyph:
            r = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
            draw_glyph(p, self._glyph, r, self._color)
        p.end()


class ClickableHeader(QWidget):
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class CollapsibleSection(QWidget):
    """Collapsible adjustment section with amber modified dot."""

    enabledChanged = Signal(bool)
    expandChanged = Signal(bool)

    def __init__(self, title: str, checkable: bool = True, expanded: bool = False, parent=None,
                 icon_name: str | None = None, nested: bool = False):
        super().__init__(parent)
        self._title = title
        self._nested = bool(nested)
        self._icon_name = icon_name
        self._modified = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header = ClickableHeader()
        self.header.setObjectName("subSectionHeader" if nested else "sectionHeader")
        self.header.setFixedHeight(24 if nested else 28)
        hlay = QHBoxLayout(self.header)
        hlay.setContentsMargins(10 if nested else 6, 2, 6, 2)
        hlay.setSpacing(5)

        self._mod_dot = _GlyphWidget(size=9)
        self._mod_dot.set_dot(False)
        if not nested:
            hlay.addWidget(self._mod_dot)

        t_init = current_theme()
        self._icon_widget: _GlyphWidget | None = None
        if icon_name:
            self._icon_widget = _GlyphWidget(icon_name, size=14, color=t_init["text_secondary"])
            hlay.addWidget(self._icon_widget)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("subSectionTitle" if nested else "sectionTitle")
        hlay.addWidget(self.title_label)
        hlay.addStretch(1)

        self._tools_layout = QHBoxLayout()
        self._tools_layout.setContentsMargins(0, 0, 0, 0)
        self._tools_layout.setSpacing(3)
        hlay.addLayout(self._tools_layout)

        self.check = TickCheckBox("", muted=True)
        self.check.setVisible(checkable)
        self._checkable = checkable
        hlay.addWidget(self.check)

        self.arrow = _GlyphWidget("chevron_down" if expanded else "chevron_right",
                                  size=12, color=t_init["text_primary"] if expanded else t_init["text_muted"])
        hlay.addWidget(self.arrow)
        root.addWidget(self.header)

        self.body = QWidget()
        self.body.setAttribute(Qt.WA_StyledBackground, True)
        self.body.setObjectName("subSectionBody" if nested else "sectionBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10 if nested else 8, 5, 6, 8)
        self.body_layout.setSpacing(3)
        root.addWidget(self.body)
        self.body.setVisible(expanded)
        self._expanded = expanded

        self.header.clicked.connect(self.toggle)
        self.check.stateChanged.connect(self._on_check_changed)

    def _on_check_changed(self, _state):
        on = self.check.isChecked()
        t = current_theme()
        self.title_label.setStyleSheet("" if on else f"color: {t['text_muted']};")
        self.enabledChanged.emit(on)

    def set_modified(self, modified: bool):
        self._modified = bool(modified)
        self._mod_dot.set_dot(self._modified)
        t = current_theme()
        if self._icon_widget is not None:
            self._icon_widget.set_color(t["accent"] if self._modified else t["text_secondary"])

    def refresh_theme(self):
        t = current_theme()
        self._mod_dot.update()
        if self._icon_widget is not None:
            self._icon_widget.set_color(t["accent"] if self._modified else t["text_secondary"])
        self.arrow.set_glyph("chevron_down" if self._expanded else "chevron_right",
                             t["text_primary"] if self._expanded else t["text_muted"])
        if self._checkable and not self.check.isChecked():
            self.title_label.setStyleSheet(f"color: {t['text_muted']};")
        else:
            self.title_label.setStyleSheet("")
        self.check.update()
        self.update()

    def is_modified(self) -> bool:
        return self._modified

    def add_tool(self, widget: QWidget):
        self._tools_layout.addWidget(widget)

    def add_row(self, w: QWidget):
        self.body_layout.addWidget(w)
        return w

    def add_spacer(self):
        self.body_layout.addStretch(1)

    def toggle(self):
        self.set_expanded(not self._expanded)

    def set_expanded(self, exp: bool):
        self._expanded = bool(exp)
        self.body.setVisible(self._expanded)
        t = current_theme()
        self.arrow.set_glyph("chevron_down" if self._expanded else "chevron_right",
                             t["text_primary"] if self._expanded else t["text_muted"])
        self.expandChanged.emit(self._expanded)

    def set_checked(self, on: bool, emit: bool = False):
        self.check.blockSignals(True)
        self.check.setChecked(bool(on))
        self.check.blockSignals(False)
        t = current_theme()
        self.title_label.setStyleSheet("" if on else f"color: {t['text_muted']};")
        if emit:
            self.enabledChanged.emit(bool(on))

    def is_checked(self) -> bool:
        return self.check.isChecked()


class HistogramWidget(QWidget):
    """RGB / split RGB / luminance histogram with clickable clipping triangles."""

    shadowClipClicked = Signal()
    highlightClipClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(94)
        self.setMaximumHeight(118)
        self._hist = None
        self._mode = "rgb"
        self._shadow_clipped = False
        self._highlight_clipped = False
        self._shadows_active = False
        self._highlights_active = False
        self.setMouseTracking(True)
        self.setToolTip("Click top-left / top-right triangles to toggle Shadow / Highlight clipping overlays")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_mode(self, mode: str):
        self._mode = mode
        self.update()

    def set_clip_toggles(self, shadows_on: bool, highlights_on: bool):
        self._shadows_active = bool(shadows_on)
        self._highlights_active = bool(highlights_on)
        self.update()

    def set_histogram(self, hist: dict | None):
        self._hist = _normalize_histogram(hist)
        self._shadow_clipped = False
        self._highlight_clipped = False
        if self._hist:
            try:
                for ch in ("r", "g", "b"):
                    arr = self._hist.get(ch)
                    if arr is not None and len(arr) >= 256:
                        if float(arr[0]) > 0.12:
                            self._shadow_clipped = True
                        if float(arr[-1]) > 0.12:
                            self._highlight_clipped = True
            except Exception:
                pass
        self.update()

    def _left_tri_rect(self) -> QRectF:
        return QRectF(4.0, 3.0, 14.0, 13.0)

    def _right_tri_rect(self) -> QRectF:
        return QRectF(self.width() - 18.0, 3.0, 14.0, 13.0)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            pos = event.position()
            if self._left_tri_rect().adjusted(-3, -2, 4, 4).contains(pos):
                self.shadowClipClicked.emit()
                return
            if self._right_tri_rect().adjusted(-4, -2, 3, 4).contains(pos):
                self.highlightClipClicked.emit()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position()
        if (self._left_tri_rect().adjusted(-3, -2, 4, 4).contains(pos)
                or self._right_tri_rect().adjusted(-4, -2, 3, 4).contains(pos)):
            self.setCursor(Qt.PointingHandCursor)
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        t = current_theme()
        p.fillRect(self.rect(), QColor(t["hist_bg"]))

        # 5-zone hairline guides
        p.setPen(QPen(QColor(t["hist_grid"]), 1))
        for i in (1, 2, 3, 4):
            x = w * i / 5.0
            p.drawLine(QPointF(x, 1.0), QPointF(x, h - 1.0))

        if not self._hist:
            p.setPen(QColor("#5b6068"))
            p.drawText(self.rect(), Qt.AlignCenter, "Histogram")
        else:
            n = 256
            pad_top = 12.0
            plot_h = max(10.0, h - pad_top - 2.0)

            def pts_for(ch: str):
                return [QPointF(1.0 + i * (w - 2.0) / (n - 1), h - 2.0 - float(v) * plot_h)
                        for i, v in enumerate(self._hist[ch])]

            def draw_channel(ch: str, color: QColor, alpha: int = 125):
                pts = pts_for(ch)
                path = QPainterPath()
                path.moveTo(1.0, h - 1.0)
                for pt in pts:
                    path.lineTo(pt)
                path.lineTo(w - 1.0, h - 1.0)
                path.closeSubpath()
                c = QColor(color)
                c.setAlpha(alpha)
                p.fillPath(path, c)
                p.setPen(QPen(color, 1.05))
                p.drawPolyline(QPolygonF(pts))

            if self._mode == "luma":
                draw_channel("luma", QColor(210, 214, 220), 145)
            elif self._mode == "split":
                third = (h - 2.0) / 3.0
                for idx, (ch, col) in enumerate((("r", QColor(235, 86, 86)),
                                                 ("g", QColor(86, 214, 112)),
                                                 ("b", QColor(88, 148, 250)))):
                    y_base = 1.0 + (idx + 1) * third
                    pts = [QPointF(1.0 + i * (w - 2.0) / (n - 1), y_base - 1.0 - float(v) * (third - 4.0))
                           for i, v in enumerate(self._hist[ch])]
                    path = QPainterPath()
                    path.moveTo(1.0, y_base)
                    for pt in pts:
                        path.lineTo(pt)
                    path.lineTo(w - 1.0, y_base)
                    path.closeSubpath()
                    c = QColor(col)
                    c.setAlpha(115)
                    p.fillPath(path, c)
                    p.setPen(QPen(col, 1.0))
                    p.drawPolyline(QPolygonF(pts))
                    if idx < 2:
                        p.setPen(QPen(QColor("#23252a"), 1))
                        p.drawLine(QPointF(1.0, y_base), QPointF(w - 1.0, y_base))
            else:
                # Additive-style overlapping RGB + subtle neutral luminance peak
                p.save()
                p.setCompositionMode(QPainter.CompositionMode_Screen)
                draw_channel("r", QColor(228, 72, 72), 145)
                draw_channel("g", QColor(70, 206, 98), 145)
                draw_channel("b", QColor(78, 134, 245), 145)
                p.restore()
                if "luma" in self._hist:
                    lpts = pts_for("luma")
                    p.setPen(QPen(QColor(230, 234, 240, 120), 0.9))
                    p.drawPolyline(QPolygonF(lpts))

        # Top-left Shadow clipping warning triangle
        lt = self._left_tri_rect()
        l_tri = QPolygonF([
            QPointF(lt.left() + 5.0, lt.top() + 1.5),
            QPointF(lt.left() + 9.5, lt.bottom() - 1.5),
            QPointF(lt.left() + 0.5, lt.bottom() - 1.5),
        ])
        if self._shadows_active:
            p.setBrush(QColor(CLIP_SHADOW))
            p.setPen(QPen(QColor("#ffffff"), 1.0))
        elif self._shadow_clipped:
            p.setBrush(QColor(CLIP_SHADOW))
            p.setPen(QPen(QColor("#78abff"), 0.8))
        else:
            p.setBrush(QColor("#2a2d33"))
            p.setPen(QPen(QColor("#434852"), 0.8))
        p.drawPolygon(l_tri)

        # Top-right Highlight clipping warning triangle
        rt = self._right_tri_rect()
        r_tri = QPolygonF([
            QPointF(rt.right() - 5.0, rt.top() + 1.5),
            QPointF(rt.right() - 0.5, rt.bottom() - 1.5),
            QPointF(rt.right() - 9.5, rt.bottom() - 1.5),
        ])
        if self._highlights_active:
            p.setBrush(QColor(CLIP_HIGHLIGHT))
            p.setPen(QPen(QColor("#ffffff"), 1.0))
        elif self._highlight_clipped:
            p.setBrush(QColor(CLIP_HIGHLIGHT))
            p.setPen(QPen(QColor("#ff8585"), 0.8))
        else:
            p.setBrush(QColor("#2a2d33"))
            p.setPen(QPen(QColor("#434852"), 0.8))
        p.drawPolygon(r_tri)

        # Outer crisp border
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(t["hist_border"]), 1))
        p.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))
        p.end()


class CurveEditor(QWidget):
    """Interactive tone curve editor with channel coloring, gradient strips, and live readout."""

    curveChanged = Signal(list)
    pointClicked = Signal(int)

    _CHANNEL_COLORS = {
        "rgb": "#e8eaec",
        "luma": "#e8eaec",
        "red": "#ff5f5f",
        "r": "#ff5f5f",
        "green": "#58d675",
        "g": "#58d675",
        "blue": "#5b9dff",
        "b": "#5b9dff",
    }

    def __init__(self, range_max: float = 255.0, parent=None):
        super().__init__(parent)
        try:
            rng = float(range_max)
        except (TypeError, ValueError):
            rng = 255.0
        if not math.isfinite(rng) or rng <= 0.0:
            rng = 255.0
        self._range = rng
        self._points: list[list[float]] = [[0.0, 0.0], [self._range, self._range]]
        self._drag = -1
        self._hover_idx = -1
        self._hist: dict | None = None
        self._hist_channel: str = "luma"
        self._curve_color: QColor = QColor("#e8eaec")
        self._midline_mode: bool = False
        self.setMinimumSize(220, 185)
        self.setMaximumHeight(230)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def set_histogram(self, hist: dict | None, channel: str = "luma"):
        self._hist = _normalize_histogram(hist)
        self._hist_channel = channel if channel in ("r", "g", "b", "luma") else "luma"
        self.set_channel_color(self._hist_channel)
        self.update()

    def set_channel_color(self, channel: str):
        self._curve_color = QColor(self._CHANNEL_COLORS.get(channel, "#e8eaec"))
        self.update()

    def set_midline_mode(self, on: bool):
        self._midline_mode = bool(on)
        self.update()

    def points(self) -> list[list[float]]:
        return [list(p) for p in self._points]

    def set_points(self, pts):
        default = [[0.0, 0.0], [self._range, self._range]]
        try:
            seq = list(pts) if pts is not None else []
        except TypeError:
            seq = []
        valid: list[list[float]] = []
        for p in seq:
            try:
                if len(p) < 2:
                    continue
                a, b = float(p[0]), float(p[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(a) and math.isfinite(b):
                valid.append([a, b])
        if len(valid) < 2:
            self._points = default
            self.update()
            return
        mx = max(max(p) for p in valid)
        if mx <= 1.5 and self._range > 2:
            valid = [[a * self._range, b * self._range] for a, b in valid]
        cleaned: list[list[float]] = []
        for a, b in sorted(valid, key=lambda p: p[0]):
            a = max(0.0, min(self._range, a))
            b = max(0.0, min(self._range, b))
            if cleaned and abs(a - cleaned[-1][0]) <= 1e-9:
                cleaned[-1] = [a, b]
            else:
                cleaned.append([a, b])
        if len(cleaned) < 2:
            self._points = default
            self.update()
            return
        if cleaned[0][0] > 0.001:
            cleaned.insert(0, [0.0, cleaned[0][1]])
        else:
            cleaned[0][0] = 0.0
        if cleaned[-1][0] < self._range - 0.001:
            cleaned.append([self._range, cleaned[-1][1]])
        else:
            cleaned[-1][0] = self._range
        self._points = cleaned
        self.update()

    def reset(self):
        self._points = [[0.0, 0.0], [self._range, self._range]]
        self.update()
        self.curveChanged.emit(self.points())

    def _plot_rect(self) -> QRectF:
        return QRectF(14.0, 8.0, max(10.0, self.width() - 22.0), max(10.0, self.height() - 22.0))

    def _to_widget(self, x, y) -> QPointF:
        r = self._plot_rect()
        return QPointF(r.left() + (x / self._range) * r.width(),
                       r.bottom() - (y / self._range) * r.height())

    def _from_widget(self, px, py):
        r = self._plot_rect()
        x = (px - r.left()) / max(1.0, r.width()) * self._range
        y = (r.bottom() - py) / max(1.0, r.height()) * self._range
        return max(0.0, min(self._range, x)), max(0.0, min(self._range, y))

    def _hit(self, pos):
        for i, (x, y) in enumerate(self._points):
            pt = self._to_widget(x, y)
            if (pt.x() - pos.x()) ** 2 + (pt.y() - pos.y()) ** 2 <= 64:
                return i
        return -1

    def mousePressEvent(self, event):
        pos = event.position()
        idx = self._hit(pos)
        if event.button() == Qt.RightButton:
            if 0 < idx < len(self._points) - 1:
                del self._points[idx]
                self.update()
                self.curveChanged.emit(self.points())
            return
        if event.button() != Qt.LeftButton:
            return
        if idx == -1:
            x, y = self._from_widget(pos.x(), pos.y())
            ins = 0
            for i, (px, _py) in enumerate(self._points):
                if px < x:
                    ins = i + 1
            lo = self._points[ins - 1][0] if ins > 0 else 0.0
            hi = self._points[ins][0] if ins < len(self._points) else self._range
            step_pad = 1.0 if self._range > 2 else 0.01
            x = max(lo + step_pad, min(hi - step_pad, x))
            self._points.insert(ins, [x, y])
            idx = ins
            self.curveChanged.emit(self.points())
        self._drag = idx
        self.pointClicked.emit(idx)
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._drag < 0:
            hi = self._hit(pos)
            if hi != self._hover_idx:
                self._hover_idx = hi
                self.setCursor(Qt.PointingHandCursor if hi >= 0 else Qt.CrossCursor)
                self.update()
            return
        x, y = self._from_widget(pos.x(), pos.y())
        i = self._drag
        step_pad = 1.0 if self._range > 2 else 0.01
        lo = self._points[i - 1][0] + step_pad if i > 0 else 0.0
        hi = self._points[i + 1][0] - step_pad if i < len(self._points) - 1 else self._range
        if i == 0:
            x = 0.0
        elif i == len(self._points) - 1:
            x = self._range
        else:
            x = max(lo, min(hi, x))
        self._points[i] = [x, y]
        self.curveChanged.emit(self.points())
        self.update()

    def mouseReleaseEvent(self, event):
        self._drag = -1
        self.update()

    def leaveEvent(self, event):
        self._hover_idx = -1
        self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event):
        idx = self._hit(event.position())
        if 0 < idx < len(self._points) - 1:
            del self._points[idx]
            self.update()
            self.curveChanged.emit(self.points())

    def paintEvent(self, event):
        from ..engine import ops
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = current_theme()
        p.fillRect(self.rect(), QColor(t["hist_bg"]))
        rect = self._plot_rect()

        # Subtle tone gradient reference bars on bottom and left
        if not self._midline_mode:
            g_bot = QLinearGradient(rect.left(), 0, rect.right(), 0)
            g_bot.setColorAt(0.0, QColor("#18191b"))
            g_bot.setColorAt(1.0, QColor("#d8dce2"))
            p.fillRect(QRectF(rect.left(), rect.bottom() + 3.0, rect.width(), 4.5), g_bot)
            g_left = QLinearGradient(0, rect.bottom(), 0, rect.top())
            g_left.setColorAt(0.0, QColor("#18191b"))
            g_left.setColorAt(1.0, QColor("#d8dce2"))
            p.fillRect(QRectF(rect.left() - 7.5, rect.top(), 4.5, rect.height()), g_left)

        # Grid
        p.setPen(QPen(QColor(t["hist_grid"]), 1))
        for i in range(1, 4):
            x = rect.left() + rect.width() * i / 4.0
            y = rect.top() + rect.height() * i / 4.0
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        p.setPen(QPen(QColor(t["hist_border"]), 1))
        p.drawRect(rect)

        # Histogram backdrop
        if self._hist is not None and not self._midline_mode:
            vals = self._hist.get(self._hist_channel)
            if vals is None:
                vals = self._hist.get("luma")
            if vals is not None and len(vals) >= 2:
                hn = len(vals)
                hpath = QPainterPath()
                hpath.moveTo(rect.left(), rect.bottom())
                for i, v in enumerate(vals):
                    hx = rect.left() + (i / (hn - 1)) * rect.width()
                    hy = rect.bottom() - float(v) * rect.height() * 0.85
                    hpath.lineTo(hx, hy)
                hpath.lineTo(rect.right(), rect.bottom())
                hpath.closeSubpath()
                ch_col = {"r": QColor(225, 78, 78, 52), "g": QColor(78, 204, 100, 52),
                          "b": QColor(84, 138, 240, 52)}.get(self._hist_channel, QColor(160, 168, 178, 40))
                p.fillPath(hpath, ch_col)

        if self._midline_mode:
            grad = QLinearGradient(rect.left(), 0, rect.right(), 0)
            for stop, col in ((0.0, "#ff4040"), (0.17, "#ffe040"), (0.33, "#40d050"),
                              (0.50, "#40d8e0"), (0.67, "#4870ff"), (0.83, "#d848ff"), (1.0, "#ff4040")):
                grad.setColorAt(stop, QColor(col))
            p.fillRect(QRectF(rect.left(), rect.bottom() + 3.0, rect.width(), 5.0), grad)
            p.setPen(QPen(QColor("#484c54"), 1, Qt.DashLine))
            mid_y = rect.top() + rect.height() * 0.5
            p.drawLine(QPointF(rect.left(), mid_y), QPointF(rect.right(), mid_y))
        else:
            p.setPen(QPen(QColor("#32363c"), 1, Qt.DashLine))
            p.drawLine(rect.bottomLeft(), rect.topRight())

        # Curve path
        n = 160
        if len(self._points) >= 2:
            lut = ops.curve_lut([(px / self._range, py / self._range) for px, py in self._points], n)
            path = QPainterPath()
            for i in range(n):
                x = i / (n - 1) * self._range
                y = float(lut[i]) * self._range
                pt = self._to_widget(x, y)
                if i == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)
            p.setPen(QPen(self._curve_color, 1.7))
            p.drawPath(path)

        # Control points
        for i, (x, y) in enumerate(self._points):
            pt = self._to_widget(x, y)
            active = (i == self._drag or i == self._hover_idx)
            p.setBrush(QColor(ACCENT_AMBER) if active else QColor("#eef0f3"))
            p.setPen(QPen(QColor("#141517"), 1.2))
            rad = 4.6 if active else 3.8
            p.drawEllipse(pt, rad, rad)

        # Live In/Out coordinate badge while dragging or hovering a point
        active_idx = self._drag if self._drag >= 0 else self._hover_idx
        if 0 <= active_idx < len(self._points):
            ax, ay = self._points[active_idx]
            if self._range > 2:
                txt = f"In: {int(round(ax))}  Out: {int(round(ay))}"
            else:
                txt = f"In: {ax:.2f}  Out: {ay:.2f}"
            f = QFont(self.font())
            f.setPointSize(8)
            p.setFont(f)
            fm = QFontMetrics(f)
            bw = fm.horizontalAdvance(txt) + 12
            pill = QRectF(rect.left() + 5.0, rect.top() + 5.0, bw, 17.0)
            p.setPen(QPen(QColor("#3c4048"), 1))
            p.setBrush(QColor(18, 19, 22, 215))
            p.drawRoundedRect(pill, 3.0, 3.0)
            p.setPen(QColor(ACCENT_AMBER if self._drag >= 0 else TEXT_PRIMARY))
            p.drawText(pill, Qt.AlignCenter, txt)

        p.end()


class NavigatorWidget(QWidget):
    """Compact mini-map preview showing the visible zoom rectangle; click/drag to pan."""

    panRequested = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(106)
        self.setMaximumHeight(144)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._qimg: QImage | None = None
        self._buf: np.ndarray | None = None
        self._view_rect: tuple[float, float, float, float] | None = None
        self._dragging = False
        self._img_box = QRectF()

    def set_image(self, rgb: np.ndarray | None):
        if rgb is None or getattr(rgb, "size", 0) == 0:
            self._qimg = None
            self._buf = None
        else:
            import cv2
            h, w = rgb.shape[:2]
            scale = min(1.0, 260.0 / max(w, h))
            small = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                               interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
            u8 = np.ascontiguousarray(np.clip(small * 255.0 + 0.5, 0, 255).astype(np.uint8))
            sh, sw = u8.shape[:2]
            self._qimg = QImage(u8.data, sw, sh, 3 * sw, QImage.Format_RGB888)
            self._buf = u8
        self.update()

    def set_viewport(self, norm_rect: tuple[float, float, float, float] | None):
        self._view_rect = norm_rect
        self.update()

    def _emit_from_pos(self, pos: QPointF):
        b = self._img_box
        if b.width() <= 1 or b.height() <= 1:
            return
        nx = max(0.0, min(1.0, (pos.x() - b.left()) / b.width()))
        ny = max(0.0, min(1.0, (pos.y() - b.top()) / b.height()))
        self.panRequested.emit(float(nx), float(ny))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._qimg is not None:
            self._dragging = True
            self._emit_from_pos(event.position())

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._emit_from_pos(event.position())

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def paintEvent(self, event):
        p = QPainter(self)
        t = current_theme()
        p.fillRect(self.rect(), QColor(t["bg_canvas"]))
        if self._qimg is None or self._qimg.isNull():
            p.setPen(QColor(t["text_muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, "Navigator")
        else:
            iw, ih = self._qimg.width(), self._qimg.height()
            aw, ah = max(1, self.width() - 8), max(1, self.height() - 8)
            s = min(aw / iw, ah / ih)
            tw, th = iw * s, ih * s
            bx = (self.width() - tw) / 2.0
            by = (self.height() - th) / 2.0
            self._img_box = QRectF(bx, by, tw, th)
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.drawImage(self._img_box, self._qimg)
            if self._view_rect is not None:
                vx, vy, vw, vh = self._view_rect
                if vw < 0.995 or vh < 0.995:
                    rx = bx + max(0.0, vx) * tw
                    ry = by + max(0.0, vy) * th
                    rw = min(1.0 - max(0.0, vx), vw) * tw
                    rh = min(1.0 - max(0.0, vy), vh) * th
                    ac = QColor(t["accent"])
                    p.setPen(QPen(ac, 1.6))
                    ac_fill = QColor(ac); ac_fill.setAlpha(38)
                    p.setBrush(ac_fill)
                    p.drawRect(QRectF(rx, ry, max(4.0, rw), max(4.0, rh)))
        p.setPen(QPen(QColor(t["border_subtle"]), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0))
        p.end()


class StarRatingBar(QWidget):
    """Interactive 5-star rating strip for both Filter Bar and Quick-Apply Utility Strip."""

    ratingChanged = Signal(object)  # None (any in filter mode), 0, or 1..5

    def __init__(self, mode: str = "apply", parent=None):
        super().__init__(parent)
        self._mode = mode  # "apply" | "filter"
        self._rating: int | None = 0 if mode == "apply" else None
        self._hover = -1   # 0 = clear/unrated slot, 1..5 = star
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(102, 22)
        self.setToolTip(
            "Filter by rating (click star for N★+, click again to clear; click 0 for Unrated)"
            if mode == "filter"
            else "Click stars to rate selected image(s); click × to clear rating"
        )

    def rating(self) -> int | None:
        return self._rating

    def set_rating(self, val: int | None):
        self._rating = None if val is None else max(0, min(5, int(val)))
        self.update()

    def _slot_rect(self, slot: int) -> QRectF:
        # slot 0 = clear/0 button (16px), slots 1..5 = stars (16px each)
        x = 2.0 + slot * 16.5
        return QRectF(x, 3.0, 15.0, 16.0)

    def _hit_slot(self, pos: QPointF) -> int:
        for s in range(6):
            if self._slot_rect(s).adjusted(-1, -2, 1, 2).contains(pos):
                return s
        return -1

    def mouseMoveEvent(self, event):
        h = self._hit_slot(event.position())
        if h != self._hover:
            self._hover = h
            self.update()

    def leaveEvent(self, event):
        if self._hover != -1:
            self._hover = -1
            self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        slot = self._hit_slot(event.position())
        if slot < 0:
            return
        if self._mode == "filter":
            if slot == 0:
                new_val = None if self._rating == 0 else 0
            else:
                new_val = None if self._rating == slot else slot
        else:
            if slot == 0:
                new_val = 0
            else:
                new_val = 0 if self._rating == slot else slot
        self._rating = new_val
        self.update()
        self.ratingChanged.emit(new_val)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = current_theme()

        # Slot 0: clear/unrated pill
        r0 = self._slot_rect(0)
        is_zero_active = (self._mode == "filter" and self._rating == 0)
        if is_zero_active or self._hover == 0:
            p.setPen(QPen(QColor(t["accent"] if is_zero_active else t["border_subtle"]), 1))
            p.setBrush(QColor(t["bg_hover"]))
            p.drawRoundedRect(r0, 3.0, 3.0)
        if self._mode == "filter":
            f = QFont(self.font())
            f.setPointSize(8)
            f.setBold(is_zero_active)
            p.setFont(f)
            p.setPen(QColor(t["accent"] if is_zero_active else t["text_muted"]))
            p.drawText(r0, Qt.AlignCenter, "0")
        else:
            draw_glyph(p, "clear_x", r0.adjusted(2.5, 3.0, -2.5, -3.0),
                       QColor(t["text_primary"] if self._hover == 0 else t["text_muted"]))

        # Slots 1..5: stars
        active_n = self._rating if (self._rating is not None and self._rating > 0) else 0
        for s in range(1, 6):
            rs = self._slot_rect(s).adjusted(1.0, 1.0, -1.0, -1.0)
            filled = (s <= active_n)
            hovered = (self._hover >= s and self._hover > 0)
            if filled:
                draw_glyph(p, "star_filled", rs, QColor(t["accent"]))
            elif hovered:
                draw_glyph(p, "star_filled", rs, QColor(t["accent_hover"]))
            else:
                draw_glyph(p, "star_empty", rs, QColor(t["text_muted"]))
        p.end()


class ColorLabelBar(QWidget):
    """Interactive 9-color label swatch strip for Filter Bar & Quick-Apply Strip."""

    labelChanged = Signal(object)  # None (any in filter mode), 0 (clear), or 1..9

    def __init__(self, mode: str = "apply", parent=None):
        super().__init__(parent)
        self._mode = mode  # "apply" | "filter"
        self._label: int | None = 0 if mode == "apply" else None
        self._hover = -1   # 0 = clear (apply mode only), 1..9 = colors
        self._show_clear = (mode == "apply")
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        n_slots = 10 if self._show_clear else 9
        self.setFixedSize(int(4 + n_slots * 15), 22)
        self.setToolTip(
            "Filter by color label (click swatch; click again to clear)"
            if mode == "filter"
            else "Click a color swatch to label selected image(s); click × to clear"
        )

    def label(self) -> int | None:
        return self._label

    def set_label(self, val: int | None):
        self._label = None if val is None else max(0, min(9, int(val)))
        self.update()

    def _slot_center(self, idx: int) -> QPointF:
        pos_i = idx if self._show_clear else (idx - 1)
        return QPointF(9.5 + pos_i * 15.0, self.height() / 2.0)

    def _hit(self, pos: QPointF) -> int:
        start = 0 if self._show_clear else 1
        for i in range(start, 10):
            c = self._slot_center(i)
            if (c.x() - pos.x()) ** 2 + (c.y() - pos.y()) ** 2 <= 49.0:
                return i
        return -1

    def mouseMoveEvent(self, event):
        h = self._hit(event.position())
        if h != self._hover:
            self._hover = h
            if 1 <= h < len(LABEL_DISPLAY):
                self.setToolTip(f"Label: {LABEL_DISPLAY[h]}")
            elif h == 0:
                self.setToolTip("Clear color label")
            self.update()

    def leaveEvent(self, event):
        if self._hover != -1:
            self._hover = -1
            self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        idx = self._hit(event.position())
        if idx < 0:
            return
        if self._mode == "filter":
            new_val = None if self._label == idx else idx
        else:
            if idx == 0:
                new_val = 0
            else:
                new_val = 0 if self._label == idx else idx
        self._label = new_val
        self.update()
        self.labelChanged.emit(new_val)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = current_theme()
        if self._show_clear:
            c0 = self._slot_center(0)
            r0 = QRectF(c0.x() - 5.5, c0.y() - 5.5, 11.0, 11.0)
            p.setPen(QPen(QColor(t["border_focus"] if self._hover == 0 else t["border_subtle"]), 1.0))
            p.setBrush(QColor(t["bg_input"]))
            p.drawEllipse(r0)
            draw_glyph(p, "clear_x", r0.adjusted(1.5, 1.5, -1.5, -1.5),
                       QColor(t["text_primary"] if self._hover == 0 else t["text_muted"]))

        for i in range(1, 10):
            c = self._slot_center(i)
            active = (self._label == i)
            hovered = (self._hover == i)
            if active:
                p.setPen(QPen(QColor(t["accent"]), 1.6))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(c, 6.7, 6.7)
            elif hovered:
                p.setPen(QPen(QColor(t["text_secondary"]), 1.1))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(c, 6.4, 6.4)
            col = QColor(LABEL_COLORS[i])
            p.setBrush(col)
            p.setPen(QPen(QColor(t["border_hairline"]), 1.0))
            p.drawEllipse(c, 4.7, 4.7)
        p.end()
