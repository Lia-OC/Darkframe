"""Printing: fit-to-page, actual-size (300 ppi), captions, and contact sheets."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter

DEFAULT_PPI = 300.0


def _finite_num(val, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return f if math.isfinite(f) else default


def _to_qimage(rgb: np.ndarray) -> tuple[QImage, np.ndarray]:
    u8 = np.ascontiguousarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8))
    h, w = u8.shape[:2]
    return QImage(u8.data, w, h, 3 * w, QImage.Format_RGB888), u8


def target_rect(img_w: int | float, img_h: int | float, page_w: float, page_h: float, mode: str = "fit",
                ppi: float = DEFAULT_PPI, device_dpi: float = 300.0) -> QRectF:
    """Where the image is painted on a page, in device units.

    mode "fit":    scale to fit inside the page rectangle (preserve aspect)
    mode "actual": image pixels at ``ppi`` pixels per inch, scaled to the device
    Both modes are centred; if "actual" does not fit it is scaled down to fit.
    """
    img_w = _finite_num(img_w, 0.0)
    img_h = _finite_num(img_h, 0.0)
    page_w = _finite_num(page_w, 0.0)
    page_h = _finite_num(page_h, 0.0)
    if img_w <= 0 or img_h <= 0 or page_w <= 0 or page_h <= 0:
        return QRectF(0, 0, 0, 0)
    ppi = _finite_num(ppi, DEFAULT_PPI)
    device_dpi = _finite_num(device_dpi, 300.0)
    if ppi <= 0:
        ppi = DEFAULT_PPI
    if device_dpi <= 0:
        device_dpi = 300.0
    ppi = max(1.0, min(100000.0, ppi))
    device_dpi = max(1.0, min(100000.0, device_dpi))
    if mode == "actual":
        tw = img_w / ppi * device_dpi
        th = img_h / ppi * device_dpi
    else:
        s = min(page_w / img_w, page_h / img_h)
        tw, th = img_w * s, img_h * s
    if not (math.isfinite(tw) and math.isfinite(th)) or tw <= 0 or th <= 0:
        return QRectF(0, 0, 0, 0)
    if tw > page_w or th > page_h:
        s = min(page_w / tw, page_h / th)
        if not math.isfinite(s) or s <= 0:
            return QRectF(0, 0, 0, 0)
        tw, th = tw * s, th * s
    x = (page_w - tw) / 2.0
    y = (page_h - th) / 2.0
    if not all(math.isfinite(v) for v in (x, y, tw, th)):
        return QRectF(0, 0, 0, 0)
    return QRectF(x, y, tw, th)


def paint_image(painter: QPainter, page: QRectF, rgb: np.ndarray, mode: str = "fit",
                ppi: float = DEFAULT_PPI, margin_mm: float = 0.0, caption: str = "") -> bool:
    """Paint an RGB float array inside `page` (device coordinates)."""
    if rgb is None or getattr(rgb, "size", 0) == 0:
        return False
    qimg, buf = _to_qimage(rgb)  # keep the buffer alive while painting
    dev_dpi = 300.0
    try:
        d = painter.device()
        if d is not None and float(d.logicalDpiY()) > 1:
            dev_dpi = float(d.logicalDpiY())
    except Exception:  # noqa: BLE001
        pass
    m_px = max(0.0, _finite_num(margin_mm, 0.0)) / 25.4 * dev_dpi
    cap_h = (dev_dpi * 0.25) if caption else 0.0
    inner_w = max(1.0, page.width() - 2.0 * m_px)
    inner_h = max(1.0, page.height() - 2.0 * m_px - cap_h)
    h, w = rgb.shape[:2]
    r = target_rect(w, h, inner_w, inner_h, mode=mode, ppi=ppi, device_dpi=dev_dpi)
    r.translate(page.left() + m_px, page.top() + m_px)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    painter.drawImage(r, qimg)
    if caption:
        f = QFont(painter.font())
        f.setPointSize(9)
        painter.setFont(f)
        painter.setPen(QColor("#222222"))
        cap_gap = max(4.0, dev_dpi * 0.04)
        cap_rect = QRectF(page.left() + m_px, r.bottom() + cap_gap, inner_w, max(1.0, cap_h - cap_gap))
        fm = QFontMetrics(f, painter.device()) if painter.device() is not None else QFontMetrics(f)
        elided = fm.elidedText(str(caption), Qt.ElideMiddle, max(16, int(inner_w)))
        painter.drawText(cap_rect, Qt.AlignHCenter | Qt.AlignTop | Qt.TextSingleLine, elided)
    del buf
    return True


def print_image(printer, rgb: np.ndarray, mode: str = "fit", ppi: float = DEFAULT_PPI,
                margin_mm: float = 0.0, caption: str = "") -> bool:
    """Print `rgb` on a QPrinter (or any QPaintDevice).  Returns True on success."""
    if rgb is None or getattr(rgb, "size", 0) == 0:
        return False
    painter = QPainter()
    if not painter.begin(printer):
        return False
    try:
        vp = painter.viewport()
        page = QRectF(0, 0, vp.width(), vp.height())
        return paint_image(painter, page, rgb, mode=mode, ppi=ppi, margin_mm=margin_mm, caption=caption)
    finally:
        painter.end()


def print_contact_sheet(printer, items: list[tuple[str, np.ndarray]], cols: int = 3, rows: int = 4,
                        margin_mm: float = 10.0, show_captions: bool = True) -> bool:
    """Print a multi-page contact sheet of `(label, rgb)` pairs."""
    if not items:
        return False
    cols = max(1, int(_finite_num(cols, 3)))
    rows = max(1, int(_finite_num(rows, 4)))
    per_page = cols * rows
    painter = QPainter()
    if not painter.begin(printer):
        return False
    try:
        dev_dpi = 300.0
        try:
            d = painter.device()
            if d is not None and float(d.logicalDpiY()) > 1:
                dev_dpi = float(d.logicalDpiY())
        except Exception:  # noqa: BLE001
            pass
        vp = painter.viewport()
        m_px = max(0.0, _finite_num(margin_mm, 10.0)) / 25.4 * dev_dpi
        gap = max(6.0, dev_dpi * 0.08)
        avail_w = max(10.0, vp.width() - 2.0 * m_px)
        avail_h = max(10.0, vp.height() - 2.0 * m_px)
        cell_w = max(1.0, (avail_w - gap * (cols - 1)) / cols)
        cell_h = max(1.0, (avail_h - gap * (rows - 1)) / rows)
        for idx, (label, rgb) in enumerate(items):
            if idx > 0 and idx % per_page == 0:
                if hasattr(printer, "newPage"):
                    printer.newPage()
            slot = idx % per_page
            r_i, c_i = divmod(slot, cols)
            cell = QRectF(m_px + c_i * (cell_w + gap), m_px + r_i * (cell_h + gap), cell_w, cell_h)
            paint_image(painter, cell, rgb, mode="fit", margin_mm=0.0,
                        caption=label if show_captions else "")
        return True
    finally:
        painter.end()
