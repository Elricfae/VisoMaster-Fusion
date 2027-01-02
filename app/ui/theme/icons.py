"""HiDPI vector icon factory tinted dynamically from ``ThemeTokens``."""

from __future__ import annotations

from PySide6 import QtCore, QtGui

from app.core.models import ThemeTokens

_LOGICAL_SIZE = 16
_DPR = 2.0


def contrast_text_hex(bg_hex: str) -> str:
    """Return high-contrast dark or light text hex for ``bg_hex``."""
    color = QtGui.QColor(bg_hex)
    if not color.isValid():
        return "#ffffff"
    luminance = (
        0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
    ) / 255.0
    return "#121417" if luminance > 0.55 else "#ffffff"


def _begin_icon_canvas() -> tuple[QtGui.QPixmap, QtGui.QPainter]:
    """Create a transparent 2x HiDPI ``16x16`` logical canvas with antialiasing."""
    pixel_size = int(_LOGICAL_SIZE * _DPR)
    pixmap = QtGui.QPixmap(pixel_size, pixel_size)
    pixmap.setDevicePixelRatio(_DPR)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    return pixmap, painter


def _make_pen(hex_color: str, width: float = 1.5) -> QtGui.QPen:
    """Create a rounded-cap stroke pen from a theme hex color."""
    pen = QtGui.QPen(QtGui.QColor(hex_color), width)
    pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
    return pen


def make_pin_icon(tokens: ThemeTokens, *, pinned: bool = False) -> QtGui.QIcon:
    """Draw a crisp pushpin icon (tilted outline when unpinned, upright solid when pinned)."""
    pixmap, painter = _begin_icon_canvas()
    if pinned:
        fg = QtGui.QColor(contrast_text_hex(tokens.accent))
        painter.setPen(_make_pen(fg.name(), 1.4))
        painter.setBrush(fg)
    else:
        fg = QtGui.QColor(tokens.text_secondary)
        painter.setPen(_make_pen(fg.name(), 1.4))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.translate(8.0, 8.0)
        painter.rotate(42.0)
        painter.translate(-8.0, -8.0)

    # Pushpin head + collar polygon and needle stem.
    body = QtGui.QPainterPath()
    body.moveTo(5.2, 2.8)
    body.lineTo(10.8, 2.8)
    body.lineTo(9.8, 7.6)
    body.lineTo(11.6, 9.2)
    body.lineTo(4.4, 9.2)
    body.lineTo(6.2, 7.6)
    body.closeSubpath()
    painter.drawPath(body)
    painter.drawLine(QtCore.QPointF(8.0, 9.2), QtCore.QPointF(8.0, 13.6))

    painter.end()
    return QtGui.QIcon(pixmap)


def make_reduce_icon(tokens: ThemeTokens, edge: str = "left") -> QtGui.QIcon:
    """Draw an edge-bar + inward chevron icon indicating panel reduction."""
    pixmap, painter = _begin_icon_canvas()
    painter.setPen(_make_pen(tokens.text_secondary, 1.5))

    if edge == "right":
        painter.drawLine(QtCore.QPointF(12.6, 3.5), QtCore.QPointF(12.6, 12.5))
        chevron = QtGui.QPainterPath()
        chevron.moveTo(4.6, 4.6)
        chevron.lineTo(9.0, 8.0)
        chevron.lineTo(4.6, 11.4)
        painter.drawPath(chevron)
    elif edge == "bottom":
        painter.drawLine(QtCore.QPointF(3.5, 12.6), QtCore.QPointF(12.5, 12.6))
        chevron = QtGui.QPainterPath()
        chevron.moveTo(4.6, 4.8)
        chevron.lineTo(8.0, 9.2)
        chevron.lineTo(11.4, 4.8)
        painter.drawPath(chevron)
    else:
        painter.drawLine(QtCore.QPointF(3.4, 3.5), QtCore.QPointF(3.4, 12.5))
        chevron = QtGui.QPainterPath()
        chevron.moveTo(11.4, 4.6)
        chevron.lineTo(7.0, 8.0)
        chevron.lineTo(11.4, 11.4)
        painter.drawPath(chevron)

    painter.end()
    return QtGui.QIcon(pixmap)


def make_expand_icon(tokens: ThemeTokens, edge: str = "left") -> QtGui.QIcon:
    """Draw a clean outward chevron icon for collapsed edge-rail reopen buttons."""
    pixmap, painter = _begin_icon_canvas()
    painter.setPen(_make_pen(tokens.text_secondary, 1.6))

    chevron = QtGui.QPainterPath()
    if edge == "right":
        chevron.moveTo(10.0, 4.2)
        chevron.lineTo(5.8, 8.0)
        chevron.lineTo(10.0, 11.8)
    elif edge == "bottom":
        chevron.moveTo(4.2, 10.2)
        chevron.lineTo(8.0, 5.8)
        chevron.lineTo(11.8, 10.2)
    else:
        chevron.moveTo(6.0, 4.2)
        chevron.lineTo(10.2, 8.0)
        chevron.lineTo(6.0, 11.8)
    painter.drawPath(chevron)

    painter.end()
    return QtGui.QIcon(pixmap)


def make_float_icon(tokens: ThemeTokens) -> QtGui.QIcon:
    """Draw an overlapping window icon for floating/docking panels."""
    pixmap, painter = _begin_icon_canvas()
    painter.setPen(_make_pen(tokens.text_secondary, 1.35))
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    # Back window frame
    painter.drawRoundedRect(QtCore.QRectF(5.5, 3.0, 7.2, 6.8), 1.0, 1.0)
    # Front window frame
    painter.drawRoundedRect(QtCore.QRectF(3.2, 5.8, 7.2, 6.8), 1.0, 1.0)
    painter.end()
    return QtGui.QIcon(pixmap)


def make_close_icon(tokens: ThemeTokens) -> QtGui.QIcon:
    """Draw a crisp close cross icon."""
    pixmap, painter = _begin_icon_canvas()
    painter.setPen(_make_pen(tokens.text_secondary, 1.6))
    painter.drawLine(QtCore.QPointF(4.6, 4.6), QtCore.QPointF(11.4, 11.4))
    painter.drawLine(QtCore.QPointF(11.4, 4.6), QtCore.QPointF(4.6, 11.4))
    painter.end()
    return QtGui.QIcon(pixmap)
