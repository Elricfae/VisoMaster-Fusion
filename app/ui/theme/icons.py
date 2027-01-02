"""HiDPI vector icon factory tinted dynamically from ``ThemeTokens``."""

from __future__ import annotations

from PySide6 import QtCore, QtGui

from app.core.models import ThemeTokens
from app.core.paths import get_temp_files_dir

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


def make_clean_vram_icon(tokens: ThemeTokens) -> QtGui.QIcon:
    """Draw a clean sweeper/trash vector icon for the VRAM cleaner button."""
    pixmap, painter = _begin_icon_canvas()
    painter.setPen(_make_pen(tokens.text_secondary, 1.35))
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

    # Top lid bar + handle
    painter.drawLine(QtCore.QPointF(3.2, 4.4), QtCore.QPointF(12.8, 4.4))
    painter.drawLine(QtCore.QPointF(6.2, 2.6), QtCore.QPointF(9.8, 2.6))
    painter.drawLine(QtCore.QPointF(6.2, 2.6), QtCore.QPointF(6.2, 4.4))
    painter.drawLine(QtCore.QPointF(9.8, 2.6), QtCore.QPointF(9.8, 4.4))

    # Tapered bin body + vertical ribs
    body = QtGui.QPainterPath()
    body.moveTo(4.4, 4.4)
    body.lineTo(5.2, 13.0)
    body.lineTo(10.8, 13.0)
    body.lineTo(11.6, 4.4)
    painter.drawPath(body)
    painter.drawLine(QtCore.QPointF(6.8, 6.6), QtCore.QPointF(7.0, 11.0))
    painter.drawLine(QtCore.QPointF(9.2, 6.6), QtCore.QPointF(9.0, 11.0))

    painter.end()
    return QtGui.QIcon(pixmap)


def make_refresh_icon(tokens: ThemeTokens) -> QtGui.QIcon:
    """Draw a crisp circular refresh arrow icon."""
    pixmap, painter = _begin_icon_canvas()
    painter.setPen(_make_pen(tokens.text_secondary, 1.5))
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

    rect = QtCore.QRectF(3.4, 3.4, 9.2, 9.2)
    painter.drawArc(rect, 35 * 16, 285 * 16)
    # Arrowhead at top-right
    arrow = QtGui.QPainterPath()
    arrow.moveTo(10.4, 2.8)
    arrow.lineTo(12.6, 4.8)
    arrow.lineTo(9.8, 5.6)
    painter.drawPath(arrow)

    painter.end()
    return QtGui.QIcon(pixmap)


def make_chevron_icon(tokens: ThemeTokens, direction: str = "down") -> QtGui.QIcon:
    """Draw a crisp upward or downward chevron icon for collapsible stage headers."""
    pixmap, painter = _begin_icon_canvas()
    painter.setPen(_make_pen(tokens.text_secondary, 1.8))

    chevron = QtGui.QPainterPath()
    if direction == "up":
        chevron.moveTo(4.0, 10.2)
        chevron.lineTo(8.0, 5.8)
        chevron.lineTo(12.0, 10.2)
    else:
        chevron.moveTo(4.0, 5.8)
        chevron.lineTo(8.0, 10.2)
        chevron.lineTo(12.0, 5.8)
    painter.drawPath(chevron)

    painter.end()
    return QtGui.QIcon(pixmap)


def _draw_reset_pixmap(color: QtGui.QColor) -> QtGui.QPixmap:
    """Render one counter-clockwise reset-to-default arrow pixmap in ``color``."""
    pixmap, painter = _begin_icon_canvas()
    pen = QtGui.QPen(color, 1.55)
    pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

    rect = QtCore.QRectF(3.5, 3.5, 9.0, 9.0)
    painter.drawArc(rect, -135 * 16, 275 * 16)

    arrow = QtGui.QPainterPath()
    arrow.moveTo(4.3, 2.7)
    arrow.lineTo(4.55, 5.1)
    arrow.lineTo(6.95, 5.35)
    painter.drawPath(arrow)

    painter.end()
    return pixmap


def make_reset_icon(tokens: ThemeTokens) -> QtGui.QIcon:
    """Draw a multi-state counter-clockwise reset arrow icon (Normal, Active, Disabled)."""
    icon = QtGui.QIcon()
    normal_color = QtGui.QColor(tokens.text_secondary)
    active_color = QtGui.QColor(tokens.text_primary)
    disabled_color = QtGui.QColor(tokens.text_muted)
    disabled_color.setAlpha(110)

    icon.addPixmap(_draw_reset_pixmap(normal_color), QtGui.QIcon.Mode.Normal)
    icon.addPixmap(_draw_reset_pixmap(active_color), QtGui.QIcon.Mode.Active)
    icon.addPixmap(_draw_reset_pixmap(disabled_color), QtGui.QIcon.Mode.Disabled)
    return icon


def _render_checkbox_check_png(fg_hex: str, scale: int) -> QtGui.QImage:
    """Render a transparent antialiased checkmark ``QImage`` at ``16 * scale`` px."""
    px_size = _LOGICAL_SIZE * scale
    image = QtGui.QImage(
        px_size, px_size, QtGui.QImage.Format.Format_ARGB32_Premultiplied
    )
    image.fill(QtCore.Qt.GlobalColor.transparent)

    painter = QtGui.QPainter(image)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    painter.scale(float(scale), float(scale))
    painter.setPen(_make_pen(fg_hex, 2.1))
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

    check_path = QtGui.QPainterPath()
    check_path.moveTo(3.6, 8.3)
    check_path.lineTo(6.8, 11.5)
    check_path.lineTo(12.6, 4.7)
    painter.drawPath(check_path)
    painter.end()
    return image


def ensure_checkbox_check_icon_path(tokens: ThemeTokens) -> str:
    """Generate and cache 1x and ``@2x`` checkbox checkmark PNGs, returning POSIX path."""
    fg_hex = contrast_text_hex(tokens.accent)
    hex_slug = fg_hex.lstrip("#").lower()
    try:
        icons_dir = get_temp_files_dir() / "ui_icons"
        icons_dir.mkdir(parents=True, exist_ok=True)
        base_path = icons_dir / f"check_{hex_slug}.png"
        hidpi_path = icons_dir / f"check_{hex_slug}@2x.png"
        if not base_path.is_file():
            _render_checkbox_check_png(fg_hex, scale=1).save(str(base_path))
        if not hidpi_path.is_file():
            _render_checkbox_check_png(fg_hex, scale=2).save(str(hidpi_path))
        if base_path.is_file():
            return base_path.as_posix()
    except OSError:
        return ""
    return ""
