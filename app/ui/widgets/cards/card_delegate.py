"""Theme-token-driven card and collapsible folder header delegate with LRU caching."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import ThemeTokens


class CardLayoutMode(str, Enum):
    """Supported card aspect ratio modes across media and face panels."""

    WIDESCREEN_16_9 = "16:9"
    SQUARE_1_1 = "1:1"


class CardSizePreset(str, Enum):
    """Standard thumbnail card size presets."""

    SMALL = "Small"
    MEDIUM = "Medium"
    LARGE = "Large"


@dataclass(frozen=True)
class CardDimensions:
    """Immutable geometry specification for one thumbnail card size."""

    label: str
    icon_width: int
    icon_height: int
    padding_x: int
    padding_top: int
    text_height: int
    spacing: int = 6

    @property
    def icon_qsize(self) -> QtCore.QSize:
        return QtCore.QSize(self.icon_width, self.icon_height)

    @property
    def grid_qsize(self) -> QtCore.QSize:
        return QtCore.QSize(
            self.icon_width + (self.padding_x * 2),
            self.icon_height + self.padding_top + self.text_height + 6,
        )


WIDESCREEN_16_9_PRESETS: dict[CardSizePreset, CardDimensions] = {
    CardSizePreset.SMALL: CardDimensions("Small", 120, 68, 8, 6, 32, 4),
    CardSizePreset.MEDIUM: CardDimensions("Medium", 160, 90, 8, 6, 34, 6),
    CardSizePreset.LARGE: CardDimensions("Large", 224, 126, 10, 8, 36, 8),
}

SQUARE_1_1_PRESETS: dict[CardSizePreset, CardDimensions] = {
    CardSizePreset.SMALL: CardDimensions("Small", 64, 64, 6, 6, 30, 4),
    CardSizePreset.MEDIUM: CardDimensions("Medium", 96, 96, 8, 6, 32, 6),
    CardSizePreset.LARGE: CardDimensions("Large", 140, 140, 8, 8, 34, 8),
}

# Custom item data roles consumed by MediaCardDelegate.
THUMBNAIL_BYTES_ROLE = int(Qt.ItemDataRole.UserRole) + 50
THUMBNAIL_KEY_ROLE = int(Qt.ItemDataRole.UserRole) + 51
CARD_CHECKED_ROLE = int(Qt.ItemDataRole.UserRole) + 52
CARD_BADGE_ROLE = int(Qt.ItemDataRole.UserRole) + 53
IS_GROUP_HEADER_ROLE = int(Qt.ItemDataRole.UserRole) + 54
GROUP_EXPANDED_ROLE = int(Qt.ItemDataRole.UserRole) + 55
GROUP_COUNTS_ROLE = int(Qt.ItemDataRole.UserRole) + 56
GROUP_PROGRESS_ROLE = int(Qt.ItemDataRole.UserRole) + 57


class MediaCardDelegate(QtWidgets.QStyledItemDelegate):
    """Paints uniform media/face cards and collapsible folder headers using ``ThemeTokens``."""

    FOLDER_HEADER_HEIGHT = 28
    MAX_SCALED_PIXMAP_CACHE = 512

    def __init__(
        self,
        dimensions: CardDimensions,
        theme_tokens: ThemeTokens,
        show_text: bool = True,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._dims = dimensions
        self._tokens = theme_tokens
        self._show_text = show_text
        self._pixmap_cache: OrderedDict[tuple[int, int, int], QtGui.QPixmap] = (
            OrderedDict()
        )

    def set_dimensions(self, dimensions: CardDimensions) -> None:
        """Update card geometry, clearing cached pixmaps when icon size changes."""
        if (
            dimensions.icon_width != self._dims.icon_width
            or dimensions.icon_height != self._dims.icon_height
        ):
            self._pixmap_cache.clear()
        self._dims = dimensions

    def set_theme_tokens(self, theme_tokens: ThemeTokens) -> None:
        """Update color tokens directly from ``ThemeManager`` (zero QSS scraping)."""
        self._tokens = theme_tokens

    def set_show_text(self, show_text: bool) -> None:
        """Toggle whether 2-line filenames are painted below thumbnails."""
        self._show_text = bool(show_text)

    def clear_pixmap_cache(self) -> None:
        """Drop all cached scaled ``QPixmap`` instances."""
        self._pixmap_cache.clear()

    def _get_scaled_pixmap(
        self, raw_data: object, icon_w: int, icon_h: int, thumb_key: object
    ) -> QtGui.QPixmap | None:
        """Decode compressed JPEG/PNG bytes once and serve repaints from LRU cache."""
        if not isinstance(raw_data, (bytes, bytearray, memoryview)):
            return None
        key_id = (
            int(thumb_key)
            if isinstance(thumb_key, int) and thumb_key > 0
            else hash((len(raw_data), bytes(raw_data[:64])))
        )
        cache_key = (key_id, icon_w, icon_h)
        cached = self._pixmap_cache.get(cache_key)
        if cached is not None:
            self._pixmap_cache.move_to_end(cache_key)
            return cached

        decoded = QtGui.QPixmap()
        if not decoded.loadFromData(bytes(raw_data)):
            return None
        scaled = (
            decoded
            if (decoded.width() <= icon_w and decoded.height() <= icon_h)
            else decoded.scaled(
                icon_w,
                icon_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self._pixmap_cache[cache_key] = scaled
        while len(self._pixmap_cache) > self.MAX_SCALED_PIXMAP_CACHE:
            self._pixmap_cache.popitem(last=False)
        return scaled

    def sizeHint(
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtCore.QSize:
        """Return full viewport width for folder headers, or fixed card grid size."""
        if bool(index.data(IS_GROUP_HEADER_ROLE)):
            parent_view = self.parent()
            viewport_w = (
                parent_view.viewport().width()
                if isinstance(parent_view, QtWidgets.QAbstractScrollArea)
                else (option.widget.width() if option.widget is not None else 300)
            )
            return QtCore.QSize(
                max(120, viewport_w - (self._dims.spacing * 2) - 6),
                self.FOLDER_HEADER_HEIGHT,
            )
        if not self._show_text:
            return QtCore.QSize(
                self._dims.icon_width + (self._dims.padding_x * 2),
                self._dims.icon_height + (self._dims.padding_top * 2),
            )
        return self._dims.grid_qsize

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        """Render either a collapsible folder header or a rounded media/face card."""
        if bool(index.data(IS_GROUP_HEADER_ROLE)):
            self._paint_group_header(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)

        is_checked = bool(index.data(CARD_CHECKED_ROLE))
        is_selected = bool(option.state & QtWidgets.QStyle.StateFlag.State_Selected)
        is_hovered = bool(option.state & QtWidgets.QStyle.StateFlag.State_MouseOver)

        card_rect = option.rect.adjusted(2, 2, -2, -2)
        bg_color, border_color, border_w = self._resolve_card_colors(
            is_checked=is_checked, is_selected=is_selected, is_hovered=is_hovered
        )

        card_path = QtGui.QPainterPath()
        card_path.addRoundedRect(QtCore.QRectF(card_rect), 5.0, 5.0)
        painter.fillPath(card_path, bg_color)
        painter.setPen(QtGui.QPen(border_color, border_w))
        painter.drawPath(card_path)

        # Draw centered thumbnail (or subtle placeholder box while loading).
        icon_w, icon_h = self._dims.icon_width, self._dims.icon_height
        icon_x = card_rect.x() + (card_rect.width() - icon_w) // 2
        icon_y = (
            card_rect.y() + self._dims.padding_top
            if self._show_text
            else card_rect.y() + (card_rect.height() - icon_h) // 2
        )
        icon_rect = QtCore.QRect(icon_x, icon_y, icon_w, icon_h)

        scaled_pm = self._get_scaled_pixmap(
            index.data(THUMBNAIL_BYTES_ROLE),
            icon_w,
            icon_h,
            index.data(THUMBNAIL_KEY_ROLE),
        )
        if scaled_pm is not None and not scaled_pm.isNull():
            draw_x = icon_rect.x() + (icon_rect.width() - scaled_pm.width()) // 2
            draw_y = icon_rect.y() + (icon_rect.height() - scaled_pm.height()) // 2
            painter.drawPixmap(draw_x, draw_y, scaled_pm)
        else:
            painter.fillRect(icon_rect, QtGui.QColor(self._tokens.bg_base))

        badge_text = str(index.data(CARD_BADGE_ROLE) or "")
        if badge_text:
            self._paint_badge(painter, icon_rect, badge_text)

        if self._show_text:
            label_text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            if label_text:
                text_rect = QtCore.QRect(
                    card_rect.x() + 4,
                    icon_rect.bottom() + 4,
                    card_rect.width() - 8,
                    max(16, self._dims.text_height - 2),
                )
                self._paint_two_line_label(painter, text_rect, label_text, option.font)

        painter.restore()

    def _resolve_card_colors(
        self, *, is_checked: bool, is_selected: bool, is_hovered: bool
    ) -> tuple[QtGui.QColor, QtGui.QColor, float]:
        """Choose card fill and border colors from ``ThemeTokens``."""
        accent = QtGui.QColor(self._tokens.accent)
        if is_checked or is_selected:
            selected_bg = QtGui.QColor(self._tokens.bg_elevated)
            return selected_bg, accent, 2.0
        if is_hovered:
            return QtGui.QColor(self._tokens.bg_elevated), accent, 1.2
        return (
            QtGui.QColor(self._tokens.bg_surface),
            QtGui.QColor(self._tokens.border),
            1.0,
        )

    def _paint_badge(
        self, painter: QtGui.QPainter, icon_rect: QtCore.QRect, badge_text: str
    ) -> None:
        """Draw a tiny corner type badge (e.g., VID / IMG) inside the thumbnail frame."""
        badge_font = QtGui.QFont(self._tokens.font_family, 7)
        badge_font.setBold(True)
        metrics = QtGui.QFontMetrics(badge_font)
        badge_w = metrics.horizontalAdvance(badge_text) + 8
        badge_rect = QtCore.QRect(
            icon_rect.right() - badge_w - 3, icon_rect.top() + 3, badge_w, 15
        )
        bg = QtGui.QColor(self._tokens.bg_base)
        bg.setAlpha(200)
        painter.fillRect(badge_rect, bg)
        painter.setFont(badge_font)
        painter.setPen(QtGui.QColor(self._tokens.text_primary))
        painter.drawText(badge_rect, int(Qt.AlignmentFlag.AlignCenter), badge_text)

    def _paint_two_line_label(
        self,
        painter: QtGui.QPainter,
        text_rect: QtCore.QRect,
        label_text: str,
        base_font: QtGui.QFont,
    ) -> None:
        """Render up to two centered lines with middle elision on the second line."""
        font = QtGui.QFont(base_font)
        if font.pointSize() > 0:
            font.setPointSize(max(8, font.pointSize() - 1))
        painter.setFont(font)
        painter.setPen(QtGui.QColor(self._tokens.text_primary))

        metrics = QtGui.QFontMetrics(font)
        max_w = max(16, text_rect.width())
        if metrics.horizontalAdvance(label_text) <= max_w:
            painter.drawText(
                text_rect,
                int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter),
                label_text,
            )
            return

        split_idx = next(
            (
                i - 1
                for i in range(1, len(label_text) + 1)
                if metrics.horizontalAdvance(label_text[:i]) > max_w
            ),
            len(label_text),
        )
        split_idx = max(1, split_idx)
        line_h = metrics.lineSpacing()
        line1 = label_text[:split_idx]
        line2 = metrics.elidedText(
            label_text[split_idx:], Qt.TextElideMode.ElideMiddle, max_w
        )
        painter.drawText(
            QtCore.QRect(text_rect.x(), text_rect.y(), text_rect.width(), line_h),
            int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter),
            line1,
        )
        painter.drawText(
            QtCore.QRect(
                text_rect.x(), text_rect.y() + line_h, text_rect.width(), line_h
            ),
            int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter),
            line2,
        )

    def _paint_group_header(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        """Draw a full-width collapsible folder bar with count badge and progress fill."""
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        bar_rect = option.rect.adjusted(2, 2, -2, -2)
        is_hovered = bool(option.state & QtWidgets.QStyle.StateFlag.State_MouseOver)
        expanded = bool(index.data(GROUP_EXPANDED_ROLE))
        counts = index.data(GROUP_COUNTS_ROLE) or (0, 0)
        raw_progress = index.data(GROUP_PROGRESS_ROLE)
        progress = -1.0 if raw_progress is None else float(raw_progress)
        title = str(index.data(Qt.ItemDataRole.DisplayRole) or "")

        bg = QtGui.QColor(
            self._tokens.bg_elevated if is_hovered else self._tokens.bg_surface
        )
        border = QtGui.QColor(
            self._tokens.accent if is_hovered else self._tokens.border
        )
        path = QtGui.QPainterPath()
        path.addRoundedRect(QtCore.QRectF(bar_rect), 4.0, 4.0)
        painter.fillPath(path, bg)

        if 0.0 <= progress < 1.0:
            fill_w = int(round(bar_rect.width() * max(0.0, min(1.0, progress))))
            accent_fill = QtGui.QColor(self._tokens.accent)
            accent_fill.setAlpha(90)
            painter.save()
            painter.setClipPath(path)
            painter.fillRect(
                QtCore.QRect(
                    bar_rect.left(), bar_rect.top(), fill_w, bar_rect.height()
                ),
                accent_fill,
            )
            painter.restore()

        painter.setPen(QtGui.QPen(border, 1.0))
        painter.drawPath(path)

        chevron = "▾" if expanded else "▸"
        count_label = f"{counts[0]} / {counts[1]}"
        font = QtGui.QFont(option.font)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(self._tokens.text_primary))

        metrics = QtGui.QFontMetrics(font)
        badge_w = metrics.horizontalAdvance(count_label) + 12
        title_rect = QtCore.QRect(
            bar_rect.left() + 8,
            bar_rect.top(),
            max(40, bar_rect.width() - badge_w - 16),
            bar_rect.height(),
        )
        elided = metrics.elidedText(
            f"{chevron}  {title}", Qt.TextElideMode.ElideMiddle, title_rect.width()
        )
        painter.drawText(
            title_rect,
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            elided,
        )

        painter.setPen(QtGui.QColor(self._tokens.text_secondary))
        count_rect = QtCore.QRect(
            bar_rect.right() - badge_w - 4, bar_rect.top(), badge_w, bar_rect.height()
        )
        painter.drawText(
            count_rect,
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
            count_label,
        )
        painter.restore()
