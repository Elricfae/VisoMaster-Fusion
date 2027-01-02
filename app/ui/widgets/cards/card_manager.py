"""Reusable CardManager providing grid layout, presets, Ctrl+Wheel zoom, and theme sync."""

from __future__ import annotations

import itertools
from functools import partial

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import ThemeTokens
from app.ui.widgets.cards.card_delegate import (
    CARD_BADGE_ROLE,
    SQUARE_1_1_PRESETS,
    THUMBNAIL_BYTES_ROLE,
    THUMBNAIL_KEY_ROLE,
    WIDESCREEN_16_9_PRESETS,
    CardDimensions,
    CardLayoutMode,
    CardSizePreset,
    MediaCardDelegate,
)

# Monotonic key counter so LRU cache entries never collide across item reloads.
_THUMBNAIL_KEY_COUNTER = itertools.count(1)


class CardManager(QtCore.QObject):
    """Manages uniform/grouped thumbnail grids, size presets, and Ctrl+Wheel zoom."""

    size_preset_changed = QtCore.Signal(object)
    dimensions_changed = QtCore.Signal()

    WIDESCREEN_MIN_WIDTH = 80
    WIDESCREEN_MAX_WIDTH = 320
    WIDESCREEN_WHEEL_STEP = 12.0

    SQUARE_MIN_WIDTH = 48
    SQUARE_MAX_WIDTH = 220
    SQUARE_WHEEL_STEP = 8.0

    def __init__(
        self,
        list_widget: QtWidgets.QListWidget,
        size_combobox: QtWidgets.QComboBox | None = None,
        *,
        layout_mode: CardLayoutMode = CardLayoutMode.WIDESCREEN_16_9,
        default_preset: CardSizePreset = CardSizePreset.MEDIUM,
        theme_tokens: ThemeTokens | None = None,
        show_text: bool = True,
        enable_wheel_zoom: bool = True,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent or list_widget)
        self._list_widget = list_widget
        self._size_combobox = size_combobox
        self._layout_mode = layout_mode
        self._presets = (
            WIDESCREEN_16_9_PRESETS
            if layout_mode == CardLayoutMode.WIDESCREEN_16_9
            else SQUARE_1_1_PRESETS
        )
        self._current_preset = default_preset
        self._current_dims = self._presets[default_preset]
        self._custom_width_px: int | None = None
        self._wheel_width_float: float | None = None
        self._show_text = show_text
        self._grouped_mode = False

        self._delegate = MediaCardDelegate(
            dimensions=self._current_dims,
            theme_tokens=theme_tokens or ThemeTokens(),
            show_text=show_text,
            parent=self._list_widget,
        )

        self._configure_list_widget()
        if self._size_combobox is not None:
            self._configure_combobox(self._size_combobox, default_preset)
        if enable_wheel_zoom:
            self._list_widget.installEventFilter(self)
            self._list_widget.viewport().installEventFilter(self)

        self.apply_size_preset(default_preset)

    @property
    def current_dimensions(self) -> CardDimensions:
        """Return the active ``CardDimensions`` (preset or Ctrl+Wheel custom size)."""
        return self._current_dims

    @property
    def layout_mode(self) -> CardLayoutMode:
        """Return ``16:9`` widescreen or ``1:1`` square layout mode."""
        return self._layout_mode

    def export_size_state(self) -> tuple[str, int | None]:
        """Return ``(preset_label, custom_width_px_or_none)`` for layout persistence."""
        return self._current_preset.value, self._custom_width_px

    def restore_size_state(
        self, preset_label: str, custom_width: int | None = None
    ) -> None:
        """Restore either a custom Ctrl+Wheel width or a named size preset."""
        if custom_width is not None and int(custom_width) > 0:
            self.apply_custom_width(int(custom_width))
        else:
            self.set_size_by_label(preset_label)

    def _configure_list_widget(self) -> None:
        """Apply smooth wrapped IconMode settings and attach ``MediaCardDelegate``."""
        lw = self._list_widget
        lw.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        lw.setFlow(QtWidgets.QListView.Flow.LeftToRight)
        lw.setWrapping(True)
        lw.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        lw.setMovement(QtWidgets.QListView.Movement.Static)
        lw.setWordWrap(True)
        lw.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lw.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        lw.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        lw.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        lw.setItemDelegate(self._delegate)

    def _configure_combobox(
        self, combobox: QtWidgets.QComboBox, default_preset: CardSizePreset
    ) -> None:
        """Populate Small/Medium/Large size dropdown and connect change signals."""
        combobox.blockSignals(True)
        combobox.clear()
        for preset in (
            CardSizePreset.SMALL,
            CardSizePreset.MEDIUM,
            CardSizePreset.LARGE,
        ):
            combobox.addItem(preset.value, preset)
        default_idx = combobox.findText(default_preset.value)
        if default_idx >= 0:
            combobox.setCurrentIndex(default_idx)
        combobox.blockSignals(False)
        combobox.currentTextChanged.connect(self.set_size_by_label)
        combobox.activated.connect(self._on_combobox_activated)

    def _on_combobox_activated(self, index: int) -> None:
        """Reset custom Ctrl+Wheel zoom if the user re-picks the current preset."""
        if self._size_combobox is None or index < 0 or self._custom_width_px is None:
            return
        preset = self._size_combobox.itemData(index)
        if isinstance(preset, CardSizePreset):
            self.apply_size_preset(preset)

    def set_theme_tokens(self, theme_tokens: ThemeTokens) -> None:
        """Sync delegate colors live whenever ``ThemeManager`` changes themes."""
        self._delegate.set_theme_tokens(theme_tokens)
        self._list_widget.viewport().update()

    def set_grouped_mode(self, enabled: bool) -> None:
        """Toggle grouped folder-header sizing (disables fixed grid size so headers span)."""
        self._grouped_mode = bool(enabled)
        self._apply_dimensions(self._current_dims)

    def set_show_text(self, show_text: bool) -> None:
        """Toggle filename labels beneath cards and recompute grid cell height."""
        self._show_text = bool(show_text)
        self._delegate.set_show_text(self._show_text)
        self._apply_dimensions(self._current_dims)

    def set_size_by_label(self, preset_label: str) -> None:
        """Apply a size preset matching ``Small``, ``Medium``, or ``Large``."""
        try:
            preset = CardSizePreset(preset_label)
        except ValueError:
            preset = CardSizePreset.MEDIUM
        self.apply_size_preset(preset)

    def apply_size_preset(self, preset: CardSizePreset) -> None:
        """Snap cards to one of the three standard presets."""
        self._current_preset = preset
        self._custom_width_px = None
        dims = self._presets[preset]
        self._wheel_width_float = float(dims.icon_width)

        if self._size_combobox is not None:
            idx = self._size_combobox.findText(preset.value)
            if idx >= 0 and self._size_combobox.currentIndex() != idx:
                self._size_combobox.blockSignals(True)
                self._size_combobox.setCurrentIndex(idx)
                self._size_combobox.blockSignals(False)

        self._apply_dimensions(dims)
        self.size_preset_changed.emit(preset)

    def apply_custom_width(self, width_px: int) -> None:
        """Apply continuous Ctrl+Wheel zoom width while preserving card aspect ratio."""
        if self._layout_mode == CardLayoutMode.WIDESCREEN_16_9:
            clamped_w = max(
                self.WIDESCREEN_MIN_WIDTH, min(self.WIDESCREEN_MAX_WIDTH, int(width_px))
            )
            scaled_h = max(45, int(round(clamped_w * 9.0 / 16.0)))
            dims = CardDimensions(
                "Custom", clamped_w, scaled_h, 8, 6, 34 if self._show_text else 0, 6
            )
        else:
            clamped_w = max(
                self.SQUARE_MIN_WIDTH, min(self.SQUARE_MAX_WIDTH, int(width_px))
            )
            dims = CardDimensions(
                "Custom", clamped_w, clamped_w, 6, 6, 32 if self._show_text else 0, 5
            )

        self._custom_width_px = clamped_w
        self._wheel_width_float = float(clamped_w)

        # Keep combobox synced to the nearest preset without resetting custom width.
        nearest = min(
            self._presets.keys(),
            key=lambda p: abs(self._presets[p].icon_width - clamped_w),
        )
        self._current_preset = nearest
        if self._size_combobox is not None:
            idx = self._size_combobox.findText(nearest.value)
            if idx >= 0 and self._size_combobox.currentIndex() != idx:
                self._size_combobox.blockSignals(True)
                self._size_combobox.setCurrentIndex(idx)
                self._size_combobox.blockSignals(False)

        self._apply_dimensions(dims)

    def _apply_dimensions(self, dims: CardDimensions) -> None:
        """Push updated card dimensions into both the list view and delegate."""
        self._current_dims = dims
        self._delegate.set_dimensions(dims)
        lw = self._list_widget
        lw.setSpacing(dims.spacing)
        lw.setIconSize(dims.icon_qsize)
        if self._grouped_mode:
            # Grouped headers must span the full viewport width rather than one tile cell.
            lw.setUniformItemSizes(False)
            lw.setGridSize(QtCore.QSize())
        else:
            lw.setUniformItemSizes(True)
            lw.setGridSize(
                dims.grid_qsize
                if self._show_text
                else QtCore.QSize(
                    dims.icon_width + dims.padding_x * 2,
                    dims.icon_height + dims.padding_top * 2,
                )
            )
        lw.scheduleDelayedItemsLayout()
        lw.viewport().update()
        self.dimensions_changed.emit()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Handle ``Ctrl+Wheel`` smooth continuous zoom over the card grid."""
        if (
            event.type() == QtCore.QEvent.Type.Wheel
            and isinstance(event, QtGui.QWheelEvent)
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        ):
            delta = event.angleDelta().y() or event.angleDelta().x()
            if delta:
                current_w = self._current_dims.icon_width
                if (
                    self._wheel_width_float is None
                    or round(self._wheel_width_float) != current_w
                ):
                    self._wheel_width_float = float(current_w)
                if self._layout_mode == CardLayoutMode.WIDESCREEN_16_9:
                    min_w, max_w, step = (
                        self.WIDESCREEN_MIN_WIDTH,
                        self.WIDESCREEN_MAX_WIDTH,
                        self.WIDESCREEN_WHEEL_STEP,
                    )
                else:
                    min_w, max_w, step = (
                        self.SQUARE_MIN_WIDTH,
                        self.SQUARE_MAX_WIDTH,
                        self.SQUARE_WHEEL_STEP,
                    )
                self._wheel_width_float = min(
                    float(max_w),
                    max(float(min_w), self._wheel_width_float + (delta / 120.0) * step),
                )
                new_w = int(round(self._wheel_width_float))
                if new_w != current_w:
                    self.apply_custom_width(new_w)
            event.accept()
            return True
        return super().eventFilter(watched, event)

    @staticmethod
    def set_item_thumbnail_bytes(
        item: QtWidgets.QListWidgetItem,
        jpeg_bytes: bytes,
        badge_text: str | None = None,
    ) -> None:
        """Attach compressed JPEG/PNG thumbnail bytes and a unique LRU cache key."""
        item.setData(THUMBNAIL_BYTES_ROLE, jpeg_bytes)
        item.setData(THUMBNAIL_KEY_ROLE, next(_THUMBNAIL_KEY_COUNTER))
        if badge_text is not None:
            item.setData(CARD_BADGE_ROLE, badge_text)

    def add_size_preset_submenu(
        self, menu: QtWidgets.QMenu, title: str = "Card Size"
    ) -> QtWidgets.QMenu:
        """Attach a Small/Medium/Large card-size preset submenu onto ``menu``."""
        size_menu = menu.addMenu(title)
        for preset in (
            CardSizePreset.SMALL,
            CardSizePreset.MEDIUM,
            CardSizePreset.LARGE,
        ):
            size_menu.addAction(preset.value, partial(self.apply_size_preset, preset))
        return size_menu
