"""Fullscreen editor mode with Photoshop-style edge-mouseover panel overlays.

Reuses the exact same panel widget instances between normal ``QDockWidget``
containers and fullscreen overlays so selections, state, and signal connections
never duplicate or fall out of sync.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from PySide6 import QtCore, QtGui, QtWidgets

_HOTSPOT_THICKNESS_PX = 14
_HIDE_DEBOUNCE_MS = 250


@dataclass
class _OverlayEdgeSlot:
    """Tracks the panel widgets, original docks, hotspot, and overlay frame for one edge."""

    edge: str  # "left", "right", or "bottom"
    docks: list[QtWidgets.QDockWidget]
    widgets: list[QtWidgets.QWidget]
    hotspot: QtWidgets.QWidget
    drawer: QtWidgets.QFrame
    drawer_layout: QtWidgets.QLayout
    was_visible: list[bool]


class _HoverHotspot(QtWidgets.QWidget):
    """Thin invisible edge strip that reveals its paired overlay drawer on hover."""

    hovered = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        self.hovered.emit()
        super().enterEvent(event)


class FullscreenOverlayController(QtCore.QObject):
    """Toggles between standard docked editing and fullscreen mouseover overlays."""

    fullscreen_changed = QtCore.Signal(bool)

    def __init__(
        self,
        main_window: QtWidgets.QMainWindow,
        viewport_host: QtWidgets.QWidget,
        edge_docks: dict[str, list[QtWidgets.QDockWidget]],
    ) -> None:
        super().__init__(main_window)
        self._main_window = main_window
        self._viewport_host = viewport_host
        self._is_active = False
        self._saved_window_was_maximized = False
        self._slots: dict[str, _OverlayEdgeSlot] = {}

        # Watch viewport resize events so hotspots and drawers stay aligned to edges.
        self._viewport_host.installEventFilter(self)

        # Single debounce timer checking whether the active drawer should auto-hide.
        self._hide_timer = QtCore.QTimer(self)
        self._hide_timer.setInterval(_HIDE_DEBOUNCE_MS)
        self._hide_timer.timeout.connect(self._check_auto_hide)

        for edge_name, docks in edge_docks.items():
            hotspot = _HoverHotspot(self._viewport_host)
            hotspot.hide()
            hotspot.hovered.connect(lambda name=edge_name: self._reveal_drawer(name))

            drawer = QtWidgets.QFrame(self._viewport_host)
            drawer.setProperty("role", "overlay")
            drawer.hide()
            drawer.installEventFilter(self)

            drawer_layout: QtWidgets.QLayout = (
                QtWidgets.QHBoxLayout(drawer)
                if edge_name == "bottom"
                else QtWidgets.QVBoxLayout(drawer)
            )
            drawer_layout.setContentsMargins(6, 6, 6, 6)
            drawer_layout.setSpacing(6)

            self._slots[edge_name] = _OverlayEdgeSlot(
                edge=edge_name,
                docks=list(docks),
                widgets=[],
                hotspot=hotspot,
                drawer=drawer,
                drawer_layout=drawer_layout,
                was_visible=[],
            )

    @property
    def is_active(self) -> bool:
        """Return ``True`` while fullscreen mouseover overlay mode is active."""
        return self._is_active

    def refresh_layout(self) -> None:
        """Recompute overlay drawer geometries (e.g. after toggling Preview lane)."""
        if self._is_active:
            self._layout_overlays()

    def toggle(self) -> None:
        """Switch between docked mode and fullscreen overlay mode."""
        if self._is_active:
            self.exit_fullscreen()
        else:
            self.enter_fullscreen()

    def enter_fullscreen(self) -> None:
        """Move panel widgets out of their docks into edge overlays and show fullscreen."""
        if self._is_active:
            return
        self._is_active = True
        self._saved_window_was_maximized = self._main_window.isMaximized()

        for slot in self._slots.values():
            slot.widgets.clear()
            slot.was_visible.clear()
            for dock in slot.docks:
                slot.was_visible.append(dock.isVisible())
                panel_widget = dock.widget()
                if panel_widget is not None:
                    # Reparent the exact same widget instance so state never resets.
                    # Qt C++ accepts nullptr/None to detach the widget without deleting it.
                    dock.setWidget(cast(QtWidgets.QWidget, None))
                    slot.drawer_layout.addWidget(panel_widget)
                    panel_widget.show()
                    slot.widgets.append(panel_widget)
                dock.hide()
            slot.hotspot.show()
            slot.hotspot.raise_()
            slot.drawer.hide()

        self._main_window.menuBar().hide()
        self._main_window.statusBar().hide()
        self._main_window.showFullScreen()
        self._layout_overlays()
        self._hide_timer.start()
        self.fullscreen_changed.emit(True)

    def exit_fullscreen(self) -> None:
        """Restore every panel widget back into its original ``QDockWidget``."""
        if not self._is_active:
            return
        self._is_active = False
        self._hide_timer.stop()

        for slot in self._slots.values():
            slot.hotspot.hide()
            slot.drawer.hide()
            for dock, panel_widget, was_vis in zip(
                slot.docks, slot.widgets, slot.was_visible, strict=False
            ):
                slot.drawer_layout.removeWidget(panel_widget)
                dock.setWidget(panel_widget)
                dock.setVisible(was_vis)
            slot.widgets.clear()
            slot.was_visible.clear()

        self._main_window.menuBar().show()
        self._main_window.statusBar().show()
        if self._saved_window_was_maximized:
            self._main_window.showMaximized()
        else:
            self._main_window.showNormal()
        self.fullscreen_changed.emit(False)

    def _reveal_drawer(self, edge_name: str) -> None:
        """Show one edge's overlay drawer and keep it above the viewport."""
        if not self._is_active:
            return
        self._layout_overlays()
        for name, slot in self._slots.items():
            if name == edge_name:
                slot.drawer.show()
                slot.drawer.raise_()
            else:
                slot.drawer.hide()

    def _should_keep_drawer_open(self, drawer: QtWidgets.QFrame) -> bool:
        """Avoid hiding while hovered, dragging a slider, using a popup, or typing."""
        if QtWidgets.QApplication.activePopupWidget() is not None:
            return True
        if QtWidgets.QApplication.mouseButtons() != QtCore.Qt.MouseButton.NoButton:
            return True

        global_cursor = QtGui.QCursor.pos()
        local_pos = drawer.mapFromGlobal(global_cursor)
        if drawer.rect().contains(local_pos):
            return True

        focus_widget = QtWidgets.QApplication.focusWidget()
        if (
            focus_widget is not None
            and drawer.isAncestorOf(focus_widget)
            and isinstance(
                focus_widget,
                (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox),
            )
        ):
            return True

        return False

    def _check_auto_hide(self) -> None:
        """Hide any open drawer once the cursor and active interactions leave it."""
        if not self._is_active:
            return
        for slot in self._slots.values():
            if slot.drawer.isVisible() and not self._should_keep_drawer_open(
                slot.drawer
            ):
                slot.drawer.hide()
                slot.hotspot.raise_()

    def _layout_overlays(self) -> None:
        """Position edge hotspot strips and overlay drawers relative to the viewport."""
        host_rect = self._viewport_host.rect()
        host_w, host_h = host_rect.width(), host_rect.height()
        if host_w <= 0 or host_h <= 0:
            return

        side_w = max(280, min(380, int(host_w * 0.24)))

        if "left" in self._slots:
            left_slot = self._slots["left"]
            left_slot.hotspot.setGeometry(0, 0, _HOTSPOT_THICKNESS_PX, host_h)
            left_slot.drawer.setGeometry(0, 0, side_w, host_h)

        if "right" in self._slots:
            right_slot = self._slots["right"]
            right_slot.hotspot.setGeometry(
                host_w - _HOTSPOT_THICKNESS_PX, 0, _HOTSPOT_THICKNESS_PX, host_h
            )
            right_slot.drawer.setGeometry(host_w - side_w, 0, side_w, host_h)

        if "bottom" in self._slots:
            bottom_slot = self._slots["bottom"]
            desired_h = bottom_slot.drawer.sizeHint().height()
            for hosted in bottom_slot.widgets:
                ideal_fn = getattr(hosted, "ideal_content_height", None)
                if callable(ideal_fn):
                    desired_h = int(ideal_fn(max(300, host_w - 12))) + 16
                    break
            max_bottom_h = max(260, int(host_h * 0.48))
            target_h = desired_h if desired_h > 0 else int(host_h * 0.32)
            bottom_h = max(160, min(max_bottom_h, target_h))
            bottom_slot.hotspot.setGeometry(
                0, host_h - _HOTSPOT_THICKNESS_PX, host_w, _HOTSPOT_THICKNESS_PX
            )
            bottom_slot.drawer.setGeometry(0, host_h - bottom_h, host_w, bottom_h)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Keep overlay geometries synchronized when the viewport resizes."""
        if (
            watched is self._viewport_host
            and event.type() == QtCore.QEvent.Type.Resize
            and self._is_active
        ):
            self._layout_overlays()
        return super().eventFilter(watched, event)
