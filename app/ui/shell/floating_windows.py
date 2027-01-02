"""Promotes floating ``QDockWidget``s into real selectable OS taskbar windows.

By default Qt creates floating docks with ``Qt.WindowType.Tool`` (Win32
``WS_EX_TOOLWINDOW``), which hides them from the Windows taskbar and Alt+Tab.
Promoting floating docks safely after drag release gives multi-screen users
independent, easily discoverable windows while preserving native dock state.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
from functools import partial
import logging
import sys

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

logger = logging.getLogger(__name__)

_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_APPWINDOW = 0x00040000
_DRAG_WAIT_POLL_MS = 40


def _apply_win32_taskbar_style(hwnd: int) -> None:
    """Clear ``WS_EX_TOOLWINDOW`` and set ``WS_EX_APPWINDOW`` on Windows HWNDs."""
    if sys.platform != "win32" or hwnd <= 0:
        return
    try:
        user32 = ctypes.windll.user32
        get_long = getattr(user32, "GetWindowLongPtrW", None)
        set_long = getattr(user32, "SetWindowLongPtrW", None)
        if get_long is None or set_long is None:
            get_long = user32.GetWindowLongW
            set_long = user32.SetWindowLongW
            get_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_long.restype = ctypes.c_long
            set_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
            set_long.restype = ctypes.c_long
        else:
            get_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_long.restype = ctypes.c_ssize_t
            set_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
            set_long.restype = ctypes.c_ssize_t

        current_exstyle = int(get_long(ctypes.c_void_p(hwnd), _GWL_EXSTYLE))
        desired_exstyle = (current_exstyle & ~_WS_EX_TOOLWINDOW) | _WS_EX_APPWINDOW
        if desired_exstyle != current_exstyle:
            set_long(ctypes.c_void_p(hwnd), _GWL_EXSTYLE, desired_exstyle)
    except Exception as exc:
        logger.debug("Could not update Win32 taskbar style for HWND %s: %s", hwnd, exc)


class FloatingDockWindowManager(QtCore.QObject):
    """Upgrades floating ``QDockWidget``s into taskbar-visible top-level windows."""

    def __init__(
        self,
        main_window: QtWidgets.QMainWindow,
        docks: Sequence[QtWidgets.QDockWidget],
        on_floating_changed: Callable[[QtWidgets.QDockWidget, bool], None] | None = None,
    ) -> None:
        super().__init__(main_window)
        self._main_window = main_window
        self._docks = list(docks)
        self._on_floating_changed = on_floating_changed

        self._pending_docks: set[QtWidgets.QDockWidget] = set()
        self._promoting: set[QtWidgets.QDockWidget] = set()

        self._drag_wait_timer = QtCore.QTimer(self)
        self._drag_wait_timer.setInterval(_DRAG_WAIT_POLL_MS)
        self._drag_wait_timer.timeout.connect(self._flush_pending_promotions)

        for dock in self._docks:
            dock.topLevelChanged.connect(partial(self._on_top_level_changed, dock))

    def _on_top_level_changed(
        self, dock: QtWidgets.QDockWidget, floating: bool
    ) -> None:
        if dock in self._promoting:
            return
        if self._on_floating_changed is not None:
            self._on_floating_changed(dock, bool(floating))

        if not floating:
            self._pending_docks.discard(dock)
            if not self._pending_docks:
                self._drag_wait_timer.stop()
            return

        self._pending_docks.add(dock)
        if QtWidgets.QApplication.mouseButtons() == Qt.MouseButton.NoButton:
            QtCore.QTimer.singleShot(0, self._flush_pending_promotions)
        elif not self._drag_wait_timer.isActive():
            self._drag_wait_timer.start()

    def _flush_pending_promotions(self) -> None:
        """Promote queued floating docks once no mouse drag button is held down."""
        if QtWidgets.QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            if self._pending_docks and not self._drag_wait_timer.isActive():
                self._drag_wait_timer.start()
            return

        self._drag_wait_timer.stop()
        queued = list(self._pending_docks)
        self._pending_docks.clear()
        for dock in queued:
            if dock.isFloating():
                self._promote_dock(dock)

    def _promote_dock(self, dock: QtWidgets.QDockWidget) -> None:
        """Convert one floating ``QDockWidget`` into a taskbar-visible top-level window."""
        if not dock.isFloating() or dock in self._promoting:
            return

        saved_geo = dock.geometry()
        was_visible = dock.isVisible()

        desired_flags = (
            (dock.windowFlags() & ~Qt.WindowType.WindowType_Mask)
            | Qt.WindowType.Window
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )

        self._promoting.add(dock)
        try:
            if dock.windowFlags() != desired_flags:
                dock.setWindowFlags(desired_flags)
            # Apply Win32 WS_EX_APPWINDOW before show() so Explorer registers a taskbar box.
            _apply_win32_taskbar_style(int(dock.winId()))
            if saved_geo.isValid() and saved_geo.width() > 0 and saved_geo.height() > 0:
                clamped_geo = self._ensure_rect_on_screen(saved_geo)
                dock.setGeometry(clamped_geo)
            if was_visible:
                dock.show()
                dock.raise_()
        finally:
            self._promoting.discard(dock)

    @staticmethod
    def _ensure_rect_on_screen(rect: QtCore.QRect) -> QtCore.QRect:
        """Keep a restored floating dock visible if its former monitor is disconnected."""
        screens = QtGui.QGuiApplication.screens()
        if not screens:
            return rect
        for screen in screens:
            if screen.availableGeometry().intersects(rect):
                return rect
        primary = QtGui.QGuiApplication.primaryScreen() or screens[0]
        avail = primary.availableGeometry()
        width = min(rect.width(), max(240, avail.width() - 80))
        height = min(rect.height(), max(180, avail.height() - 80))
        x = avail.x() + max(0, (avail.width() - width) // 2)
        y = avail.y() + max(0, (avail.height() - height) // 2)
        return QtCore.QRect(x, y, width, height)

    def promote_existing_floating_docks(self) -> None:
        """Promote any docks already floating (e.g. after ``MainWindow.restoreState``)."""
        for dock in self._docks:
            is_floating = dock.isFloating()
            if self._on_floating_changed is not None:
                self._on_floating_changed(dock, is_floating)
            if is_floating:
                self._promote_dock(dock)
