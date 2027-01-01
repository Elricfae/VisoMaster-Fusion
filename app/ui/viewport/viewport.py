"""Central preview viewport with zoom, pan, fit-to-window, and before/after split."""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets


def _rgb_array_to_pixmap(frame_rgb: np.ndarray) -> QtGui.QPixmap:
    """Convert a contiguous ``(H, W, 3)`` uint8 RGB array directly to a ``QPixmap``."""
    contiguous_rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    frame_height, frame_width, _ = contiguous_rgb.shape
    bytes_per_line = frame_width * 3
    # QPixmap.fromImage copies pixel data immediately into Qt's backing store while
    # contiguous_rgb is alive, avoiding an extra full-frame QImage.copy() allocation.
    qt_image = QtGui.QImage(
        contiguous_rgb.data,
        frame_width,
        frame_height,
        bytes_per_line,
        QtGui.QImage.Format.Format_RGB888,
    )
    return QtGui.QPixmap.fromImage(qt_image)


class PreviewViewport(QtWidgets.QGraphicsView):
    """Viewport-centric canvas displaying raw and processed frames smoothly."""

    fullscreen_toggle_requested = QtCore.Signal()
    split_toggle_requested = QtCore.Signal(bool)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item = QtWidgets.QGraphicsPixmapItem()
        # Explicitly enable SmoothTransformation (Qt defaults items to nearest-neighbor!).
        self._pixmap_item.setTransformationMode(
            QtCore.Qt.TransformationMode.SmoothTransformation
        )
        self._scene.addItem(self._pixmap_item)

        self._raw_frame_rgb: np.ndarray | None = None
        self._processed_frame_rgb: np.ndarray | None = None
        self._split_enabled = False
        self._split_ratio = 0.5
        self._dragging_split = False
        self._is_panning = False
        self._last_pan_pos = QtCore.QPoint()
        self._has_fit_once = False
        self._last_scene_size: tuple[int, int] | None = None

        self.setRenderHints(
            QtGui.QPainter.RenderHint.Antialiasing
            | QtGui.QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(
            QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.setResizeAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        # Clean empty-state hint overlaid until the user opens media or a project.
        self._empty_label = QtWidgets.QLabel(
            "Open an image/video or load a .viso project to begin", self
        )
        self._empty_label.setProperty("role", "muted")
        self._empty_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

    def set_frames(
        self,
        raw_frame_rgb: np.ndarray | None,
        processed_frame_rgb: np.ndarray | None = None,
    ) -> None:
        """Update displayed raw and processed frames and refresh the viewport."""
        self._raw_frame_rgb = raw_frame_rgb
        self._processed_frame_rgb = (
            processed_frame_rgb if processed_frame_rgb is not None else raw_frame_rgb
        )
        self._empty_label.setVisible(self._processed_frame_rgb is None)
        self._refresh_composed_pixmap()

        if self._processed_frame_rgb is not None and not self._has_fit_once:
            self.fit_to_window()
            self._has_fit_once = True

    def set_split_compare(self, enabled: bool) -> None:
        """Toggle vertical before/after split comparison mode."""
        self._split_enabled = bool(enabled)
        self._refresh_composed_pixmap()
        self.viewport().update()

    def fit_to_window(self) -> None:
        """Scale and center the current frame inside the viewport bounds."""
        pixmap = self._pixmap_item.pixmap()
        if pixmap.isNull():
            return
        self.setSceneRect(QtCore.QRectF(pixmap.rect()))
        self.fitInView(self._pixmap_item, QtCore.Qt.AspectRatioMode.KeepAspectRatio)

    def reset_zoom_100(self) -> None:
        """Reset viewport magnification to 1:1 native pixels."""
        self.resetTransform()

    def _on_context_menu(self, point: QtCore.QPoint) -> None:
        """Show right-click actions relevant to the preview frame."""
        menu = QtWidgets.QMenu(self)
        menu.addAction("Fit to Window", self.fit_to_window)
        menu.addAction("Reset Zoom (100%)", self.reset_zoom_100)
        split_action = menu.addAction("Before / After Split")
        if split_action is not None:
            split_action.setCheckable(True)
            split_action.setChecked(self._split_enabled)
            split_action.toggled.connect(self.split_toggle_requested.emit)
        menu.addAction(
            "Toggle Fullscreen Overlay (F11)",
            lambda _c=False: self.fullscreen_toggle_requested.emit(),
        )

        pixmap = self._pixmap_item.pixmap()
        if not pixmap.isNull():
            menu.addSeparator()
            menu.addAction("Save Frame Screenshot (PNG)...", self._save_screenshot)
            menu.addAction(
                "Copy Frame to Clipboard",
                lambda: QtWidgets.QApplication.clipboard().setPixmap(pixmap),
            )
        menu.exec(self.viewport().mapToGlobal(point))

    def _save_screenshot(self) -> None:
        """Save the currently displayed frame to a PNG file."""
        pixmap = self._pixmap_item.pixmap()
        if pixmap.isNull():
            return
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Frame Screenshot", "frame.png", "PNG Image (*.png)"
        )
        if selected:
            pixmap.save(selected, "PNG")

    def _refresh_composed_pixmap(self) -> None:
        """Build the final displayed pixmap (applying vertical split if active)."""
        if self._processed_frame_rgb is None:
            self._pixmap_item.setPixmap(QtGui.QPixmap())
            return

        display_rgb = self._processed_frame_rgb
        if (
            self._split_enabled
            and self._raw_frame_rgb is not None
            and self._raw_frame_rgb.shape == self._processed_frame_rgb.shape
        ):
            frame_width = display_rgb.shape[1]
            split_col = max(0, min(frame_width, int(frame_width * self._split_ratio)))
            display_rgb = self._processed_frame_rgb.copy()
            display_rgb[:, :split_col] = self._raw_frame_rgb[:, :split_col]

        pixmap = _rgb_array_to_pixmap(display_rgb)
        self._pixmap_item.setTransformationMode(
            QtCore.Qt.TransformationMode.SmoothTransformation
        )
        self._pixmap_item.setPixmap(pixmap)
        pixmap_size = (pixmap.width(), pixmap.height())
        if pixmap_size != self._last_scene_size:
            self._last_scene_size = pixmap_size
            self.setSceneRect(QtCore.QRectF(pixmap.rect()))

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Keep the centered empty-state prompt sized to the viewport."""
        super().resizeEvent(event)
        self._empty_label.setGeometry(self.rect())

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Zoom smoothly around the mouse cursor on wheel scroll."""
        zoom_factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(zoom_factor, zoom_factor)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        """Double-click anywhere in the viewport to fit the frame to window."""
        self.fit_to_window()
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Start split-divider drag (left button near divider) or canvas pan."""
        click_pos = event.position().toPoint()
        if (
            self._split_enabled
            and event.button() == QtCore.Qt.MouseButton.LeftButton
            and abs(click_pos.x() - int(self.viewport().width() * self._split_ratio))
            <= 12
        ):
            self._dragging_split = True
            event.accept()
            return

        if event.button() == QtCore.Qt.MouseButton.MiddleButton or (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier
        ):
            self._is_panning = True
            self._last_pan_pos = click_pos
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Update split ratio or scrollbars while dragging."""
        cursor_pos = event.position().toPoint()
        if self._dragging_split:
            viewport_width = max(1, self.viewport().width())
            self._split_ratio = max(0.05, min(0.95, cursor_pos.x() / viewport_width))
            self._refresh_composed_pixmap()
            self.viewport().update()
            event.accept()
            return

        if self._is_panning:
            delta = cursor_pos - self._last_pan_pos
            self._last_pan_pos = cursor_pos
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """End split drag or panning gesture cleanly."""
        self._dragging_split = False
        if self._is_panning:
            self._is_panning = False
            self.unsetCursor()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint the graphics scene plus the split-compare divider line when active."""
        super().paintEvent(event)
        if not self._split_enabled or self._processed_frame_rgb is None:
            return
        painter = QtGui.QPainter(self.viewport())
        split_x = int(self.viewport().width() * self._split_ratio)
        painter.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 2))
        painter.drawLine(split_x, 0, split_x, self.viewport().height())
        painter.end()
