"""Central preview viewport with zoom, pan, fit-to-window, and before/after split."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from app.core.paths import get_recordings_dir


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
    auto_fit_changed = QtCore.Signal(bool)
    screenshot_saved = QtCore.Signal(str)

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        default_output_dir: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._default_output_dir = (
            Path(default_output_dir)
            if default_output_dir is not None
            else get_recordings_dir()
        )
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
        self._auto_fit_enabled = True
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

        # Compact non-interactive corner badge indicating Preview vs Editor vs Recording.
        self._source_badge = QtWidgets.QLabel(self)
        self._source_badge.setProperty("role", "viewport_badge")
        self._source_badge.setProperty("preview", False)
        self._source_badge.setProperty("recording", False)
        self._source_badge.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )
        self._source_badge.hide()

    @property
    def default_output_dir(self) -> Path:
        """Return the active default output directory for saved frame screenshots."""
        return self._default_output_dir

    def set_default_output_dir(self, output_dir: Path) -> None:
        """Update the default output folder used for saved frame screenshots."""
        self._default_output_dir = Path(output_dir)

    @property
    def auto_fit_enabled(self) -> bool:
        """Return whether dynamic fit-to-viewport scaling is currently enabled."""
        return self._auto_fit_enabled

    def set_auto_fit(self, enabled: bool) -> None:
        """Toggle dynamic fit-to-window mode, fitting immediately when enabled."""
        flag = bool(enabled)
        changed = flag != self._auto_fit_enabled
        self._auto_fit_enabled = flag
        if changed:
            self.auto_fit_changed.emit(flag)
        if flag:
            self.fit_to_window()

    def set_source_badge(
        self,
        text: str,
        *,
        is_preview: bool = False,
        is_recording: bool = False,
    ) -> None:
        """Update the corner indicator pill showing Preview, Editor, or Recording state."""
        self._source_badge.setText(text)
        self._source_badge.setProperty("preview", bool(is_preview))
        self._source_badge.setProperty("recording", bool(is_recording))
        style = self._source_badge.style()
        if style is not None:
            style.unpolish(self._source_badge)
            style.polish(self._source_badge)
        self._source_badge.adjustSize()
        self._source_badge.move(10, 10)
        self._source_badge.setVisible(bool(text))
        if text:
            self._source_badge.raise_()

    def clear_frame(self, empty_message: str | None = None) -> None:
        """Clear displayed frame and show the centered empty-state hint."""
        self._raw_frame_rgb = None
        self._processed_frame_rgb = None
        self._last_scene_size = None
        self._has_fit_once = False
        self._pixmap_item.setPixmap(QtGui.QPixmap())
        if empty_message is not None:
            self._empty_label.setText(empty_message)
        self._empty_label.show()
        self.viewport().update()

    def set_frames(
        self,
        raw_frame_rgb: np.ndarray | None,
        processed_frame_rgb: np.ndarray | None = None,
        *,
        refit_on_size_change: bool = False,
    ) -> None:
        """Update displayed raw and processed frames and refresh the viewport."""
        self._raw_frame_rgb = raw_frame_rgb
        self._processed_frame_rgb = (
            processed_frame_rgb if processed_frame_rgb is not None else raw_frame_rgb
        )
        self._empty_label.setVisible(self._processed_frame_rgb is None)
        size_changed = self._refresh_composed_pixmap()

        if self._processed_frame_rgb is not None and (
            not self._has_fit_once
            or (self._auto_fit_enabled and (size_changed or refit_on_size_change))
        ):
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
        """Reset viewport magnification to 1:1 native pixels and disable auto-fit."""
        if self._auto_fit_enabled:
            self.set_auto_fit(False)
        self.resetTransform()

    def _on_context_menu(self, point: QtCore.QPoint) -> None:
        """Show right-click actions relevant to the preview frame."""
        menu = QtWidgets.QMenu(self)
        fit_action = menu.addAction("Fit View (Auto)")
        if fit_action is not None:
            fit_action.setCheckable(True)
            fit_action.setChecked(self._auto_fit_enabled)
            fit_action.toggled.connect(self.set_auto_fit)
        menu.addAction("Reset Zoom (100%)", self.reset_zoom_100)
        split_action = menu.addAction("Before / After Split")
        if split_action is not None:
            split_action.setCheckable(True)
            split_action.setChecked(self._split_enabled)
            split_action.toggled.connect(self.split_toggle_requested.emit)
        menu.addAction(
            "Toggle Fullscreen Overlay (F11)",
            self.fullscreen_toggle_requested.emit,
        )

        pixmap = self._pixmap_item.pixmap()
        if not pixmap.isNull():
            menu.addSeparator()
            menu.addAction(
                "Quick Save Frame to Recordings (PNG)",
                self.quick_save_screenshot,
            )
            menu.addAction("Save Frame Screenshot (PNG)...", self._save_screenshot)
            menu.addAction(
                "Copy Frame to Clipboard",
                lambda: QtWidgets.QApplication.clipboard().setPixmap(pixmap),
            )
        menu.exec(self.viewport().mapToGlobal(point))

    def _build_default_screenshot_path(self) -> Path:
        """Return a collision-free timestamped PNG path inside ``default_output_dir``."""
        self._default_output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = self._default_output_dir / f"frame_{stamp}.png"
        counter = 2
        while candidate.exists():
            candidate = self._default_output_dir / f"frame_{stamp}_{counter}.png"
            counter += 1
        return candidate

    def quick_save_screenshot(self) -> Path | None:
        """Save the current viewport frame directly into ``default_output_dir`` as PNG."""
        pixmap = self._pixmap_item.pixmap()
        if pixmap.isNull():
            return None
        target_path = self._build_default_screenshot_path()
        if pixmap.save(str(target_path), "PNG"):
            self.screenshot_saved.emit(str(target_path))
            return target_path
        return None

    def _save_screenshot(self) -> None:
        """Save the currently displayed frame to a PNG file (defaulting to recordings/)."""
        pixmap = self._pixmap_item.pixmap()
        if pixmap.isNull():
            return
        suggested_path = self._build_default_screenshot_path()
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Frame Screenshot",
            str(suggested_path),
            "PNG Image (*.png)",
        )
        if selected and pixmap.save(selected, "PNG"):
            self.screenshot_saved.emit(selected)

    def _refresh_composed_pixmap(self) -> bool:
        """Build the final displayed pixmap; returns ``True`` if scene size changed."""
        if self._processed_frame_rgb is None:
            self._pixmap_item.setPixmap(QtGui.QPixmap())
            return False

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
            return True
        return False

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Keep empty-state prompt, badge, and dynamic fit-to-window scaling updated."""
        super().resizeEvent(event)
        self._empty_label.setGeometry(self.rect())
        self._source_badge.move(10, 10)
        if self._source_badge.isVisible():
            self._source_badge.raise_()
        if self._auto_fit_enabled and not self._pixmap_item.pixmap().isNull():
            self.fit_to_window()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Zoom smoothly around the mouse cursor on wheel scroll (disables auto-fit)."""
        if self._auto_fit_enabled:
            self.set_auto_fit(False)
        zoom_factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(zoom_factor, zoom_factor)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        """Double-click anywhere in the viewport to re-enable dynamic fit-to-window."""
        self.set_auto_fit(True)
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
