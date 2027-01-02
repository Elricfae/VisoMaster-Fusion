"""Central preview viewport with zoom, pan, fit-to-window, and before/after split."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from app.core.paths import get_recordings_dir

_SPLIT_HIT_HALF_WIDTH_PX = 20


def _rgb_array_to_pixmap(frame_rgb: np.ndarray) -> QtGui.QPixmap:
    """Convert a ``(H, W, 3)`` uint8 RGB array directly to a ``QPixmap``."""
    contiguous_rgb = (
        frame_rgb
        if (frame_rgb.dtype == np.uint8 and frame_rgb.flags["C_CONTIGUOUS"])
        else np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    )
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


class _ClippedRawPixmapItem(QtWidgets.QGraphicsItem):
    """Paints the left ``[0, split_col)`` slice of the raw pixmap without CPU array copies."""

    def __init__(self, parent: QtWidgets.QGraphicsItem | None = None) -> None:
        super().__init__(parent)
        self._pixmap = QtGui.QPixmap()
        self._split_col = 0

    @property
    def pixmap(self) -> QtGui.QPixmap:
        return self._pixmap

    def set_pixmap(self, pixmap: QtGui.QPixmap) -> None:
        self.prepareGeometryChange()
        self._pixmap = pixmap
        self.update()

    def set_split_column(self, split_col: int) -> None:
        clamped = max(0, int(split_col))
        if clamped != self._split_col:
            self._split_col = clamped
            self.update()

    def boundingRect(self) -> QtCore.QRectF:
        if self._pixmap.isNull():
            return QtCore.QRectF()
        return QtCore.QRectF(self._pixmap.rect())

    def paint(
        self,
        painter: QtGui.QPainter,
        _option: QtWidgets.QStyleOptionGraphicsItem,
        _widget: QtWidgets.QWidget | None = None,
    ) -> None:
        if self._pixmap.isNull() or self._split_col <= 0:
            return
        draw_w = float(min(self._split_col, self._pixmap.width()))
        draw_h = float(self._pixmap.height())
        if draw_w <= 0.0 or draw_h <= 0.0:
            return
        rect = QtCore.QRectF(0.0, 0.0, draw_w, draw_h)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(rect, self._pixmap, rect)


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
        self._pixmap_item.setZValue(0.0)
        self._scene.addItem(self._pixmap_item)

        self._raw_pixmap_item = _ClippedRawPixmapItem()
        self._raw_pixmap_item.setZValue(1.0)
        self._raw_pixmap_item.hide()
        self._scene.addItem(self._raw_pixmap_item)

        self._raw_frame_rgb: np.ndarray | None = None
        self._processed_frame_rgb: np.ndarray | None = None
        self._raw_pixmap_dirty = False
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
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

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
        self._raw_pixmap_dirty = False
        self._last_scene_size = None
        self._has_fit_once = False
        self._pixmap_item.setPixmap(QtGui.QPixmap())
        self._raw_pixmap_item.set_pixmap(QtGui.QPixmap())
        self._raw_pixmap_item.hide()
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
        self._raw_pixmap_dirty = True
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
        if not self._split_enabled:
            self._dragging_split = False
        elif self._processed_frame_rgb is not None:
            split_x = self._split_viewport_x()
            vp_width = self.viewport().width()
            if split_x is None or not (8.0 <= split_x <= max(8.0, vp_width - 8.0)):
                self._update_split_ratio_from_viewport_x(vp_width * 0.5)
        self._sync_split_overlay()
        self._update_viewport_cursor(None)
        self.viewport().update()

    def _split_frame_column(self) -> int | None:
        """Return the exact integer pixel column separating raw and processed frames."""
        if self._processed_frame_rgb is None:
            return None
        frame_width = int(self._processed_frame_rgb.shape[1])
        if frame_width <= 0:
            return None
        return max(0, min(frame_width, int(round(frame_width * self._split_ratio))))

    def _split_viewport_x(self) -> float | None:
        """Map the frame split column into exact viewport X coordinates."""
        split_col = self._split_frame_column()
        if split_col is None or self._pixmap_item.pixmap().isNull():
            return None
        return float(
            self.viewportTransform().map(QtCore.QPointF(float(split_col), 0.0)).x()
        )

    def _split_viewport_y_bounds(self) -> tuple[float, float]:
        """Return the clamped top and bottom viewport Y bounds of the displayed frame."""
        vp_height = float(self.viewport().height())
        if self._processed_frame_rgb is None or self._pixmap_item.pixmap().isNull():
            return 0.0, vp_height
        frame_height = float(self._processed_frame_rgb.shape[0])
        transform = self.viewportTransform()
        top_y = float(transform.map(QtCore.QPointF(0.0, 0.0)).y())
        bot_y = float(transform.map(QtCore.QPointF(0.0, frame_height)).y())
        clamped_top = max(0.0, min(vp_height, min(top_y, bot_y)))
        clamped_bot = max(0.0, min(vp_height, max(top_y, bot_y)))
        return clamped_top, clamped_bot

    def _update_split_ratio_from_viewport_x(self, viewport_x: float) -> None:
        """Map a viewport X coordinate back to normalized ``[0.0, 1.0]`` frame ratio."""
        if self._processed_frame_rgb is None:
            return
        frame_width = int(self._processed_frame_rgb.shape[1])
        if frame_width <= 0:
            return
        inv_transform, invertible = self.viewportTransform().inverted()
        if not invertible:
            return
        scene_x = float(inv_transform.map(QtCore.QPointF(viewport_x, 0.0)).x())
        self._split_ratio = max(0.0, min(1.0, scene_x / float(frame_width)))

    def _is_over_split_line(self, pos: QtCore.QPointF) -> bool:
        """Return ``True`` when ``pos`` lies within the draggable split-divider band."""
        if not self._split_enabled or self._processed_frame_rgb is None:
            return False
        split_x = self._split_viewport_x()
        if split_x is None:
            return False
        top_y, bot_y = self._split_viewport_y_bounds()
        return (
            abs(float(pos.x()) - split_x) <= _SPLIT_HIT_HALF_WIDTH_PX
            and (top_y - 8.0) <= float(pos.y()) <= (bot_y + 8.0)
        )

    def _update_viewport_cursor(self, pos: QtCore.QPointF | None = None) -> None:
        """Keep the viewport cursor synced with panning and split-divider hover/drag."""
        if self._is_panning:
            self.viewport().setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
        elif self._dragging_split or (pos is not None and self._is_over_split_line(pos)):
            self.viewport().setCursor(QtCore.Qt.CursorShape.SizeHorCursor)
        else:
            self.viewport().unsetCursor()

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
                lambda: QtWidgets.QApplication.clipboard().setPixmap(
                    self._compose_screenshot_pixmap()
                ),
            )
        menu.exec(self.viewport().mapToGlobal(point))

    def _compose_screenshot_pixmap(self) -> QtGui.QPixmap:
        """Return the displayed pixmap, compositing raw + processed when split is active."""
        base_pm = self._pixmap_item.pixmap()
        if base_pm.isNull() or not self._split_enabled:
            return base_pm
        self._sync_split_overlay()
        raw_pm = self._raw_pixmap_item.pixmap
        split_col = self._split_frame_column()
        if raw_pm.isNull() or split_col is None or split_col <= 0:
            return base_pm
        composed = base_pm.copy()
        draw_w = min(split_col, composed.width(), raw_pm.width())
        draw_h = min(composed.height(), raw_pm.height())
        if draw_w > 0 and draw_h > 0:
            painter = QtGui.QPainter(composed)
            rect = QtCore.QRect(0, 0, draw_w, draw_h)
            painter.drawPixmap(rect, raw_pm, rect)
            painter.end()
        return composed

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
        pixmap = self._compose_screenshot_pixmap()
        if pixmap.isNull():
            return None
        target_path = self._build_default_screenshot_path()
        if pixmap.save(str(target_path), "PNG"):
            self.screenshot_saved.emit(str(target_path))
            return target_path
        return None

    def _save_screenshot(self) -> None:
        """Save the currently displayed frame to a PNG file (defaulting to recordings/)."""
        pixmap = self._compose_screenshot_pixmap()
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

    def _sync_split_overlay(self) -> None:
        """Update the clipped raw overlay item without copying NumPy arrays."""
        if (
            not self._split_enabled
            or self._processed_frame_rgb is None
            or self._raw_frame_rgb is None
            or self._raw_frame_rgb.shape != self._processed_frame_rgb.shape
        ):
            self._raw_pixmap_item.hide()
            return

        if self._raw_pixmap_dirty:
            if self._raw_frame_rgb is self._processed_frame_rgb:
                self._raw_pixmap_item.set_pixmap(self._pixmap_item.pixmap())
            else:
                self._raw_pixmap_item.set_pixmap(
                    _rgb_array_to_pixmap(self._raw_frame_rgb)
                )
            self._raw_pixmap_dirty = False

        split_col = self._split_frame_column()
        self._raw_pixmap_item.set_split_column(split_col if split_col is not None else 0)
        self._raw_pixmap_item.show()

    def _refresh_composed_pixmap(self) -> bool:
        """Build the processed pixmap (and lazy raw split layer); returns True if size changed."""
        if self._processed_frame_rgb is None:
            self._pixmap_item.setPixmap(QtGui.QPixmap())
            self._raw_pixmap_item.set_pixmap(QtGui.QPixmap())
            self._raw_pixmap_item.hide()
            self._raw_pixmap_dirty = False
            return False

        pixmap = _rgb_array_to_pixmap(self._processed_frame_rgb)
        self._pixmap_item.setPixmap(pixmap)
        self._sync_split_overlay()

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
        pos_f = event.position()
        click_pos = pos_f.toPoint()
        if (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and self._is_over_split_line(pos_f)
        ):
            self._dragging_split = True
            self._update_viewport_cursor(pos_f)
            event.accept()
            return

        if event.button() == QtCore.Qt.MouseButton.MiddleButton or (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier
        ):
            self._is_panning = True
            self._last_pan_pos = click_pos
            self._update_viewport_cursor(pos_f)
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Update split ratio, pan scrollbars, or update split-divider hover cursor."""
        pos_f = event.position()
        cursor_pos = pos_f.toPoint()
        if self._dragging_split:
            self._update_split_ratio_from_viewport_x(float(pos_f.x()))
            self._sync_split_overlay()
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

        self._update_viewport_cursor(pos_f)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """End split drag or panning gesture cleanly."""
        self._dragging_split = False
        self._is_panning = False
        self._update_viewport_cursor(event.position())
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """Restore default cursor when pointer leaves the viewport without dragging."""
        if not self._dragging_split and not self._is_panning:
            self.viewport().unsetCursor()
        super().leaveEvent(event)

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        """Force full overlay repaint after scroll-blitting when split compare is active."""
        super().scrollContentsBy(dx, dy)
        if self._split_enabled:
            self.viewport().update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint the graphics scene plus the split-compare divider line when active."""
        super().paintEvent(event)
        if not self._split_enabled or self._processed_frame_rgb is None:
            return
        split_x = self._split_viewport_x()
        if split_x is None:
            return
        top_y, bot_y = self._split_viewport_y_bounds()
        if bot_y <= top_y:
            return
        painter = QtGui.QPainter(self.viewport())
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        painter.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 2))
        painter.drawLine(QtCore.QLineF(split_x, top_y, split_x, bot_y))
        painter.end()
