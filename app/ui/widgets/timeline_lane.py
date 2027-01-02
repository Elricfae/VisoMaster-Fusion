"""Reusable single-lane NLE widget hosting header, wrapping actions, zoom, and canvas."""

from __future__ import annotations

import json
from collections.abc import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from app.core.models import (
    MediaAsset,
    ThemeTokens,
    TimelineClip,
    TimelineTarget,
    TimelineTransition,
)
from app.media.timeline_ops import total_timeline_frames
from app.ui.widgets.media_panel import ASSET_MIME_TYPE
from app.ui.widgets.responsive_layout import ElidedLabel, FlowLayout
from app.ui.widgets.timeline_canvas import PREVIEW_CLIP_MIME_TYPE, TimelineCanvas

_ZOOM_SLIDER_MAX = 1000
_MAX_PIXELS_PER_FRAME = 40.0
_QT_MAX_WIDGET_WIDTH = 16_777_215
_WHEEL_SLIDER_STEP = 55


class _ClickableStripWidget(QtWidgets.QWidget):
    """Strip widget that activates its parent lane whenever clicked."""

    clicked = QtCore.Signal()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        self.clicked.emit()
        super().mousePressEvent(event)


class TimelineLaneWidget(QtWidgets.QFrame):
    """One complete interactive timeline lane (Preview or Editor) with independent zoom."""

    activated = QtCore.Signal()
    playhead_scrubbed = QtCore.Signal(int)
    clear_stale_thumbnails_requested = QtCore.Signal(str)
    timeline_thumbnails_requested = QtCore.Signal(str, list)

    def __init__(
        self,
        lane_role: TimelineTarget,
        title: str,
        theme_tokens: ThemeTokens | None = None,
        max_zoom_visible_frames: int = 30,
        empty_hint: str = "",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setProperty("role", "timeline_lane")
        self.setProperty("active", False)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )

        self._lane_role: TimelineTarget = lane_role
        self._fps = 30.0
        self._playhead_frame = 0
        self._clips: list[TimelineClip] = []
        self._had_clips = False
        self._max_zoom_visible_frames = max(5, int(max_zoom_visible_frames))
        self._max_zoom = 1.0
        self._zoom_multiplier = 1.0
        self._suppress_slider_anchor = False

        self._build_ui(title, theme_tokens or ThemeTokens(), empty_hint)
        self._apply_zoom_geometry(anchor_mode="none")

    def _build_ui(self, title: str, theme_tokens: ThemeTokens, empty_hint: str) -> None:
        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(6, 4, 6, 4)
        root_layout.setSpacing(3)

        # Tier 1: Compact lane header (active badge, title, elided summary, per-lane zoom)
        self._header_widget = _ClickableStripWidget(self)
        self._header_widget.setProperty("role", "lane_header")
        self._header_widget.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_StyledBackground, True
        )
        self._header_widget.clicked.connect(self.activated.emit)
        header_layout = QtWidgets.QHBoxLayout(self._header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(6)

        self._active_badge = QtWidgets.QLabel("ACTIVE")
        self._active_badge.setProperty("role", "lane_badge")
        self._active_badge.hide()
        header_layout.addWidget(self._active_badge)

        self._title_label = QtWidgets.QLabel(title)
        title_font = self._title_label.font()
        title_font.setBold(True)
        self._title_label.setFont(title_font)
        header_layout.addWidget(self._title_label)

        self._summary_label = ElidedLabel("Empty")
        self._summary_label.setProperty("role", "muted")
        header_layout.addWidget(self._summary_label, stretch=1)

        self._warning_badge = QtWidgets.QLabel()
        self._warning_badge.setProperty("role", "warning_badge")
        self._warning_badge.hide()
        header_layout.addWidget(self._warning_badge)

        self._fit_zoom_btn = QtWidgets.QToolButton()
        self._fit_zoom_btn.setText("Fit")
        self._fit_zoom_btn.setToolTip("Fit lane to window width (1.0x)")
        self._fit_zoom_btn.clicked.connect(lambda _c=False: self.reset_zoom_to_fit())
        header_layout.addWidget(self._fit_zoom_btn)

        self._zoom_label = QtWidgets.QLabel("1.0x")
        self._zoom_label.setProperty("role", "mono")
        self._zoom_label.setMinimumWidth(40)
        self._zoom_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        header_layout.addWidget(self._zoom_label)

        self._zoom_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._zoom_slider.setRange(0, _ZOOM_SLIDER_MAX)
        self._zoom_slider.setValue(0)
        self._zoom_slider.setMinimumWidth(64)
        self._zoom_slider.setMaximumWidth(104)
        self._zoom_slider.setToolTip(
            "Zoom lane (1.0x fits window width; Ctrl+Wheel zooms at cursor)"
        )
        self._zoom_slider.valueChanged.connect(self._on_zoom_slider_changed)
        header_layout.addWidget(self._zoom_slider)
        root_layout.addWidget(self._header_widget)

        # Tier 2: Wrapping FlowLayout for lane-specific edit controls (zero overlap)
        self._actions_container = _ClickableStripWidget(self)
        self._actions_container.clicked.connect(self.activated.emit)
        self.actions_layout = FlowLayout(
            self._actions_container, margin=0, h_spacing=4, v_spacing=3
        )
        root_layout.addWidget(self._actions_container)

        # Tier 3: Scrollable NLE canvas
        self._scroll_area = QtWidgets.QScrollArea()
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._scroll_area.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._scroll_area.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self._scroll_area.viewport().installEventFilter(self)
        self._scroll_area.horizontalScrollBar().valueChanged.connect(
            self._on_horizontal_scroll
        )

        self.canvas = TimelineCanvas(
            theme_tokens=theme_tokens,
            lane_role=self._lane_role,
            empty_hint=empty_hint,
        )
        self._scroll_area.setMinimumHeight(self.canvas.minimumHeight() + 2)
        self.canvas.set_visible_x_provider(self._visible_canvas_x_bounds)
        self.canvas.activated.connect(self.activated.emit)
        self.canvas.playhead_scrubbed.connect(self._on_canvas_scrubbed)
        self.canvas.clear_stale_thumbnails_requested.connect(
            lambda: self.clear_stale_thumbnails_requested.emit(self._lane_role)
        )
        self.canvas.timeline_thumbnails_requested.connect(
            lambda batch: self.timeline_thumbnails_requested.emit(
                self._lane_role, batch
            )
        )
        self.canvas.wheel_zoom_requested.connect(self._on_canvas_wheel_zoom)
        self._scroll_area.setWidget(self.canvas)
        root_layout.addWidget(self._scroll_area, stretch=1)

    @property
    def lane_role(self) -> TimelineTarget:
        return self._lane_role

    @property
    def scroll_area(self) -> QtWidgets.QScrollArea:
        return self._scroll_area

    @property
    def actions_container(self) -> QtWidgets.QWidget:
        return self._actions_container

    @property
    def playhead_frame(self) -> int:
        return self._playhead_frame

    @property
    def zoom_multiplier(self) -> float:
        return self._zoom_multiplier

    def ideal_height(self, available_width: int | None = None) -> int:
        """Compute exact height needed to show header, wrapped actions, and canvas."""
        ref_w = available_width if available_width is not None else self.width()
        inner_w = max(240, (ref_w if ref_w > 100 else 1100) - 14)
        header_h = max(24, self._header_widget.sizeHint().height())
        actions_h = (
            self.actions_layout.heightForWidth(inner_w)
            if self.actions_layout.count() > 0
            else 0
        )
        scrollbar_h = (
            self._scroll_area.horizontalScrollBar().sizeHint().height()
            if self._scroll_area.horizontalScrollBar().isVisible()
            else 4
        )
        canvas_h = self.canvas.minimumHeight() + scrollbar_h
        # Margins (4+4) + 2 spacings (3+3) + 4px frame border breathing room.
        return header_h + actions_h + canvas_h + 18

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(480, self.ideal_height())

    def selected_clip(self) -> TimelineClip | None:
        selected_id = self.canvas.selected_clip_id
        return next((clip for clip in self._clips if clip.id == selected_id), None)

    def set_active(self, active: bool) -> None:
        """Update visual active styling (accent border + ``ACTIVE`` pill)."""
        is_active = bool(active)
        self._active_badge.setVisible(is_active)
        if bool(self.property("active")) != is_active:
            self.setProperty("active", is_active)
            style = self.style()
            if style is not None:
                style.unpolish(self)
                style.polish(self)
            self.update()

    def set_summary(self, text: str) -> None:
        self._summary_label.setText(text)

    def set_warning_badge(self, text: str, tooltip: str = "") -> None:
        """Show or hide an inline warning pill in the lane header."""
        self._warning_badge.setText(text)
        self._warning_badge.setToolTip(tooltip)
        self._warning_badge.setVisible(bool(text))

    def apply_theme_tokens(self, theme_tokens: ThemeTokens) -> None:
        self.canvas.set_theme_tokens(theme_tokens)

    def set_max_zoom_visible_frames(self, visible_frames: int) -> None:
        self._max_zoom_visible_frames = max(5, int(visible_frames))
        self._apply_zoom_geometry(anchor_mode="playhead")

    def reset_zoom_to_fit(self) -> None:
        """Reset zoom slider to minimum 1.0x fit-to-window with zero scrollbars."""
        self._zoom_slider.blockSignals(True)
        self._zoom_slider.setValue(0)
        self._zoom_slider.blockSignals(False)
        self._apply_zoom_geometry(anchor_mode="none")
        self._scroll_area.horizontalScrollBar().setValue(0)

    def set_playhead_frame(self, frame_index: int) -> None:
        self._playhead_frame = max(0, int(frame_index))
        self.canvas.set_playhead(self._playhead_frame)
        self._auto_scroll_for_playhead()

    def set_lane_data(
        self,
        clips: Sequence[TimelineClip],
        assets: Sequence[MediaAsset],
        frames_per_second: float,
        transitions: Sequence[TimelineTransition] = (),
        *,
        reset_zoom: bool = False,
    ) -> None:
        self._fps = max(1.0, float(frames_per_second))
        self._clips = list(clips)
        self.canvas.set_data(clips, transitions, assets, self._fps)

        has_clips_now = bool(self._clips)
        if reset_zoom or (has_clips_now and not self._had_clips):
            self._had_clips = has_clips_now
            self.reset_zoom_to_fit()
        else:
            self._had_clips = has_clips_now
            self._apply_zoom_geometry(anchor_mode="none")

    def store_thumbnail(
        self, asset_id: str, frame_index: int, jpeg_bytes: bytes
    ) -> None:
        if self.canvas.has_asset(asset_id):
            self.canvas.store_thumbnail_bytes(asset_id, frame_index, jpeg_bytes)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if (
            watched is self._scroll_area.viewport()
            and event.type() == QtCore.QEvent.Type.Resize
        ):
            self._apply_zoom_geometry(anchor_mode="none")
        return super().eventFilter(watched, event)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._apply_zoom_geometry(anchor_mode="none")

    # --- Viewport-Fit Exponential Zoom Math -----------------------------------

    def _viewport_width(self) -> int:
        return max(100, int(self._scroll_area.viewport().width()))

    def _visible_canvas_x_bounds(self) -> tuple[int, int]:
        scroll_x = int(self._scroll_area.horizontalScrollBar().value())
        return scroll_x, scroll_x + self._viewport_width()

    def _recompute_max_zoom(self, total_frames: int, viewport_width: int) -> float:
        if total_frames <= 1:
            return 1.0
        by_visible_frames = max(
            1.0, total_frames / float(max(5, self._max_zoom_visible_frames))
        )
        max_canvas_w = min(
            _QT_MAX_WIDGET_WIDTH,
            max(viewport_width, int(round(total_frames * _MAX_PIXELS_PER_FRAME))),
        )
        by_ppf = max(1.0, max_canvas_w / float(max(1, viewport_width)))
        return max(1.0, min(by_visible_frames, by_ppf))

    def _apply_zoom_geometry(self, *, anchor_mode: str = "none") -> None:
        vp_w = self._viewport_width()
        has_clips = bool(self._clips)
        total_frames = max(1, total_timeline_frames(self._clips)) if has_clips else 100
        self._max_zoom = (
            self._recompute_max_zoom(total_frames, vp_w) if has_clips else 1.0
        )

        slider_val = int(self._zoom_slider.value())
        if slider_val <= 0 or self._max_zoom <= 1.0001:
            multiplier = 1.0
        else:
            multiplier = self._max_zoom ** (slider_val / float(_ZOOM_SLIDER_MAX))

        self._zoom_multiplier = multiplier
        self._zoom_label.setText(f"{multiplier:.1f}x")

        if multiplier <= 1.0001:
            self.canvas.set_viewport_scale(
                pixels_per_frame=vp_w / float(total_frames),
                canvas_width=0,
            )
            self._scroll_area.horizontalScrollBar().setValue(0)
            return

        canvas_width = min(
            _QT_MAX_WIDGET_WIDTH, max(vp_w + 1, int(round(vp_w * multiplier)))
        )
        self.canvas.set_viewport_scale(
            pixels_per_frame=canvas_width / float(total_frames),
            canvas_width=canvas_width,
        )

        if anchor_mode == "playhead":
            head_x = self.canvas.frame_to_x(self._playhead_frame)
            target_scroll = max(0, int(round(head_x - (vp_w * 0.5))))
            self._scroll_area.horizontalScrollBar().setValue(target_scroll)

    def _on_zoom_slider_changed(self, _value: int) -> None:
        if self._suppress_slider_anchor:
            return
        self._apply_zoom_geometry(anchor_mode="playhead")

    def _on_canvas_wheel_zoom(self, steps: int, anchor_canvas_x: float) -> None:
        """Zoom smoothly on ``Ctrl+Wheel`` keeping the frame under cursor pinned."""
        scrollbar = self._scroll_area.horizontalScrollBar()
        anchor_frame = self.canvas.x_to_frame(anchor_canvas_x)
        cursor_vp_x = anchor_canvas_x - float(scrollbar.value())

        next_slider = max(
            0,
            min(
                _ZOOM_SLIDER_MAX, self._zoom_slider.value() + steps * _WHEEL_SLIDER_STEP
            ),
        )
        if next_slider == self._zoom_slider.value():
            return

        self._suppress_slider_anchor = True
        try:
            self._zoom_slider.setValue(next_slider)
            self._apply_zoom_geometry(anchor_mode="none")
        finally:
            self._suppress_slider_anchor = False

        if self._zoom_multiplier > 1.0001:
            new_anchor_x = float(self.canvas.frame_to_x(anchor_frame))
            scrollbar.setValue(max(0, int(round(new_anchor_x - cursor_vp_x))))
        else:
            scrollbar.setValue(0)

    def _on_horizontal_scroll(self, _value: int) -> None:
        self.canvas.schedule_thumbnail_refresh()

    def _auto_scroll_for_playhead(self) -> None:
        vp_w = self._viewport_width()
        if self._zoom_multiplier <= 1.0001 or self.canvas.width() <= vp_w + 1:
            return
        scrollbar = self._scroll_area.horizontalScrollBar()
        scroll_x = int(scrollbar.value())
        head_x = self.canvas.frame_to_x(self._playhead_frame)
        margin = 16
        if head_x > scroll_x + vp_w - margin:
            scrollbar.setValue(max(0, head_x - margin))
        elif head_x < scroll_x + margin:
            scrollbar.setValue(max(0, head_x - vp_w + margin))

    def _on_canvas_scrubbed(self, frame_index: int) -> None:
        self._playhead_frame = max(0, int(frame_index))
        self.playhead_scrubbed.emit(self._playhead_frame)

    # --- Lane-Level Drag-and-Drop Fallback (Header / Action Strip) ------------

    def _accepts_lane_drop(self, mime: QtCore.QMimeData) -> bool:
        if self._lane_role == "preview":
            return mime.hasFormat(ASSET_MIME_TYPE)
        return mime.hasFormat(ASSET_MIME_TYPE) or mime.hasFormat(PREVIEW_CLIP_MIME_TYPE)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if self._accepts_lane_drop(event.mimeData()):
            event.acceptProposedAction()

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        if self._accepts_lane_drop(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        mime = event.mimeData()
        drop_frame = (
            0 if self._lane_role == "preview" else total_timeline_frames(self._clips)
        )
        if self._lane_role == "editor" and mime.hasFormat(PREVIEW_CLIP_MIME_TYPE):
            raw = bytes(mime.data(PREVIEW_CLIP_MIME_TYPE).data())
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return
            if isinstance(payload, dict) and payload.get("asset_id"):
                self.canvas.clip_segment_dropped_at_frame.emit(payload, drop_frame)
                event.acceptProposedAction()
            return

        if mime.hasFormat(ASSET_MIME_TYPE):
            raw = bytes(mime.data(ASSET_MIME_TYPE).data())
            asset_id = raw.decode("utf-8", errors="ignore")
            if asset_id:
                self.canvas.asset_dropped_at_frame.emit(asset_id, drop_frame)
                event.acceptProposedAction()
