"""Visual Timeline dock with viewport-fit exponential zoom, transport, and clip editors."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from app.core.models import MediaAsset, ThemeTokens, TimelineClip, TimelineTransition
from app.core.timecode import format_timecode, frames_to_seconds
from app.media.timeline_ops import total_timeline_frames
from app.ui.widgets.timeline_canvas import TimelineCanvas

_ZOOM_SLIDER_MAX = 1000
_MAX_PIXELS_PER_FRAME = 40.0
_QT_MAX_WIDGET_WIDTH = 16_777_215
_WHEEL_SLIDER_STEP = 55


class TimelinePanel(QtWidgets.QWidget):
    """Complete NLE timeline dock hosting transport, viewport-fit zoom, and canvas."""

    play_toggled = QtCore.Signal(bool)
    step_requested = QtCore.Signal(int)
    loop_toggled = QtCore.Signal(bool)
    audio_mute_toggled = QtCore.Signal(bool)
    playhead_changed = QtCore.Signal(int)
    clip_updated = QtCore.Signal(object)
    clips_layout_changed = QtCore.Signal(list)
    pack_clips_requested = QtCore.Signal()
    clip_split_requested = QtCore.Signal(str, int)
    clip_copy_requested = QtCore.Signal(str)
    clip_duplicate_requested = QtCore.Signal(str)
    clip_paste_requested = QtCore.Signal(int)
    clip_mute_toggled = QtCore.Signal(str)
    clip_reveal_requested = QtCore.Signal(str)
    clip_deleted = QtCore.Signal(str)
    transition_requested = QtCore.Signal(str, str, int)
    transition_updated = QtCore.Signal(object)
    transition_deleted = QtCore.Signal(str)
    transitions_clear_requested = QtCore.Signal(str)
    asset_dropped_at_frame = QtCore.Signal(str, int)
    clear_stale_thumbnails_requested = QtCore.Signal()
    timeline_thumbnails_requested = QtCore.Signal(list)

    def __init__(
        self,
        theme_tokens: ThemeTokens | None = None,
        audio_enabled: bool = True,
        max_zoom_visible_frames: int = 30,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._fps = 30.0
        self._playhead_frame = 0
        self._clips: list[TimelineClip] = []
        self._transitions: list[TimelineTransition] = []
        self._selected_transition: TimelineTransition | None = None
        self._had_clips = False
        self._max_zoom_visible_frames = max(5, int(max_zoom_visible_frames))
        self._max_zoom = 1.0
        self._zoom_multiplier = 1.0
        self._suppress_slider_anchor = False

        self._build_ui(theme_tokens or ThemeTokens(), audio_enabled)
        self._apply_zoom_geometry(anchor_mode="none")

    def _build_ui(self, theme_tokens: ThemeTokens, audio_enabled: bool) -> None:
        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(6, 4, 6, 4)
        root_layout.setSpacing(4)
        self.canvas = TimelineCanvas(theme_tokens=theme_tokens)

        # Row 1: Transport bar
        transport_row = QtWidgets.QHBoxLayout()
        self._play_btn = QtWidgets.QToolButton()
        self._play_btn.setText("▶ Play")
        self._play_btn.setCheckable(True)
        self._play_btn.toggled.connect(self._on_play_toggled)
        transport_row.addWidget(self._play_btn)

        prev_btn = QtWidgets.QToolButton()
        prev_btn.setText("◀ -1")
        prev_btn.clicked.connect(lambda _c=False: self.step_requested.emit(-1))
        transport_row.addWidget(prev_btn)

        next_btn = QtWidgets.QToolButton()
        next_btn.setText("+1 ▶")
        next_btn.clicked.connect(lambda _c=False: self.step_requested.emit(1))
        transport_row.addWidget(next_btn)

        self._loop_btn = QtWidgets.QToolButton()
        self._loop_btn.setText("Loop")
        self._loop_btn.setCheckable(True)
        self._loop_btn.toggled.connect(self.loop_toggled.emit)
        transport_row.addWidget(self._loop_btn)

        self._audio_btn = QtWidgets.QToolButton()
        self._audio_btn.setCheckable(True)
        self._audio_btn.setChecked(not audio_enabled)
        self._audio_btn.setText("Audio Muted" if not audio_enabled else "Audio On")
        self._audio_btn.toggled.connect(self._on_audio_toggled)
        transport_row.addWidget(self._audio_btn)

        self._timecode_label = QtWidgets.QLabel("00:00:00:00")
        self._timecode_label.setProperty("role", "mono")
        transport_row.addWidget(self._timecode_label)

        self._fps_label = QtWidgets.QLabel("30 fps")
        self._fps_label.setProperty("role", "mono")
        self._fps_label.setToolTip("Source clip FPS / measured playback FPS")
        transport_row.addWidget(self._fps_label)

        transport_row.addStretch(1)

        self._fit_zoom_btn = QtWidgets.QToolButton()
        self._fit_zoom_btn.setText("Fit")
        self._fit_zoom_btn.setToolTip("Fit entire timeline to window width (1.0x)")
        self._fit_zoom_btn.clicked.connect(lambda _c=False: self.reset_zoom_to_fit())
        transport_row.addWidget(self._fit_zoom_btn)

        self._zoom_label = QtWidgets.QLabel("1.0x")
        self._zoom_label.setProperty("role", "mono")
        self._zoom_label.setMinimumWidth(46)
        self._zoom_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        transport_row.addWidget(self._zoom_label)

        self._zoom_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._zoom_slider.setRange(0, _ZOOM_SLIDER_MAX)
        self._zoom_slider.setValue(0)
        self._zoom_slider.setFixedWidth(120)
        self._zoom_slider.setToolTip(
            "Zoom Timeline (1.0x fits window width; Ctrl+Wheel zooms at cursor)"
        )
        self._zoom_slider.valueChanged.connect(self._on_zoom_slider_changed)
        transport_row.addWidget(self._zoom_slider)
        root_layout.addLayout(transport_row)

        # Row 2: Clip & Transition edit bar
        edit_row = QtWidgets.QHBoxLayout()
        split_btn = QtWidgets.QPushButton("Split")
        split_btn.clicked.connect(self._on_split_clicked)
        edit_row.addWidget(split_btn)

        copy_btn = QtWidgets.QPushButton("Copy")
        copy_btn.clicked.connect(self._on_copy_clicked)
        edit_row.addWidget(copy_btn)

        paste_btn = QtWidgets.QPushButton("Paste")
        paste_btn.clicked.connect(
            lambda _c=False: self.clip_paste_requested.emit(self._playhead_frame)
        )
        edit_row.addWidget(paste_btn)

        pack_btn = QtWidgets.QPushButton("Dock / Close Gaps")
        pack_btn.setToolTip("Snap all clips flush end-to-end starting at frame 0")
        pack_btn.clicked.connect(lambda _c=False: self.pack_clips_requested.emit())
        edit_row.addWidget(pack_btn)

        trans_btn = QtWidgets.QToolButton()
        trans_btn.setText("Transition ▾")
        trans_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        trans_menu = QtWidgets.QMenu(trans_btn)
        for label, kind, dur in (
            ("Fade In (15f)", "fade_in", 15),
            ("Fade Out (15f)", "fade_out", 15),
            ("Fade to Black (20f)", "fade_to_black", 20),
            ("Crossfade (20f)", "crossfade", 20),
        ):
            trans_menu.addAction(
                label,
                lambda _c=False, k=kind, d=dur: self._on_transition_selected(k, d),
            )
        trans_menu.addSeparator()
        trans_menu.addAction("Clear Clip Transitions", self._on_clear_transitions)
        trans_btn.setMenu(trans_menu)
        edit_row.addWidget(trans_btn)

        self._remove_trans_btn = QtWidgets.QPushButton("Remove Transition")
        self._remove_trans_btn.clicked.connect(self._on_remove_selected_transition)
        self._remove_trans_btn.hide()
        edit_row.addWidget(self._remove_trans_btn)

        delete_btn = QtWidgets.QPushButton("Delete")
        delete_btn.clicked.connect(self._on_delete_clicked)
        edit_row.addWidget(delete_btn)

        edit_row.addStretch(1)
        self._duration_label = QtWidgets.QLabel("Duration:")
        edit_row.addWidget(self._duration_label)
        self._duration_spin = QtWidgets.QSpinBox()
        self._duration_spin.setRange(1, 1_000_000)
        self._duration_spin.setSuffix(" f")
        self._duration_spin.setEnabled(False)
        self._duration_spin.editingFinished.connect(self._on_duration_edited)
        edit_row.addWidget(self._duration_spin)

        self._duration_sec_label = QtWidgets.QLabel("0.0s")
        self._duration_sec_label.setProperty("role", "muted")
        edit_row.addWidget(self._duration_sec_label)
        root_layout.addLayout(edit_row)

        # Row 3: Scrollable NLE canvas (fits window width at 1.0x with no scrollbar)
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

        self.canvas.set_visible_x_provider(self._visible_canvas_x_bounds)
        self.canvas.playhead_scrubbed.connect(self._on_canvas_scrubbed)
        self.canvas.clip_selected.connect(self._on_clip_selected)
        self.canvas.transition_selected.connect(self._on_transition_object_selected)
        self.canvas.clips_layout_changed.connect(self.clips_layout_changed.emit)
        self.canvas.clip_split_requested.connect(self.clip_split_requested.emit)
        self.canvas.clip_copy_requested.connect(self.clip_copy_requested.emit)
        self.canvas.clip_duplicate_requested.connect(self.clip_duplicate_requested.emit)
        self.canvas.clip_paste_requested.connect(self.clip_paste_requested.emit)
        self.canvas.clip_mute_toggled.connect(self.clip_mute_toggled.emit)
        self.canvas.clip_reveal_requested.connect(self.clip_reveal_requested.emit)
        self.canvas.clip_deleted.connect(self.clip_deleted.emit)
        self.canvas.transition_requested.connect(self.transition_requested.emit)
        self.canvas.transition_updated.connect(self.transition_updated.emit)
        self.canvas.transition_deleted.connect(self.transition_deleted.emit)
        self.canvas.transitions_clear_requested.connect(
            self.transitions_clear_requested.emit
        )
        self.canvas.asset_dropped_at_frame.connect(self.asset_dropped_at_frame.emit)
        self.canvas.clear_stale_thumbnails_requested.connect(
            self.clear_stale_thumbnails_requested.emit
        )
        self.canvas.timeline_thumbnails_requested.connect(
            self.timeline_thumbnails_requested.emit
        )
        self.canvas.wheel_zoom_requested.connect(self._on_canvas_wheel_zoom)
        self._scroll_area.setWidget(self.canvas)
        root_layout.addWidget(self._scroll_area, stretch=1)

    @property
    def scroll_area(self) -> QtWidgets.QScrollArea:
        return self._scroll_area

    @property
    def zoom_multiplier(self) -> float:
        return self._zoom_multiplier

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

    def apply_theme_tokens(self, theme_tokens: ThemeTokens) -> None:
        self.canvas.set_theme_tokens(theme_tokens)

    def set_max_zoom_visible_frames(self, visible_frames: int) -> None:
        """Update max-zoom density setting live and refresh zoom geometry."""
        self._max_zoom_visible_frames = max(5, int(visible_frames))
        self._apply_zoom_geometry(anchor_mode="playhead")

    def reset_zoom_to_fit(self) -> None:
        """Reset zoom slider to minimum level 1 (1.0x fit-to-window, zero scrollbars)."""
        self._zoom_slider.blockSignals(True)
        self._zoom_slider.setValue(0)
        self._zoom_slider.blockSignals(False)
        self._apply_zoom_geometry(anchor_mode="none")
        self._scroll_area.horizontalScrollBar().setValue(0)

    def set_playing_state(self, is_playing: bool) -> None:
        self._play_btn.blockSignals(True)
        self._play_btn.setChecked(is_playing)
        self._play_btn.setText("⏸ Pause" if is_playing else "▶ Play")
        self._play_btn.blockSignals(False)
        self.canvas.set_playback_active(is_playing)

    def set_playhead_frame(self, frame_index: int) -> None:
        self._playhead_frame = max(0, int(frame_index))
        self._timecode_label.setText(format_timecode(self._playhead_frame, self._fps))
        self.canvas.set_playhead(self._playhead_frame)
        self._auto_scroll_for_playhead()

    def set_fps_metrics(
        self, source_fps: float, measured_fps: float | None = None
    ) -> None:
        """Display source clip FPS and optional live measured playback FPS."""
        safe_src = max(1.0, float(source_fps))
        if measured_fps is not None and measured_fps > 0.0:
            self._fps_label.setText(f"{round(safe_src)}/{round(measured_fps)} fps")
            self._fps_label.setToolTip(
                f"Source: {safe_src:.2f} fps | Playing: {measured_fps:.1f} fps"
            )
        else:
            src_text = f"{safe_src:.2f}".rstrip("0").rstrip(".")
            self._fps_label.setText(f"{src_text} fps")
            self._fps_label.setToolTip(f"Timeline rate: {safe_src:.2f} fps")

    def set_timeline_data(
        self,
        clips: Sequence[TimelineClip],
        assets: Sequence[MediaAsset],
        frames_per_second: float,
        transitions: Sequence[TimelineTransition] = (),
    ) -> None:
        self._fps = max(1.0, float(frames_per_second))
        self._clips = list(clips)
        self._transitions = list(transitions)
        if self._selected_transition is not None:
            self._selected_transition = next(
                (t for t in self._transitions if t.id == self._selected_transition.id),
                None,
            )
        self.canvas.set_data(clips, transitions, assets, self._fps)
        if not self._play_btn.isChecked():
            self.set_fps_metrics(self._fps, None)

        has_clips_now = bool(self._clips)
        if has_clips_now and not self._had_clips:
            self._had_clips = True
            self.reset_zoom_to_fit()
        else:
            self._had_clips = has_clips_now
            self._apply_zoom_geometry(anchor_mode="none")
        self._sync_selection_controls()

    def store_thumbnail(
        self, asset_id: str, frame_index: int, jpeg_bytes: bytes
    ) -> None:
        self.canvas.store_thumbnail_bytes(asset_id, frame_index, jpeg_bytes)

    # --- Viewport-Fit Exponential Zoom Math -----------------------------------

    def _viewport_width(self) -> int:
        return max(100, int(self._scroll_area.viewport().width()))

    def _visible_canvas_x_bounds(self) -> tuple[int, int]:
        scroll_x = int(self._scroll_area.horizontalScrollBar().value())
        vp_w = self._viewport_width()
        return scroll_x, scroll_x + vp_w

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
            canvas_width = vp_w
            self.canvas.set_viewport_scale(
                pixels_per_frame=canvas_width / float(total_frames),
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
            0, min(_ZOOM_SLIDER_MAX, self._zoom_slider.value() + steps * _WHEEL_SLIDER_STEP)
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
        """Page-scroll when zoomed in and playhead moves outside the viewport."""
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

    # --- Clip & Transition Selection Controls ---------------------------------

    def _selected_clip(self) -> TimelineClip | None:
        selected_id = self.canvas.selected_clip_id
        return next((c for c in self._clips if c.id == selected_id), None)

    def _sync_selection_controls(self) -> None:
        """Show either the selected transition editor or the selected clip duration."""
        if self._selected_transition is not None:
            trans = self._selected_transition
            self._remove_trans_btn.show()
            self._duration_label.setText(f"Transition ({trans.kind}):")
            self._duration_spin.setEnabled(True)
            self._duration_spin.blockSignals(True)
            self._duration_spin.setValue(trans.duration_frames)
            self._duration_spin.blockSignals(False)
            self._duration_sec_label.setText(
                f"{frames_to_seconds(trans.duration_frames, self._fps):.2f}s"
            )
            return

        self._remove_trans_btn.hide()
        self._duration_label.setText("Duration:")
        clip = self._selected_clip()
        self._duration_spin.setEnabled(clip is not None)
        if clip is None:
            self._duration_sec_label.setText("0.0s")
            return
        self._duration_spin.blockSignals(True)
        self._duration_spin.setValue(clip.duration_frames)
        self._duration_spin.blockSignals(False)
        self._duration_sec_label.setText(
            f"{frames_to_seconds(clip.duration_frames, self._fps):.1f}s"
        )

    def _on_play_toggled(self, playing: bool) -> None:
        self._play_btn.setText("⏸ Pause" if playing else "▶ Play")
        self.play_toggled.emit(playing)

    def _on_audio_toggled(self, muted: bool) -> None:
        self._audio_btn.setText("Audio Muted" if muted else "Audio On")
        self.audio_mute_toggled.emit(muted)

    def _on_canvas_scrubbed(self, frame_index: int) -> None:
        self._playhead_frame = frame_index
        self._timecode_label.setText(format_timecode(frame_index, self._fps))
        self.playhead_changed.emit(frame_index)

    def _on_clip_selected(self, _clip_id: str) -> None:
        self._selected_transition = None
        self._sync_selection_controls()

    def _on_transition_object_selected(self, transition: object) -> None:
        self._selected_transition = (
            transition if isinstance(transition, TimelineTransition) else None
        )
        self._sync_selection_controls()

    def _on_duration_edited(self) -> None:
        new_duration = max(2, int(self._duration_spin.value()))
        if self._selected_transition is not None:
            if new_duration != self._selected_transition.duration_frames:
                self.transition_updated.emit(
                    self._selected_transition.model_copy(
                        update={"duration_frames": new_duration}
                    )
                )
            return
        clip = self._selected_clip()
        if clip is not None and new_duration != clip.duration_frames:
            self.clip_updated.emit(
                clip.model_copy(update={"duration_frames": new_duration})
            )

    def _on_remove_selected_transition(self) -> None:
        if self._selected_transition is not None:
            self.transition_deleted.emit(self._selected_transition.id)

    def _on_split_clicked(self) -> None:
        clip = self._selected_clip()
        if clip is not None:
            self.clip_split_requested.emit(clip.id, self._playhead_frame)

    def _on_copy_clicked(self) -> None:
        clip = self._selected_clip()
        if clip is not None:
            self.clip_copy_requested.emit(clip.id)

    def _on_delete_clicked(self) -> None:
        if self._selected_transition is not None:
            self.transition_deleted.emit(self._selected_transition.id)
            return
        clip = self._selected_clip()
        if clip is not None:
            self.clip_deleted.emit(clip.id)

    def _on_transition_selected(self, kind: str, duration_frames: int) -> None:
        clip = self._selected_clip()
        if clip is not None:
            self.transition_requested.emit(clip.id, kind, duration_frames)

    def _on_clear_transitions(self) -> None:
        clip = self._selected_clip()
        if clip is not None:
            self.transitions_clear_requested.emit(clip.id)
