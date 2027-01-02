"""Dual-lane NLE Timeline dock hosting stacked Preview (Source) and Editor lanes."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import (
    MediaAsset,
    ThemeTokens,
    TimelineClip,
    TimelineTarget,
    TimelineTransition,
)
from app.core.timecode import (
    format_duration_hms,
    frames_to_seconds,
    seconds_to_frames,
)
from app.media.timeline_ops import (
    collect_timeline_video_fps_summary,
    compute_timeline_duration_seconds,
    resolve_clip_at_frame,
    resolve_clip_fps,
    resolve_effective_fps,
    total_timeline_frames,
)
from app.ui.widgets.responsive_layout import FlowLayout, fit_spinbox_to_text
from app.ui.widgets.timeline_canvas import TimelineCanvas
from app.ui.widgets.timeline_lane import TimelineLaneWidget
from app.ui.widgets.timeline_seek_widgets import SeekFrameSpinBox, TimecodeSeekEdit
from app.ui.widgets.timeline_transitions import TRANSITION_MENU_PRESETS


class _TopFitGrip(QtWidgets.QWidget):
    """Subtle top-edge strip supporting double-click to size-to-fit the Timeline dock."""

    double_clicked = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "fit_grip")
        self.setFixedHeight(6)
        self.setCursor(Qt.CursorShape.SplitVCursor)
        self.setToolTip("Double-click to resize Timeline dock to fit")

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class _VolumeToolButton(QtWidgets.QToolButton):
    """Compact transport button with popup slider & wheel control for playback volume."""

    volume_changed = QtCore.Signal(int)

    def __init__(
        self, initial_percent: int = 100, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._muted = False
        self._percent = max(0, min(150, int(initial_percent)))
        self.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setToolTip(
            "Playback monitoring volume (does not affect recorded/exported audio).\n"
            "Click for slider or scroll mouse wheel to adjust."
        )

        menu = QtWidgets.QMenu(self)
        popup = QtWidgets.QWidget(menu)
        layout = QtWidgets.QVBoxLayout(popup)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header = QtWidgets.QLabel("Playback Volume (monitoring only)")
        header.setProperty("role", "muted")
        layout.addWidget(header)

        slider_row = QtWidgets.QHBoxLayout()
        slider_row.setSpacing(6)
        self._slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 150)
        self._slider.setSingleStep(5)
        self._slider.setPageStep(10)
        self._slider.setValue(self._percent)
        self._slider.setFixedWidth(140)
        self._slider.valueChanged.connect(self._on_slider_changed)
        slider_row.addWidget(self._slider)

        self._value_label = QtWidgets.QLabel(f"{self._percent}%")
        self._value_label.setProperty("role", "mono")
        self._value_label.setMinimumWidth(40)
        self._value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        slider_row.addWidget(self._value_label)

        reset_btn = QtWidgets.QPushButton("100%")
        reset_btn.setToolTip("Reset playback volume to 100%")
        reset_btn.clicked.connect(lambda _c=False: self.set_volume_percent(100))
        slider_row.addWidget(reset_btn)
        layout.addLayout(slider_row)

        action = QtWidgets.QWidgetAction(menu)
        action.setDefaultWidget(popup)
        menu.addAction(action)
        self.setMenu(menu)
        self._refresh_label()

    @property
    def volume_percent(self) -> int:
        return self._percent

    def set_muted_visual(self, muted: bool) -> None:
        self._muted = bool(muted)
        self._refresh_label()

    def set_volume_percent(self, percent: int) -> None:
        clamped = max(0, min(150, int(percent)))
        if self._slider.value() != clamped:
            self._slider.setValue(clamped)
        else:
            self._on_slider_changed(clamped)

    def _on_slider_changed(self, value: int) -> None:
        self._percent = max(0, min(150, int(value)))
        self._value_label.setText(f"{self._percent}%")
        self._refresh_label()
        self.volume_changed.emit(self._percent)

    def _refresh_label(self) -> None:
        if self._muted or self._percent == 0:
            icon = "🔇"
        elif self._percent <= 33:
            icon = "🔈"
        elif self._percent <= 66:
            icon = "🔉"
        else:
            icon = "🔊"
        self.setText(f"{icon} {self._percent}%")

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        delta_y = event.angleDelta().y()
        if delta_y != 0:
            step = 5 if delta_y > 0 else -5
            self.set_volume_percent(self._percent + step)
            event.accept()
            return
        super().wheelEvent(event)


class TimelinePanel(QtWidgets.QWidget):
    """Stacked dual-lane timeline dock with wrapping transport & dynamic size-to-fit."""

    active_target_changed = QtCore.Signal(str)
    preview_visibility_changed = QtCore.Signal(bool)
    fit_height_requested = QtCore.Signal()
    play_toggled = QtCore.Signal(bool)
    step_requested = QtCore.Signal(int)
    loop_toggled = QtCore.Signal(bool)
    audio_mute_toggled = QtCore.Signal(bool)
    audio_volume_changed = QtCore.Signal(float)
    clear_stale_thumbnails_requested = QtCore.Signal(str)
    timeline_thumbnails_requested = QtCore.Signal(str, list)

    # Preview (Source) lane signals
    preview_playhead_changed = QtCore.Signal(int)
    preview_clip_split_requested = QtCore.Signal(str, int)
    preview_clip_edge_trimmed = QtCore.Signal(str, str, int)
    preview_clip_deleted = QtCore.Signal(str)
    preview_clip_mute_toggled = QtCore.Signal(str)
    preview_reset_requested = QtCore.Signal()
    preview_clear_requested = QtCore.Signal()
    preview_send_to_editor_requested = QtCore.Signal(str, str)
    preview_asset_dropped = QtCore.Signal(str)

    # Editor (Sequence) lane signals
    playhead_changed = QtCore.Signal(int)
    clip_updated = QtCore.Signal(object)
    clips_layout_changed = QtCore.Signal(list)
    clip_edge_trimmed = QtCore.Signal(str, str, int)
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
    clip_segment_dropped_at_frame = QtCore.Signal(dict, int)

    def __init__(
        self,
        theme_tokens: ThemeTokens | None = None,
        audio_enabled: bool = True,
        max_zoom_visible_frames: int = 30,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._active_target: TimelineTarget = "editor"
        self._sequence_fps_by_target: dict[TimelineTarget, float] = {
            "preview": 30.0,
            "editor": 30.0,
        }
        self._playhead_by_target: dict[TimelineTarget, int] = {
            "preview": 0,
            "editor": 0,
        }
        self._fps_display_by_target: dict[TimelineTarget, tuple[str, str]] = {
            "preview": ("30 fps", "Preview timeline rate: 30.00 fps"),
            "editor": ("30 fps", "Editor timeline rate: 30.00 fps"),
        }
        self._preview_clips: list[TimelineClip] = []
        self._preview_asset: MediaAsset | None = None
        self._editor_clips: list[TimelineClip] = []
        self._editor_assets_by_id: dict[str, MediaAsset] = {}
        self._transitions: list[TimelineTransition] = []
        self._selected_transition: TimelineTransition | None = None
        self._last_synced_duration_time = QtCore.QTime(0, 0, 0)

        self._build_ui(
            theme_tokens or ThemeTokens(),
            audio_enabled=audio_enabled,
            max_zoom_visible_frames=max_zoom_visible_frames,
        )
        self.set_active_target("editor")

    @property
    def canvas(self) -> TimelineCanvas:
        """Primary Editor canvas alias."""
        return self.editor_lane.canvas

    @property
    def active_target(self) -> TimelineTarget:
        return self._active_target

    @property
    def transport_container(self) -> QtWidgets.QWidget:
        return self._transport_container

    def _build_ui(
        self,
        theme_tokens: ThemeTokens,
        *,
        audio_enabled: bool,
        max_zoom_visible_frames: int,
    ) -> None:
        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(6, 2, 6, 4)
        root_layout.setSpacing(4)

        # Double-clickable top fit grip right along the Timeline dock's upper boundary.
        self._fit_grip = _TopFitGrip(self)
        self._fit_grip.double_clicked.connect(self.fit_height_requested.emit)
        root_layout.addWidget(self._fit_grip)

        # Row 1: Responsive wrapping Active Target Switcher + Shared Transport Controls
        self._transport_container = QtWidgets.QWidget(self)
        self._transport_layout = FlowLayout(
            self._transport_container, margin=0, h_spacing=5, v_spacing=3
        )

        self._preview_target_btn = QtWidgets.QToolButton()
        self._preview_target_btn.setText("Preview")
        self._preview_target_btn.setCheckable(True)
        self._preview_target_btn.setToolTip(
            "Switch viewport, playback & audio to Preview lane (Alt+1)"
        )
        self._preview_target_btn.clicked.connect(
            lambda _c=False: self._request_target("preview")
        )
        self._transport_layout.addWidget(self._preview_target_btn)

        self._editor_target_btn = QtWidgets.QToolButton()
        self._editor_target_btn.setText("Editor")
        self._editor_target_btn.setCheckable(True)
        self._editor_target_btn.setChecked(True)
        self._editor_target_btn.setToolTip(
            "Switch viewport, playback & audio to Editor lane (Alt+2)"
        )
        self._editor_target_btn.clicked.connect(
            lambda _c=False: self._request_target("editor")
        )
        self._transport_layout.addWidget(self._editor_target_btn)

        self._target_group = QtWidgets.QButtonGroup(self)
        self._target_group.setExclusive(True)
        self._target_group.addButton(self._preview_target_btn)
        self._target_group.addButton(self._editor_target_btn)

        self._toggle_preview_btn = QtWidgets.QToolButton()
        self._toggle_preview_btn.setCheckable(True)
        self._toggle_preview_btn.setChecked(True)
        self._toggle_preview_btn.setText("▾ Preview")
        self._toggle_preview_btn.setToolTip(
            "Collapse or expand the Preview lane (auto-resizes dock height)"
        )
        self._toggle_preview_btn.toggled.connect(self._on_toggle_preview_lane)
        self._transport_layout.addWidget(self._toggle_preview_btn)

        self._fit_height_btn = QtWidgets.QToolButton()
        self._fit_height_btn.setText("⇕ Fit")
        self._fit_height_btn.setToolTip(
            "Resize Timeline dock to fit all lanes (or double-click dock top border)"
        )
        self._fit_height_btn.clicked.connect(
            lambda _c=False: self.fit_height_requested.emit()
        )
        self._transport_layout.addWidget(self._fit_height_btn)

        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.Shape.VLine)
        sep.setFixedSize(2, 18)
        self._transport_layout.addWidget(sep)

        self._play_btn = QtWidgets.QToolButton()
        self._play_btn.setText("▶ Play")
        self._play_btn.setCheckable(True)
        self._play_btn.toggled.connect(self._on_play_toggled)
        self._transport_layout.addWidget(self._play_btn)

        prev_btn = QtWidgets.QToolButton()
        prev_btn.setText("◀ -1")
        prev_btn.clicked.connect(lambda _c=False: self.step_requested.emit(-1))
        self._transport_layout.addWidget(prev_btn)

        next_btn = QtWidgets.QToolButton()
        next_btn.setText("+1 ▶")
        next_btn.clicked.connect(lambda _c=False: self.step_requested.emit(1))
        self._transport_layout.addWidget(next_btn)

        self._loop_btn = QtWidgets.QToolButton()
        self._loop_btn.setText("Loop")
        self._loop_btn.setCheckable(True)
        self._loop_btn.toggled.connect(self.loop_toggled.emit)
        self._transport_layout.addWidget(self._loop_btn)

        self._audio_btn = QtWidgets.QToolButton()
        self._audio_btn.setCheckable(True)
        self._audio_btn.setChecked(not audio_enabled)
        self._audio_btn.setText("Audio Muted" if not audio_enabled else "Audio On")
        self._audio_btn.setToolTip(
            "Mute or unmute live playback audio (does not affect export)"
        )
        self._audio_btn.toggled.connect(self._on_audio_toggled)
        self._transport_layout.addWidget(self._audio_btn)

        self._volume_btn = _VolumeToolButton(initial_percent=100, parent=self)
        self._volume_btn.set_muted_visual(not audio_enabled)
        self._volume_btn.volume_changed.connect(self._on_audio_volume_changed)
        self._transport_layout.addWidget(self._volume_btn)

        self._frame_seek_spin = SeekFrameSpinBox(self)
        self._frame_seek_spin.seek_requested.connect(self._on_transport_seek_requested)
        self._transport_layout.addWidget(self._frame_seek_spin)

        self._timecode_edit = TimecodeSeekEdit(self)
        self._timecode_edit.seek_requested.connect(self._on_transport_seek_requested)
        self._transport_layout.addWidget(self._timecode_edit)

        self._fps_label = QtWidgets.QLabel("30 fps")
        self._fps_label.setProperty("role", "mono")
        self._fps_label.setToolTip("Source clip FPS / measured playback FPS")
        self._transport_layout.addWidget(self._fps_label)

        root_layout.addWidget(self._transport_container)

        # Row 2: Stacked Preview + Editor lanes in a vertical QSplitter
        self._splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        self._splitter.setChildrenCollapsible(False)

        self.preview_lane = TimelineLaneWidget(
            lane_role="preview",
            title="Preview",
            theme_tokens=theme_tokens,
            max_zoom_visible_frames=max_zoom_visible_frames,
            empty_hint=(
                "Click a video or image in Media to preview, test pipeline, "
                "Split/Trim & drag segments down to Editor"
            ),
        )
        self._build_preview_actions()

        self.editor_lane = TimelineLaneWidget(
            lane_role="editor",
            title="Editor",
            theme_tokens=theme_tokens,
            max_zoom_visible_frames=max_zoom_visible_frames,
            empty_hint="Drag clips from Media or cut segments from Preview here",
        )
        self._build_editor_actions()

        self._splitter.addWidget(self.preview_lane)
        self._splitter.addWidget(self.editor_lane)
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 1)
        root_layout.addWidget(self._splitter, stretch=1)

        self._connect_lane_signals()

    def _build_preview_actions(self) -> None:
        actions = self.preview_lane.actions_layout
        self._preview_split_btn = QtWidgets.QPushButton("Split")
        self._preview_split_btn.setToolTip("Split Preview clip at playhead (S)")
        self._preview_split_btn.clicked.connect(self._on_preview_split_clicked)
        actions.addWidget(self._preview_split_btn)

        self._preview_delete_btn = QtWidgets.QPushButton("Delete")
        self._preview_delete_btn.setToolTip("Delete selected Preview segment")
        self._preview_delete_btn.clicked.connect(self._on_preview_delete_clicked)
        actions.addWidget(self._preview_delete_btn)

        self._preview_reset_btn = QtWidgets.QPushButton("Reset")
        self._preview_reset_btn.setToolTip("Restore full uncut source media in Preview")
        self._preview_reset_btn.clicked.connect(
            lambda _c=False: self.preview_reset_requested.emit()
        )
        actions.addWidget(self._preview_reset_btn)

        self._preview_send_btn = QtWidgets.QPushButton("→ Send to Editor")
        self._preview_send_btn.setToolTip(
            "Append selected Preview segment to Editor (or drag clip directly down)"
        )
        self._preview_send_btn.clicked.connect(self._on_preview_send_clicked)
        actions.addWidget(self._preview_send_btn)

        self._preview_clear_btn = QtWidgets.QPushButton("Clear")
        self._preview_clear_btn.setToolTip("Unload Preview lane")
        self._preview_clear_btn.clicked.connect(
            lambda _c=False: self.preview_clear_requested.emit()
        )
        actions.addWidget(self._preview_clear_btn)
        self._sync_preview_controls()

    def _build_editor_actions(self) -> None:
        actions = self.editor_lane.actions_layout
        split_btn = QtWidgets.QPushButton("Split")
        split_btn.setToolTip("Split selected Editor clip at playhead (S)")
        split_btn.clicked.connect(self._on_editor_split_clicked)
        actions.addWidget(split_btn)

        copy_btn = QtWidgets.QPushButton("Copy")
        copy_btn.clicked.connect(self._on_editor_copy_clicked)
        actions.addWidget(copy_btn)

        paste_btn = QtWidgets.QPushButton("Paste")
        paste_btn.clicked.connect(
            lambda _c=False: self.clip_paste_requested.emit(
                self._playhead_by_target["editor"]
            )
        )
        actions.addWidget(paste_btn)

        pack_btn = QtWidgets.QPushButton("Dock")
        pack_btn.setToolTip(
            "Snap all Editor clips flush end-to-end starting at frame 0"
        )
        pack_btn.clicked.connect(lambda _c=False: self.pack_clips_requested.emit())
        actions.addWidget(pack_btn)

        trans_btn = QtWidgets.QToolButton()
        trans_btn.setText("Transition")
        trans_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        trans_menu = QtWidgets.QMenu(trans_btn)
        for label, kind, dur in TRANSITION_MENU_PRESETS:
            trans_menu.addAction(
                label,
                partial(self._on_transition_selected, kind, dur),
            )
        trans_menu.addSeparator()
        trans_menu.addAction("Clear Clip Transitions", self._on_clear_transitions)
        trans_btn.setMenu(trans_menu)
        actions.addWidget(trans_btn)

        self._remove_trans_btn = QtWidgets.QPushButton("Remove Trans.")
        self._remove_trans_btn.clicked.connect(self._on_remove_selected_transition)
        self._remove_trans_btn.hide()
        actions.addWidget(self._remove_trans_btn)

        delete_btn = QtWidgets.QPushButton("Delete")
        delete_btn.clicked.connect(self._on_editor_delete_clicked)
        actions.addWidget(delete_btn)

        self._mute_clip_btn = QtWidgets.QToolButton()
        self._mute_clip_btn.setCheckable(True)
        self._mute_clip_btn.setProperty("role", "danger_toggle")
        self._mute_clip_btn.setText("🔇 Mute Clip")
        self._mute_clip_btn.setEnabled(False)
        self._mute_clip_btn.setToolTip(
            "Select a video clip to mute/unmute its audio (affects playback and export)"
        )
        self._mute_clip_btn.clicked.connect(self._on_editor_mute_clip_clicked)
        actions.addWidget(self._mute_clip_btn)

        self._duration_label = QtWidgets.QLabel("Duration:")
        actions.addWidget(self._duration_label)

        self._duration_spin = QtWidgets.QSpinBox()
        self._duration_spin.setRange(1, 1_000_000)
        self._duration_spin.setSuffix(" f")
        self._duration_spin.setProperty("role", "mono")
        self._duration_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if (dur_le := self._duration_spin.lineEdit()) is not None:
            dur_le.setTextMargins(3, 0, 3, 0)
        self._duration_spin.setEnabled(False)
        self._duration_spin.setToolTip("Duration in frames — edit to resize")
        self._duration_spin.valueChanged.connect(
            lambda _v: self._fit_duration_widgets()
        )
        self._duration_spin.editingFinished.connect(self._on_duration_edited)
        actions.addWidget(self._duration_spin)

        self._duration_time_edit = QtWidgets.QTimeEdit()
        self._duration_time_edit.setDisplayFormat("HH:mm:ss")
        self._duration_time_edit.setTimeRange(
            QtCore.QTime(0, 0, 0), QtCore.QTime(23, 59, 59)
        )
        self._duration_time_edit.setProperty("role", "mono")
        self._duration_time_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if (time_le := self._duration_time_edit.lineEdit()) is not None:
            time_le.setTextMargins(3, 0, 3, 0)
        self._duration_time_edit.setEnabled(False)
        self._duration_time_edit.setToolTip(
            "Duration in HH:MM:SS — edit hours, minutes, or seconds"
        )
        self._duration_time_edit.editingFinished.connect(self._on_duration_time_edited)
        actions.addWidget(self._duration_time_edit)
        self._fit_duration_widgets()

    def _connect_lane_signals(self) -> None:
        # Preview lane
        self.preview_lane.activated.connect(lambda: self._request_target("preview"))
        self.preview_lane.playhead_scrubbed.connect(self._on_preview_scrubbed)
        self.preview_lane.clear_stale_thumbnails_requested.connect(
            self.clear_stale_thumbnails_requested.emit
        )
        self.preview_lane.timeline_thumbnails_requested.connect(
            self.timeline_thumbnails_requested.emit
        )
        p_canvas = self.preview_lane.canvas
        p_canvas.clip_selected.connect(lambda _cid: self._sync_preview_controls())
        p_canvas.clip_split_requested.connect(self.preview_clip_split_requested.emit)
        p_canvas.clip_edge_trimmed.connect(self.preview_clip_edge_trimmed.emit)
        p_canvas.clip_deleted.connect(self.preview_clip_deleted.emit)
        p_canvas.clip_mute_toggled.connect(self.preview_clip_mute_toggled.emit)
        p_canvas.preview_send_to_editor_requested.connect(
            self.preview_send_to_editor_requested.emit
        )
        p_canvas.preview_reset_requested.connect(self.preview_reset_requested.emit)
        p_canvas.asset_dropped_at_frame.connect(
            lambda aid, _f: self.preview_asset_dropped.emit(aid)
        )

        # Editor lane
        self.editor_lane.activated.connect(lambda: self._request_target("editor"))
        self.editor_lane.playhead_scrubbed.connect(self._on_editor_scrubbed)
        self.editor_lane.clear_stale_thumbnails_requested.connect(
            self.clear_stale_thumbnails_requested.emit
        )
        self.editor_lane.timeline_thumbnails_requested.connect(
            self.timeline_thumbnails_requested.emit
        )
        e_canvas = self.editor_lane.canvas
        e_canvas.clip_selected.connect(self._on_editor_clip_selected)
        e_canvas.transition_selected.connect(self._on_transition_object_selected)
        e_canvas.clips_layout_changed.connect(self.clips_layout_changed.emit)
        e_canvas.clip_edge_trimmed.connect(self.clip_edge_trimmed.emit)
        e_canvas.clip_split_requested.connect(self.clip_split_requested.emit)
        e_canvas.clip_copy_requested.connect(self.clip_copy_requested.emit)
        e_canvas.clip_duplicate_requested.connect(self.clip_duplicate_requested.emit)
        e_canvas.clip_paste_requested.connect(self.clip_paste_requested.emit)
        e_canvas.clip_mute_toggled.connect(self.clip_mute_toggled.emit)
        e_canvas.clip_reveal_requested.connect(self.clip_reveal_requested.emit)
        e_canvas.clip_deleted.connect(self.clip_deleted.emit)
        e_canvas.transition_requested.connect(self.transition_requested.emit)
        e_canvas.transition_updated.connect(self.transition_updated.emit)
        e_canvas.transition_deleted.connect(self.transition_deleted.emit)
        e_canvas.transitions_clear_requested.connect(
            self.transitions_clear_requested.emit
        )
        e_canvas.asset_dropped_at_frame.connect(self.asset_dropped_at_frame.emit)
        e_canvas.clip_segment_dropped_at_frame.connect(
            self.clip_segment_dropped_at_frame.emit
        )

    # --- Public API & Dynamic Size-to-Fit -------------------------------------

    def ideal_content_height(self, available_width: int | None = None) -> int:
        """Compute exact height needed to display transport bar and visible lane(s)."""
        ref_w = available_width if available_width is not None else self.width()
        inner_w = max(260, (ref_w if ref_w > 120 else 1100) - 12)
        grip_h = self._fit_grip.height()
        transport_h = self._transport_layout.heightForWidth(inner_w)
        editor_h = self.editor_lane.ideal_height(inner_w)
        if self.is_preview_expanded():
            preview_h = self.preview_lane.ideal_height(inner_w)
            lanes_h = preview_h + self._splitter.handleWidth() + editor_h
        else:
            lanes_h = editor_h
        # Margins (2+4) + 2 spacings (4+4) + 4px breathing room.
        return grip_h + transport_h + lanes_h + 18

    def reset_splitter_sizes(self) -> None:
        """Balance vertical splitter evenly according to each lane's ideal height."""
        if self.is_preview_expanded():
            ref_w = max(260, self.width() - 12)
            self._splitter.setSizes(
                [
                    self.preview_lane.ideal_height(ref_w),
                    self.editor_lane.ideal_height(ref_w),
                ]
            )

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(600, self.ideal_content_height())

    def apply_theme_tokens(self, theme_tokens: ThemeTokens) -> None:
        self.preview_lane.apply_theme_tokens(theme_tokens)
        self.editor_lane.apply_theme_tokens(theme_tokens)
        self._frame_seek_spin.fit_to_range()
        self._timecode_edit.fit_to_font()
        self._fit_duration_widgets()

    def set_max_zoom_visible_frames(self, visible_frames: int) -> None:
        self.preview_lane.set_max_zoom_visible_frames(visible_frames)
        self.editor_lane.set_max_zoom_visible_frames(visible_frames)

    def reset_zoom_to_fit(self) -> None:
        self.editor_lane.reset_zoom_to_fit()
        if self._preview_clips:
            self.preview_lane.reset_zoom_to_fit()

    def set_preview_expanded(self, expanded: bool) -> None:
        is_expanded = bool(expanded)
        was_expanded = self.is_preview_expanded()
        self.preview_lane.setVisible(is_expanded)
        self._toggle_preview_btn.blockSignals(True)
        self._toggle_preview_btn.setChecked(is_expanded)
        self._toggle_preview_btn.setText("▾ Preview" if is_expanded else "▸ Preview")
        self._toggle_preview_btn.blockSignals(False)
        if was_expanded != is_expanded:
            self.preview_visibility_changed.emit(is_expanded)

    def is_preview_expanded(self) -> bool:
        return not self.preview_lane.isHidden()

    def export_splitter_sizes(self) -> list[int]:
        """Return current vertical splitter sizes for layout persistence."""
        return [int(v) for v in self._splitter.sizes() if int(v) > 0]

    def restore_splitter_sizes(self, sizes: Sequence[int]) -> None:
        """Restore vertical splitter sizes when both lanes are expanded."""
        if (
            self.is_preview_expanded()
            and len(sizes) == 2
            and all(int(s) > 0 for s in sizes)
        ):
            self._splitter.setSizes([int(sizes[0]), int(sizes[1])])

    def set_active_target(self, target: TimelineTarget) -> None:
        self._active_target = target
        self._preview_target_btn.blockSignals(True)
        self._editor_target_btn.blockSignals(True)
        self._preview_target_btn.setChecked(target == "preview")
        self._editor_target_btn.setChecked(target == "editor")
        self._preview_target_btn.blockSignals(False)
        self._editor_target_btn.blockSignals(False)
        self.preview_lane.set_active(target == "preview")
        self.editor_lane.set_active(target == "editor")
        self._refresh_transport_readouts(force=True)

    def set_playing_state(self, is_playing: bool) -> None:
        self._play_btn.blockSignals(True)
        self._play_btn.setChecked(is_playing)
        self._play_btn.setText("⏸ Pause" if is_playing else "▶ Play")
        self._play_btn.blockSignals(False)

    def set_playhead_frame(self, target: str, frame_index: int) -> None:
        lane_target: TimelineTarget = "preview" if target == "preview" else "editor"
        clamped = max(0, int(frame_index))
        self._playhead_by_target[lane_target] = clamped
        if lane_target == "preview":
            self.preview_lane.set_playhead_frame(clamped)
        else:
            self.editor_lane.set_playhead_frame(clamped)
        if lane_target == self._active_target:
            self._refresh_transport_readouts()

    def set_fps_metrics(
        self, target: str, source_fps: float, measured_fps: float | None = None
    ) -> None:
        lane_target: TimelineTarget = "preview" if target == "preview" else "editor"
        safe_src = max(1.0, float(source_fps))
        seq_fps = self._sequence_fps_by_target.get(lane_target, 30.0)
        if measured_fps is not None and measured_fps > 0.0:
            text = f"{round(safe_src)}/{round(measured_fps)} fps"
            tip = f"Clip: {safe_src:.2f} fps | Playing: {measured_fps:.1f} fps"
        else:
            src_text = f"{safe_src:.2f}".rstrip("0").rstrip(".")
            text = f"{src_text} fps"
            if abs(safe_src - seq_fps) > 0.05:
                tip = f"Clip: {safe_src:.2f} fps | Sequence: {seq_fps:.2f} fps"
            else:
                tip = f"Timeline rate: {safe_src:.2f} fps"
        self._fps_display_by_target[lane_target] = (text, tip)
        if lane_target == self._active_target:
            self._fps_label.setText(text)
            self._fps_label.setToolTip(tip)

    def set_preview_data(
        self,
        asset: MediaAsset | None,
        clips: Sequence[TimelineClip],
        frames_per_second: float,
        *,
        reset_zoom: bool = False,
    ) -> None:
        self._preview_asset = asset
        self._preview_clips = list(clips)
        safe_fps = max(1.0, float(frames_per_second))
        self._sequence_fps_by_target["preview"] = safe_fps
        assets = [asset] if asset is not None else []
        self.preview_lane.set_lane_data(
            clips=self._preview_clips,
            assets=assets,
            frames_per_second=safe_fps,
            reset_zoom=reset_zoom,
        )
        if asset is None:
            self.preview_lane.set_summary("Empty")
        else:
            fps_txt = f"{safe_fps:.2f}".rstrip("0").rstrip(".")
            self.preview_lane.set_summary(
                f"{Path(asset.file_path).name} · {asset.width}x{asset.height} · "
                f"{fps_txt} fps · {len(self._preview_clips)} seg"
            )
        if not self._play_btn.isChecked():
            self.set_fps_metrics("preview", safe_fps, None)
        self._sync_preview_controls()
        if self._active_target == "preview":
            self._refresh_transport_readouts()

    def set_timeline_data(
        self,
        clips: Sequence[TimelineClip],
        assets: Sequence[MediaAsset],
        frames_per_second: float,
        transitions: Sequence[TimelineTransition] = (),
    ) -> None:
        sequence_fps = max(1.0, float(frames_per_second))
        self._editor_clips = list(clips)
        self._editor_assets_by_id = {asset.id: asset for asset in assets}
        self._transitions = list(transitions)
        self._sequence_fps_by_target["editor"] = sequence_fps
        if self._selected_transition is not None:
            self._selected_transition = next(
                (t for t in self._transitions if t.id == self._selected_transition.id),
                None,
            )
        self.editor_lane.set_lane_data(
            clips=self._editor_clips,
            assets=assets,
            frames_per_second=sequence_fps,
            transitions=self._transitions,
        )
        if self._editor_clips:
            real_sec = compute_timeline_duration_seconds(
                self._editor_clips, self._editor_assets_by_id, sequence_fps
            )
            dur_hms = format_duration_hms(real_sec)
            fps_summary = collect_timeline_video_fps_summary(
                self._editor_clips, self._editor_assets_by_id
            )
            if fps_summary is not None and (fps_summary[1] - fps_summary[0]) > 0.05:
                min_txt = f"{fps_summary[0]:.2f}".rstrip("0").rstrip(".")
                max_txt = f"{fps_summary[1]:.2f}".rstrip("0").rstrip(".")
                out_txt = f"{sequence_fps:.2f}".rstrip("0").rstrip(".")
                self.editor_lane.set_summary(
                    f"{len(self._editor_clips)} clip(s) · {dur_hms} · "
                    f"Mixed {min_txt}-{max_txt} fps (Out: {out_txt} fps)"
                )
                self.editor_lane.set_warning_badge(
                    f"⚠ Mixed FPS ({min_txt}-{max_txt})",
                    "This sequence mixes multiple video frame rates. Exporting as "
                    "Variable FPS (VFR) preserves native clip rates, but can cause "
                    "stutter, seeking glitches, or A/V desync in some players and "
                    "editors. Constant Frame Rate (CFR) in Export settings is "
                    "recommended.",
                )
            else:
                fps_txt = f"{sequence_fps:.2f}".rstrip("0").rstrip(".")
                self.editor_lane.set_summary(
                    f"{len(self._editor_clips)} clip(s) · {dur_hms} · {fps_txt} fps"
                )
                self.editor_lane.set_warning_badge("")
        else:
            self.editor_lane.set_summary("Empty")
            self.editor_lane.set_warning_badge("")
        if not self._play_btn.isChecked():
            selected_clip = self.editor_lane.selected_clip()
            if selected_clip is not None:
                display_fps = resolve_clip_fps(
                    selected_clip, self._editor_assets_by_id, sequence_fps
                )
            else:
                display_fps = resolve_effective_fps(
                    self._editor_clips,
                    self._editor_assets_by_id,
                    self._playhead_by_target["editor"],
                    sequence_fps,
                )
            self.set_fps_metrics("editor", display_fps, None)
        self._sync_editor_selection_controls()
        if self._active_target == "editor":
            self._refresh_transport_readouts()

    def store_thumbnail(
        self, asset_id: str, frame_index: int, jpeg_bytes: bytes
    ) -> None:
        self.preview_lane.store_thumbnail(asset_id, frame_index, jpeg_bytes)
        self.editor_lane.store_thumbnail(asset_id, frame_index, jpeg_bytes)

    # --- Internal Handlers ----------------------------------------------------

    def _request_target(self, target: TimelineTarget) -> None:
        if target != self._active_target:
            self.active_target_changed.emit(target)

    def _on_toggle_preview_lane(self, expanded: bool) -> None:
        self.preview_lane.setVisible(expanded)
        self._toggle_preview_btn.setText("▾ Preview" if expanded else "▸ Preview")
        self.preview_visibility_changed.emit(expanded)

    def _refresh_transport_readouts(self, *, force: bool = False) -> None:
        target = self._active_target
        frame = self._playhead_by_target.get(target, 0)
        fps = self._sequence_fps_by_target.get(target, 30.0)
        clips = self._preview_clips if target == "preview" else self._editor_clips
        has_clips = bool(clips)
        max_frame = max(0, total_timeline_frames(clips) - 1) if has_clips else 0
        self._frame_seek_spin.sync_state(
            frame, max_frame, enabled=has_clips, force=force
        )
        self._timecode_edit.sync_state(
            frame, fps, max_frame, enabled=has_clips, force=force
        )
        fps_text, fps_tip = self._fps_display_by_target.get(
            target, ("30 fps", "Timeline rate: 30.00 fps")
        )
        self._fps_label.setText(fps_text)
        self._fps_label.setToolTip(fps_tip)

    def _on_transport_seek_requested(self, frame_index: int) -> None:
        clips = (
            self._preview_clips
            if self._active_target == "preview"
            else self._editor_clips
        )
        if not clips:
            return
        max_frame = max(0, total_timeline_frames(clips) - 1)
        clamped = max(0, min(max_frame, int(frame_index)))
        if self._active_target == "preview":
            self._on_preview_scrubbed(clamped)
        else:
            self._on_editor_scrubbed(clamped)

    def _on_play_toggled(self, playing: bool) -> None:
        self._play_btn.setText("⏸ Pause" if playing else "▶ Play")
        self.play_toggled.emit(playing)

    def _on_audio_toggled(self, muted: bool) -> None:
        self._audio_btn.setText("Audio Muted" if muted else "Audio On")
        self._volume_btn.set_muted_visual(muted)
        self.audio_mute_toggled.emit(muted)

    def _on_audio_volume_changed(self, percent: int) -> None:
        if percent > 0 and self._audio_btn.isChecked():
            self._audio_btn.setChecked(False)
        self.audio_volume_changed.emit(percent / 100.0)

    def _on_preview_scrubbed(self, frame_index: int) -> None:
        self._playhead_by_target["preview"] = frame_index
        if self._active_target == "preview":
            self._refresh_transport_readouts()
        self.preview_playhead_changed.emit(frame_index)

    def _on_editor_scrubbed(self, frame_index: int) -> None:
        self._playhead_by_target["editor"] = frame_index
        if not self._play_btn.isChecked():
            playhead_fps = resolve_effective_fps(
                self._editor_clips,
                self._editor_assets_by_id,
                frame_index,
                self._sequence_fps_by_target["editor"],
            )
            self.set_fps_metrics("editor", playhead_fps, None)
        if self._active_target == "editor":
            self._refresh_transport_readouts()
        self.playhead_changed.emit(frame_index)

    def _active_preview_clip(self) -> TimelineClip | None:
        selected = self.preview_lane.selected_clip()
        if selected is not None:
            return selected
        return resolve_clip_at_frame(
            self._preview_clips, self._playhead_by_target["preview"]
        )

    def _active_duration_fps(self) -> float:
        editor_fps = self._sequence_fps_by_target["editor"]
        if self._selected_transition is None:
            clip = self.editor_lane.selected_clip()
            if clip is not None:
                return resolve_clip_fps(clip, self._editor_assets_by_id, editor_fps)
        return editor_fps

    def _fit_duration_widgets(self) -> None:
        fit_spinbox_to_text(
            self._duration_spin,
            f"{self._duration_spin.value()} f",
            min_sample="00000 f",
        )
        fit_spinbox_to_text(
            self._duration_time_edit,
            "00:00:00",
            min_sample="00:00:00",
        )

    def _sync_preview_controls(self) -> None:
        has_asset = self._preview_asset is not None
        has_clips = bool(self._preview_clips)
        self._preview_split_btn.setEnabled(has_clips)
        self._preview_delete_btn.setEnabled(has_clips)
        self._preview_send_btn.setEnabled(has_clips)
        self._preview_reset_btn.setEnabled(has_asset)
        self._preview_clear_btn.setEnabled(has_asset)

    def _set_duration_controls_values(
        self, duration_frames: int, duration_fps: float
    ) -> None:
        dur_sec = frames_to_seconds(duration_frames, duration_fps)
        clamped_secs = min(86399, max(0, int(round(dur_sec))))
        qtime = QtCore.QTime(0, 0, 0).addSecs(clamped_secs)
        self._last_synced_duration_time = qtime

        self._duration_spin.blockSignals(True)
        self._duration_spin.setValue(max(1, int(duration_frames)))
        self._duration_spin.blockSignals(False)

        self._duration_time_edit.blockSignals(True)
        self._duration_time_edit.setTime(qtime)
        self._duration_time_edit.blockSignals(False)
        self._duration_time_edit.setToolTip(
            f"Duration: {format_duration_hms(dur_sec)} "
            f"({dur_sec:.2f}s @ {duration_fps:.2f} fps) — edit to resize"
        )
        self._fit_duration_widgets()

    def _sync_editor_selection_controls(self) -> None:
        dur_fps = self._active_duration_fps()
        if self._selected_transition is not None:
            trans = self._selected_transition
            self._remove_trans_btn.show()
            self._sync_mute_clip_button(None)
            self._duration_label.setText(f"Trans ({trans.kind}):")
            self._duration_spin.setEnabled(True)
            self._duration_time_edit.setEnabled(True)
            self._set_duration_controls_values(trans.duration_frames, dur_fps)
            return

        self._remove_trans_btn.hide()
        self._duration_label.setText("Duration:")
        clip = self.editor_lane.selected_clip()
        self._sync_mute_clip_button(clip)
        has_clip = clip is not None
        self._duration_spin.setEnabled(has_clip)
        self._duration_time_edit.setEnabled(has_clip)
        if clip is None:
            self._last_synced_duration_time = QtCore.QTime(0, 0, 0)
            self._duration_time_edit.blockSignals(True)
            self._duration_time_edit.setTime(self._last_synced_duration_time)
            self._duration_time_edit.blockSignals(False)
            self._duration_time_edit.setToolTip(
                "Duration in HH:MM:SS — select a clip to edit"
            )
            self._fit_duration_widgets()
            return
        self._set_duration_controls_values(clip.duration_frames, dur_fps)

    def _sync_mute_clip_button(self, clip: TimelineClip | None) -> None:
        self._mute_clip_btn.blockSignals(True)
        if clip is None:
            self._mute_clip_btn.setEnabled(False)
            self._mute_clip_btn.setChecked(False)
            self._mute_clip_btn.setText("🔇 Mute Clip")
            self._mute_clip_btn.setToolTip(
                "Select a video clip to mute/unmute its audio (affects playback and export)"
            )
        else:
            asset = self._editor_assets_by_id.get(clip.asset_id)
            is_image = asset is not None and asset.kind == "image"
            self._mute_clip_btn.setEnabled(not is_image)
            self._mute_clip_btn.setChecked(bool(clip.muted) and not is_image)
            if is_image:
                self._mute_clip_btn.setText("🔇 Mute Clip")
                self._mute_clip_btn.setToolTip("Still images have no audio track")
            elif clip.muted:
                self._mute_clip_btn.setText("🔇 Muted")
                self._mute_clip_btn.setToolTip(
                    "Selected clip audio is muted (excluded from both playback and export) — click to unmute"
                )
            else:
                self._mute_clip_btn.setText("🔇 Mute Clip")
                self._mute_clip_btn.setToolTip(
                    "Mute selected clip audio (excludes clip audio from both playback and export)"
                )
        self._mute_clip_btn.blockSignals(False)

    def _on_preview_split_clicked(self) -> None:
        playhead = self._playhead_by_target["preview"]
        clip = resolve_clip_at_frame(self._preview_clips, playhead)
        if clip is not None:
            self.preview_clip_split_requested.emit(clip.id, playhead)

    def _on_preview_delete_clicked(self) -> None:
        clip = self._active_preview_clip()
        if clip is not None:
            self.preview_clip_deleted.emit(clip.id)

    def _on_preview_send_clicked(self) -> None:
        clip = self._active_preview_clip()
        if clip is not None:
            self.preview_send_to_editor_requested.emit(clip.id, "end")

    def _on_editor_clip_selected(self, _clip_id: str) -> None:
        self._selected_transition = None
        self._sync_editor_selection_controls()
        if not self._play_btn.isChecked():
            seq_fps = self._sequence_fps_by_target["editor"]
            clip = self.editor_lane.selected_clip()
            clip_fps = (
                resolve_clip_fps(clip, self._editor_assets_by_id, seq_fps)
                if clip is not None
                else resolve_effective_fps(
                    self._editor_clips,
                    self._editor_assets_by_id,
                    self._playhead_by_target["editor"],
                    seq_fps,
                )
            )
            self.set_fps_metrics("editor", clip_fps, None)

    def _on_transition_object_selected(self, transition: object) -> None:
        self._selected_transition = (
            transition if isinstance(transition, TimelineTransition) else None
        )
        self._sync_editor_selection_controls()

    def _on_duration_edited(self) -> None:
        if self._selected_transition is not None:
            new_duration = max(2, int(self._duration_spin.value()))
            if new_duration != self._selected_transition.duration_frames:
                self.transition_updated.emit(
                    self._selected_transition.model_copy(
                        update={"duration_frames": new_duration}
                    )
                )
            return
        clip = self.editor_lane.selected_clip()
        new_duration = max(1, int(self._duration_spin.value()))
        if clip is not None and new_duration != clip.duration_frames:
            self.clip_updated.emit(
                clip.model_copy(update={"duration_frames": new_duration})
            )

    def _on_duration_time_edited(self) -> None:
        edited_time = self._duration_time_edit.time()
        # Avoid truncating sub-second frames when the user focuses & blurs without editing.
        if edited_time == self._last_synced_duration_time:
            return
        total_seconds = (
            (edited_time.hour() * 3600)
            + (edited_time.minute() * 60)
            + edited_time.second()
        )
        dur_fps = self._active_duration_fps()
        if self._selected_transition is not None:
            new_frames = max(2, seconds_to_frames(float(total_seconds), dur_fps))
            if new_frames != self._selected_transition.duration_frames:
                self.transition_updated.emit(
                    self._selected_transition.model_copy(
                        update={"duration_frames": new_frames}
                    )
                )
            else:
                self._sync_editor_selection_controls()
            return

        clip = self.editor_lane.selected_clip()
        if clip is not None:
            new_frames = max(1, seconds_to_frames(float(total_seconds), dur_fps))
            if new_frames != clip.duration_frames:
                self.clip_updated.emit(
                    clip.model_copy(update={"duration_frames": new_frames})
                )
            else:
                self._sync_editor_selection_controls()

    def _on_remove_selected_transition(self) -> None:
        if self._selected_transition is not None:
            self.transition_deleted.emit(self._selected_transition.id)

    def _on_editor_split_clicked(self) -> None:
        playhead = self._playhead_by_target["editor"]
        clip = resolve_clip_at_frame(self._editor_clips, playhead)
        if clip is not None:
            self.clip_split_requested.emit(clip.id, playhead)

    def _on_editor_copy_clicked(self) -> None:
        clip = self.editor_lane.selected_clip()
        if clip is not None:
            self.clip_copy_requested.emit(clip.id)

    def _on_editor_delete_clicked(self) -> None:
        if self._selected_transition is not None:
            self.transition_deleted.emit(self._selected_transition.id)
            return
        clip = self.editor_lane.selected_clip()
        if clip is not None:
            self.clip_deleted.emit(clip.id)

    def _on_editor_mute_clip_clicked(self) -> None:
        clip = self.editor_lane.selected_clip()
        if clip is not None:
            self.clip_mute_toggled.emit(clip.id)

    def _on_transition_selected(self, kind: str, duration_frames: int) -> None:
        clip = self.editor_lane.selected_clip()
        if clip is not None:
            self.transition_requested.emit(clip.id, kind, duration_frames)

    def _on_clear_transitions(self) -> None:
        clip = self.editor_lane.selected_clip()
        if clip is not None:
            self.transitions_clear_requested.emit(clip.id)
