"""Playback preroll metronome, NVDEC/OpenCV pool, picture-led live audio, webcam, and export."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6 import QtCore

from app.core.models import (
    AppSettings,
    DetectedFaceRecord,
    ExportProfile,
    KeyframeRecord,
    MediaAsset,
    PersonRecord,
    PipelineStageConfig,
    ProjectSettings,
    TimelineClip,
    TimelineTarget,
    TimelineTransition,
)
from app.core.timecode import frames_to_seconds
from app.engine.backends import BackendRuntime
from app.engine.module_registry import ModuleRegistry
from app.engine.pipeline import PipelineExecutor
from app.media.compositor import TimelineCompositor
from app.media.exporter import JobQueueRunner, VideoExporter
from app.media.frame_source import MediaSourcePool, WebcamSource
from app.media.playback import PlaybackClock
from app.media.playback_buffer import PlaybackBufferWorker, PlaybackStateSnapshot
from app.media.thumbnails import ThumbnailWorker, TimelineThumbnailRequest
from app.media.timeline_ops import (
    resolve_clip_at_frame,
    resolve_effective_fps,
    total_timeline_frames,
)
from app.storage.app_repo import AppRepository
from app.storage.project_repo import ProjectRepository
from app.ui.widgets.audio_output import TimelineAudioPlayer

_LATE_FRAME_RETRY_MS = 4
_MAX_PREROLL_WAIT_SEC = 0.30
_FPS_WINDOW_SEC = 0.50


@dataclass(frozen=True)
class ProjectSnapshot:
    """Immutable in-memory snapshot eliminating SQLite reads during scrubbing & playback."""

    settings: ProjectSettings
    clips: tuple[TimelineClip, ...]
    transitions: tuple[TimelineTransition, ...]
    assets_by_id: Mapping[str, MediaAsset]
    stages: tuple[PipelineStageConfig, ...]
    persons: tuple[PersonRecord, ...]
    keyframes: tuple[KeyframeRecord, ...]
    detected_faces: tuple[DetectedFaceRecord, ...] = ()


class _MediaSignalBridge(QtCore.QObject):
    """Marshals background thumbnail, export, and job-queue callbacks onto the Qt thread."""

    thumbnail_ready = QtCore.Signal(str, int, int, bytes)
    export_progress = QtCore.Signal(int, int, float)
    export_frame_preview = QtCore.Signal(object, object, int, int, int)
    export_finished = QtCore.Signal(bool, str)
    jobs_updated = QtCore.Signal()


class PlaybackController(QtCore.QObject):
    """Owns decoding pool, preroll playback buffer, PreciseTimer metronome, audio, and export."""

    timeline_frame_requested = QtCore.Signal(object, int, int)
    direct_frame_requested = QtCore.Signal(object, int)
    playback_frame_ready = QtCore.Signal(object, object, int, int, float, int)
    active_target_changed = QtCore.Signal(str)
    fps_metrics_updated = QtCore.Signal(str, float, object)
    playhead_updated = QtCore.Signal(str, int)
    playing_state_changed = QtCore.Signal(bool)
    thumbnail_ready = QtCore.Signal(str, int, int, bytes)
    export_progress = QtCore.Signal(int, int, float)
    export_frame_preview = QtCore.Signal(object, object, int, int, int)
    export_finished = QtCore.Signal(bool, str)
    jobs_updated = QtCore.Signal()
    status_message = QtCore.Signal(str)

    def __init__(
        self,
        app_repo: AppRepository,
        app_settings: AppSettings,
        registry: ModuleRegistry,
        runtime: BackendRuntime,
        executor: PipelineExecutor | None = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._registry = registry
        self._runtime = runtime
        self._executor = executor or PipelineExecutor(
            registry=registry, runtime=runtime
        )

        self.source_pool = MediaSourcePool(
            max_open_videos=app_settings.max_open_video_handles,
            decoder_backend=app_settings.video_decoder_backend,
            gpu_id=app_settings.gpu_id,
            opencv_threads=app_settings.opencv_decode_threads,
        )
        self.compositor = TimelineCompositor(self.source_pool)
        self.clock = PlaybackClock()
        self.audio_player = TimelineAudioPlayer(self)
        self.audio_player.set_muted(not app_settings.audio_enabled_by_default)

        self._webcam: WebcamSource | None = None
        self._export_cancel_event = threading.Event()
        self._export_thread: threading.Thread | None = None
        self._active_project_repo: ProjectRepository | None = None
        self._active_target: TimelineTarget = "editor"
        self._editor_snapshot: ProjectSnapshot | None = None
        self._preview_snapshot: ProjectSnapshot | None = None
        self._playheads: dict[TimelineTarget, int] = {"preview": 0, "editor": 0}
        self._render_generation: int = 0
        self._buffer_generation: int = 0
        self._snapshot_lock = threading.RLock()

        # Sequential lookahead playback buffer + PreciseTimer metronome state.
        self._playback_buffer: PlaybackBufferWorker | None = None
        self._preroll_target_frames = 4
        self._preroll_started_at = 0.0
        self._next_display_deadline = 0.0
        self._frame_was_late = False
        self._fps_window_start = 0.0
        self._fps_window_frames = 0
        self._display_fps_ema = 0.0

        self._bridge = _MediaSignalBridge(self)
        self._bridge.thumbnail_ready.connect(self.thumbnail_ready.emit)
        self._bridge.export_progress.connect(self.export_progress.emit)
        self._bridge.export_frame_preview.connect(self.export_frame_preview.emit)
        self._bridge.export_finished.connect(self.export_finished.emit)
        self._bridge.jobs_updated.connect(self.jobs_updated.emit)

        self.thumbnail_worker = ThumbnailWorker(
            source_pool=None,
            on_thumbnail_ready=self._bridge.thumbnail_ready.emit,
            jpeg_quality=app_settings.thumbnail_jpeg_quality,
            max_queue_size=app_settings.thumbnail_max_queue,
        )
        self.job_runner = JobQueueRunner(
            app_repo=app_repo,
            registry=registry,
            runtime=runtime,
            on_job_updated=self._bridge.jobs_updated.emit,
            executor=self._executor,
        )

        self._preroll_timer = QtCore.QTimer(self)
        self._preroll_timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self._preroll_timer.setInterval(10)
        self._preroll_timer.timeout.connect(self._on_preroll_tick)

        self._metronome_timer = QtCore.QTimer(self)
        self._metronome_timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self._metronome_timer.setSingleShot(True)
        self._metronome_timer.timeout.connect(self._on_metronome_tick)

        self._webcam_timer = QtCore.QTimer(self)
        self._webcam_timer.setInterval(33)
        self._webcam_timer.timeout.connect(self._on_webcam_tick)

    def apply_app_settings(self, app_settings: AppSettings) -> None:
        """Apply updated decoder, thread, thumbnail, and audio settings live."""
        self.source_pool.configure(
            max_open_videos=app_settings.max_open_video_handles,
            decoder_backend=app_settings.video_decoder_backend,
            gpu_id=app_settings.gpu_id,
            opencv_threads=app_settings.opencv_decode_threads,
        )
        self.thumbnail_worker.configure(
            jpeg_quality=app_settings.thumbnail_jpeg_quality,
            max_queue_size=app_settings.thumbnail_max_queue,
        )

    @property
    def active_target(self) -> TimelineTarget:
        """Return whichever timeline (``'preview'`` or ``'editor'``) drives playback."""
        return self._active_target

    @property
    def render_generation(self) -> int:
        """Monotonic token incremented on target switch / playback start to drop stale frames."""
        return self._render_generation

    def playhead_for(self, target: TimelineTarget) -> int:
        """Return the last known playhead frame for ``target``."""
        if target == self._active_target:
            return self.clock.current_frame
        return self._playheads.get(target, 0)

    def bump_render_generation(self) -> int:
        """Advance and return the render generation token to invalidate in-flight frames."""
        self._render_generation += 1
        return self._render_generation

    def _active_snapshot_locked(self) -> ProjectSnapshot | None:
        return (
            self._preview_snapshot
            if self._active_target == "preview"
            else self._editor_snapshot
        )

    @staticmethod
    def _effective_fps_for_snapshot(
        snapshot: ProjectSnapshot | None, frame_index: int
    ) -> float:
        if snapshot is None:
            return 30.0
        return resolve_effective_fps(
            snapshot.clips,
            snapshot.assets_by_id,
            frame_index,
            snapshot.settings.frames_per_second,
        )

    def bind_project(
        self, project_repo: ProjectRepository, snapshot: ProjectSnapshot
    ) -> None:
        """Bind a newly opened ``.viso`` repository and reset to the Editor timeline."""
        self.stop_playback()
        self.stop_webcam()
        self.thumbnail_worker.clear_pending()
        self._active_project_repo = project_repo
        with self._snapshot_lock:
            self._editor_snapshot = snapshot
            self._preview_snapshot = None
            self._active_target = "editor"
        self._playheads = {"preview": 0, "editor": 0}
        self.bump_render_generation()
        eff_fps = self._effective_fps_for_snapshot(snapshot, 0)
        self.clock.configure(
            snapshot.settings.frames_per_second,
            total_timeline_frames(snapshot.clips),
        )
        self.clock.seek(0)
        self.active_target_changed.emit("editor")
        self.playhead_updated.emit("editor", 0)
        self.fps_metrics_updated.emit("editor", eff_fps, None)

    def update_editor_snapshot(self, snapshot: ProjectSnapshot) -> None:
        """Replace cached Editor snapshot after a DB mutation (zero DB queries on scrub)."""
        total_frames = total_timeline_frames(snapshot.clips)
        with self._snapshot_lock:
            self._editor_snapshot = snapshot
            is_editor_active = self._active_target == "editor"
        self._playheads["editor"] = max(
            0, min(max(0, total_frames - 1), self._playheads["editor"])
        )
        eff_fps = self._effective_fps_for_snapshot(snapshot, self._playheads["editor"])
        if is_editor_active:
            self.clock.configure(snapshot.settings.frames_per_second, total_frames)
            self._playheads["editor"] = self.clock.current_frame
        if not self.clock.is_playing:
            self.fps_metrics_updated.emit("editor", eff_fps, None)

    def update_preview_snapshot(self, snapshot: ProjectSnapshot | None) -> None:
        """Replace cached ephemeral Preview snapshot after a preview mutation."""
        with self._snapshot_lock:
            self._preview_snapshot = snapshot
            is_preview_active = self._active_target == "preview"
        if snapshot is None:
            self._playheads["preview"] = 0
            if is_preview_active:
                self.stop_playback()
                self.clock.configure(30.0, 1)
                self.clock.seek(0)
                self.playhead_updated.emit("preview", 0)
                self.fps_metrics_updated.emit("preview", 30.0, None)
            return

        total_frames = total_timeline_frames(snapshot.clips)
        self._playheads["preview"] = max(
            0, min(max(0, total_frames - 1), self._playheads["preview"])
        )
        eff_fps = self._effective_fps_for_snapshot(snapshot, self._playheads["preview"])
        if is_preview_active:
            self.clock.configure(snapshot.settings.frames_per_second, total_frames)
            self._playheads["preview"] = self.clock.current_frame
        if not self.clock.is_playing:
            self.fps_metrics_updated.emit("preview", eff_fps, None)

    def update_pipeline_stages(self, stages: Sequence[PipelineStageConfig]) -> None:
        """Update cached pipeline stages in memory and flush stale playback frames live."""
        stages_tuple = tuple(stages)
        with self._snapshot_lock:
            if self._editor_snapshot is not None:
                self._editor_snapshot = replace(
                    self._editor_snapshot, stages=stages_tuple
                )
            if self._preview_snapshot is not None:
                self._preview_snapshot = replace(
                    self._preview_snapshot, stages=stages_tuple
                )
        if self.clock.is_playing and self._playback_buffer is not None:
            self._playback_buffer.invalidate_from(self.clock.current_frame)

    def reset_target_playhead(
        self, target: TimelineTarget, frame_index: int = 0
    ) -> None:
        """Set the stored playhead for ``target`` (syncing clock immediately if active)."""
        clamped_req = max(0, int(frame_index))
        self._playheads[target] = clamped_req
        if target == self._active_target:
            clamped = self.clock.seek(clamped_req)
            self._playheads[target] = clamped
            self.playhead_updated.emit(target, clamped)

    def set_active_target(
        self,
        target: TimelineTarget,
        *,
        request_frame: bool = True,
        force_emit: bool = False,
    ) -> None:
        """Switch Viewport, playback, and audio cleanly between Preview and Editor."""
        if target == self._active_target and not force_emit:
            if request_frame and not self.clock.is_playing:
                self.request_timeline_frame(self.clock.current_frame)
            return

        if target != self._active_target:
            self._playheads[self._active_target] = self.clock.current_frame

        self.stop_playback()
        self.stop_webcam()
        with self._snapshot_lock:
            self._active_target = target
            snap = self._active_snapshot_locked()
        self.bump_render_generation()

        if snap is not None:
            total_frames = total_timeline_frames(snap.clips)
            restored = max(
                0, min(max(0, total_frames - 1), self._playheads.get(target, 0))
            )
            fps = self._effective_fps_for_snapshot(snap, restored)
            self.clock.configure(snap.settings.frames_per_second, total_frames)
            restored = self.clock.seek(restored)
            self._playheads[target] = restored
        else:
            fps = 30.0
            self.clock.configure(fps, 1)
            restored = self.clock.seek(0)
            self._playheads[target] = 0

        self.active_target_changed.emit(target)
        self.playhead_updated.emit(target, restored)
        self.fps_metrics_updated.emit(target, fps, None)
        if request_frame:
            self.request_timeline_frame(restored)

    def _get_playback_state_snapshot(self) -> PlaybackStateSnapshot | None:
        """Thread-safe snapshot getter passed into ``PlaybackBufferWorker``."""
        with self._snapshot_lock:
            snap = self._active_snapshot_locked()
        if snap is None:
            return None
        return PlaybackStateSnapshot(
            clips=snap.clips,
            transitions=snap.transitions,
            assets_by_id=snap.assets_by_id,
            canvas_width=snap.settings.canvas_width,
            canvas_height=snap.settings.canvas_height,
            frames_per_second=snap.settings.frames_per_second,
            stages=snap.stages,
            persons=snap.persons,
            keyframes=snap.keyframes,
            detected_faces=snap.detected_faces,
        )

    def _run_playback_pipeline(
        self,
        raw_rgb: np.ndarray,
        frame_index: int,
        stages: Sequence[PipelineStageConfig],
        persons: Sequence[PersonRecord],
        keyframes: Sequence[KeyframeRecord],
        detected_faces: Sequence[DetectedFaceRecord] = (),
    ) -> tuple[np.ndarray, int]:
        """Run active pipeline stages (or zero-copy bypass when no stages are enabled)."""
        if not any(stage.enabled for stage in stages):
            return raw_rgb, 0
        result_ctx = self._executor.execute_frame(
            frame_rgb=raw_rgb,
            frame_index=frame_index,
            stages=stages,
            persons=persons,
            keyframes=keyframes,
            detected_faces=detected_faces,
        )
        return result_ctx.frame_rgb, len(result_ctx.faces)

    def _build_frame_provider(
        self, frame_index: int
    ) -> Callable[[], np.ndarray | None] | None:
        """Capture current active immutable snapshot into a lazy off-thread decode callable."""
        with self._snapshot_lock:
            snapshot = self._active_snapshot_locked()
        if snapshot is None or not snapshot.clips:
            return None

        def _render_off_thread() -> np.ndarray | None:
            return self.compositor.render_frame(
                frame_index=frame_index,
                clips=snapshot.clips,
                transitions=snapshot.transitions,
                assets_by_id=snapshot.assets_by_id,
                canvas_width=snapshot.settings.canvas_width,
                canvas_height=snapshot.settings.canvas_height,
            )

        return _render_off_thread

    def request_timeline_frame(self, frame_index: int) -> None:
        """Schedule off-thread decode + compose + pipeline for single-frame scrub/step."""
        provider = self._build_frame_provider(frame_index)
        if provider is not None:
            self.timeline_frame_requested.emit(
                provider, frame_index, self._render_generation
            )

    # --- High-Precision Preroll Playback & Picture-Led Audio ------------------

    def _start_buffer_from(self, start_frame: int) -> None:
        """Launch a fresh sequential lookahead buffer and wait for brief preroll."""
        self._preroll_timer.stop()
        self._metronome_timer.stop()
        if self._playback_buffer is not None:
            self._playback_buffer.stop(wait=False)
            self._playback_buffer = None

        with self._snapshot_lock:
            snap = self._active_snapshot_locked()
        if snap is None or not snap.clips:
            self.stop_playback()
            return

        self._buffer_generation = self.bump_render_generation()
        total_frames = max(1, total_timeline_frames(snap.clips))
        clamped_start = max(0, min(total_frames - 1, int(start_frame)))
        remaining = max(1, total_frames - clamped_start)
        has_pipeline = any(stage.enabled for stage in snap.stages)
        self._preroll_target_frames = min(2 if has_pipeline else 4, remaining)
        self._preroll_started_at = time.perf_counter()
        self._frame_was_late = False
        self._fps_window_start = time.perf_counter()
        self._fps_window_frames = 0
        self._display_fps_ema = 0.0

        self._playback_buffer = PlaybackBufferWorker(
            compositor=self.compositor,
            run_pipeline_fn=self._run_playback_pipeline,
            get_state_fn=self._get_playback_state_snapshot,
            start_frame=clamped_start,
            is_looping=self.clock.is_looping,
        )
        self._preroll_timer.start()

    def _prewarm_audio_for_frame(self, frame_index: int) -> None:
        """Pre-open the audio reader right before displaying the first prerolled frame."""
        if self.audio_player.is_muted:
            return
        with self._snapshot_lock:
            snap = self._active_snapshot_locked()
        if snap is None:
            return
        active_clip = resolve_clip_at_frame(snap.clips, frame_index)
        if active_clip is None or active_clip.muted:
            return
        asset = snap.assets_by_id.get(active_clip.asset_id)
        if asset is None or asset.kind != "video" or not asset.has_audio:
            return
        local_frame = active_clip.source_in_frame + max(
            0, frame_index - active_clip.timeline_start_frame
        )
        start_sec = frames_to_seconds(local_frame, max(1.0, asset.frames_per_second))
        self.audio_player.start_for_clip(
            active_clip.id, Path(asset.file_path), start_sec
        )

    def set_playing(self, playing: bool) -> None:
        if playing:
            with self._snapshot_lock:
                snap = self._active_snapshot_locked()
            if snap is None or not snap.clips:
                self.playing_state_changed.emit(False)
                return

            self.stop_webcam()
            total_frames = max(1, total_timeline_frames(snap.clips))
            start_frame = self.clock.current_frame
            if start_frame >= total_frames - 1 and total_frames > 1:
                start_frame = 0
            self.clock.start(from_frame=start_frame)
            self._playheads[self._active_target] = start_frame
            self.playing_state_changed.emit(True)
            self._start_buffer_from(start_frame)
        else:
            self.stop_playback()

    def stop_playback(self, *, wait: bool = False) -> None:
        self._preroll_timer.stop()
        self._metronome_timer.stop()
        if self._playback_buffer is not None:
            self._playback_buffer.stop(wait=wait)
            self._playback_buffer = None
        self.clock.pause()
        self._playheads[self._active_target] = self.clock.current_frame
        self.audio_player.stop(wait=wait)
        self._display_fps_ema = 0.0
        with self._snapshot_lock:
            snap = self._active_snapshot_locked()
        eff_fps = self._effective_fps_for_snapshot(snap, self.clock.current_frame)
        self.fps_metrics_updated.emit(self._active_target, eff_fps, None)
        self.playing_state_changed.emit(False)

    def seek_to_frame(
        self, frame_index: int, target: TimelineTarget | None = None
    ) -> None:
        """Update playhead immediately and dispatch decode (or reset live playback buffer)."""
        if target is not None and target != self._active_target:
            self.set_active_target(target, request_frame=False)
        clamped = self.clock.seek(frame_index)
        self._playheads[self._active_target] = clamped
        self.playhead_updated.emit(self._active_target, clamped)
        if self.clock.is_playing:
            self.audio_player.stop(wait=False)
            if self._playback_buffer is not None:
                self._preroll_timer.stop()
                self._metronome_timer.stop()
                self._buffer_generation = self.bump_render_generation()
                with self._snapshot_lock:
                    snap = self._active_snapshot_locked()
                total_frames = (
                    max(1, total_timeline_frames(snap.clips))
                    if snap is not None and snap.clips
                    else 1
                )
                remaining = max(1, total_frames - clamped)
                has_pipeline = snap is not None and any(
                    stage.enabled for stage in snap.stages
                )
                self._preroll_target_frames = min(2 if has_pipeline else 4, remaining)
                self._preroll_started_at = time.perf_counter()
                self._frame_was_late = False
                self._fps_window_start = self._preroll_started_at
                self._fps_window_frames = 0
                self._display_fps_ema = 0.0
                self._playback_buffer.invalidate_from(clamped)
                self._preroll_timer.start()
            else:
                self._start_buffer_from(clamped)
        else:
            with self._snapshot_lock:
                snap = self._active_snapshot_locked()
            eff_fps = self._effective_fps_for_snapshot(snap, clamped)
            self.fps_metrics_updated.emit(self._active_target, eff_fps, None)
            self.request_timeline_frame(clamped)

    def step_frame(self, delta: int) -> None:
        if self.clock.is_playing:
            self.stop_playback()
        self.seek_to_frame(self.clock.current_frame + delta)

    def set_looping(self, looping: bool) -> None:
        self.clock.is_looping = bool(looping)
        if self._playback_buffer is not None:
            self._playback_buffer.set_looping(self.clock.is_looping)

    def set_audio_muted(self, muted: bool) -> None:
        """Mute immediately or let the next displayed frame resume synced audio."""
        self.audio_player.set_muted(muted)

    def set_audio_volume(self, volume: float) -> None:
        """Adjust live playback monitoring volume (never affects exported video audio)."""
        self.audio_player.set_volume(volume)

    def _on_preroll_tick(self) -> None:
        """Start the PreciseTimer metronome once brief lookahead preroll is ready."""
        if not self.clock.is_playing or self._playback_buffer is None:
            self._preroll_timer.stop()
            return

        waited = time.perf_counter() - self._preroll_started_at
        ready = self._playback_buffer.has_preroll(self._preroll_target_frames) or (
            self._playback_buffer.buffered_count() >= 1
            and waited >= _MAX_PREROLL_WAIT_SEC
        )
        if not ready:
            return

        self._preroll_timer.stop()
        self._prewarm_audio_for_frame(self.clock.current_frame)
        self._next_display_deadline = time.perf_counter()
        self._fps_window_start = self._next_display_deadline
        self._fps_window_frames = 0
        self._on_metronome_tick()

    def _on_metronome_tick(self) -> None:
        """Display the next prerolled frame on schedule and drive picture-led live audio."""
        if (
            not self.clock.is_playing
            or self._playback_buffer is None
            or self._buffer_generation != self._render_generation
        ):
            return

        item, nxt = self._playback_buffer.pop_and_peek()
        if item is None:
            if self._playback_buffer.is_eof:
                err = self._playback_buffer.error_message
                if err:
                    self.status_message.emit(f"Playback error: {err}")
                self.stop_playback()
                return
            self._frame_was_late = True
            self._metronome_timer.start(_LATE_FRAME_RETRY_MS)
            return

        self.clock.current_frame = item.timeline_frame
        self._playheads[self._active_target] = item.timeline_frame
        self.playhead_updated.emit(self._active_target, item.timeline_frame)
        self.playback_frame_ready.emit(
            item.raw_frame_rgb,
            item.processed_frame_rgb,
            item.timeline_frame,
            item.face_count,
            item.elapsed_ms,
            self._buffer_generation,
        )

        # Notify picture-led audio right when the frame hits the viewport.
        self.audio_player.frame_shown(
            clip_id=item.clip_id,
            file_path=Path(item.asset_path) if item.asset_path else None,
            media_position_sec=item.media_time_sec,
            clip_muted=item.clip_muted,
            clip_has_audio=item.clip_has_audio,
        )

        now = time.perf_counter()
        self._fps_window_frames += 1
        window_elapsed = now - self._fps_window_start
        if window_elapsed >= _FPS_WINDOW_SEC:
            instant_fps = self._fps_window_frames / max(window_elapsed, 1e-6)
            self._display_fps_ema = (
                (0.65 * self._display_fps_ema + 0.35 * instant_fps)
                if self._display_fps_ema > 0.0
                else instant_fps
            )
            self._fps_window_start = now
            self._fps_window_frames = 0
            self.fps_metrics_updated.emit(
                self._active_target, item.clip_fps, self._display_fps_ema
            )

        delay_sec = self._playback_buffer.recommended_delay_sec(
            item, nxt, self.clock.frames_per_second
        )
        if self._frame_was_late:
            self._frame_was_late = False
            self._next_display_deadline = now
        self._next_display_deadline += delay_sec
        if self._next_display_deadline < now:
            self._next_display_deadline = now + 0.001

        wait_ms = max(1, int((self._next_display_deadline - now) * 1000.0))
        if self.clock.is_playing:
            self._metronome_timer.start(wait_ms)

    # --- Webcam Live Feed -----------------------------------------------------

    def set_webcam_enabled(self, enabled: bool, device_index: int = 0) -> None:
        if not enabled:
            self.stop_webcam()
            return
        self.stop_playback()
        self.stop_webcam()
        camera = WebcamSource(device_index=device_index)
        if not camera.is_open:
            self.status_message.emit(f"Could not open webcam device {device_index}")
            return
        self._webcam = camera
        self._webcam_timer.start()
        self.status_message.emit(f"Webcam {device_index} active")

    def stop_webcam(self) -> None:
        self._webcam_timer.stop()
        if self._webcam is not None:
            self._webcam.close()
            self._webcam = None

    def _on_webcam_tick(self) -> None:
        if self._webcam is None:
            return
        frame_rgb = self._webcam.read_rgb()
        if frame_rgb is not None:
            self.direct_frame_requested.emit(frame_rgb, 0)

    # --- Visible-Only Thumbnails & Direct Export ------------------------------

    def request_visible_card_thumbnails(self, asset_ids: Sequence[str]) -> None:
        """Enqueue cover thumbnails strictly for currently visible Media Bin cards."""
        if self._active_project_repo is None or self._editor_snapshot is None:
            return
        for asset_id in asset_ids:
            asset = self._editor_snapshot.assets_by_id.get(asset_id)
            if asset is not None:
                self.thumbnail_worker.request_thumbnail(
                    project_repo=self._active_project_repo,
                    asset=asset,
                    frame_index=-1,
                    max_width=320,
                    max_height=180,
                )

    def clear_stale_timeline_thumbnails(self, lane_id: str | None = None) -> None:
        """Cancel off-screen queued timeline strip tiles for one lane or all lanes."""
        self.thumbnail_worker.clear_timeline_pending(lane_id=lane_id)

    def request_timeline_thumbnails_batch(
        self, lane_id: str, requests: Sequence[tuple[str, int, int, int, int]]
    ) -> None:
        """Submit a per-lane cancellable visible-strip thumbnail batch to CPU OpenCV."""
        if self._active_project_repo is None or self._editor_snapshot is None:
            return
        resolved: list[TimelineThumbnailRequest] = []
        for asset_id, frame_index, max_width, max_height, tolerance_frames in requests:
            asset = self._editor_snapshot.assets_by_id.get(asset_id)
            if asset is not None:
                resolved.append(
                    TimelineThumbnailRequest(
                        asset=asset,
                        frame_index=frame_index,
                        max_width=max_width,
                        max_height=max_height,
                        tolerance_frames=tolerance_frames,
                    )
                )
        self.thumbnail_worker.submit_timeline_batch(
            self._active_project_repo, resolved, lane_id=lane_id
        )

    def start_direct_export(self, export_profile: ExportProfile) -> None:
        if self._active_project_repo is None:
            return
        if self._export_thread is not None and self._export_thread.is_alive():
            return

        self.stop_playback(wait=True)
        self.stop_webcam()
        self.bump_render_generation()

        project_path = self._active_project_repo.db_path
        self._export_cancel_event.clear()
        preview_cb = (
            self._bridge.export_frame_preview.emit
            if export_profile.preview_during_export
            else None
        )

        def _worker() -> None:
            from app.engine.backends import grouped_launch

            grouped_launch.ignore_recordings()
            exporter = VideoExporter()
            try:
                repo = ProjectRepository(project_path)
                out_path = exporter.export_project(
                    project_repo=repo,
                    executor=self._executor,
                    export_profile=export_profile,
                    on_progress=self._bridge.export_progress.emit,
                    on_frame_rendered=preview_cb,
                    cancel_event=self._export_cancel_event,
                )
                self._bridge.export_finished.emit(True, f"Exported to {out_path.name}")
            except Exception as exc:
                self._bridge.export_finished.emit(False, str(exc))

        self._export_thread = threading.Thread(
            target=_worker, name="VisoMasterDirectExport", daemon=True
        )
        self._export_thread.start()

    def cancel_direct_export(self) -> None:
        self._export_cancel_event.set()

    def shutdown(self) -> None:
        self.stop_playback(wait=True)
        self.stop_webcam()
        self.cancel_direct_export()
        self.job_runner.cancel_current()
        self.thumbnail_worker.shutdown()
        self.source_pool.close_all()
