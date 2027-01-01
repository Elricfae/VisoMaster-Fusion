"""Playback preroll metronome, NVDEC/OpenCV pool, picture-led live audio, webcam, and export."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6 import QtCore

from app.core.models import (
    AppSettings,
    ExportProfile,
    KeyframeRecord,
    MediaAsset,
    PersonRecord,
    PipelineStageConfig,
    ProjectSettings,
    TimelineClip,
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
from app.media.timeline_ops import resolve_clip_at_frame, total_timeline_frames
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


class _MediaSignalBridge(QtCore.QObject):
    """Marshals background thumbnail, export, and job-queue callbacks onto the Qt thread."""

    thumbnail_ready = QtCore.Signal(str, int, int, bytes)
    export_progress = QtCore.Signal(int, int, float)
    export_finished = QtCore.Signal(bool, str)
    jobs_updated = QtCore.Signal()


class PlaybackController(QtCore.QObject):
    """Owns decoding pool, preroll playback buffer, PreciseTimer metronome, audio, and export."""

    timeline_frame_requested = QtCore.Signal(object, int)
    direct_frame_requested = QtCore.Signal(object, int)
    playback_frame_ready = QtCore.Signal(object, object, int, int, float)
    fps_metrics_updated = QtCore.Signal(float, object)
    playhead_updated = QtCore.Signal(int)
    playing_state_changed = QtCore.Signal(bool)
    thumbnail_ready = QtCore.Signal(str, int, int, bytes)
    export_progress = QtCore.Signal(int, int, float)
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
        self._executor = executor or PipelineExecutor(registry=registry, runtime=runtime)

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
        self._snapshot: ProjectSnapshot | None = None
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

    def bind_project(
        self, project_repo: ProjectRepository, snapshot: ProjectSnapshot
    ) -> None:
        """Bind a newly opened ``.viso`` repository and its initial in-memory snapshot."""
        self.stop_playback()
        self.thumbnail_worker.clear_pending()
        self._active_project_repo = project_repo
        self.update_snapshot(snapshot)

    def update_snapshot(self, snapshot: ProjectSnapshot) -> None:
        """Replace cached in-memory snapshot after a mutation (zero DB queries on scrub)."""
        with self._snapshot_lock:
            self._snapshot = snapshot
        self.clock.configure(
            snapshot.settings.frames_per_second,
            total_timeline_frames(snapshot.clips),
        )

    def _get_playback_state_snapshot(self) -> PlaybackStateSnapshot | None:
        """Thread-safe snapshot getter passed into ``PlaybackBufferWorker``."""
        with self._snapshot_lock:
            snap = self._snapshot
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
        )

    def _run_playback_pipeline(
        self,
        raw_rgb: np.ndarray,
        frame_index: int,
        stages: Sequence[PipelineStageConfig],
        persons: Sequence[PersonRecord],
        keyframes: Sequence[KeyframeRecord],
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
        )
        return result_ctx.frame_rgb, len(result_ctx.faces)

    def _build_frame_provider(
        self, frame_index: int
    ) -> Callable[[], np.ndarray | None] | None:
        """Capture current immutable snapshot into a lazy off-thread decode callable."""
        with self._snapshot_lock:
            snapshot = self._snapshot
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
            self.timeline_frame_requested.emit(provider, frame_index)

    def request_asset_preview(self, asset: MediaAsset) -> None:
        """Decode frame 0 of a Media Bin asset off the main thread for preview."""

        def _decode_asset_frame() -> np.ndarray | None:
            return self.source_pool.read_frame_rgb(asset, 0)

        self.timeline_frame_requested.emit(_decode_asset_frame, 0)

    # --- High-Precision Preroll Playback & Picture-Led Audio ------------------

    def _start_buffer_from(self, start_frame: int) -> None:
        """Launch a fresh sequential lookahead buffer and wait for brief preroll."""
        self._preroll_timer.stop()
        self._metronome_timer.stop()
        if self._playback_buffer is not None:
            self._playback_buffer.stop()
            self._playback_buffer = None

        with self._snapshot_lock:
            snap = self._snapshot
        if snap is None or not snap.clips:
            self.stop_playback()
            return

        total_frames = max(1, total_timeline_frames(snap.clips))
        clamped_start = max(0, min(total_frames - 1, int(start_frame)))
        remaining = max(1, total_frames - clamped_start)
        self._preroll_target_frames = min(4, remaining)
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
            snap = self._snapshot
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
                snap = self._snapshot
            if snap is None or not snap.clips:
                self.playing_state_changed.emit(False)
                return

            self.stop_webcam()
            self.thumbnail_worker.clear_timeline_pending()
            total_frames = max(1, total_timeline_frames(snap.clips))
            start_frame = self.clock.current_frame
            if start_frame >= total_frames - 1 and total_frames > 1:
                start_frame = 0
            self.clock.start(from_frame=start_frame)
            self.playing_state_changed.emit(True)
            self._start_buffer_from(start_frame)
        else:
            self.stop_playback()

    def stop_playback(self) -> None:
        self._preroll_timer.stop()
        self._metronome_timer.stop()
        if self._playback_buffer is not None:
            self._playback_buffer.stop()
            self._playback_buffer = None
        self.clock.pause()
        self.audio_player.stop()
        self._display_fps_ema = 0.0
        self.fps_metrics_updated.emit(self.clock.frames_per_second, None)
        self.playing_state_changed.emit(False)

    def seek_to_frame(self, frame_index: int) -> None:
        """Update playhead immediately and dispatch decode (or restart playback buffer)."""
        clamped = self.clock.seek(frame_index)
        self.playhead_updated.emit(clamped)
        if self.clock.is_playing:
            self.audio_player.stop()
            self._start_buffer_from(clamped)
        else:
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
        if not self.clock.is_playing or self._playback_buffer is None:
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
        self.playhead_updated.emit(item.timeline_frame)
        self.playback_frame_ready.emit(
            item.raw_frame_rgb,
            item.processed_frame_rgb,
            item.timeline_frame,
            item.face_count,
            item.elapsed_ms,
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
            self.fps_metrics_updated.emit(item.clip_fps, self._display_fps_ema)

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
        if self._active_project_repo is None or self._snapshot is None:
            return
        for asset_id in asset_ids:
            asset = self._snapshot.assets_by_id.get(asset_id)
            if asset is not None:
                self.thumbnail_worker.request_thumbnail(
                    project_repo=self._active_project_repo,
                    asset=asset,
                    frame_index=-1,
                    max_width=320,
                    max_height=180,
                )

    def clear_stale_timeline_thumbnails(self) -> None:
        """Cancel off-screen queued timeline strip tiles when scrolling or zooming."""
        self.thumbnail_worker.clear_timeline_pending()

    def request_timeline_thumbnails_batch(
        self, requests: Sequence[tuple[str, int, int, int, int]]
    ) -> None:
        """Submit a cancellable visible-strip thumbnail batch to the CPU OpenCV worker."""
        if self._active_project_repo is None or self._snapshot is None:
            return
        resolved: list[TimelineThumbnailRequest] = []
        for asset_id, frame_index, max_width, max_height, tolerance_frames in requests:
            asset = self._snapshot.assets_by_id.get(asset_id)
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
        self.thumbnail_worker.submit_timeline_batch(self._active_project_repo, resolved)

    def start_direct_export(self, export_profile: ExportProfile) -> None:
        if self._active_project_repo is None:
            return
        if self._export_thread is not None and self._export_thread.is_alive():
            return

        project_path = self._active_project_repo.db_path
        self._export_cancel_event.clear()

        def _worker() -> None:
            exporter = VideoExporter()
            executor = PipelineExecutor(self._registry, self._runtime)
            try:
                repo = ProjectRepository(project_path)
                out_path = exporter.export_project(
                    project_repo=repo,
                    executor=executor,
                    export_profile=export_profile,
                    on_progress=self._bridge.export_progress.emit,
                    cancel_event=self._export_cancel_event,
                )
                self._bridge.export_finished.emit(True, f"Exported to {out_path.name}")
            except Exception as exc:
                self._bridge.export_finished.emit(False, str(exc))
            finally:
                executor.unload_all()

        self._export_thread = threading.Thread(
            target=_worker, name="VisoMasterDirectExport", daemon=True
        )
        self._export_thread.start()

    def cancel_direct_export(self) -> None:
        self._export_cancel_event.set()

    def shutdown(self) -> None:
        self.stop_playback()
        self.stop_webcam()
        self.cancel_direct_export()
        self.job_runner.cancel_current()
        self.thumbnail_worker.shutdown()
        self.source_pool.close_all()
