"""Sequential lookahead preroll playback buffer with VFR PTS and adaptive pacing."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from app.core.models import (
    DetectedFaceRecord,
    KeyframeRecord,
    MediaAsset,
    PersonRecord,
    PipelineStageConfig,
    TimelineClip,
    TimelineTransition,
)
from app.engine.backends import grouped_launch
from app.media.compositor import TimelineCompositor
from app.media.timeline_ops import total_timeline_frames

logger = logging.getLogger(__name__)

_READY_TIMES_WINDOW = 24
_STEADY_FRAMES_TARGET = 6
_MIN_PTS_DELTA_SEC = 0.004  # 250 fps ceiling for VFR PTS delta sanity
_MAX_PTS_DELTA_SEC = 0.25  # 4 fps floor before falling back to nominal clip FPS
_RAM_BUDGET_BYTES = 192 * 1024 * 1024  # 192 MB cap for buffered preview frames
_ACTIVE_PIPELINE_BUFFER_CAPACITY = 3  # Low-latency lookahead when AI stages are active


@dataclass(frozen=True)
class PlaybackStateSnapshot:
    """Immutable timeline + pipeline inputs consumed by ``PlaybackBufferWorker``."""

    clips: tuple[TimelineClip, ...]
    transitions: tuple[TimelineTransition, ...]
    assets_by_id: Mapping[str, MediaAsset]
    canvas_width: int
    canvas_height: int
    frames_per_second: float
    stages: tuple[PipelineStageConfig, ...]
    persons: tuple[PersonRecord, ...]
    keyframes: tuple[KeyframeRecord, ...]
    detected_faces: tuple[DetectedFaceRecord, ...] = ()


@dataclass(frozen=True)
class BufferedPlaybackFrame:
    """One decoded + pipeline-processed frame ready for display by the metronome."""

    timeline_frame: int
    raw_frame_rgb: np.ndarray
    processed_frame_rgb: np.ndarray
    face_count: int
    elapsed_ms: float
    clip_id: str | None
    asset_path: str | None
    clip_muted: bool
    clip_has_audio: bool
    clip_fps: float
    media_time_sec: float | None
    has_container_pts: bool
    ready_wall_time: float


PipelineRunner = Callable[
    [
        np.ndarray,
        int,
        Sequence[PipelineStageConfig],
        Sequence[PersonRecord],
        Sequence[KeyframeRecord],
        Sequence[DetectedFaceRecord],
    ],
    tuple[np.ndarray, int],
]
SnapshotProvider = Callable[[], PlaybackStateSnapshot | None]


def _adaptive_buffer_capacity(canvas_width: int, canvas_height: int) -> int:
    """Bound lookahead frame count by RAM so 1080p gets ~14 frames and 4K gets ~8."""
    frame_bytes = max(1, int(canvas_width) * int(canvas_height) * 3)
    by_ram = int(_RAM_BUDGET_BYTES // frame_bytes)
    return max(6, min(14, by_ram))


class PlaybackBufferWorker:
    """Background sequential producer keeping a lookahead queue ready for the metronome."""

    def __init__(
        self,
        compositor: TimelineCompositor,
        run_pipeline_fn: PipelineRunner,
        get_state_fn: SnapshotProvider,
        start_frame: int,
        is_looping: bool = False,
    ) -> None:
        self._compositor = compositor
        self._run_pipeline_fn = run_pipeline_fn
        self._get_state_fn = get_state_fn
        self._start_frame = max(0, int(start_frame))
        self._is_looping = bool(is_looping)

        self._cond = threading.Condition()
        self._buffer: deque[BufferedPlaybackFrame] = deque()
        self._work_durations: deque[float] = deque(maxlen=_READY_TIMES_WINDOW)
        self._generation = 0
        self._reset_cursor: int | None = None
        self._stop_requested = False
        self._eof = False
        self._error_message: str | None = None

        self._thread = threading.Thread(
            target=self._run_producer,
            name="VisoMasterPlaybackProducer",
            daemon=True,
        )
        self._thread.start()

    @property
    def is_eof(self) -> bool:
        with self._cond:
            return self._eof

    @property
    def error_message(self) -> str | None:
        with self._cond:
            return self._error_message

    def set_looping(self, looping: bool) -> None:
        with self._cond:
            self._is_looping = bool(looping)
            self._cond.notify_all()

    def buffered_count(self) -> int:
        with self._cond:
            return len(self._buffer)

    def has_preroll(self, min_frames: int = 4) -> bool:
        """Return ``True`` once ``min_frames`` are queued or the producer reached EOF."""
        with self._cond:
            return len(self._buffer) >= max(1, int(min_frames)) or self._eof

    def pop_and_peek(
        self,
    ) -> tuple[BufferedPlaybackFrame | None, BufferedPlaybackFrame | None]:
        """Atomically pop the next ready frame and peek at the frame following it."""
        with self._cond:
            if not self._buffer:
                return None, None
            current = self._buffer.popleft()
            nxt = self._buffer[0] if self._buffer else None
            self._cond.notify_all()
            return current, nxt

    def recommended_delay_sec(
        self,
        current: BufferedPlaybackFrame,
        nxt: BufferedPlaybackFrame | None,
        default_fps: float,
    ) -> float:
        """Compute ideal display delay using VFR PTS delta + steady worker-pace smoothing."""
        nominal_fps = max(1.0, float(current.clip_fps or default_fps or 30.0))
        target_delay = 1.0 / nominal_fps

        if (
            nxt is not None
            and nxt.clip_id is not None
            and nxt.clip_id == current.clip_id
            and current.has_container_pts
            and nxt.has_container_pts
            and current.media_time_sec is not None
            and nxt.media_time_sec is not None
        ):
            pts_delta = nxt.media_time_sec - current.media_time_sec
            if _MIN_PTS_DELTA_SEC <= pts_delta <= _MAX_PTS_DELTA_SEC:
                target_delay = pts_delta

        with self._cond:
            durations = tuple(self._work_durations)
            waiting = len(self._buffer)

        if len(durations) < _READY_TIMES_WINDOW // 2:
            return target_delay

        pace = sum(durations) / float(len(durations))
        if waiting > _STEADY_FRAMES_TARGET:
            pace *= _STEADY_FRAMES_TARGET / float(waiting)
        return max(target_delay, min(pace, 0.5))

    def invalidate_from(self, frame_index: int) -> None:
        """Discard stale buffered frames and resume producing from ``frame_index``."""
        with self._cond:
            self._generation += 1
            self._buffer.clear()
            self._work_durations.clear()
            self._reset_cursor = max(0, int(frame_index))
            self._eof = False
            self._error_message = None
            self._cond.notify_all()

    def stop(self, *, wait: bool = False, timeout_seconds: float = 2.0) -> None:
        """Stop the producer thread and release buffered frames (optionally joining)."""
        with self._cond:
            self._stop_requested = True
            self._generation += 1
            self._buffer.clear()
            self._cond.notify_all()
        if wait and self._thread.is_alive():
            self._thread.join(timeout=timeout_seconds)

    def _run_producer(self) -> None:
        grouped_launch.ignore_recordings()
        cursor = self._start_frame
        black_cache: tuple[int, int, np.ndarray] | None = None

        while True:
            with self._cond:
                if self._stop_requested:
                    return
                if self._reset_cursor is not None:
                    cursor = self._reset_cursor
                    self._reset_cursor = None

            state = self._get_state_fn()
            if state is None or not state.clips:
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()
                return

            total_frames = max(1, total_timeline_frames(state.clips))
            if cursor >= total_frames:
                with self._cond:
                    looping = self._is_looping
                if looping:
                    cursor = 0
                else:
                    with self._cond:
                        self._eof = True
                        self._cond.notify_all()
                        while not self._stop_requested and self._reset_cursor is None:
                            self._cond.wait(timeout=0.05)
                        if self._stop_requested:
                            return
                        continue

            has_active_pipeline = any(stage.enabled for stage in state.stages)
            max_buf = (
                _ACTIVE_PIPELINE_BUFFER_CAPACITY
                if has_active_pipeline
                else _adaptive_buffer_capacity(state.canvas_width, state.canvas_height)
            )
            with self._cond:
                while (
                    len(self._buffer) >= max_buf
                    and not self._stop_requested
                    and self._reset_cursor is None
                ):
                    self._cond.wait(timeout=0.05)
                if self._stop_requested:
                    return
                if self._reset_cursor is not None:
                    cursor = self._reset_cursor
                    self._reset_cursor = None
                gen = self._generation

            t0 = time.perf_counter()
            try:
                rendered = self._compositor.render_frame_info(
                    frame_index=cursor,
                    clips=state.clips,
                    transitions=state.transitions,
                    assets_by_id=state.assets_by_id,
                    canvas_width=state.canvas_width,
                    canvas_height=state.canvas_height,
                    default_fps=state.frames_per_second,
                )

                if rendered is None:
                    # Timeline gap between clips: emit a black canvas frame cleanly.
                    if (
                        black_cache is None
                        or black_cache[0] != state.canvas_width
                        or black_cache[1] != state.canvas_height
                    ):
                        black_arr: np.ndarray = np.zeros(
                            (state.canvas_height, state.canvas_width, 3), dtype=np.uint8
                        )
                        black_cache = (
                            state.canvas_width,
                            state.canvas_height,
                            black_arr,
                        )
                    raw_rgb = black_cache[2]
                    processed_rgb = raw_rgb
                    face_count = 0
                    clip_id: str | None = None
                    asset_path: str | None = None
                    clip_muted = True
                    clip_has_audio = False
                    clip_fps = max(1.0, state.frames_per_second)
                    media_time_sec: float | None = None
                    has_pts = False
                else:
                    raw_rgb = rendered.frame_rgb
                    processed_rgb, face_count = self._run_pipeline_fn(
                        raw_rgb,
                        cursor,
                        state.stages,
                        state.persons,
                        state.keyframes,
                        state.detected_faces,
                    )
                    clip_id = rendered.clip_id
                    asset_path = rendered.asset_path
                    clip_muted = rendered.clip_muted
                    clip_has_audio = rendered.clip_has_audio
                    clip_fps = rendered.clip_fps
                    media_time_sec = rendered.media_time_sec
                    has_pts = rendered.has_container_pts

                now = time.perf_counter()
                item = BufferedPlaybackFrame(
                    timeline_frame=cursor,
                    raw_frame_rgb=raw_rgb,
                    processed_frame_rgb=processed_rgb,
                    face_count=face_count,
                    elapsed_ms=(now - t0) * 1000.0,
                    clip_id=clip_id,
                    asset_path=asset_path,
                    clip_muted=clip_muted,
                    clip_has_audio=clip_has_audio,
                    clip_fps=clip_fps,
                    media_time_sec=media_time_sec,
                    has_container_pts=has_pts,
                    ready_wall_time=now,
                )
            except Exception as exc:
                logger.exception("Playback producer failed at frame %d", cursor)
                with self._cond:
                    self._error_message = f"{type(exc).__name__}: {exc}"
                    self._eof = True
                    self._cond.notify_all()
                return

            should_yield = False
            with self._cond:
                if self._stop_requested:
                    return
                if self._generation != gen:
                    # Stale frame from before a live seek or pipeline edit — discard.
                    continue
                self._buffer.append(item)
                self._work_durations.append(max(0.0, item.elapsed_ms / 1000.0))
                should_yield = has_active_pipeline and len(self._buffer) >= 2
                self._cond.notify_all()

            cursor += 1
            if should_yield:
                # Brief cooperative yield keeps UI/DWM responsive under continuous GPU work.
                time.sleep(0.001)
