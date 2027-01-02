"""Background preview worker with latest-frame-wins coalescing and off-thread decode.

Accepts either a pre-decoded RGB frame (e.g., webcam) or a lazy ``frame_provider``
callable (e.g., ``TimelineCompositor.render_frame``) so video decoding, canvas
resizing, transitions, and AI pipeline inference never block the Qt main thread.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from app.core.models import (
    DetectedFaceRecord,
    KeyframeRecord,
    PersonRecord,
    PipelineStageConfig,
)
from app.engine.backends import grouped_launch
from app.engine.contracts import PipelineContext
from app.engine.pipeline import PipelineExecutor

logger = logging.getLogger(__name__)

FrameProvider = Callable[[], np.ndarray | None]
ResultCallback = Callable[[np.ndarray, PipelineContext, float, int], None]
ErrorCallback = Callable[[str], None]


@dataclass
class _PreviewRequest:
    """Snapshot of inputs needed to decode and run one preview frame off-thread."""

    frame_index: int
    stages: tuple[PipelineStageConfig, ...]
    persons: tuple[PersonRecord, ...]
    keyframes: tuple[KeyframeRecord, ...]
    detected_faces: tuple[DetectedFaceRecord, ...] = ()
    frame_rgb: np.ndarray | None = None
    frame_provider: FrameProvider | None = None
    request_token: int = 0


class PreviewWorker:
    """Single background thread executing only the latest submitted preview request."""

    def __init__(
        self,
        executor: PipelineExecutor,
        on_result: ResultCallback | None = None,
        on_error: ErrorCallback | None = None,
    ) -> None:
        self._executor = executor
        self._on_result = on_result
        self._on_error = on_error

        self._condition = threading.Condition()
        self._pending_request: _PreviewRequest | None = None
        self._stop_requested = False

        self._worker_thread = threading.Thread(
            target=self._run_loop,
            name="VisoMasterPreviewWorker",
            daemon=True,
        )
        self._worker_thread.start()

    def submit(
        self,
        frame_rgb: np.ndarray | None,
        frame_index: int,
        stages: Sequence[PipelineStageConfig],
        persons: Sequence[PersonRecord] = (),
        keyframes: Sequence[KeyframeRecord] = (),
        *,
        detected_faces: Sequence[DetectedFaceRecord] = (),
        frame_provider: FrameProvider | None = None,
        request_token: int = 0,
    ) -> None:
        """Schedule a preview render, replacing any unstarted older scrub/play request."""
        if frame_rgb is None and frame_provider is None:
            return
        request = _PreviewRequest(
            frame_index=frame_index,
            stages=tuple(stages),
            persons=tuple(persons),
            keyframes=tuple(keyframes),
            detected_faces=tuple(detected_faces),
            frame_rgb=frame_rgb,
            frame_provider=frame_provider,
            request_token=int(request_token),
        )
        with self._condition:
            if self._stop_requested:
                return
            # Overwriting _pending_request drops stale scrub frames automatically.
            self._pending_request = request
            self._condition.notify()

    def shutdown(self, timeout_seconds: float = 3.0) -> None:
        """Stop the background worker cleanly and unload cached models."""
        with self._condition:
            self._stop_requested = True
            self._pending_request = None
            self._condition.notify_all()

        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout_seconds)
        self._executor.unload_all()

    def _run_loop(self) -> None:
        """Wait for the latest preview request, decode if lazy, and run the pipeline."""
        grouped_launch.ignore_recordings()
        while True:
            with self._condition:
                while self._pending_request is None and not self._stop_requested:
                    self._condition.wait()
                if self._stop_requested:
                    return
                active_request = self._pending_request
                self._pending_request = None

            if active_request is None:
                continue

            start_time = time.perf_counter()
            try:
                raw_frame_rgb = (
                    active_request.frame_provider()
                    if active_request.frame_provider is not None
                    else active_request.frame_rgb
                )
                if raw_frame_rgb is None:
                    continue

                result_context = self._executor.execute_frame(
                    frame_rgb=raw_frame_rgb,
                    frame_index=active_request.frame_index,
                    stages=active_request.stages,
                    persons=active_request.persons,
                    keyframes=active_request.keyframes,
                    detected_faces=active_request.detected_faces,
                )
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                if self._on_result is not None:
                    self._on_result(
                        raw_frame_rgb,
                        result_context,
                        elapsed_ms,
                        active_request.request_token,
                    )
            except Exception as exc:
                logger.exception("Preview pipeline execution failed.")
                if self._on_error is not None:
                    self._on_error(f"{type(exc).__name__}: {exc}")
