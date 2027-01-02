"""Parallel CPU OpenCV + batched FFmpeg keyframe thumbnail workers with SQLite prefetch.

Decodes timeline strips across contiguous worker chunks with extended forward-grab
and direct BGR resizing, routes wide-span and high-resolution (4K–8K VR) strips
through progressive batched FFmpeg keyframe extraction with automatic OpenCV
fallback, prefetches SQLite cache ranges in a single query, and extracts Media Bin
covers concurrently via LIFO workers with libjpeg draft downscaling.
"""

from __future__ import annotations

import bisect
import logging
import os
import subprocess
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.core.models import MediaAsset
from app.media.frame_source import MediaSourcePool
from app.media.thumbnail_extractors import (
    ThreadLocalCapturePool,
    encode_bgr_to_jpeg,
    extract_single_cover_ffmpeg_nokey,
    extract_video_chunk_ffmpeg_nokey,
    get_ffmpeg_binary,
    is_near_black_bgr,
    read_image_thumbnail_bgr,
    resize_frame,
    should_use_ffmpeg_keyframe_fast_path,
    split_contiguous_chunks,
)
from app.storage.project_repo import ProjectRepository

logger = logging.getLogger(__name__)

ThumbnailReadyCallback = Callable[[str, int, int, bytes], None]

_SQLITE_BATCH_FLUSH_SIZE = 8
_HIGH_RES_COVER_PIXELS = 3840 * 1920
_FFMPEG_MAX_CHUNK_INPUTS = 12


def _is_near_black_rgb(frame_rgb: np.ndarray) -> bool:
    """Detect nearly pure-black fade-in frames so card covers pick a visible frame."""
    sample = cv2.resize(frame_rgb, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    return bool(np.mean(gray < 24) >= 0.98 and np.mean(gray >= 48) < 0.005)


def encode_rgb_to_jpeg(
    frame_rgb: np.ndarray,
    max_width: int,
    max_height: int,
    crop_to_fill: bool = False,
    quality: int = 80,
) -> bytes:
    """Resize ``frame_rgb`` (aspect-fit or center-crop) and encode as compact JPEG bytes."""
    target_rgb = resize_frame(
        frame_rgb, max_width, max_height, crop_to_fill=crop_to_fill
    )
    if target_rgb is None:
        return b""
    target_bgr = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded_buf = cv2.imencode(
        ".jpg", target_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    return encoded_buf.tobytes() if ok else b""


def extract_asset_thumbnail_jpeg(
    source_pool: MediaSourcePool,
    asset: MediaAsset,
    max_width: int = 320,
    max_height: int = 180,
    frame_index: int | None = None,
    crop_to_fill: bool = False,
    quality: int = 80,
) -> bytes | None:
    """Decode one exact frame from ``asset`` via ``source_pool`` and return JPEG bytes."""
    frame_rgb: np.ndarray | None = None
    if frame_index is None and asset.kind == "video":
        max_idx = max(0, int(asset.frame_count) - 1)
        candidates = [
            min(max_idx, max(0, max_idx // 2)),
            min(max_idx, max(0, int(asset.frame_count * 0.1))),
            min(max_idx, max(0, int(asset.frame_count * 0.25))),
            0,
        ]
        seen: set[int] = set()
        fallback_frame: np.ndarray | None = None
        for idx in candidates:
            if idx in seen:
                continue
            seen.add(idx)
            decoded = source_pool.read_frame_rgb(asset, idx)
            if decoded is None:
                continue
            if fallback_frame is None:
                fallback_frame = decoded
            if not _is_near_black_rgb(decoded):
                frame_rgb = decoded
                break
        if frame_rgb is None:
            frame_rgb = fallback_frame
    else:
        sample_frame = (
            0
            if asset.kind == "image"
            else max(0, int(frame_index if frame_index is not None else 0))
        )
        frame_rgb = source_pool.read_frame_rgb(asset, sample_frame)
        if frame_rgb is None and sample_frame != 0:
            frame_rgb = source_pool.read_frame_rgb(asset, 0)

    if frame_rgb is None:
        return None

    encoded = encode_rgb_to_jpeg(
        frame_rgb,
        max_width=max_width,
        max_height=max_height,
        crop_to_fill=crop_to_fill,
        quality=quality,
    )
    return encoded if encoded else None


def _match_cached_thumbnail(
    cached_frames: Sequence[int],
    cached_blobs: Sequence[bytes],
    target_frame: int,
    tolerance_frames: int,
) -> tuple[int, bytes] | None:
    """Find an exact or nearest cached thumbnail in ``cached_frames`` via ``bisect``."""
    if not cached_frames:
        return None
    tol = max(0, int(tolerance_frames))
    idx = bisect.bisect_left(cached_frames, target_frame)
    best_idx: int | None = None
    best_dist = tol + 1
    if idx < len(cached_frames):
        dist = abs(cached_frames[idx] - target_frame)
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    if idx > 0:
        dist = abs(target_frame - cached_frames[idx - 1])
        if dist < best_dist:
            best_dist = dist
            best_idx = idx - 1
    if best_idx is None or best_dist > tol:
        return None
    return cached_frames[best_idx], cached_blobs[best_idx]


@dataclass(frozen=True)
class TimelineThumbnailRequest:
    """One visible timeline strip tile request for batch extraction."""

    asset: MediaAsset
    frame_index: int
    max_width: int
    max_height: int
    tolerance_frames: int = 0


@dataclass(frozen=True)
class _CardThumbnailJob:
    """Queued cover thumbnail request bound to a specific ``.viso`` repository."""

    project_repo: ProjectRepository
    asset: MediaAsset
    frame_index: int
    max_width: int
    max_height: int
    crop_to_fill: bool

    @property
    def dedup_key(self) -> tuple[str, int, int]:
        return (self.asset.id, self.frame_index, self.max_width)


class ThumbnailWorker:
    """Parallel CPU OpenCV + hybrid FFmpeg thumbnail extractor for cards and strips."""

    def __init__(
        self,
        source_pool: MediaSourcePool | None = None,
        on_thumbnail_ready: ThumbnailReadyCallback | None = None,
        jpeg_quality: int = 80,
        max_queue_size: int = 48,
    ) -> None:
        cpu_count = os.cpu_count() or 4
        self._strip_worker_count = max(2, min(6, cpu_count // 4))
        self._strip_cv_threads = max(
            2, min(4, cpu_count // max(1, self._strip_worker_count * 2))
        )
        self._ffmpeg_chunk_workers = min(4, self._strip_worker_count)
        self._card_worker_count = max(2, min(4, cpu_count // 4))
        self._card_cv_threads = 2

        self._owns_pools = source_pool is None
        self._card_pool: MediaSourcePool | None = source_pool
        self._timeline_pool: MediaSourcePool | None = source_pool
        self._card_capture_pool: ThreadLocalCapturePool | None = None
        self._timeline_capture_pool: ThreadLocalCapturePool | None = None
        self._strip_executor: ThreadPoolExecutor | None = None

        if self._owns_pools:
            self._card_capture_pool = ThreadLocalCapturePool(
                max_open_per_thread=2,
                decode_threads=self._card_cv_threads,
                forward_grab_max_step=16,
            )
            self._timeline_capture_pool = ThreadLocalCapturePool(
                max_open_per_thread=3,
                decode_threads=self._strip_cv_threads,
                forward_grab_max_step=64,
            )
            self._strip_executor = ThreadPoolExecutor(
                max_workers=self._strip_worker_count,
                thread_name_prefix="VisoMasterStripDecode",
            )

        self._on_thumbnail_ready = on_thumbnail_ready
        self._jpeg_quality = max(50, min(95, int(jpeg_quality)))
        self._max_queue_size = max(8, int(max_queue_size))
        self._stop_requested = False

        # Media Bin cover card queue (LIFO, deduplicated, served by N worker threads).
        self._card_cond = threading.Condition()
        self._card_queue: deque[_CardThumbnailJob] = deque()
        self._card_keys: set[tuple[str, int, int]] = set()

        # Per-lane generation-stamped cancellable timeline strip batch state.
        self._timeline_cond = threading.Condition()
        self._lane_generations: dict[str, int] = {}
        self._pending_lane_batches: OrderedDict[
            str,
            tuple[int, ProjectRepository, tuple[TimelineThumbnailRequest, ...]],
        ] = OrderedDict()
        self._active_lane_repo: dict[str, ProjectRepository] = {}
        self._active_lane_keys: dict[str, set[tuple[str, int, int]]] = {}

        # Active FFmpeg child process registry for immediate cancellation & shutdown.
        self._proc_lock = threading.Lock()
        self._active_procs: dict[str, set[subprocess.Popen[bytes]]] = {}

        card_threads_to_start = self._card_worker_count if self._owns_pools else 1
        self._card_threads: list[threading.Thread] = [
            threading.Thread(
                target=self._run_card_loop,
                name=f"VisoMasterCardThumbWorker-{idx}",
                daemon=True,
            )
            for idx in range(card_threads_to_start)
        ]
        self._timeline_thread = threading.Thread(
            target=self._run_timeline_loop,
            name="VisoMasterTimelineThumbWorker",
            daemon=True,
        )
        for thread in self._card_threads:
            thread.start()
        self._timeline_thread.start()

    def configure(self, jpeg_quality: int, max_queue_size: int) -> None:
        """Apply updated JPEG quality and bounded card queue cap live."""
        clamped_quality = max(50, min(95, int(jpeg_quality)))
        clamped_cap = max(8, int(max_queue_size))
        with self._card_cond:
            self._jpeg_quality = clamped_quality
            self._max_queue_size = clamped_cap
            while len(self._card_queue) > self._max_queue_size:
                dropped = self._card_queue.popleft()
                self._card_keys.discard(dropped.dedup_key)

    def pending_count(self) -> int:
        with self._card_cond:
            card_pending = len(self._card_queue)
        with self._timeline_cond:
            strip_pending = sum(
                len(batch[2]) for batch in self._pending_lane_batches.values()
            )
        return card_pending + strip_pending

    def request_thumbnail(
        self,
        project_repo: ProjectRepository,
        asset: MediaAsset,
        frame_index: int = -1,
        max_width: int = 320,
        max_height: int = 180,
        crop_to_fill: bool = False,
    ) -> None:
        """Enqueue a deduplicated LIFO cover thumbnail request."""
        job = _CardThumbnailJob(
            project_repo=project_repo,
            asset=asset,
            frame_index=frame_index,
            max_width=max_width,
            max_height=max_height,
            crop_to_fill=crop_to_fill,
        )
        with self._card_cond:
            if self._stop_requested or job.dedup_key in self._card_keys:
                return
            while len(self._card_queue) >= self._max_queue_size:
                oldest = self._card_queue.popleft()
                self._card_keys.discard(oldest.dedup_key)
            self._card_keys.add(job.dedup_key)
            self._card_queue.append(job)
            self._card_cond.notify()

    def submit_timeline_batch(
        self,
        project_repo: ProjectRepository,
        requests: Sequence[TimelineThumbnailRequest],
        lane_id: str = "editor",
    ) -> int:
        """Supersede any active strip pass for ``lane_id`` without cancelling other lanes.

        If ``lane_id`` already has an active or queued pass for the same repository
        whose remaining uncompleted keys cover ``requests``, keep it running instead
        of cancelling and restarting identical work.
        """
        should_kill_old = False
        with self._timeline_cond:
            generation = self._lane_generations.get(lane_id, 0)
            if self._stop_requested:
                return generation

            if requests:
                req_keys = {
                    (req.asset.id, req.frame_index, req.max_width) for req in requests
                }
                active_keys = self._active_lane_keys.get(lane_id)
                if (
                    active_keys
                    and self._active_lane_repo.get(lane_id) is project_repo
                    and req_keys.issubset(active_keys)
                ):
                    return generation

                generation += 1
                self._lane_generations[lane_id] = generation
                self._active_lane_repo[lane_id] = project_repo
                self._active_lane_keys[lane_id] = set(req_keys)
                self._pending_lane_batches[lane_id] = (
                    generation,
                    project_repo,
                    tuple(requests),
                )
                self._pending_lane_batches.move_to_end(lane_id)
                self._timeline_cond.notify()
                should_kill_old = True
            else:
                generation += 1
                self._lane_generations[lane_id] = generation
                self._pending_lane_batches.pop(lane_id, None)
                self._active_lane_keys.pop(lane_id, None)
                self._active_lane_repo.pop(lane_id, None)
                should_kill_old = True

        if should_kill_old:
            self._kill_lane_procs(lane_id)
        return generation

    def clear_timeline_pending(self, lane_id: str | None = None) -> None:
        """Cancel active/queued strip extraction for one ``lane_id`` or all lanes."""
        with self._timeline_cond:
            if lane_id is None:
                for key in list(self._lane_generations.keys()):
                    self._lane_generations[key] += 1
                self._pending_lane_batches.clear()
                self._active_lane_keys.clear()
                self._active_lane_repo.clear()
            else:
                self._lane_generations[lane_id] = (
                    self._lane_generations.get(lane_id, 0) + 1
                )
                self._pending_lane_batches.pop(lane_id, None)
                self._active_lane_keys.pop(lane_id, None)
                self._active_lane_repo.pop(lane_id, None)
        self._kill_lane_procs(lane_id)

    def clear_pending(self) -> None:
        """Cancel all queued card cover and timeline strip jobs."""
        with self._card_cond:
            self._card_queue.clear()
            self._card_keys.clear()
        self.clear_timeline_pending()

    def shutdown(self, timeout_seconds: float = 2.0) -> None:
        """Stop all background threads/executors cleanly and close owned decoder pools."""
        self._stop_requested = True
        with self._card_cond:
            self._card_queue.clear()
            self._card_keys.clear()
            self._card_cond.notify_all()
        with self._timeline_cond:
            for key in list(self._lane_generations.keys()):
                self._lane_generations[key] += 1
            self._pending_lane_batches.clear()
            self._active_lane_keys.clear()
            self._active_lane_repo.clear()
            self._timeline_cond.notify_all()

        # Kill any active FFmpeg child processes first so blocked readers unblock at once.
        self._kill_lane_procs(None)

        for thread in self._card_threads:
            if thread.is_alive():
                thread.join(timeout=timeout_seconds)
        if self._timeline_thread.is_alive():
            self._timeline_thread.join(timeout=timeout_seconds)

        if self._strip_executor is not None:
            self._strip_executor.shutdown(wait=True, cancel_futures=True)
            self._strip_executor = None

        if self._card_capture_pool is not None:
            self._card_capture_pool.close_all()
        if self._timeline_capture_pool is not None:
            self._timeline_capture_pool.close_all()

    def _is_lane_generation_current(self, lane_id: str, generation: int) -> bool:
        with self._timeline_cond:
            return (
                not self._stop_requested
                and self._lane_generations.get(lane_id) == generation
            )

    def _mark_lane_key_done(
        self, lane_id: str, generation: int, req_key: tuple[str, int, int]
    ) -> None:
        with self._timeline_cond:
            if self._lane_generations.get(lane_id) == generation:
                active = self._active_lane_keys.get(lane_id)
                if active is not None:
                    active.discard(req_key)

    def _register_lane_proc(
        self, lane_id: str, generation: int, proc: subprocess.Popen[bytes]
    ) -> bool:
        with self._proc_lock:
            if not self._is_lane_generation_current(lane_id, generation):
                return False
            self._active_procs.setdefault(lane_id, set()).add(proc)
            return True

    def _unregister_lane_proc(
        self, lane_id: str, proc: subprocess.Popen[bytes]
    ) -> None:
        with self._proc_lock:
            procs = self._active_procs.get(lane_id)
            if procs is not None:
                procs.discard(proc)
                if not procs:
                    self._active_procs.pop(lane_id, None)

    def _kill_lane_procs(self, lane_id: str | None = None) -> None:
        procs_to_kill: list[subprocess.Popen[bytes]] = []
        with self._proc_lock:
            if lane_id is None:
                for proc_set in self._active_procs.values():
                    procs_to_kill.extend(proc_set)
                self._active_procs.clear()
            else:
                procs_to_kill.extend(self._active_procs.pop(lane_id, set()))
        for proc in procs_to_kill:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass

    # --- Media Bin Cover Workers ----------------------------------------------

    def _extract_owned_card_jpeg(
        self, job: _CardThumbnailJob, quality: int
    ) -> bytes | None:
        """Decode one Media Bin cover using draft JPEG, fast FFmpeg VR cover, or BGR OpenCV."""
        asset = job.asset
        file_path = Path(asset.file_path)
        if asset.kind == "image":
            frame_bgr = read_image_thumbnail_bgr(
                file_path, job.max_width, job.max_height
            )
            if frame_bgr is None:
                return None
            encoded = encode_bgr_to_jpeg(
                frame_bgr,
                max_width=job.max_width,
                max_height=job.max_height,
                crop_to_fill=job.crop_to_fill,
                quality=quality,
            )
            return encoded if encoded else None

        capture_pool = self._card_capture_pool
        if capture_pool is None:
            return None

        if job.frame_index < 0:
            # Fast single-keyframe FFmpeg cover for 4K–8K VR videos before OpenCV fallback.
            if (
                int(asset.width) * int(asset.height) >= _HIGH_RES_COVER_PIXELS
                and get_ffmpeg_binary() is not None
                and asset.frames_per_second > 0.0
            ):
                fps = max(1.0, float(asset.frames_per_second))
                max_idx = max(0, int(asset.frame_count) - 1)
                for candidate_idx in (max_idx // 2, int(asset.frame_count * 0.1)):
                    if self._stop_requested:
                        return None
                    fast_jpeg = extract_single_cover_ffmpeg_nokey(
                        asset=asset,
                        timestamp_sec=candidate_idx / fps,
                        max_width=job.max_width,
                        max_height=job.max_height,
                        quality=quality,
                        crop_to_fill=job.crop_to_fill,
                    )
                    if fast_jpeg:
                        return fast_jpeg

            max_idx = max(0, int(asset.frame_count) - 1)
            candidates = [
                min(max_idx, max(0, max_idx // 2)),
                min(max_idx, max(0, int(asset.frame_count * 0.1))),
                min(max_idx, max(0, int(asset.frame_count * 0.25))),
                0,
            ]
            seen: set[int] = set()
            fallback_bgr: np.ndarray | None = None
            chosen_bgr: np.ndarray | None = None
            for idx in candidates:
                if self._stop_requested:
                    return None
                if idx in seen:
                    continue
                seen.add(idx)
                decoded = capture_pool.read_frame_bgr(
                    file_path, idx, is_cancelled=lambda: self._stop_requested
                )
                if decoded is None:
                    continue
                if fallback_bgr is None:
                    fallback_bgr = decoded
                if not is_near_black_bgr(decoded):
                    chosen_bgr = decoded
                    break
            frame_bgr = chosen_bgr if chosen_bgr is not None else fallback_bgr
        else:
            sample_frame = max(0, int(job.frame_index))
            frame_bgr = capture_pool.read_frame_bgr(
                file_path, sample_frame, is_cancelled=lambda: self._stop_requested
            )
            if frame_bgr is None and sample_frame != 0:
                frame_bgr = capture_pool.read_frame_bgr(
                    file_path, 0, is_cancelled=lambda: self._stop_requested
                )

        if frame_bgr is None:
            return None
        encoded = encode_bgr_to_jpeg(
            frame_bgr,
            max_width=job.max_width,
            max_height=job.max_height,
            crop_to_fill=job.crop_to_fill,
            quality=quality,
        )
        return encoded if encoded else None

    def _run_card_loop(self) -> None:
        while True:
            with self._card_cond:
                while not self._card_queue and not self._stop_requested:
                    self._card_cond.wait()
                if self._stop_requested:
                    return
                job = self._card_queue.pop()
                self._card_keys.discard(job.dedup_key)
                quality = self._jpeg_quality

            try:
                jpeg_bytes = job.project_repo.get_cached_thumbnail(
                    job.asset.id, job.frame_index, job.max_width
                )
                if jpeg_bytes is None:
                    if self._owns_pools:
                        jpeg_bytes = self._extract_owned_card_jpeg(job, quality)
                    elif self._card_pool is not None:
                        sample_idx = None if job.frame_index < 0 else job.frame_index
                        jpeg_bytes = extract_asset_thumbnail_jpeg(
                            source_pool=self._card_pool,
                            asset=job.asset,
                            max_width=job.max_width,
                            max_height=job.max_height,
                            frame_index=sample_idx,
                            crop_to_fill=job.crop_to_fill,
                            quality=quality,
                        )
                    if jpeg_bytes:
                        job.project_repo.put_cached_thumbnail(
                            job.asset.id, job.frame_index, job.max_width, jpeg_bytes
                        )

                if jpeg_bytes and self._on_thumbnail_ready is not None:
                    self._on_thumbnail_ready(
                        job.asset.id, job.frame_index, job.max_width, jpeg_bytes
                    )
            except Exception as exc:
                logger.warning(
                    "Card thumbnail extraction failed for %s: %s",
                    job.asset.file_path,
                    exc,
                )

    # --- Parallel Hybrid Timeline Strip Worker --------------------------------

    def _run_timeline_loop(self) -> None:
        while True:
            with self._timeline_cond:
                while not self._pending_lane_batches and not self._stop_requested:
                    self._timeline_cond.wait()
                if self._stop_requested:
                    return
                lane_id, batch = self._pending_lane_batches.popitem(last=True)

            generation, project_repo, raw_requests = batch
            if not self._is_lane_generation_current(lane_id, generation):
                continue

            with self._card_cond:
                quality = self._jpeg_quality

            # Deduplicate and group by (asset_id, max_width) preserving clip order,
            # sorting each group's target frames ascending for fast forward decoding.
            grouped: OrderedDict[tuple[str, int], list[TimelineThumbnailRequest]] = (
                OrderedDict()
            )
            seen_keys: set[tuple[str, int, int]] = set()
            for req in raw_requests:
                dedup = (req.asset.id, req.frame_index, req.max_width)
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                grouped.setdefault((req.asset.id, req.max_width), []).append(req)

            for group_reqs in grouped.values():
                group_reqs.sort(key=lambda r: r.frame_index)

            db_lock = threading.Lock()
            pending_db_writes: list[tuple[str, int, int, bytes]] = []

            def _flush_db_writes(force: bool = False) -> None:
                batch_to_write: list[tuple[str, int, int, bytes]] = []
                with db_lock:
                    if not pending_db_writes:
                        return
                    if not force and len(pending_db_writes) < _SQLITE_BATCH_FLUSH_SIZE:
                        return
                    batch_to_write = list(pending_db_writes)
                    pending_db_writes.clear()
                if batch_to_write:
                    try:
                        project_repo.put_cached_thumbnails_batch(batch_to_write)
                    except Exception as exc:
                        logger.warning("Failed to flush thumbnail cache batch: %s", exc)

            def _deliver_decoded_tile(
                req: TimelineThumbnailRequest,
                jpeg_bytes: bytes,
            ) -> None:
                if not jpeg_bytes:
                    return
                with db_lock:
                    pending_db_writes.append(
                        (req.asset.id, req.frame_index, req.max_width, jpeg_bytes)
                    )
                if (
                    self._is_lane_generation_current(lane_id, generation)
                    and self._on_thumbnail_ready is not None
                ):
                    self._on_thumbnail_ready(
                        req.asset.id, req.frame_index, req.max_width, jpeg_bytes
                    )
                self._mark_lane_key_done(
                    lane_id, generation, (req.asset.id, req.frame_index, req.max_width)
                )
                _flush_db_writes(force=False)

            def _is_cancelled() -> bool:
                return not self._is_lane_generation_current(lane_id, generation)

            try:
                for (_asset_id, width), group_reqs in grouped.items():
                    if _is_cancelled():
                        break
                    asset = group_reqs[0].asset

                    # Phase A: Single-query SQLite range prefetch for this (asset, width).
                    min_f = min(
                        max(
                            0,
                            r.frame_index
                            - (r.tolerance_frames if asset.kind == "video" else 0),
                        )
                        for r in group_reqs
                    )
                    max_f = max(
                        r.frame_index
                        + (r.tolerance_frames if asset.kind == "video" else 0)
                        for r in group_reqs
                    )
                    cached_frames: list[int] = []
                    cached_blobs: list[bytes] = []
                    try:
                        cached_rows = project_repo.get_cached_thumbnails_range(
                            asset.id, width, min_f, max_f
                        )
                        cached_frames = [row[0] for row in cached_rows]
                        cached_blobs = [row[1] for row in cached_rows]
                    except Exception as exc:
                        logger.warning(
                            "Range thumbnail cache lookup failed for %s: %s",
                            asset.file_path,
                            exc,
                        )

                    missing_reqs: list[TimelineThumbnailRequest] = []
                    for req in group_reqs:
                        if _is_cancelled():
                            break
                        tol = req.tolerance_frames if asset.kind == "video" else 0
                        hit = _match_cached_thumbnail(
                            cached_frames, cached_blobs, req.frame_index, tol
                        )
                        if hit is not None:
                            cached_frame, cached_bytes = hit
                            if (
                                self._is_lane_generation_current(lane_id, generation)
                                and self._on_thumbnail_ready is not None
                            ):
                                self._on_thumbnail_ready(
                                    req.asset.id,
                                    cached_frame,
                                    req.max_width,
                                    cached_bytes,
                                )
                            self._mark_lane_key_done(
                                lane_id,
                                generation,
                                (req.asset.id, req.frame_index, req.max_width),
                            )
                        else:
                            missing_reqs.append(req)

                    if not missing_reqs or _is_cancelled():
                        continue

                    # Phase B: Decode uncached tiles.
                    if not self._owns_pools and self._timeline_pool is not None:
                        for req in missing_reqs:
                            if _is_cancelled():
                                break
                            try:
                                frame_rgb = self._timeline_pool.read_frame_rgb(
                                    req.asset, req.frame_index
                                )
                                if frame_rgb is None or _is_cancelled():
                                    continue
                                jpeg_bytes = encode_rgb_to_jpeg(
                                    frame_rgb,
                                    max_width=req.max_width,
                                    max_height=req.max_height,
                                    crop_to_fill=False,
                                    quality=quality,
                                )
                                _deliver_decoded_tile(req, jpeg_bytes)
                            except Exception as exc:
                                logger.warning(
                                    "Timeline thumbnail failed for %s@%d: %s",
                                    req.asset.file_path,
                                    req.frame_index,
                                    exc,
                                )
                        continue

                    if asset.kind == "image":
                        try:
                            req0 = missing_reqs[0]
                            frame_bgr = read_image_thumbnail_bgr(
                                Path(asset.file_path), req0.max_width, req0.max_height
                            )
                            if frame_bgr is not None and not _is_cancelled():
                                jpeg_bytes = encode_bgr_to_jpeg(
                                    frame_bgr,
                                    max_width=req0.max_width,
                                    max_height=req0.max_height,
                                    crop_to_fill=False,
                                    quality=quality,
                                )
                                for req in missing_reqs:
                                    _deliver_decoded_tile(req, jpeg_bytes)
                        except Exception as exc:
                            logger.warning(
                                "Image timeline thumbnail failed for %s: %s",
                                asset.file_path,
                                exc,
                            )
                        continue

                    self._decode_video_group_parallel(
                        asset=asset,
                        missing_reqs=missing_reqs,
                        lane_id=lane_id,
                        generation=generation,
                        quality=quality,
                        deliver_tile=_deliver_decoded_tile,
                        is_cancelled=_is_cancelled,
                    )
            finally:
                _flush_db_writes(force=True)
                with self._timeline_cond:
                    if (
                        self._lane_generations.get(lane_id) == generation
                        and lane_id not in self._pending_lane_batches
                    ):
                        self._active_lane_keys.pop(lane_id, None)
                        self._active_lane_repo.pop(lane_id, None)

    def _decode_video_group_parallel(
        self,
        *,
        asset: MediaAsset,
        missing_reqs: Sequence[TimelineThumbnailRequest],
        lane_id: str,
        generation: int,
        quality: int,
        deliver_tile: Callable[[TimelineThumbnailRequest, bytes], None],
        is_cancelled: Callable[[], bool],
    ) -> None:
        """Decode uncached video tiles via hybrid FFmpeg keyframe chunks or parallel OpenCV."""
        executor = self._strip_executor
        capture_pool = self._timeline_capture_pool
        if executor is None or capture_pool is None:
            return

        file_path = Path(asset.file_path)
        sorted_frames = [req.frame_index for req in missing_reqs]
        min_tol = min(req.tolerance_frames for req in missing_reqs)
        use_ffmpeg = should_use_ffmpeg_keyframe_fast_path(
            asset, sorted_frames, min_tol
        )

        def _decode_opencv_list(reqs: Sequence[TimelineThumbnailRequest]) -> None:
            for req in reqs:
                if is_cancelled():
                    break
                try:
                    frame_bgr = capture_pool.read_frame_bgr(
                        file_path, req.frame_index, is_cancelled=is_cancelled
                    )
                    if frame_bgr is None or is_cancelled():
                        continue
                    jpeg_bytes = encode_bgr_to_jpeg(
                        frame_bgr,
                        max_width=req.max_width,
                        max_height=req.max_height,
                        crop_to_fill=False,
                        quality=quality,
                    )
                    deliver_tile(req, jpeg_bytes)
                except Exception as exc:
                    logger.warning(
                        "Timeline thumbnail failed for %s@%d: %s",
                        req.asset.file_path,
                        req.frame_index,
                        exc,
                    )

        def _decode_ffmpeg_chunk(reqs: Sequence[TimelineThumbnailRequest]) -> None:
            if is_cancelled() or not reqs:
                return
            req_by_frame = {req.frame_index: req for req in reqs}
            frame_list = [req.frame_index for req in reqs]
            max_w = reqs[0].max_width
            max_h = reqs[0].max_height

            def _on_ffmpeg_jpeg(frame_idx: int, jpeg_bytes: bytes) -> None:
                matched_req = req_by_frame.get(frame_idx)
                if matched_req is not None and not is_cancelled():
                    deliver_tile(matched_req, jpeg_bytes)

            completed = extract_video_chunk_ffmpeg_nokey(
                asset=asset,
                frame_indices=frame_list,
                max_width=max_w,
                max_height=max_h,
                quality=quality,
                on_jpeg=_on_ffmpeg_jpeg,
                is_cancelled=is_cancelled,
                register_proc=lambda proc: self._register_lane_proc(
                    lane_id, generation, proc
                ),
                unregister_proc=lambda proc: self._unregister_lane_proc(lane_id, proc),
            )
            if is_cancelled():
                return
            remaining = [req for req in reqs if req.frame_index not in completed]
            if remaining:
                _decode_opencv_list(remaining)

        if use_ffmpeg:
            chunks = split_contiguous_chunks(
                missing_reqs,
                self._ffmpeg_chunk_workers,
                max_chunk_size=_FFMPEG_MAX_CHUNK_INPUTS,
            )
            worker_fn = _decode_ffmpeg_chunk
        else:
            chunks = split_contiguous_chunks(missing_reqs, self._strip_worker_count)
            worker_fn = _decode_opencv_list

        if len(chunks) == 1:
            worker_fn(chunks[0])
            return

        futures: list[Future[None]] = [
            executor.submit(worker_fn, chunk) for chunk in chunks
        ]
        for fut in futures:
            try:
                fut.result()
            except Exception as exc:
                logger.warning("Parallel timeline thumbnail chunk error: %s", exc)
