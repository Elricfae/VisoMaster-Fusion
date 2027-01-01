"""Persistent CPU OpenCV thumbnail encoder with card and generation-stamped strip workers.

Decodes exact video frames via single-threaded CPU OpenCV handles (no FFmpeg
subprocesses, no keyframe snapping, and zero NVDEC GPU contention) and batches
SQLite cache writes so timeline strips populate rapidly left-to-right.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from app.core.models import MediaAsset
from app.media.frame_source import MediaSourcePool
from app.storage.project_repo import ProjectRepository

logger = logging.getLogger(__name__)

ThumbnailReadyCallback = Callable[[str, int, int, bytes], None]

_SQLITE_BATCH_FLUSH_SIZE = 8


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
    source_height, source_width = frame_rgb.shape[:2]
    if source_height <= 0 or source_width <= 0:
        return b""

    if crop_to_fill:
        scale = max(max_width / float(source_width), max_height / float(source_height))
        scaled_w = max(max_width, int(round(source_width * scale)))
        scaled_h = max(max_height, int(round(source_height * scale)))
        resized_rgb = cv2.resize(
            frame_rgb,
            (scaled_w, scaled_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        crop_x = max(0, (scaled_w - max_width) // 2)
        crop_y = max(0, (scaled_h - max_height) // 2)
        target_rgb = resized_rgb[
            crop_y : crop_y + max_height, crop_x : crop_x + max_width
        ]
    else:
        scale = min(
            1.0,
            min(max_width / float(source_width), max_height / float(source_height)),
        )
        scaled_w = max(1, int(round(source_width * scale)))
        scaled_h = max(1, int(round(source_height * scale)))
        target_rgb = (
            cv2.resize(frame_rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame_rgb
        )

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
    """Decode one exact frame from ``asset`` via CPU OpenCV and return JPEG bytes."""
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


@dataclass(frozen=True)
class TimelineThumbnailRequest:
    """One visible timeline strip tile request for batch OpenCV extraction."""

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
    """Dual-thread CPU OpenCV thumbnail extractor for Media Bin cards and timeline strips."""

    def __init__(
        self,
        source_pool: MediaSourcePool | None = None,
        on_thumbnail_ready: ThumbnailReadyCallback | None = None,
        jpeg_quality: int = 80,
        max_queue_size: int = 48,
    ) -> None:
        self._owns_pools = source_pool is None
        if source_pool is not None:
            self._card_pool = source_pool
            self._timeline_pool = source_pool
        else:
            self._card_pool = MediaSourcePool(
                max_open_videos=2,
                decoder_backend="opencv",
                opencv_threads=1,
                thumbnail_mode=True,
            )
            self._timeline_pool = MediaSourcePool(
                max_open_videos=4,
                decoder_backend="opencv",
                opencv_threads=1,
                thumbnail_mode=True,
            )

        self._on_thumbnail_ready = on_thumbnail_ready
        self._jpeg_quality = max(50, min(95, int(jpeg_quality)))
        self._max_queue_size = max(8, int(max_queue_size))
        self._stop_requested = False

        # Media Bin cover card queue (LIFO, deduplicated).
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

        self._card_thread = threading.Thread(
            target=self._run_card_loop, name="VisoMasterCardThumbWorker", daemon=True
        )
        self._timeline_thread = threading.Thread(
            target=self._run_timeline_loop,
            name="VisoMasterTimelineThumbWorker",
            daemon=True,
        )
        self._card_thread.start()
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
        """Supersede any active strip pass for ``lane_id`` without cancelling other lanes."""
        with self._timeline_cond:
            generation = self._lane_generations.get(lane_id, 0)
            if self._stop_requested:
                return generation
            generation += 1
            self._lane_generations[lane_id] = generation
            if requests:
                self._pending_lane_batches[lane_id] = (
                    generation,
                    project_repo,
                    tuple(requests),
                )
                self._pending_lane_batches.move_to_end(lane_id)
                self._timeline_cond.notify()
            else:
                self._pending_lane_batches.pop(lane_id, None)
            return generation

    def clear_timeline_pending(self, lane_id: str | None = None) -> None:
        """Cancel active/queued strip extraction for one ``lane_id`` or all lanes."""
        with self._timeline_cond:
            if lane_id is None:
                for key in list(self._lane_generations.keys()):
                    self._lane_generations[key] += 1
                self._pending_lane_batches.clear()
            else:
                self._lane_generations[lane_id] = (
                    self._lane_generations.get(lane_id, 0) + 1
                )
                self._pending_lane_batches.pop(lane_id, None)

    def clear_pending(self) -> None:
        """Cancel all queued card cover and timeline strip jobs."""
        with self._card_cond:
            self._card_queue.clear()
            self._card_keys.clear()
        self.clear_timeline_pending()

    def shutdown(self, timeout_seconds: float = 2.0) -> None:
        """Stop both background threads cleanly and close owned decoder pools."""
        self._stop_requested = True
        with self._card_cond:
            self._card_queue.clear()
            self._card_keys.clear()
            self._card_cond.notify_all()
        with self._timeline_cond:
            for key in list(self._lane_generations.keys()):
                self._lane_generations[key] += 1
            self._pending_lane_batches.clear()
            self._timeline_cond.notify_all()

        if self._card_thread.is_alive():
            self._card_thread.join(timeout=timeout_seconds)
        if self._timeline_thread.is_alive():
            self._timeline_thread.join(timeout=timeout_seconds)

        if self._owns_pools:
            self._card_pool.close_all()
            self._timeline_pool.close_all()

    def _is_lane_generation_current(self, lane_id: str, generation: int) -> bool:
        with self._timeline_cond:
            return (
                not self._stop_requested
                and self._lane_generations.get(lane_id) == generation
            )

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

            # Deduplicate and group by asset (preserving clip encounter order) while
            # sorting each asset's target frames ascending for fast forward decoding.
            grouped: OrderedDict[str, list[TimelineThumbnailRequest]] = OrderedDict()
            seen_keys: set[tuple[str, int, int]] = set()
            for req in raw_requests:
                dedup = (req.asset.id, req.frame_index, req.max_width)
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                grouped.setdefault(req.asset.id, []).append(req)

            ordered_requests: list[TimelineThumbnailRequest] = []
            for asset_reqs in grouped.values():
                asset_reqs.sort(key=lambda r: r.frame_index)
                ordered_requests.extend(asset_reqs)

            pending_db_writes: list[tuple[str, int, int, bytes]] = []
            try:
                for req in ordered_requests:
                    if not self._is_lane_generation_current(lane_id, generation):
                        break

                    try:
                        if req.asset.kind == "video" and req.tolerance_frames > 0:
                            nearest = project_repo.get_nearest_cached_thumbnail(
                                req.asset.id,
                                req.frame_index,
                                req.max_width,
                                req.tolerance_frames,
                            )
                            if nearest is not None:
                                cached_frame, cached_bytes = nearest
                                if (
                                    self._is_lane_generation_current(
                                        lane_id, generation
                                    )
                                    and self._on_thumbnail_ready is not None
                                ):
                                    self._on_thumbnail_ready(
                                        req.asset.id,
                                        cached_frame,
                                        req.max_width,
                                        cached_bytes,
                                    )
                                continue
                        else:
                            cached_exact = project_repo.get_cached_thumbnail(
                                req.asset.id, req.frame_index, req.max_width
                            )
                            if cached_exact is not None:
                                if (
                                    self._is_lane_generation_current(
                                        lane_id, generation
                                    )
                                    and self._on_thumbnail_ready is not None
                                ):
                                    self._on_thumbnail_ready(
                                        req.asset.id,
                                        req.frame_index,
                                        req.max_width,
                                        cached_exact,
                                    )
                                continue

                        if not self._is_lane_generation_current(lane_id, generation):
                            break

                        frame_rgb = self._timeline_pool.read_frame_rgb(
                            req.asset, req.frame_index
                        )
                        if frame_rgb is None:
                            continue
                        if not self._is_lane_generation_current(lane_id, generation):
                            break

                        jpeg_bytes = encode_rgb_to_jpeg(
                            frame_rgb,
                            max_width=req.max_width,
                            max_height=req.max_height,
                            crop_to_fill=False,
                            quality=quality,
                        )
                        if not jpeg_bytes:
                            continue

                        pending_db_writes.append(
                            (req.asset.id, req.frame_index, req.max_width, jpeg_bytes)
                        )
                        if (
                            self._is_lane_generation_current(lane_id, generation)
                            and self._on_thumbnail_ready is not None
                        ):
                            self._on_thumbnail_ready(
                                req.asset.id,
                                req.frame_index,
                                req.max_width,
                                jpeg_bytes,
                            )

                        if len(pending_db_writes) >= _SQLITE_BATCH_FLUSH_SIZE:
                            project_repo.put_cached_thumbnails_batch(pending_db_writes)
                            pending_db_writes.clear()
                    except Exception as exc:
                        logger.warning(
                            "Timeline thumbnail failed for %s@%d: %s",
                            req.asset.file_path,
                            req.frame_index,
                            exc,
                        )
            finally:
                if pending_db_writes:
                    try:
                        project_repo.put_cached_thumbnails_batch(pending_db_writes)
                    except Exception as exc:
                        logger.warning("Failed to flush thumbnail cache batch: %s", exc)
