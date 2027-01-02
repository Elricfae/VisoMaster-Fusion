"""Unified cross-platform media probing, NVDEC/OpenCV decoder pool, and webcam capture."""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.core.console import log_info
from app.core.models import MediaAsset
from app.media.media_probe import (
    BT601_TO_BT709_BGR,
    has_bt709_colors,
    nvdec_skip_reason_for_path,
    nvdec_skip_reason_from_probe,
    probe_video_info,
)
from app.media.nv_decoder import NvVideoHandle, is_nvdec_available

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
)
VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
)

_FORWARD_GRAB_MAX_STEP = 6
_MAX_CONCURRENT_NVDEC_HANDLES = 2


@dataclass(frozen=True)
class GpuDecoderStats:
    """Telemetry describing one active NVDEC hardware video decoder in VRAM."""

    file_name: str
    file_path: str
    width: int
    height: int
    gpu_id: int
    estimated_vram_mb: int


class _VideoHandleProtocol(Protocol):
    """Common interface implemented by both NVDEC and OpenCV video handles."""

    lock: threading.RLock

    @property
    def is_closed(self) -> bool: ...
    def read_frame_rgb(self, target_frame_index: int) -> np.ndarray | None: ...
    def read_frame_with_pts(
        self, target_frame_index: int
    ) -> tuple[np.ndarray | None, float | None]: ...
    def close(self) -> None: ...


def normalize_media_path(file_path: str | Path) -> str:
    """Return a canonical OS-normalized path key for duplicate detection."""
    return os.path.normcase(os.path.normpath(os.path.abspath(str(file_path))))


def fit_frame_to_canvas(
    frame_rgb: np.ndarray, canvas_width: int, canvas_height: int
) -> np.ndarray:
    """Fit ``frame_rgb`` inside ``(canvas_height, canvas_width, 3)`` preserving aspect."""
    source_height, source_width = frame_rgb.shape[:2]
    if source_width == canvas_width and source_height == canvas_height:
        return frame_rgb

    scale = min(
        canvas_width / float(max(1, source_width)),
        canvas_height / float(max(1, source_height)),
    )
    scaled_width = max(1, int(round(source_width * scale)))
    scaled_height = max(1, int(round(source_height * scale)))

    # Use INTER_AREA for crisp downscaling and INTER_LANCZOS4 for sharp upscaling.
    resized_rgb = cv2.resize(
        frame_rgb,
        (scaled_width, scaled_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4,
    )
    canvas: np.ndarray = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    offset_x = (canvas_width - scaled_width) // 2
    offset_y = (canvas_height - scaled_height) // 2
    canvas[offset_y : offset_y + scaled_height, offset_x : offset_x + scaled_width] = (
        resized_rgb
    )
    return canvas


def _open_cv_capture(
    file_path: Path,
    *,
    decode_threads: int = 0,
    open_timeout_ms: int | None = None,
    read_timeout_ms: int | None = None,
) -> cv2.VideoCapture:
    """Open ``cv2.VideoCapture`` with optional FFmpeg thread/timeout hints and auto-rotation."""
    params: list[int] = []
    if decode_threads > 0 and hasattr(cv2, "CAP_PROP_N_THREADS"):
        params.extend([int(cv2.CAP_PROP_N_THREADS), int(decode_threads)])
    if open_timeout_ms is not None and hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        params.extend([int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), int(open_timeout_ms)])
    if read_timeout_ms is not None and hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        params.extend([int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), int(read_timeout_ms)])

    capture = (
        cv2.VideoCapture(str(file_path), cv2.CAP_FFMPEG, params)
        if params
        else cv2.VideoCapture(str(file_path))
    )
    if capture.isOpened() and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture


def probe_media_file(
    file_path: Path, default_image_duration_sec: float = 3.0
) -> MediaAsset:
    """Inspect a still image or video file quickly (falling back to ffprobe only on bogus FPS/count)."""
    resolved_path = Path(file_path)
    try:
        stat_info = resolved_path.stat()
        file_meta = {
            "file_size_bytes": int(stat_info.st_size),
            "file_mtime": float(stat_info.st_mtime),
        }
    except OSError:
        file_meta = {"file_size_bytes": 0, "file_mtime": 0.0}

    suffix = resolved_path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        from PIL import Image, ImageOps

        with Image.open(resolved_path) as image:
            transposed = ImageOps.exif_transpose(image) or image
            width, height = transposed.size
        default_frames = max(1, int(round(max(0.1, default_image_duration_sec) * 30.0)))
        return MediaAsset(
            kind="image",
            file_path=str(resolved_path),
            width=width,
            height=height,
            frames_per_second=30.0,
            frame_count=default_frames,
            has_audio=False,
            metadata=file_meta,
        )

    capture = _open_cv_capture(resolved_path, decode_threads=1, open_timeout_ms=5000)
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
        raw_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    fps_invalid = not math.isfinite(raw_fps) or not (1.0 <= raw_fps <= 240.0)
    count_invalid = raw_frame_count <= 1
    dims_invalid = width <= 0 or height <= 0
    fps = 30.0 if fps_invalid else raw_fps
    frame_count = max(1, raw_frame_count)

    # Guard VFR MKV/WebM files where OpenCV reports 1000 fps or -1/0 frames.
    if fps_invalid or count_invalid or dims_invalid:
        probe_info = probe_video_info(resolved_path)
        if probe_info.probed:
            if dims_invalid and probe_info.width > 0 and probe_info.height > 0:
                if probe_info.rotation in (90, 270):
                    width, height = probe_info.height, probe_info.width
                else:
                    width, height = probe_info.width, probe_info.height
            if fps_invalid and 1.0 <= probe_info.avg_fps <= 240.0:
                fps = probe_info.avg_fps
            if count_invalid and probe_info.duration_sec > 0.0:
                frame_count = max(1, int(round(probe_info.duration_sec * fps)))

    # Audio stream presence is verified lazily via cached ffprobe on playback start.
    return MediaAsset(
        kind="video",
        file_path=str(resolved_path),
        width=width,
        height=height,
        frames_per_second=fps,
        frame_count=frame_count,
        has_audio=True,
        metadata=file_meta,
    )


class WebcamSource:
    """Live camera capture returning RGB frames through the same media contract."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = int(device_index)
        self._capture: cv2.VideoCapture | None = None
        self._open_device()

    def _open_device(self) -> None:
        if sys.platform == "win32":
            capture = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
            if capture.isOpened():
                self._capture = capture
                return
            capture.release()

        capture = cv2.VideoCapture(self.device_index)
        if capture.isOpened():
            self._capture = capture
        else:
            capture.release()
            self._capture = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def read_rgb(self) -> np.ndarray | None:
        if not self.is_open or self._capture is None:
            return None
        ok, frame_bgr = self._capture.read()
        if not ok or frame_bgr is None:
            return None
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class _OpenCvVideoHandle:
    """Thread-safe ``cv2.VideoCapture`` wrapper with PTS, forward-grab, and BT.709."""

    def __init__(
        self,
        file_path: Path,
        decode_threads: int = 0,
        *,
        apply_bt709: bool = False,
        open_timeout_ms: int | None = None,
        read_timeout_ms: int | None = None,
    ) -> None:
        self.lock = threading.RLock()
        self._closed = False
        self._apply_bt709 = bool(apply_bt709)
        self.capture = _open_cv_capture(
            file_path,
            decode_threads=decode_threads,
            open_timeout_ms=open_timeout_ms,
            read_timeout_ms=read_timeout_ms,
        )
        self.next_frame_index = 0

    @property
    def is_closed(self) -> bool:
        return self._closed

    def read_frame_with_pts(
        self, target_frame_index: int
    ) -> tuple[np.ndarray | None, float | None]:
        """Decode ``target_frame_index`` and return ``(rgb_frame, pts_seconds_or_none)``."""
        with self.lock:
            if self._closed or not self.capture.isOpened():
                return None, None

            clamped_target = max(0, int(target_frame_index))
            delta = clamped_target - self.next_frame_index
            if self.next_frame_index >= 0 and 0 < delta <= _FORWARD_GRAB_MAX_STEP:
                grab_ok = True
                for _ in range(delta):
                    if not self.capture.grab():
                        grab_ok = False
                        break
                if not grab_ok:
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, float(clamped_target))
            elif delta != 0:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, float(clamped_target))

            ok, frame_bgr = self.capture.read()
            if not ok or frame_bgr is None:
                self.next_frame_index = -1
                return None, None

            pos_msec = float(self.capture.get(cv2.CAP_PROP_POS_MSEC))
            pts_sec: float | None = None
            if math.isfinite(pos_msec) and (
                pos_msec > 0.0 or (clamped_target == 0 and pos_msec >= 0.0)
            ):
                pts_sec = pos_msec / 1000.0

            self.next_frame_index = clamped_target + 1
            if self._apply_bt709 and frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
                frame_bgr = cv2.transform(frame_bgr, BT601_TO_BT709_BGR)
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), pts_sec

    def read_frame_rgb(self, target_frame_index: int) -> np.ndarray | None:
        frame_rgb, _pts = self.read_frame_with_pts(target_frame_index)
        return frame_rgb

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
            self.capture.release()


class MediaSourcePool:
    """Thread-safe LRU cache of decoded still images and NVDEC/OpenCV video decoders."""

    def __init__(
        self,
        max_open_videos: int = 6,
        max_cached_images: int = 24,
        decoder_backend: str = "auto",
        gpu_id: int = 0,
        opencv_threads: int = 0,
        thumbnail_mode: bool = False,
    ) -> None:
        self._max_open_videos = max(1, int(max_open_videos))
        self._max_cached_images = max(4, int(max_cached_images))
        self._decoder_backend = decoder_backend
        self._gpu_id = self._clamp_cuda_gpu_id(gpu_id)
        self._opencv_threads = 1 if thumbnail_mode else max(0, int(opencv_threads))
        self._thumbnail_mode = thumbnail_mode
        self._pool_lock = threading.RLock()
        self._video_handles: OrderedDict[str, _VideoHandleProtocol] = OrderedDict()
        self._image_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    @staticmethod
    def _clamp_cuda_gpu_id(gpu_id: int) -> int:
        """Clamp ``gpu_id`` to installed CUDA device count so NVDEC never gets an invalid ordinal."""
        try:
            import torch

            if torch.cuda.is_available():
                count = int(torch.cuda.device_count())
                if count > 0:
                    return max(0, min(count - 1, int(gpu_id)))
        except Exception:
            pass
        return 0

    def configure(
        self,
        *,
        max_open_videos: int,
        decoder_backend: str,
        gpu_id: int,
        opencv_threads: int,
    ) -> None:
        """Apply updated decoder settings live, reopening handles cleanly on change."""
        safe_gpu_id = self._clamp_cuda_gpu_id(gpu_id)
        handles_to_close: list[_VideoHandleProtocol] = []
        with self._pool_lock:
            needs_reset = (
                decoder_backend != self._decoder_backend
                or safe_gpu_id != self._gpu_id
                or opencv_threads != self._opencv_threads
            )
            self._max_open_videos = max(1, int(max_open_videos))
            self._decoder_backend = decoder_backend
            self._gpu_id = safe_gpu_id
            if not self._thumbnail_mode:
                self._opencv_threads = max(0, int(opencv_threads))
            if needs_reset:
                handles_to_close = list(self._video_handles.values())
                self._video_handles.clear()
            else:
                while len(self._video_handles) > self._max_open_videos:
                    _, evicted = self._video_handles.popitem(last=False)
                    handles_to_close.append(evicted)

        for handle in handles_to_close:
            handle.close()

    def read_frame_with_pts(
        self, asset: MediaAsset, source_frame_index: int = 0
    ) -> tuple[np.ndarray | None, float | None]:
        """Decode one RGB frame + optional container PTS seconds from ``asset``."""
        file_path = Path(asset.file_path)
        if not file_path.is_file():
            return None, None

        cache_key = str(file_path)
        if asset.kind == "image":
            return self._read_cached_image(cache_key, file_path), None
        return self._read_cached_video_frame_with_pts(
            cache_key, file_path, source_frame_index
        )

    def read_frame_rgb(
        self, asset: MediaAsset, source_frame_index: int = 0
    ) -> np.ndarray | None:
        """Decode one RGB uint8 frame from an image or video ``MediaAsset``."""
        frame_rgb, _pts = self.read_frame_with_pts(asset, source_frame_index)
        return frame_rgb

    def _read_cached_image(self, cache_key: str, file_path: Path) -> np.ndarray | None:
        with self._pool_lock:
            cached_rgb = self._image_cache.get(cache_key)
            if cached_rgb is not None:
                self._image_cache.move_to_end(cache_key)
                return cached_rgb

        try:
            from PIL import Image, ImageOps

            with Image.open(file_path) as image:
                transposed = ImageOps.exif_transpose(image) or image
                rgb_array = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            logger.warning("Failed to decode image %s: %s", file_path, exc)
            return None

        with self._pool_lock:
            self._image_cache[cache_key] = rgb_array
            self._image_cache.move_to_end(cache_key)
            while len(self._image_cache) > self._max_cached_images:
                self._image_cache.popitem(last=False)
        return rgb_array

    def _open_video_handle(self, file_path: Path) -> _VideoHandleProtocol:
        """Open NVDEC hardware decoder when compatible/available, else OpenCV."""
        if self._thumbnail_mode:
            return _OpenCvVideoHandle(
                file_path,
                decode_threads=1,
                apply_bt709=False,
                open_timeout_ms=5000,
                read_timeout_ms=5000,
            )

        with self._pool_lock:
            backend = self._decoder_backend
            gpu_id = self._gpu_id
            opencv_threads = self._opencv_threads

        want_nvdec = backend in ("auto", "nvdec") and is_nvdec_available()
        ext_skip_reason = nvdec_skip_reason_for_path(file_path)
        probe_info = probe_video_info(file_path)

        if want_nvdec:
            skip_reason = ext_skip_reason or nvdec_skip_reason_from_probe(probe_info)
            if skip_reason is not None:
                logger.info(
                    "Skipping NVDEC for %s (%s); using OpenCV.",
                    file_path.name,
                    skip_reason,
                )
            else:
                try:
                    return NvVideoHandle(
                        file_path, gpu_id=gpu_id, probe_info=probe_info
                    )
                except Exception as exc:
                    logger.info(
                        "NVDEC unavailable for %s (%s); falling back to OpenCV.",
                        file_path.name,
                        exc,
                    )

        return _OpenCvVideoHandle(
            file_path,
            decode_threads=opencv_threads,
            apply_bt709=has_bt709_colors(probe_info),
            open_timeout_ms=5000,
            read_timeout_ms=5000,
        )

    def _acquire_video_handle(
        self, cache_key: str, file_path: Path
    ) -> _VideoHandleProtocol:
        """Fetch or create a video handle without holding ``_pool_lock`` during open/close."""
        with self._pool_lock:
            existing = self._video_handles.get(cache_key)
            if existing is not None and not existing.is_closed:
                self._video_handles.move_to_end(cache_key)
                return existing

        new_handle = self._open_video_handle(file_path)
        evicted_handles: list[_VideoHandleProtocol] = []
        with self._pool_lock:
            existing = self._video_handles.get(cache_key)
            if existing is not None and not existing.is_closed:
                self._video_handles.move_to_end(cache_key)
                evicted_handles.append(new_handle)
                chosen = existing
            else:
                self._video_handles[cache_key] = new_handle
                self._video_handles.move_to_end(cache_key)
                # Cap concurrent NVDEC GPU handles so multi-clip timelines don't bloat VRAM.
                max_nvdec = min(_MAX_CONCURRENT_NVDEC_HANDLES, self._max_open_videos)
                nvdec_keys = [
                    key
                    for key, handle in self._video_handles.items()
                    if isinstance(handle, NvVideoHandle)
                ]
                while len(nvdec_keys) > max_nvdec:
                    oldest_key = nvdec_keys.pop(0)
                    evicted_nv = self._video_handles.pop(oldest_key, None)
                    if evicted_nv is not None:
                        evicted_handles.append(evicted_nv)
                while len(self._video_handles) > self._max_open_videos:
                    _, evicted = self._video_handles.popitem(last=False)
                    evicted_handles.append(evicted)
                chosen = new_handle

        for evicted in evicted_handles:
            evicted.close()
        return chosen

    def _read_cached_video_frame_with_pts(
        self, cache_key: str, file_path: Path, frame_index: int
    ) -> tuple[np.ndarray | None, float | None]:
        # Retry once if a handle was evicted by another thread right before reading.
        for _attempt in range(2):
            handle = self._acquire_video_handle(cache_key, file_path)
            try:
                with handle.lock:
                    if handle.is_closed:
                        continue
                    return handle.read_frame_with_pts(frame_index)
            except Exception as exc:
                if isinstance(handle, NvVideoHandle):
                    logger.warning(
                        "NVDEC read failed on %s (%s); switching to OpenCV.",
                        file_path.name,
                        exc,
                    )
                    probe_info = probe_video_info(file_path)
                    with self._pool_lock:
                        opencv_threads = self._opencv_threads
                    fallback = _OpenCvVideoHandle(
                        file_path,
                        decode_threads=opencv_threads,
                        apply_bt709=has_bt709_colors(probe_info),
                        open_timeout_ms=5000,
                        read_timeout_ms=5000,
                    )
                    with self._pool_lock:
                        if self._video_handles.get(cache_key) is handle:
                            self._video_handles[cache_key] = fallback
                            self._video_handles.move_to_end(cache_key)
                    handle.close()
                    return fallback.read_frame_with_pts(frame_index)
                return None, None
        return None, None

    def describe_gpu_decoders(self) -> list[GpuDecoderStats]:
        """Return telemetry for every currently open NVDEC hardware decoder."""
        stats: list[GpuDecoderStats] = []
        with self._pool_lock:
            handles = list(self._video_handles.values())
        for handle in handles:
            if isinstance(handle, NvVideoHandle) and not handle.is_closed:
                stats.append(
                    GpuDecoderStats(
                        file_name=handle.file_path.name,
                        file_path=str(handle.file_path),
                        width=handle.width,
                        height=handle.height,
                        gpu_id=handle.gpu_id,
                        estimated_vram_mb=handle.estimated_vram_mb,
                    )
                )
        return stats

    def release_gpu_decoders(self) -> int:
        """Close all open NVDEC hardware decoders immediately to reclaim VRAM."""
        to_close: list[NvVideoHandle] = []
        with self._pool_lock:
            for key in list(self._video_handles.keys()):
                handle = self._video_handles.get(key)
                if isinstance(handle, NvVideoHandle):
                    self._video_handles.pop(key, None)
                    to_close.append(handle)
        for handle in to_close:
            handle.close()
        if to_close:
            log_info(
                "NVDEC",
                f"Closed {len(to_close)} NVDEC GPU video decoder(s) to reclaim VRAM.",
            )
        return len(to_close)

    def close_all(self) -> None:
        """Close every cached video decoder and clear image caches."""
        with self._pool_lock:
            handles_to_close = list(self._video_handles.values())
            self._video_handles.clear()
            self._image_cache.clear()
        for handle in handles_to_close:
            handle.close()
