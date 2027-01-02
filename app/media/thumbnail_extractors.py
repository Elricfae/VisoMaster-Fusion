"""Low-level CPU OpenCV, Pillow draft, and batched FFmpeg keyframe thumbnail extractors.

Provides zero-copy BGR resizing/encoding, per-thread OpenCV capture pools with
extended forward-grab, and progressive MJPEG-streaming FFmpeg keyframe extraction
for high-resolution VR and wide-span video timelines.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np

from app.core.models import MediaAsset
from app.media.frame_source import _open_cv_capture

logger = logging.getLogger(__name__)

T = TypeVar("T")

_FFMPEG_BIN_LOCK = threading.Lock()
_FFMPEG_BIN_CHECKED = False
_FFMPEG_BIN_PATH: str | None = None

_HIGH_RES_PIXEL_THRESHOLD = 3840 * 1920
_FFMPEG_HIGH_RES_MIN_GAP = 60
_FFMPEG_HIGH_RES_MIN_TOL = 30
_FFMPEG_STD_MIN_GAP = 90
_FFMPEG_STD_MIN_TOL = 45
_JPEG_DRAFT_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".mpo"})


def get_ffmpeg_binary() -> str | None:
    """Return cached path to the ``ffmpeg`` executable, or ``None`` if unavailable."""
    global _FFMPEG_BIN_CHECKED, _FFMPEG_BIN_PATH
    with _FFMPEG_BIN_LOCK:
        if not _FFMPEG_BIN_CHECKED:
            _FFMPEG_BIN_PATH = shutil.which("ffmpeg")
            _FFMPEG_BIN_CHECKED = True
        return _FFMPEG_BIN_PATH


def resize_frame(
    frame: np.ndarray,
    max_width: int,
    max_height: int,
    *,
    crop_to_fill: bool = False,
) -> np.ndarray | None:
    """Resize an RGB or BGR image array (aspect-fit or center-crop) to target bounds."""
    source_height, source_width = frame.shape[:2]
    if source_height <= 0 or source_width <= 0 or max_width <= 0 or max_height <= 0:
        return None

    if crop_to_fill:
        scale = max(max_width / float(source_width), max_height / float(source_height))
        scaled_w = max(max_width, int(round(source_width * scale)))
        scaled_h = max(max_height, int(round(source_height * scale)))
        resized = cv2.resize(
            frame,
            (scaled_w, scaled_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        crop_x = max(0, (scaled_w - max_width) // 2)
        crop_y = max(0, (scaled_h - max_height) // 2)
        return resized[crop_y : crop_y + max_height, crop_x : crop_x + max_width]

    scale = min(
        1.0,
        min(max_width / float(source_width), max_height / float(source_height)),
    )
    scaled_w = max(1, int(round(source_width * scale)))
    scaled_h = max(1, int(round(source_height * scale)))
    if scale < 1.0:
        return cv2.resize(frame, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
    return frame


def encode_bgr_to_jpeg(
    frame_bgr: np.ndarray,
    max_width: int,
    max_height: int,
    *,
    crop_to_fill: bool = False,
    quality: int = 80,
) -> bytes:
    """Resize ``frame_bgr`` directly in BGR space and encode as compact JPEG bytes."""
    target_bgr = resize_frame(
        frame_bgr, max_width, max_height, crop_to_fill=crop_to_fill
    )
    if target_bgr is None:
        return b""
    ok, encoded_buf = cv2.imencode(
        ".jpg", target_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    return encoded_buf.tobytes() if ok else b""


def is_near_black_bgr(frame_bgr: np.ndarray) -> bool:
    """Detect nearly pure-black fade-in BGR frames so card covers pick a visible frame."""
    sample = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    return bool(np.mean(gray < 24) >= 0.98 and np.mean(gray >= 48) < 0.005)


def read_image_thumbnail_bgr(
    file_path: Path, max_width: int, max_height: int
) -> np.ndarray | None:
    """Decode an image file into BGR, using libjpeg ``draft()`` for huge JPEGs."""
    try:
        from PIL import Image, ImageOps

        with Image.open(file_path) as image:
            if file_path.suffix.lower() in _JPEG_DRAFT_EXTENSIONS:
                draft_bounds = (
                    max(64, int(max_width) * 2),
                    max(64, int(max_height) * 2),
                )
                image.draft("RGB", draft_bounds)
            transposed = ImageOps.exif_transpose(image) or image
            rgb_array = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        logger.warning("Failed to decode image thumbnail %s: %s", file_path, exc)
        return None


class _ThumbnailCaptureHandle:
    """Single-owner OpenCV capture with extended forward-grab and direct BGR reads."""

    def __init__(
        self,
        file_path: Path,
        *,
        decode_threads: int = 2,
        forward_grab_max_step: int = 64,
    ) -> None:
        self._closed = False
        self._forward_grab_max_step = max(0, int(forward_grab_max_step))
        self.capture = _open_cv_capture(
            file_path,
            decode_threads=max(1, int(decode_threads)),
            open_timeout_ms=5000,
            read_timeout_ms=5000,
        )
        self.next_frame_index = 0

    @property
    def is_open(self) -> bool:
        return not self._closed and self.capture.isOpened()

    def read_frame_bgr(
        self,
        target_frame_index: int,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> np.ndarray | None:
        """Decode ``target_frame_index`` directly in BGR with cooperative cancellation."""
        if self._closed or not self.capture.isOpened():
            return None

        clamped_target = max(0, int(target_frame_index))
        delta = clamped_target - self.next_frame_index
        if self.next_frame_index >= 0 and 0 < delta <= self._forward_grab_max_step:
            grab_ok = True
            for step in range(delta):
                if is_cancelled is not None and (step & 7) == 0 and is_cancelled():
                    return None
                if not self.capture.grab():
                    grab_ok = False
                    break
            if not grab_ok:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, float(clamped_target))
        elif delta != 0:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, float(clamped_target))

        if is_cancelled is not None and is_cancelled():
            return None

        ok, frame_bgr = self.capture.read()
        if not ok or frame_bgr is None:
            self.next_frame_index = -1
            return None

        self.next_frame_index = clamped_target + 1
        return frame_bgr

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.capture.release()


class ThreadLocalCapturePool:
    """Lock-free hot-path per-thread OpenCV capture LRU with deterministic shutdown."""

    def __init__(
        self,
        max_open_per_thread: int = 3,
        decode_threads: int = 2,
        forward_grab_max_step: int = 64,
    ) -> None:
        self._max_open_per_thread = max(1, int(max_open_per_thread))
        self._decode_threads = max(1, int(decode_threads))
        self._forward_grab_max_step = max(0, int(forward_grab_max_step))
        self._lock = threading.Lock()
        self._closed = False
        self._per_thread: dict[int, OrderedDict[str, _ThumbnailCaptureHandle]] = {}

    def _get_thread_cache(
        self,
    ) -> OrderedDict[str, _ThumbnailCaptureHandle] | None:
        tid = threading.get_ident()
        with self._lock:
            if self._closed:
                return None
            cache = self._per_thread.get(tid)
            if cache is None:
                cache = OrderedDict()
                self._per_thread[tid] = cache
            return cache

    def read_frame_bgr(
        self,
        file_path: Path,
        frame_index: int,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> np.ndarray | None:
        """Read ``frame_index`` from ``file_path`` using this thread's own capture handle."""
        if not file_path.is_file():
            return None
        cache = self._get_thread_cache()
        if cache is None:
            return None

        key = str(file_path)
        handle = cache.get(key)
        if handle is not None and handle.is_open:
            cache.move_to_end(key)
        else:
            if handle is not None:
                cache.pop(key, None)
                handle.close()
            handle = _ThumbnailCaptureHandle(
                file_path,
                decode_threads=self._decode_threads,
                forward_grab_max_step=self._forward_grab_max_step,
            )
            if not handle.is_open:
                handle.close()
                return None
            evicted: list[_ThumbnailCaptureHandle] = []
            with self._lock:
                if self._closed:
                    handle.close()
                    return None
                cache[key] = handle
                cache.move_to_end(key)
                while len(cache) > self._max_open_per_thread:
                    _, old_handle = cache.popitem(last=False)
                    evicted.append(old_handle)
            for old_handle in evicted:
                old_handle.close()

        return handle.read_frame_bgr(frame_index, is_cancelled=is_cancelled)

    def close_all(self) -> None:
        """Close every cached capture handle across all worker threads."""
        handles_to_close: list[_ThumbnailCaptureHandle] = []
        with self._lock:
            self._closed = True
            for cache in self._per_thread.values():
                handles_to_close.extend(cache.values())
                cache.clear()
            self._per_thread.clear()
        for handle in handles_to_close:
            handle.close()


def split_contiguous_chunks(
    items: Sequence[T],
    max_chunks: int,
    *,
    max_chunk_size: int | None = None,
) -> list[list[T]]:
    """Split ``items`` into balanced contiguous slices preserving ascending order."""
    total = len(items)
    if total == 0:
        return []
    chunk_count = max(1, min(int(max_chunks), total))
    if max_chunk_size is not None and max_chunk_size > 0:
        chunk_count = max(chunk_count, int(math.ceil(total / float(max_chunk_size))))
        chunk_count = min(chunk_count, total)

    base_size, remainder = divmod(total, chunk_count)
    chunks: list[list[T]] = []
    cursor = 0
    for idx in range(chunk_count):
        size = base_size + (1 if idx < remainder else 0)
        if size > 0:
            chunks.append(list(items[cursor : cursor + size]))
            cursor += size
    return chunks


def jpeg_quality_to_ffmpeg_qscale(quality: int) -> int:
    """Map Pillow/OpenCV JPEG quality ``[50..95]`` to FFmpeg ``mjpeg -q:v`` ``[2..15]``."""
    clamped = max(50, min(95, int(quality)))
    return max(2, min(15, int(round(2.0 + (95 - clamped) * 0.2))))


def should_use_ffmpeg_keyframe_fast_path(
    asset: MediaAsset,
    sorted_frames: Sequence[int],
    min_tolerance: int,
) -> bool:
    """Return ``True`` when batched keyframe-only FFmpeg seeking is faster and safe."""
    if (
        get_ffmpeg_binary() is None
        or asset.kind != "video"
        or asset.frames_per_second <= 0.0
        or len(sorted_frames) < 2
    ):
        return False

    min_gap = min(
        (b - a for a, b in zip(sorted_frames, sorted_frames[1:]) if b > a),
        default=0,
    )
    is_high_res = (int(asset.width) * int(asset.height)) >= _HIGH_RES_PIXEL_THRESHOLD
    gap_threshold = _FFMPEG_HIGH_RES_MIN_GAP if is_high_res else _FFMPEG_STD_MIN_GAP
    tol_threshold = _FFMPEG_HIGH_RES_MIN_TOL if is_high_res else _FFMPEG_STD_MIN_TOL
    return min_gap >= gap_threshold and int(min_tolerance) >= tol_threshold


def extract_jpeg_frames_from_buffer(buffer: bytearray) -> list[bytes]:
    """Incrementally pop complete SOI..EOI JPEG frames from ``buffer`` in-place."""
    frames: list[bytes] = []
    while True:
        soi = buffer.find(b"\xff\xd8")
        if soi < 0:
            if buffer.endswith(b"\xff"):
                del buffer[:-1]
            else:
                buffer.clear()
            break
        if soi > 0:
            del buffer[:soi]

        pos = 2
        buf_len = len(buffer)
        complete_end = -1
        while pos + 1 < buf_len:
            if buffer[pos] != 0xFF:
                fallback_eoi = buffer.find(b"\xff\xd9", pos)
                if fallback_eoi >= 0:
                    complete_end = fallback_eoi + 2
                break

            marker_pos = pos + 1
            while marker_pos < buf_len and buffer[marker_pos] == 0xFF:
                marker_pos += 1
            if marker_pos >= buf_len:
                break

            marker = buffer[marker_pos]
            if marker == 0xD9:
                complete_end = marker_pos + 1
                break
            if marker == 0xDA:
                # Start of Scan: skip SOS header then locate the entropy-coded EOI.
                if marker_pos + 3 > buf_len:
                    break
                seg_len = (buffer[marker_pos + 1] << 8) | buffer[marker_pos + 2]
                scan_start = marker_pos + 1 + seg_len
                if scan_start > buf_len:
                    break
                eoi = buffer.find(b"\xff\xd9", scan_start)
                if eoi >= 0:
                    complete_end = eoi + 2
                break
            if marker in (0x00, 0x01) or (0xD0 <= marker <= 0xD8):
                pos = marker_pos + 1
                continue

            if marker_pos + 3 > buf_len:
                break
            seg_len = (buffer[marker_pos + 1] << 8) | buffer[marker_pos + 2]
            if seg_len < 2:
                fallback_eoi = buffer.find(b"\xff\xd9", marker_pos + 1)
                if fallback_eoi >= 0:
                    complete_end = fallback_eoi + 2
                break
            next_pos = marker_pos + 1 + seg_len
            if next_pos > buf_len:
                break
            pos = next_pos

        if complete_end < 0:
            break
        frames.append(bytes(buffer[:complete_end]))
        del buffer[:complete_end]

    return frames


def extract_video_chunk_ffmpeg_nokey(
    asset: MediaAsset,
    frame_indices: Sequence[int],
    max_width: int,
    max_height: int,
    quality: int,
    *,
    on_jpeg: Callable[[int, bytes], None],
    is_cancelled: Callable[[], bool],
    register_proc: Callable[[subprocess.Popen[bytes]], bool],
    unregister_proc: Callable[[subprocess.Popen[bytes]], None],
) -> set[int]:
    """Decode a chunk of keyframes in one ``ffmpeg`` process, streaming JPEGs live."""
    ffmpeg_bin = get_ffmpeg_binary()
    if ffmpeg_bin is None or not frame_indices or is_cancelled():
        return set()

    fps = max(1.0, float(asset.frames_per_second))
    qscale = jpeg_quality_to_ffmpeg_qscale(quality)
    file_path = str(asset.file_path)

    cmd: list[str] = [ffmpeg_bin, "-v", "error"]
    for frame_idx in frame_indices:
        ts_sec = max(0.0, float(frame_idx) / fps)
        cmd.extend(
            [
                "-noaccurate_seek",
                "-skip_frame",
                "nokey",
                "-ss",
                f"{ts_sec:.3f}",
                "-i",
                file_path,
            ]
        )

    if len(frame_indices) == 1:
        cmd.extend(
            [
                "-frames:v",
                "1",
                "-vf",
                f"scale={max_width}:{max_height}:force_original_aspect_ratio=decrease",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-q:v",
                str(qscale),
                "pipe:1",
            ]
        )
    else:
        filter_parts = [
            (
                f"[{idx}:v]trim=end_frame=1,setpts=PTS-STARTPTS,"
                f"scale={max_width}:{max_height}:force_original_aspect_ratio=decrease,"
                f"setsar=1[v{idx}]"
            )
            for idx in range(len(frame_indices))
        ]
        concat_inputs = "".join(f"[v{idx}]" for idx in range(len(frame_indices)))
        filter_parts.append(
            f"{concat_inputs}concat=n={len(frame_indices)}:v=1:a=0,setpts=N/30/TB[out]"
        )
        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[out]",
                "-fps_mode",
                "passthrough",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-q:v",
                str(qscale),
                "pipe:1",
            ]
        )

    completed: set[int] = set()
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if not register_proc(proc):
            proc.kill()
            return completed

        stdout = proc.stdout
        if stdout is None:
            return completed

        stream_buf = bytearray()
        emitted_idx = 0
        total_expected = len(frame_indices)
        while emitted_idx < total_expected:
            if is_cancelled():
                proc.kill()
                break
            chunk = stdout.read(16384)
            if not chunk:
                break
            stream_buf.extend(chunk)
            for jpeg_bytes in extract_jpeg_frames_from_buffer(stream_buf):
                if emitted_idx >= total_expected or is_cancelled():
                    break
                target_frame = frame_indices[emitted_idx]
                emitted_idx += 1
                completed.add(target_frame)
                on_jpeg(target_frame, jpeg_bytes)
    except Exception as exc:
        logger.warning("FFmpeg keyframe strip chunk failed for %s: %s", file_path, exc)
    finally:
        if proc is not None:
            unregister_proc(proc)
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass

    return completed


def extract_single_cover_ffmpeg_nokey(
    asset: MediaAsset,
    timestamp_sec: float,
    max_width: int,
    max_height: int,
    quality: int,
    *,
    crop_to_fill: bool = False,
) -> bytes | None:
    """Decode one fast keyframe cover for high-res videos, rejecting near-black frames."""
    ffmpeg_bin = get_ffmpeg_binary()
    if ffmpeg_bin is None or asset.kind != "video":
        return None

    qscale = jpeg_quality_to_ffmpeg_qscale(quality)
    if crop_to_fill:
        vf = (
            f"scale={max_width}:{max_height}:force_original_aspect_ratio=increase,"
            f"crop={max_width}:{max_height}"
        )
    else:
        vf = f"scale={max_width}:{max_height}:force_original_aspect_ratio=decrease"

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-noaccurate_seek",
        "-skip_frame",
        "nokey",
        "-ss",
        f"{max(0.0, float(timestamp_sec)):.3f}",
        "-i",
        str(asset.file_path),
        "-frames:v",
        "1",
        "-vf",
        vf,
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-q:v",
        str(qscale),
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=4.0,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None

    if completed.returncode != 0 or not completed.stdout:
        return None

    frames = extract_jpeg_frames_from_buffer(bytearray(completed.stdout))
    if not frames:
        return None
    jpeg_bytes = frames[0]
    decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or is_near_black_bgr(decoded):
        return None
    return jpeg_bytes
