"""Optional NVIDIA NVDEC GPU video decoder backed by ``PyNvVideoCodec``.

Degrades cleanly on macOS, Linux without NVIDIA GPUs, or codecs unsupported by
NVDEC so ``MediaSourcePool`` can fall back seamlessly to OpenCV.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.core.console import log_info
from app.engine.backends.cuda_sync import download_hwc_tensor_to_cpu
from app.engine.backends.gpu_memory import query_gpu_memory_mb
from app.media.media_probe import VideoProbeInfo, probe_video_info

logger = logging.getLogger(__name__)

_NVDEC_PROBE_LOCK = threading.Lock()
_NVDEC_AVAILABLE: bool | None = None
_UINT16_CONVERT_STRIP_ROWS = 512


def is_nvdec_available() -> bool:
    """Return ``True`` when ``PyNvVideoCodec`` and CUDA PyTorch are both usable."""
    global _NVDEC_AVAILABLE

    if os.environ.get("VISOMASTER_DISABLE_PYNV", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return False

    with _NVDEC_PROBE_LOCK:
        if _NVDEC_AVAILABLE is not None:
            return _NVDEC_AVAILABLE
        try:
            import PyNvVideoCodec as nvc
            import torch

            if getattr(torch.version, "hip", None) is not None:
                _NVDEC_AVAILABLE = False
                return False

            _NVDEC_AVAILABLE = bool(
                hasattr(nvc, "SimpleDecoder") and torch.cuda.is_available()
            )
        except Exception:
            _NVDEC_AVAILABLE = False
        return _NVDEC_AVAILABLE


def _rgbp_tensor_to_uint8_chw(raw_tensor: Any) -> Any:
    """Convert a ``[3, H, W]`` uint8 or 10/12-bit uint16 RGBP tensor to uint8 safely.

    PyTorch CUDA does not implement bit-shift on ``torch.uint16``. Converting in
    512-row strips via ``int32`` avoids ``rshift_cuda`` errors while keeping peak
    temporary VRAM tiny even on 4K/8K frames.
    """
    import torch

    if raw_tensor.ndim == 4:
        raw_tensor = raw_tensor[0]
    if raw_tensor.dtype == torch.uint8:
        return raw_tensor.clone()

    if raw_tensor.dtype == torch.uint16:
        frame_height = int(raw_tensor.shape[1])
        output_uint8 = torch.empty(
            raw_tensor.shape, dtype=torch.uint8, device=raw_tensor.device
        )
        for row_start in range(0, frame_height, _UINT16_CONVERT_STRIP_ROWS):
            row_end = min(row_start + _UINT16_CONVERT_STRIP_ROWS, frame_height)
            # Rounded right-shift by 8 converts 16-bit full-range NVDEC samples to 8-bit.
            strip_int32 = raw_tensor[:, row_start:row_end, :].to(torch.int32)
            strip_int32.add_(128).bitwise_right_shift_(8).clamp_(0, 255)
            output_uint8[:, row_start:row_end, :].copy_(strip_int32.to(torch.uint8))
        return output_uint8

    return raw_tensor.clamp(0, 255).to(torch.uint8)


def _apply_gpu_rotation(tensor_chw: Any, rotation: int) -> Any:
    """Apply clockwise display rotation (90, 180, 270) to a ``[3, H, W]`` CUDA tensor."""
    import torch

    angle = int(rotation) % 360
    if angle == 90:
        return torch.rot90(tensor_chw, k=3, dims=(1, 2)).contiguous()
    if angle == 180:
        return torch.rot90(tensor_chw, k=2, dims=(1, 2)).contiguous()
    if angle == 270:
        return torch.rot90(tensor_chw, k=1, dims=(1, 2)).contiguous()
    return tensor_chw


def _sync_stream_blocking(stream: Any, event: Any | None) -> None:
    """Synchronize ``stream`` via a blocking CUDA event to avoid CPU spin-wait."""
    if stream is None:
        return
    if event is not None:
        try:
            event.record(stream)
            event.synchronize()
            return
        except Exception:
            pass
    stream.synchronize()


class NvVideoHandle:
    """Thread-safe NVDEC ``SimpleDecoder`` returning CPU ``(H, W, 3)`` RGB frames + PTS."""

    def __init__(
        self,
        file_path: Path,
        gpu_id: int = 0,
        probe_info: VideoProbeInfo | None = None,
    ) -> None:
        import PyNvVideoCodec as nvc
        import torch

        self.lock = threading.RLock()
        self._closed = False
        self.file_path = Path(file_path)
        device_count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        self.gpu_id = (
            max(0, min(device_count - 1, int(gpu_id))) if device_count > 0 else 0
        )
        self.next_frame_index = 0
        self._decoder_cursor = 0
        self._tick_sec = 0.0
        self._first_timestamp = 0
        self._prefetched_frame0_rgb: np.ndarray | None = None
        self._prefetched_frame0_pts: float | None = None
        self._stream: Any = None
        self._sync_event: Any = None
        self._decoder: Any = None
        self.width: int = 0
        self.height: int = 0
        self.estimated_vram_mb: int = 0

        vram_before_mb, _ = query_gpu_memory_mb(self.gpu_id)
        try:
            torch.cuda.init()
            self._stream = torch.cuda.Stream(device=self.gpu_id)
            try:
                self._sync_event = torch.cuda.Event(blocking=True)
            except Exception:
                self._sync_event = None

            self._decoder = nvc.SimpleDecoder(
                str(self.file_path),
                gpu_id=self.gpu_id,
                cuda_stream=self._stream.cuda_stream,
                use_device_memory=True,
                output_color_type=nvc.OutputColorType.RGBP,
            )

            meta = self._decoder.get_stream_metadata()
            stored_width = int(getattr(meta, "width", 0) or 0)
            stored_height = int(getattr(meta, "height", 0) or 0)
            num_frames = int(getattr(meta, "num_frames", 0) or 0)
            fps = float(getattr(meta, "average_fps", 0.0) or 0.0)
            if stored_width <= 0 or stored_height <= 0 or num_frames <= 0 or fps <= 0.0:
                raise RuntimeError(
                    f"Invalid NVDEC stream metadata ({stored_width}x{stored_height}, "
                    f"frames={num_frames}, fps={fps})"
                )
            self.width = stored_width
            self.height = stored_height
            self.frame_count = num_frames

            # Query container timebase once for VFR PTS calculation, releasing demuxer immediately.
            try:
                demuxer = nvc.CreateDemuxer(filename=str(self.file_path))
                tb_den = float(demuxer.GetTimebaseDen())
                if tb_den > 0.0:
                    self._tick_sec = float(demuxer.GetTimebaseNum()) / tb_den
                demuxer = None
            except Exception:
                self._tick_sec = 0.0

            if probe_info is not None and probe_info.probed:
                self._container_rotation = int(probe_info.rotation)
            else:
                self._container_rotation = probe_video_info(self.file_path).rotation

            # Sanity-verify frame 0 immediately on open so unsupported profiles fail
            # fast, and cache the decoded frame to avoid a redundant seek on first read.
            frame0, ts0 = self._decode_next_batch_frame()
            if frame0 is None:
                raise RuntimeError("NVDEC returned empty batch on frame 0")
            self._first_timestamp = int(ts0) if ts0 is not None else 0
            self._prefetched_frame0_rgb = frame0
            self._prefetched_frame0_pts = 0.0 if self._tick_sec > 0.0 else None
            self._decoder_cursor = 1
            self.next_frame_index = 0

            vram_after_mb, _ = query_gpu_memory_mb(self.gpu_id)
            self.estimated_vram_mb = max(0, vram_after_mb - vram_before_mb)
            log_info(
                "NVDEC",
                f"Opened {self.file_path.name} ({self.width}x{self.height}) "
                f"on GPU {self.gpu_id} | vram=+{self.estimated_vram_mb} MiB",
            )
        except Exception:
            self.close()
            raise

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _decode_next_batch_frame(self) -> tuple[np.ndarray | None, int | None]:
        """Decode one frame at the current decoder cursor on the dedicated CUDA stream."""
        import torch

        batch: Any = None
        dlpack_tensor: Any = None
        try:
            with torch.cuda.stream(self._stream):
                batch = self._decoder.get_batch_frames(1)
                if not batch:
                    return None, None
                decoded_item = batch[0]
                raw_ts = getattr(decoded_item, "timestamp", None)
                timestamp = int(raw_ts) if raw_ts is not None else None
                dlpack_tensor = torch.from_dlpack(decoded_item)
                rgb_chw = _rgbp_tensor_to_uint8_chw(dlpack_tensor)
                if self._container_rotation != 0:
                    rgb_chw = _apply_gpu_rotation(rgb_chw, self._container_rotation)
                rgb_hwc = rgb_chw.permute(1, 2, 0).contiguous()
                frame_rgb: np.ndarray = download_hwc_tensor_to_cpu(rgb_hwc)
            _sync_stream_blocking(self._stream, self._sync_event)
            return frame_rgb, timestamp
        finally:
            dlpack_tensor = None
            batch = None

    def read_frame_with_pts(
        self, target_frame_index: int
    ) -> tuple[np.ndarray | None, float | None]:
        """Decode ``target_frame_index`` and return ``(rgb_frame, pts_seconds_or_none)``."""
        with self.lock:
            if self._closed or self._decoder is None:
                return None, None

            clamped = max(0, min(self.frame_count - 1, int(target_frame_index)))

            if clamped == 0 and self._prefetched_frame0_rgb is not None:
                cached = self._prefetched_frame0_rgb
                cached_pts = self._prefetched_frame0_pts
                self._prefetched_frame0_rgb = None
                self._prefetched_frame0_pts = None
                self.next_frame_index = 1
                return cached, cached_pts

            self._prefetched_frame0_rgb = None
            self._prefetched_frame0_pts = None
            if clamped != self._decoder_cursor:
                self._decoder.seek_to_index(clamped)
                self._decoder_cursor = clamped

            frame_rgb, raw_ts = self._decode_next_batch_frame()
            if frame_rgb is None:
                if clamped < max(0, self.frame_count - 5):
                    raise RuntimeError(
                        f"NVDEC returned premature empty batch at frame {clamped}"
                    )
                return None, None

            pts_sec: float | None = None
            if self._tick_sec > 0.0 and raw_ts is not None:
                pts_sec = max(0.0, (raw_ts - self._first_timestamp) * self._tick_sec)

            self._decoder_cursor = clamped + 1
            self.next_frame_index = clamped + 1
            return frame_rgb, pts_sec

    def read_frame_rgb(self, target_frame_index: int) -> np.ndarray | None:
        """Decode ``target_frame_index`` on NVDEC and return a contiguous RGB uint8 array."""
        frame_rgb, _pts = self.read_frame_with_pts(target_frame_index)
        return frame_rgb

    def close(self) -> None:
        """Synchronize the CUDA stream and release the NVDEC decoder safely."""
        with self.lock:
            if self._closed:
                return
            self._closed = True
            self._prefetched_frame0_rgb = None
            self._prefetched_frame0_pts = None
            if self._stream is not None:
                try:
                    _sync_stream_blocking(self._stream, self._sync_event)
                except Exception:
                    pass
            self._decoder = None
            self._sync_event = None
            self._stream = None
