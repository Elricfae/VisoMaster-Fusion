"""Cached video stream probing, NVDEC compatibility guards, and BT.709 heuristics."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Containers where PyNvVideoCodec SimpleDecoder lacks reliable random-access
# indexing (re-scanning streams on seek, miscounting frames, or seek drift).
NVDEC_UNSUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".gif", ".mkv", ".webm", ".flv"}
)
NVDEC_UNSUPPORTED_CONTAINERS: frozenset[str] = frozenset(
    {"matroska", "webm", "flv", "gif", "image2", "image2pipe"}
)
NVDEC_SUPPORTED_CODECS: frozenset[str] = frozenset(
    {
        "h264",
        "hevc",
        "av1",
        "vp8",
        "vp9",
        "vc1",
        "wmv3",
        "mpeg4",
        "mpeg2video",
        "mpeg1video",
        "mjpeg",
    }
)

# OpenCV decodes YUV using BT.601 coefficients; this matrix converts BT.601 BGR
# pixels to BT.709 for HD SDR videos.
BT601_TO_BT709_BGR: np.ndarray = np.array(
    [
        [1.04180, -0.02769, -0.01411],
        [0.05840, 0.84505, 0.09655],
        [-0.01405, -0.07235, 1.08640],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class VideoProbeInfo:
    """Cached container, stream, rotation, timing, and audio metadata from ``ffprobe``."""

    format_name: str = ""
    codec_name: str = ""
    pix_fmt: str = ""
    width: int = 0
    height: int = 0
    rotation: int = 0
    has_video: bool = False
    has_audio: bool = False
    probed: bool = False
    color_space: str = ""
    color_transfer: str = ""
    avg_fps: float = 0.0
    duration_sec: float = 0.0


_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_CACHE: OrderedDict[tuple[str, int, int], VideoProbeInfo] = OrderedDict()
_PROBE_CACHE_MAX = 256


def reset_video_probe_cache() -> None:
    """Clear the cached ``ffprobe`` metadata map."""
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.clear()


def _parse_rational_fps(raw: Any) -> float:
    """Parse an ffprobe rational FPS string (e.g. ``'60000/1001'``) into a sane float."""
    if raw is None:
        return 0.0
    text = str(raw).strip()
    if not text or text in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in text:
            num_s, den_s = text.split("/", 1)
            den = float(den_s)
            if den <= 0.0:
                return 0.0
            fps = float(num_s) / den
        else:
            fps = float(text)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(fps) or not (1.0 <= fps <= 240.0):
        return 0.0
    return fps


def _parse_positive_float(raw: Any) -> float:
    """Parse a positive finite float duration from ffprobe JSON, else ``0.0``."""
    if raw is None:
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return value if (math.isfinite(value) and value > 0.0) else 0.0


def _find_rotation_value(node: Any) -> Any:
    """Recursively locate a displaymatrix/tag ``rotation`` field in ffprobe JSON."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key.lower() == "rotation":
                return value
            found = _find_rotation_value(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_rotation_value(item)
            if found is not None:
                return found
    return None


def probe_video_info(file_path: str | Path) -> VideoProbeInfo:
    """Probe container, primary video stream, rotation, FPS, and audio once per file.

    Results are cached per ``(abspath, mtime_ns, size)`` so repeated decoder opens
    and audio checks avoid spawning additional ``ffprobe`` subprocesses.
    """
    resolved = Path(file_path)
    if not resolved.is_file():
        return VideoProbeInfo()

    try:
        stat_info = os.stat(resolved)
        cache_key: tuple[str, int, int] | None = (
            os.path.abspath(str(resolved)),
            int(stat_info.st_mtime_ns),
            int(stat_info.st_size),
        )
    except OSError:
        cache_key = None

    if cache_key is not None:
        with _PROBE_CACHE_LOCK:
            cached = _PROBE_CACHE.get(cache_key)
            if cached is not None:
                _PROBE_CACHE.move_to_end(cache_key)
                return cached

    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        return VideoProbeInfo()

    info = VideoProbeInfo()
    try:
        command = [
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(resolved),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=8,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 0 and completed.stdout:
            payload = json.loads(completed.stdout)
            fmt_dict = payload.get("format") or {}
            format_name = (
                str(fmt_dict.get("format_name") or "").strip().lower()
                if isinstance(fmt_dict, dict)
                else ""
            )
            format_duration = (
                _parse_positive_float(fmt_dict.get("duration"))
                if isinstance(fmt_dict, dict)
                else 0.0
            )

            streams = payload.get("streams") or []
            video_stream: dict[str, Any] | None = None
            has_audio = False
            if isinstance(streams, list):
                for stream in streams:
                    if not isinstance(stream, dict):
                        continue
                    codec_type = str(stream.get("codec_type") or "").strip().lower()
                    if codec_type == "video" and video_stream is None:
                        video_stream = stream
                    elif codec_type == "audio":
                        has_audio = True

            if video_stream is not None:
                rotation = 0
                raw_rot = _find_rotation_value(video_stream)
                if raw_rot is not None:
                    # ffprobe displaymatrix rotation is counter-clockwise; negate to
                    # clockwise degrees to match OpenCV CAP_PROP_ORIENTATION_AUTO=1.
                    angle = (-int(round(float(raw_rot)))) % 360
                    if angle in (90, 180, 270):
                        rotation = angle

                avg_fps = _parse_rational_fps(video_stream.get("avg_frame_rate"))
                if avg_fps <= 0.0:
                    avg_fps = _parse_rational_fps(video_stream.get("r_frame_rate"))
                duration_sec = format_duration or _parse_positive_float(
                    video_stream.get("duration")
                )

                info = VideoProbeInfo(
                    format_name=format_name,
                    codec_name=str(video_stream.get("codec_name") or "")
                    .strip()
                    .lower(),
                    pix_fmt=str(video_stream.get("pix_fmt") or "").strip().lower(),
                    width=int(video_stream.get("width") or 0),
                    height=int(video_stream.get("height") or 0),
                    rotation=rotation,
                    has_video=True,
                    has_audio=has_audio,
                    probed=True,
                    color_space=str(video_stream.get("color_space") or "")
                    .strip()
                    .lower(),
                    color_transfer=str(video_stream.get("color_transfer") or "")
                    .strip()
                    .lower(),
                    avg_fps=avg_fps,
                    duration_sec=duration_sec,
                )
            else:
                info = VideoProbeInfo(
                    format_name=format_name,
                    has_video=False,
                    has_audio=has_audio,
                    probed=True,
                    duration_sec=format_duration,
                )
    except Exception:
        return VideoProbeInfo()

    if cache_key is not None and info.probed:
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[cache_key] = info
            _PROBE_CACHE.move_to_end(cache_key)
            while len(_PROBE_CACHE) > _PROBE_CACHE_MAX:
                _PROBE_CACHE.popitem(last=False)

    return info


def nvdec_skip_reason_for_path(file_path: str | Path) -> str | None:
    """Fast extension-based NVDEC skip check without spawning ``ffprobe``."""
    ext = Path(file_path).suffix.lower()
    if ext in NVDEC_UNSUPPORTED_EXTENSIONS:
        return (
            f"container '{ext}' lacks reliable random-access seeking "
            "in PyNvVideoCodec"
        )
    return None


def nvdec_skip_reason_from_probe(info: VideoProbeInfo) -> str | None:
    """Return a skip reason when probed container/codec is unsuitable for NVDEC."""
    if not info.probed:
        return None
    if not info.has_video:
        return "no video stream found"
    format_tokens = {
        token.strip().lower()
        for token in info.format_name.split(",")
        if token.strip()
    }
    if format_tokens & NVDEC_UNSUPPORTED_CONTAINERS:
        return (
            f"container '{info.format_name}' lacks reliable random-access seeking "
            "in PyNvVideoCodec"
        )
    codec = info.codec_name.strip().lower()
    if codec and codec not in NVDEC_SUPPORTED_CODECS:
        return f"codec '{codec}' is not supported by NVDEC"
    return None


def has_bt709_colors(info: VideoProbeInfo) -> bool:
    """Return ``True`` when an SDR YUV video should be interpreted as BT.709."""
    if not info.has_video or not info.pix_fmt.startswith(("yuv", "nv", "p0")):
        return False
    if info.color_space and info.color_space != "unknown":
        return info.color_space == "bt709"
    if info.pix_fmt.startswith("yuvj"):
        return False
    if info.color_transfer in ("smpte2084", "arib-std-b67"):
        return False
    return info.width >= 1280 or info.height > 576
