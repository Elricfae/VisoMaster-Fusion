"""Monotonic timeline playback clock and streaming FFmpeg PCM audio helpers."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class StreamingPcmAudioProcess:
    """Incremental FFmpeg ``s16le`` PCM reader with bounded memory and safe shutdown."""

    def __init__(
        self,
        file_path: Path,
        start_seconds: float = 0.0,
        duration_seconds: float | None = None,
        sample_rate: int = 48000,
        channels: int = 2,
    ) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._process: subprocess.Popen[bytes] | None = None

        ffmpeg_bin = shutil.which("ffmpeg")
        resolved = Path(file_path)
        if ffmpeg_bin is None or not resolved.is_file():
            return
        if duration_seconds is not None and duration_seconds <= 0.0:
            return

        command = [
            ffmpeg_bin,
            "-v",
            "error",
            "-ss",
            f"{max(0.0, float(start_seconds)):.3f}",
        ]
        if duration_seconds is not None:
            command.extend(["-t", f"{float(duration_seconds):.3f}"])
        command.extend(
            [
                "-i",
                str(resolved),
                "-vn",
                "-f",
                "s16le",
                "-ac",
                str(int(channels)),
                "-ar",
                str(int(sample_rate)),
                "pipe:1",
            ]
        )
        try:
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            logger.warning("Failed to start streaming audio for %s: %s", resolved, exc)
            self._process = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                not self._closed
                and self._process is not None
                and self._process.stdout is not None
            )

    def read_chunk(self, num_bytes: int = 16384) -> bytes:
        """Read up to ``num_bytes`` of PCM audio, returning ``b''`` at EOF or close."""
        with self._lock:
            if self._closed or self._process is None or self._process.stdout is None:
                return b""
            stdout = self._process.stdout
        try:
            return stdout.read(max(1, int(num_bytes)))
        except Exception:
            return b""

    def close(self) -> None:
        """Terminate the FFmpeg child process and close its pipe without leaking."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._process
            self._process = None

        if proc is None:
            return
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        else:
            try:
                proc.wait(timeout=0.5)
            except Exception:
                pass


def extract_audio_pcm_s16le(
    file_path: Path,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int = 48000,
    channels: int = 2,
) -> bytes | None:
    """Extract signed 16-bit PCM audio bytes from ``file_path`` via FFmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None or not Path(file_path).is_file():
        return None
    if duration_seconds <= 0.0:
        return None

    command = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_seconds):.3f}",
        "-t",
        f"{duration_seconds:.3f}",
        "-i",
        str(file_path),
        "-vn",
        "-f",
        "s16le",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            timeout=15,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0 or not completed.stdout:
            return None
        return completed.stdout
    except Exception as exc:
        logger.warning("Failed to extract PCM audio from %s: %s", file_path, exc)
        return None


class PlaybackClock:
    """Drift-free monotonic frame ticker for timeline playback."""

    def __init__(self, frames_per_second: float = 30.0, total_frames: int = 1) -> None:
        self.frames_per_second = max(1.0, float(frames_per_second))
        self.total_frames = max(1, int(total_frames))
        self.is_playing = False
        self.is_looping = False
        self.current_frame = 0
        self._start_wall_time = 0.0
        self._start_frame = 0

    def configure(self, frames_per_second: float, total_frames: int) -> None:
        """Update project FPS and timeline duration cleanly."""
        self.frames_per_second = max(1.0, float(frames_per_second))
        self.total_frames = max(1, int(total_frames))
        self.current_frame = min(self.current_frame, self.total_frames - 1)

    def start(self, from_frame: int | None = None) -> None:
        """Start or resume playback anchored to ``time.monotonic()``."""
        if from_frame is not None:
            self.current_frame = max(0, min(self.total_frames - 1, int(from_frame)))
        self._start_frame = self.current_frame
        self._start_wall_time = time.monotonic()
        self.is_playing = True

    def pause(self) -> None:
        """Pause playback at ``self.current_frame``."""
        self.is_playing = False

    def seek(self, frame_index: int) -> int:
        """Jump to ``frame_index`` and re-anchor playback timing if running."""
        clamped = max(0, min(self.total_frames - 1, int(frame_index)))
        self.current_frame = clamped
        if self.is_playing:
            self._start_frame = clamped
            self._start_wall_time = time.monotonic()
        return clamped

    def advance(self, now_monotonic: float | None = None) -> tuple[int, bool]:
        """Compute target frame for ``now_monotonic``; returns ``(frame, reached_end)``."""
        if not self.is_playing:
            return self.current_frame, False

        now = time.monotonic() if now_monotonic is None else now_monotonic
        elapsed_seconds = max(0.0, now - self._start_wall_time)
        target_frame = self._start_frame + int(elapsed_seconds * self.frames_per_second)

        if target_frame >= self.total_frames:
            if self.is_looping:
                wrapped_frame = target_frame % self.total_frames
                self.current_frame = wrapped_frame
                self._start_frame = wrapped_frame
                self._start_wall_time = now
                return wrapped_frame, False
            self.current_frame = self.total_frames - 1
            self.is_playing = False
            return self.current_frame, True

        self.current_frame = target_frame
        return target_frame, False
