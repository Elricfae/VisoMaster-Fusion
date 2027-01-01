"""Picture-led WSOLA live audio synchronization primitives (pure Python + NumPy).

The picture leads: each time a video frame is actually displayed, ``PictureClock``
tracks the live media position and playback rate. ``SoundStretcher`` pulls 20 ms
blocks from ``SoundReader`` at the projected speaker-output time, passing 1.0x
audio untouched inside an 8 ms deadband and pitch-preservingly time-stretching
whenever heavy AI pipelines or VFR timestamps shift playback speed.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.media.media_probe import probe_video_info

logger = logging.getLogger(__name__)

AUDIO_RATE = 48000
AUDIO_CHANNELS = 2
AUDIO_HOP = 960  # 20 ms block at 48 kHz
_SEARCH = 480  # +/- 10 ms WSOLA overlap search range
_COARSE = 4
_KEEP_ON = 384  # 8 ms deadband: untouched bit-exact pass-through at 1.0x
_JUMP_SEC = 0.4  # drift threshold before smoothly crossfade-jumping to picture
_CATCH_UP_SEC = 0.4
_MAX_SPEED = 3.0
_MIN_SPEED = 0.05  # slower than this the picture is considered stopped
_READ_AHEAD_SEC = 10.0
_KEEP_BEHIND_SEC = 1.0
_OPEN_BEFORE_SEC = 0.5
_FRAME_BYTES_F32 = 4 * AUDIO_CHANNELS


class PictureClock:
    """Estimates current media timestamp and live playback speed from displayed frames."""

    WINDOW_SEC = 1.0
    FEWEST = 5
    LONGEST_SEC = 5.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._shown: deque[tuple[float, float]] = deque(maxlen=240)
        self._speed: float | None = None

    def reset(self) -> None:
        """Clear observed frame history and speed estimate."""
        with self._lock:
            self._shown.clear()
            self._speed = None

    def shown(self, position_sec: float, now: float) -> None:
        """Record that media timestamp ``position_sec`` was displayed at ``now``."""
        with self._lock:
            if self._shown and not (0.0 <= position_sec - self._shown[-1][1] < 1.0):
                # Non-monotonic jump (seek, loop wrap, or clip cut): start a fresh trace.
                self._shown.clear()
            self._shown.append((now, float(position_sec)))

    def at(self, when: float, now: float) -> tuple[float, float] | None:
        """Project ``(media_position_sec, speed)`` at ``when``, or ``None`` if stalled."""
        with self._lock:
            every = list(self._shown)
            shown = [p for p in every if now - p[0] <= self.WINDOW_SEC]
            if len(shown) < self.FEWEST:
                shown = [
                    p for p in every[-self.FEWEST :] if now - p[0] <= self.LONGEST_SEC
                ]
            last = every[-1] if every else None
            speed = self._speed

        if last is None:
            return None

        gap = 0.0
        if len(shown) > 1:
            gap = (shown[-1][0] - shown[0][0]) / (len(shown) - 1)
        if now - last[0] > max(0.25, 3.0 * gap):
            return None

        if len(shown) >= self.FEWEST and shown[-1][0] - shown[0][0] > 0.12:
            t_arr, p_arr = np.array(shown, dtype=np.float64).T
            weight = np.exp((t_arr - t_arr[-1]) / max(0.35, 2.0 * gap))
            weight /= weight.sum()
            mean_t = float(weight @ t_arr)
            mean_p = float(weight @ p_arr)
            spread = float(weight @ ((t_arr - mean_t) ** 2))
            if spread <= 1e-12:
                return None
            speed = float(weight @ ((t_arr - mean_t) * (p_arr - mean_p))) / spread
            position = mean_p + (when - mean_t) * speed
            with self._lock:
                self._speed = speed
        elif speed is not None:
            position = last[1] + (when - last[0]) * speed
        else:
            return None

        return (position, speed) if speed >= _MIN_SPEED else None


class SoundStretcher:
    """Pitch-preserving WSOLA time-stretcher outputting 20 ms float32 stereo blocks."""

    def __init__(self, fetch: Callable[[int, int], np.ndarray]) -> None:
        self._fetch = fetch
        self._position: float | None = None
        self._natural = 0
        self._tail: np.ndarray = np.zeros((AUDIO_HOP, AUDIO_CHANNELS), np.float32)
        ramp = np.sin(np.linspace(0.0, np.pi / 2.0, AUDIO_HOP, endpoint=False)) ** 2
        self._rise = ramp.astype(np.float32)[:, None]

    @property
    def playing(self) -> bool:
        return self._position is not None

    def next_block(self, target: tuple[float, float] | None) -> np.ndarray:
        """Return one 20 ms ``(AUDIO_HOP, 2)`` float32 block for ``(pos_sec, speed)``."""
        if target is None:
            block = self._tail * (1.0 - self._rise)
            self._tail = np.zeros_like(self._tail)
            self._position = None
            return block

        wanted = target[0] * AUDIO_RATE
        speed = target[1]
        if (
            self._position is None
            or abs(wanted - self._position) > _JUMP_SEC * AUDIO_RATE
        ):
            self._position = wanted
            start = round(wanted)
        else:
            start = self._natural
            if abs(self._position - start) > _KEEP_ON:
                start = self._best_start(round(self._position))

        speed += (wanted - self._position) / AUDIO_RATE / _CATCH_UP_SEC
        self._position += min(max(speed, 0.0), _MAX_SPEED) * AUDIO_HOP

        sound = self._fetch(start, 2 * AUDIO_HOP)
        block = self._tail * (1.0 - self._rise) + sound[:AUDIO_HOP] * self._rise
        self._tail = sound[AUDIO_HOP:]
        self._natural = start + AUDIO_HOP
        return block

    def _best_start(self, wanted: int) -> int:
        """Locate the sample offset near ``wanted`` that best continues ``self._tail``."""
        tail = self._tail.sum(axis=1)
        if not tail.any():
            return wanted
        first = wanted - _SEARCH
        around = self._fetch(first, 2 * _SEARCH + AUDIO_HOP).sum(axis=1)
        small = around.reshape(-1, _COARSE).mean(axis=1)
        model = tail.reshape(-1, _COARSE).mean(axis=1)
        best = self._closest(small, model) * _COARSE
        low = max(0, best - _COARSE)
        high = min(2 * _SEARCH, best + _COARSE)
        return first + low + self._closest(around[low : high + AUDIO_HOP], tail)

    @staticmethod
    def _closest(sound: np.ndarray, model: np.ndarray) -> int:
        score = np.correlate(sound, model, "valid")
        energy: np.ndarray = np.cumsum(
            np.concatenate(([0.0], sound.astype(np.float64) ** 2))
        )
        energy = energy[len(model) :] - energy[: -len(model)]
        return int(np.argmax(score / np.sqrt(np.maximum(energy, 0.0) + 1e-9)))


class SoundReader:
    """Bounded lookahead FFmpeg float32 PCM decoder indexed by exact sample offset."""

    def __init__(self, file_path: str | Path, start_sec: float) -> None:
        self.first = max(0, round(float(start_sec) * AUDIO_RATE))
        self._lock = threading.Condition()
        self._blocks: deque[tuple[int, np.ndarray]] = deque()
        self._start = self._end = self.first
        self._wanted = self.first
        self._closed = False
        self.finished = False
        self.silent = False
        self._process: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

        resolved = Path(file_path)
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None or not resolved.is_file():
            self.silent = True
            self.finished = True
            return

        # Fast-path silent videos using cached ffprobe metadata without spawning FFmpeg.
        probe_info = probe_video_info(resolved)
        if probe_info.probed and not probe_info.has_audio:
            self.silent = True
            self.finished = True
            return

        args = [
            ffmpeg_bin,
            "-v",
            "error",
            "-nostdin",
            "-vn",
            "-sn",
            "-dn",
            "-ss",
            f"{self.first / AUDIO_RATE:.6f}",
            "-i",
            str(resolved),
            "-map",
            "0:a:0",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ac",
            str(AUDIO_CHANNELS),
            "-ar",
            str(AUDIO_RATE),
            "-f",
            "f32le",
            "pipe:1",
        ]
        flags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        )
        try:
            self._process = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
            )
        except Exception as exc:
            logger.warning("Live sound FFmpeg launch failed for %s: %s", resolved, exc)
            self.silent = True
            self.finished = True
            return

        self._thread = threading.Thread(
            target=self._run, name="VisoMasterLiveSoundReader", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        assert self._process is not None
        pipe = self._process.stdout
        assert pipe is not None
        read_size = _FRAME_BYTES_F32 * (AUDIO_RATE // 10)  # 100 ms chunks (38.4 KB)
        read_fn = getattr(pipe, "read1", pipe.read)
        carry = b""
        try:
            while True:
                raw = read_fn(read_size)
                if not raw:
                    break
                if carry:
                    raw = carry + raw
                    carry = b""
                aligned_len = (len(raw) // _FRAME_BYTES_F32) * _FRAME_BYTES_F32
                if aligned_len < len(raw):
                    carry = raw[aligned_len:]
                if aligned_len == 0:
                    continue
                samples: np.ndarray = np.frombuffer(
                    raw[:aligned_len], dtype=np.float32
                ).reshape(-1, AUDIO_CHANNELS)
                with self._lock:
                    self._blocks.append((self._end, samples))
                    self._end += len(samples)
                    self._lock.wait_for(
                        lambda: (
                            self._closed
                            or (self._end - self._wanted) < _READ_AHEAD_SEC * AUDIO_RATE
                        )
                    )
                    if self._closed:
                        return
        except (OSError, ValueError):
            pass

        failed = False
        if not self._closed:
            try:
                failed = self._process.wait(timeout=2.0) != 0
            except subprocess.TimeoutExpired:
                pass

        with self._lock:
            self.silent = failed and self._end == self._start
            self.finished = True

    def fetch(self, start: int, count: int) -> np.ndarray:
        """Return ``(count, 2)`` float32 samples starting at ``start`` (zero-padded)."""
        sound: np.ndarray = np.zeros((count, AUDIO_CHANNELS), dtype=np.float32)
        with self._lock:
            self._wanted = max(self._wanted, start)
            oldest = start - _KEEP_BEHIND_SEC * AUDIO_RATE
            while self._blocks:
                first, block = self._blocks[0]
                if first + len(block) >= oldest:
                    break
                self._blocks.popleft()
                self.first = first + len(block)

            for first, block in self._blocks:
                low = max(start, first)
                size = min(start + count, first + len(block)) - low
                if size > 0:
                    sound[low - start : low - start + size] = block[
                        low - first : low - first + size
                    ]
            self._lock.notify_all()
        return sound

    def covers(self, position_sec: float) -> bool:
        """Return ``True`` if ``position_sec`` is buffered or within lookahead reach."""
        sample = position_sec * AUDIO_RATE
        with self._lock:
            if sample < self.first:
                return False
            return self.finished or sample <= self._end + _READ_AHEAD_SEC * AUDIO_RATE

    def close(self) -> None:
        """Stop FFmpeg and join the background reader thread cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._lock.notify_all()

        proc = self._process
        thread = self._thread
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if proc is not None:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass


def open_sound_reader(file_path: str | Path, position_sec: float) -> SoundReader:
    """Open a ``SoundReader`` slightly before ``position_sec`` for instant WSOLA headroom."""
    return SoundReader(file_path, max(0.0, float(position_sec) - _OPEN_BEFORE_SEC))
