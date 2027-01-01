"""Picture-led live audio sink backed by ``PictureClock`` and WSOLA ``SoundStretcher``.

Runs ``QAudioSink`` in push mode inside a dedicated daemon thread with its own
``QEventLoop`` (zero ``stateChanged`` signal connections, preserving PySide6 6.11
compatibility). Audio tracks the exact displayed video frame timestamp, compensates
for sink + OS output latency, and smoothly stretches without pitch shift when heavy
AI pipelines or VFR timestamps shift playback speed.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore

from app.media.audio_sync import (
    AUDIO_CHANNELS,
    AUDIO_HOP,
    AUDIO_RATE,
    PictureClock,
    SoundReader,
    SoundStretcher,
    open_sound_reader,
)

logger = logging.getLogger(__name__)

_SINK_SEC = 0.12  # ~120 ms audio device queue ahead of hardware playback
_DEVICE_SEC = 0.065 if sys.platform == "win32" else 0.030  # OS audio output latency


def _open_audio_sink() -> tuple[Any, type]:
    """Create a 48 kHz stereo ``QAudioSink`` preferring Float32 with Int16 fallback."""
    from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

    output_device = QMediaDevices.defaultAudioOutput()
    if output_device.isNull():
        raise RuntimeError("No audio output device available")

    sound_format = QAudioFormat()
    sound_format.setSampleRate(AUDIO_RATE)
    sound_format.setChannelCount(AUDIO_CHANNELS)
    sound_format.setSampleFormat(QAudioFormat.SampleFormat.Float)
    sample_type: type = np.float32

    if not output_device.isFormatSupported(sound_format):
        sound_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        sample_type = np.int16
        if not output_device.isFormatSupported(sound_format):
            raise RuntimeError("Audio output does not support 48 kHz stereo PCM")

    sink = QAudioSink(output_device, sound_format)
    sink.setBufferSize(int(_SINK_SEC * AUDIO_RATE) * sound_format.bytesPerFrame())
    return sink, sample_type


def _block_to_bytes(block: np.ndarray, sample_type: type) -> bytes:
    """Serialize a ``(AUDIO_HOP, 2)`` float32 audio block to device sample bytes."""
    if sample_type is np.int16:
        scaled = np.clip(block, -1.0, 1.0) * 32767.0
        return scaled.astype(np.int16).tobytes()
    return block.astype(np.float32, copy=False).tobytes()


class TimelineAudioPlayer(QtCore.QObject):
    """Plays timeline clip audio tightly synced to displayed video frames."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._muted = False
        self._volume = 1.0
        self._clock = PictureClock()
        self._active_clip_id: str | None = None
        self._active_path: str | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._direct_sink: Any = None

    @property
    def is_muted(self) -> bool:
        """Return ``True`` when audio playback is muted."""
        return self._muted

    @property
    def is_playing(self) -> bool:
        """Return ``True`` while the live audio thread is active."""
        return self._thread is not None and self._thread.is_alive()

    def set_volume(self, volume: float) -> None:
        """Set playback gain in ``[0.0, 2.0]``."""
        self._volume = max(0.0, min(2.0, float(volume)))

    def set_muted(self, muted: bool) -> None:
        """Toggle mute state; muting stops active audio immediately."""
        self._muted = bool(muted)
        if self._muted:
            self.stop()

    def start_for_clip(
        self, clip_id: str, file_path: Path, position_sec: float
    ) -> None:
        """Start or switch the live sound thread for ``clip_id`` at ``position_sec``."""
        if self._muted:
            return
        resolved_str = str(file_path)
        if (
            self.is_playing
            and self._active_clip_id == clip_id
            and self._active_path == resolved_str
        ):
            return

        self.stop()
        self._clock.reset()
        self._active_clip_id = clip_id
        self._active_path = resolved_str
        stop_evt = threading.Event()
        self._stop_event = stop_evt
        self._thread = threading.Thread(
            target=self._play_loop,
            args=(resolved_str, max(0.0, float(position_sec)), stop_evt),
            name="VisoMasterLiveSound",
            daemon=True,
        )
        self._thread.start()

    def frame_shown(
        self,
        *,
        clip_id: str | None,
        file_path: Path | None,
        media_position_sec: float | None,
        clip_muted: bool,
        clip_has_audio: bool,
    ) -> None:
        """Notify live sound that a video frame was just displayed on screen."""
        if (
            self._muted
            or clip_muted
            or not clip_has_audio
            or clip_id is None
            or file_path is None
            or media_position_sec is None
        ):
            if self.is_playing:
                self.stop()
            return

        if clip_id != self._active_clip_id or not self.is_playing:
            self.start_for_clip(clip_id, file_path, media_position_sec)
        self._clock.shown(media_position_sec, time.perf_counter())

    def load_and_play_clip_async(
        self, file_path: Path, start_seconds: float, duration_seconds: float
    ) -> None:
        """Compatibility helper starting clip playback at ``start_seconds``."""
        if duration_seconds <= 0.0:
            self.stop()
            return
        self.start_for_clip(str(file_path), file_path, start_seconds)

    def play_pcm(self, pcm_bytes: bytes) -> None:
        """Play a short raw 48 kHz stereo Int16 PCM buffer directly (for smoke tests)."""
        self.stop()
        if not pcm_bytes or self._muted:
            return
        try:
            from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

            output_device = QMediaDevices.defaultAudioOutput()
            if output_device.isNull():
                return
            fmt = QAudioFormat()
            fmt.setSampleRate(AUDIO_RATE)
            fmt.setChannelCount(AUDIO_CHANNELS)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            sink = QAudioSink(output_device, fmt, self)
            sink.setVolume(self._volume)
            io_dev = sink.start()
            if io_dev is None:
                sink.deleteLater()
                return
            self._direct_sink = sink
            io_dev.write(pcm_bytes)
        except Exception as exc:
            logger.warning("Direct PCM playback unavailable: %s", exc)
            self._release_direct_sink()

    def stop(self) -> None:
        """Stop live audio playback and join its background thread cleanly."""
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._active_clip_id = None
        self._active_path = None
        self._clock.reset()
        self._release_direct_sink()

    def _release_direct_sink(self) -> None:
        sink = self._direct_sink
        self._direct_sink = None
        if sink is not None:
            try:
                sink.stop()
                sink.deleteLater()
            except Exception:
                pass

    def _play_loop(
        self, file_path: str, initial_position_sec: float, stop_evt: threading.Event
    ) -> None:
        """Dedicated off-UI audio loop syncing WSOLA blocks to ``PictureClock``."""
        from PySide6.QtMultimedia import QtAudio

        reader: SoundReader | None = None
        sink: Any = None
        events = QtCore.QEventLoop()
        try:
            sink, sample_type = _open_audio_sink()
            output = sink.start()
            if output is None:
                raise RuntimeError(f"QAudioSink failed to start: {sink.error()}")

            frame_bytes = int(sink.format().bytesPerFrame())
            if int(sink.bufferSize()) < AUDIO_HOP * frame_bytes:
                raise RuntimeError("Audio sink buffer smaller than one 20 ms hop")

            reader = open_sound_reader(file_path, initial_position_sec)
            stretcher = SoundStretcher(
                lambda start, count: reader.fetch(start, count)
                if reader is not None
                else np.zeros((count, AUDIO_CHANNELS), dtype=np.float32)
            )

            while not stop_evt.is_set():
                events.processEvents()
                if reader.silent:
                    return
                if sink.error() not in (
                    QtAudio.Error.NoError,
                    QtAudio.Error.UnderrunError,
                ):
                    raise RuntimeError(f"Audio output error: {sink.error()}")

                free_bytes = int(sink.bytesFree())
                if free_bytes < AUDIO_HOP * frame_bytes:
                    stop_evt.wait(0.004)
                    continue

                now = time.perf_counter()
                queued_sec = (
                    max(0, int(sink.bufferSize()) - free_bytes)
                    / float(frame_bytes)
                    / float(AUDIO_RATE)
                )
                target = self._clock.at(now + queued_sec + _DEVICE_SEC, now)
                if target is not None:
                    clamped_pos = max(0.0, target[0])
                    target = (clamped_pos, target[1])
                    if not reader.covers(clamped_pos):
                        reader.close()
                        reader = open_sound_reader(file_path, clamped_pos)

                block = stretcher.next_block(target) * self._volume
                output.write(_block_to_bytes(block, sample_type))
        except Exception as exc:
            logger.warning("Live audio stopped: %s", exc)
        finally:
            if sink is not None:
                try:
                    sink.stop()
                except Exception:
                    pass
            if reader is not None:
                reader.close()
