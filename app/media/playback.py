"""Timeline playback transport state model."""

from __future__ import annotations


class PlaybackClock:
    """Tracks timeline playhead position, frame rate, duration, and transport state."""

    def __init__(self, frames_per_second: float = 30.0, total_frames: int = 1) -> None:
        self.frames_per_second = max(1.0, float(frames_per_second))
        self.total_frames = max(1, int(total_frames))
        self.is_playing = False
        self.is_looping = False
        self.current_frame = 0

    def configure(self, frames_per_second: float, total_frames: int) -> None:
        """Update project FPS and timeline duration cleanly."""
        self.frames_per_second = max(1.0, float(frames_per_second))
        self.total_frames = max(1, int(total_frames))
        self.current_frame = min(self.current_frame, self.total_frames - 1)

    def start(self, from_frame: int | None = None) -> None:
        """Mark playback active, optionally clamping to ``from_frame``."""
        if from_frame is not None:
            self.current_frame = max(0, min(self.total_frames - 1, int(from_frame)))
        self.is_playing = True

    def pause(self) -> None:
        """Pause playback at ``self.current_frame``."""
        self.is_playing = False

    def seek(self, frame_index: int) -> int:
        """Clamp and jump ``self.current_frame`` to ``frame_index``."""
        clamped = max(0, min(self.total_frames - 1, int(frame_index)))
        self.current_frame = clamped
        return clamped
