"""Shared frame-to-timecode conversion utilities for timeline and playback."""

from __future__ import annotations


def _validated_fps(frames_per_second: float) -> float:
    """Ensure ``frames_per_second`` is positive before performing math."""
    if frames_per_second <= 0.0:
        raise ValueError(
            f"frames_per_second must be positive, got {frames_per_second}."
        )
    return float(frames_per_second)


def frames_to_seconds(frame_index: int, frames_per_second: float) -> float:
    """Convert a non-negative ``frame_index`` into elapsed seconds."""
    safe_fps = _validated_fps(frames_per_second)
    clamped_frame = max(0, int(frame_index))
    return clamped_frame / safe_fps


def seconds_to_frames(duration_seconds: float, frames_per_second: float) -> int:
    """Convert a duration in seconds into the nearest non-negative frame count."""
    safe_fps = _validated_fps(frames_per_second)
    clamped_seconds = max(0.0, float(duration_seconds))
    return int(round(clamped_seconds * safe_fps))


def format_timecode(frame_index: int, frames_per_second: float) -> str:
    """Format a timeline ``frame_index`` as ``HH:MM:SS:FF``."""
    safe_fps = _validated_fps(frames_per_second)
    nominal_fps = max(1, int(round(safe_fps)))
    clamped_frame = max(0, int(frame_index))

    # Split total frames using the rounded nominal frame rate so FF stays in [0, fps - 1].
    total_seconds, frame_remainder = divmod(clamped_frame, nominal_fps)
    total_minutes, second_remainder = divmod(total_seconds, 60)
    hours, minute_remainder = divmod(total_minutes, 60)
    return (
        f"{hours:02d}:{minute_remainder:02d}:{second_remainder:02d}:"
        f"{frame_remainder:02d}"
    )


def parse_timecode(timecode_text: str, frames_per_second: float) -> int:
    """Parse an ``HH:MM:SS:FF`` string back into a timeline frame index."""
    safe_fps = _validated_fps(frames_per_second)
    nominal_fps = max(1, int(round(safe_fps)))

    segments = timecode_text.strip().split(":")
    if len(segments) != 4:
        raise ValueError(f"Expected HH:MM:SS:FF timecode, got {timecode_text!r}.")

    hours, minutes, seconds, frame_part = (int(segment) for segment in segments)
    if min(hours, minutes, seconds, frame_part) < 0:
        raise ValueError(f"Timecode components cannot be negative: {timecode_text!r}.")

    total_seconds = (hours * 3600) + (minutes * 60) + seconds
    return (total_seconds * nominal_fps) + frame_part


def format_duration_hms(duration_seconds: float) -> str:
    """Format a non-negative duration in seconds as ``HH:MM:SS``."""
    total_seconds = int(round(max(0.0, float(duration_seconds))))
    total_minutes, second_remainder = divmod(total_seconds, 60)
    hours, minute_remainder = divmod(total_minutes, 60)
    return f"{hours:02d}:{minute_remainder:02d}:{second_remainder:02d}"


def parse_duration_hms(hms_text: str) -> float:
    """Parse an ``HH:MM:SS`` duration string into total seconds."""
    segments = hms_text.strip().split(":")
    if len(segments) != 3:
        raise ValueError(f"Expected HH:MM:SS duration, got {hms_text!r}.")

    hours, minutes, seconds = (int(segment) for segment in segments)
    if min(hours, minutes, seconds) < 0 or minutes >= 60 or seconds >= 60:
        raise ValueError(f"Invalid HH:MM:SS duration: {hms_text!r}.")

    return float((hours * 3600) + (minutes * 60) + seconds)
