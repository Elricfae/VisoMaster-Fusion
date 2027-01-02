"""Shared frame-to-timecode conversion utilities for timeline and playback."""

from __future__ import annotations

import math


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


def parse_flexible_timecode(timecode_text: str, frames_per_second: float) -> int:
    """Parse ``HH:MM:SS:FF``, ``MM:SS:FF``, ``MM:SS``, or seconds into a frame index."""
    safe_fps = _validated_fps(frames_per_second)
    nominal_fps = max(1, int(round(safe_fps)))

    raw = timecode_text.strip()
    if not raw:
        raise ValueError("Timecode text cannot be empty.")

    normalized = raw.replace(";", ":")
    if ":" in normalized:
        segments = [seg.strip() for seg in normalized.split(":")]
        if any(not seg for seg in segments):
            raise ValueError(f"Malformed timecode: {timecode_text!r}.")
        if len(segments) == 4:
            hours, minutes, seconds, frame_part = (int(seg) for seg in segments)
            if min(hours, minutes, seconds, frame_part) < 0:
                raise ValueError(
                    f"Timecode components cannot be negative: {timecode_text!r}."
                )
            return (((hours * 3600) + (minutes * 60) + seconds) * nominal_fps) + (
                frame_part
            )
        if len(segments) == 3:
            minutes, seconds, frame_part = (int(seg) for seg in segments)
            if min(minutes, seconds, frame_part) < 0:
                raise ValueError(
                    f"Timecode components cannot be negative: {timecode_text!r}."
                )
            return (((minutes * 60) + seconds) * nominal_fps) + frame_part
        if len(segments) == 2:
            minutes = int(segments[0])
            if minutes < 0:
                raise ValueError(
                    f"Timecode components cannot be negative: {timecode_text!r}."
                )
            if "." in segments[1]:
                sec_float = float(segments[1])
                if not math.isfinite(sec_float) or sec_float < 0.0:
                    raise ValueError(f"Invalid seconds value: {timecode_text!r}.")
                return seconds_to_frames((minutes * 60.0) + sec_float, safe_fps)
            seconds = int(segments[1])
            if seconds < 0:
                raise ValueError(
                    f"Timecode components cannot be negative: {timecode_text!r}."
                )
            return ((minutes * 60) + seconds) * nominal_fps
        raise ValueError(f"Unsupported timecode format: {timecode_text!r}.")

    sec_text = normalized[:-1].strip() if normalized.lower().endswith("s") else normalized
    sec_value = float(sec_text)
    if not math.isfinite(sec_value) or sec_value < 0.0:
        raise ValueError(f"Invalid seconds value: {timecode_text!r}.")
    return seconds_to_frames(sec_value, safe_fps)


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
