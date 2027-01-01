"""Pure stateless NLE timeline operations enforcing non-overlapping magnetic docking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from app.core.models import (
    MediaAsset,
    TimelineClip,
    TimelineTransition,
    new_entity_id,
)

TransitionKind = Literal["fade_in", "fade_out", "fade_to_black", "crossfade"]


def total_timeline_frames(clips: Sequence[TimelineClip]) -> int:
    """Return total timeline length in frames (at least 1 when empty)."""
    return max(
        (clip.timeline_start_frame + clip.duration_frames for clip in clips),
        default=1,
    )


def resolve_clip_at_frame(
    clips: Sequence[TimelineClip], frame_index: int
) -> TimelineClip | None:
    """Return the active clip covering ``frame_index``, or ``None`` if in a gap."""
    for clip in clips:
        clip_end_frame = clip.timeline_start_frame + clip.duration_frames
        if clip.timeline_start_frame <= frame_index < clip_end_frame:
            return clip
    return None


def split_clip_at_frame(
    clip: TimelineClip, split_frame: int
) -> tuple[TimelineClip, TimelineClip] | None:
    """Split ``clip`` into two flush adjacent clips at ``split_frame``."""
    local_offset = split_frame - clip.timeline_start_frame
    if local_offset <= 0 or local_offset >= clip.duration_frames:
        return None

    left_clip = clip.model_copy(
        update={
            "duration_frames": local_offset,
            "source_out_frame": clip.source_in_frame + local_offset - 1,
        }
    )
    right_clip = TimelineClip(
        id=new_entity_id(),
        track_id=clip.track_id,
        asset_id=clip.asset_id,
        timeline_start_frame=split_frame,
        duration_frames=clip.duration_frames - local_offset,
        source_in_frame=clip.source_in_frame + local_offset,
        source_out_frame=clip.source_out_frame,
        volume=clip.volume,
        muted=clip.muted,
    )
    return left_clip, right_clip


def duplicate_clip_at_frame(
    source_clip: TimelineClip, target_start_frame: int
) -> TimelineClip:
    """Create a pasted copy of ``source_clip`` starting at ``target_start_frame``."""
    return source_clip.model_copy(
        update={
            "id": new_entity_id(),
            "timeline_start_frame": max(0, int(target_start_frame)),
        }
    )


def move_clip(clip: TimelineClip, new_start_frame: int) -> TimelineClip:
    """Return a copy of ``clip`` relocated to ``new_start_frame`` (clamped >= 0)."""
    return clip.model_copy(
        update={"timeline_start_frame": max(0, int(new_start_frame))}
    )


def set_clip_duration(
    clip: TimelineClip,
    new_duration_frames: int,
    asset: MediaAsset | None,
) -> TimelineClip:
    """Adjust clip duration; still images allow arbitrary lengths, videos clamp to source."""
    safe_duration = max(1, int(new_duration_frames))
    if asset is not None and asset.kind == "video":
        max_remaining = max(1, asset.frame_count - clip.source_in_frame)
        safe_duration = min(safe_duration, max_remaining)

    return clip.model_copy(
        update={
            "duration_frames": safe_duration,
            "source_out_frame": clip.source_in_frame + safe_duration - 1,
        }
    )


def find_adjacent_clips(
    clips: Sequence[TimelineClip], reference_clip: TimelineClip
) -> tuple[TimelineClip | None, TimelineClip | None]:
    """Return ``(previous_clip, next_clip)`` on the same track ordered by start frame."""
    same_track = sorted(
        (clip for clip in clips if clip.track_id == reference_clip.track_id),
        key=lambda clip: clip.timeline_start_frame,
    )
    for index, candidate in enumerate(same_track):
        if candidate.id == reference_clip.id:
            prev_clip = same_track[index - 1] if index > 0 else None
            next_clip = same_track[index + 1] if index + 1 < len(same_track) else None
            return prev_clip, next_clip
    return None, None


def build_transition(
    track_id: str,
    kind: TransitionKind,
    duration_frames: int,
    outgoing_clip_id: str | None = None,
    incoming_clip_id: str | None = None,
) -> TimelineTransition:
    """Construct a validated ``TimelineTransition`` with clamped positive duration."""
    return TimelineTransition(
        id=new_entity_id(),
        track_id=track_id,
        outgoing_clip_id=outgoing_clip_id,
        incoming_clip_id=incoming_clip_id,
        kind=kind,
        duration_frames=max(2, int(duration_frames)),
    )


def _snap_position(
    desired_start: int,
    duration: int,
    snap_targets: Sequence[int],
    threshold: int,
) -> tuple[int, int | None]:
    """Magnetically snap either the start or end edge to the closest target."""
    best_delta = threshold + 1
    snapped_start = desired_start
    guide_frame: int | None = None

    for target in snap_targets:
        start_delta = abs(desired_start - target)
        if start_delta <= threshold and start_delta < best_delta:
            best_delta = start_delta
            snapped_start = target
            guide_frame = target

        end_delta = abs((desired_start + duration) - target)
        if end_delta <= threshold and end_delta < best_delta:
            best_delta = end_delta
            snapped_start = max(0, target - duration)
            guide_frame = target

    return snapped_start, guide_frame


def resolve_non_overlapping_move(
    clips: Sequence[TimelineClip],
    moved_clip_id: str,
    desired_start_frame: int,
    *,
    playhead_frame: int = -1,
    snap_threshold_frames: int = 4,
) -> tuple[list[TimelineClip], int | None]:
    """Dock/reorder ``moved_clip_id`` with magnetic snapping and zero track overlap.

    Returns ``(updated_clips, snap_guide_frame)`` where no two clips on the same
    track share any frame.
    """
    moved = next((c for c in clips if c.id == moved_clip_id), None)
    if moved is None:
        return list(clips), None

    other_tracks = [c for c in clips if c.track_id != moved.track_id]
    siblings = sorted(
        (c for c in clips if c.track_id == moved.track_id and c.id != moved_clip_id),
        key=lambda c: c.timeline_start_frame,
    )

    # Collect magnetic snap edges: frame 0, playhead, and sibling start/end boundaries.
    snap_targets = [0]
    if playhead_frame >= 0:
        snap_targets.append(playhead_frame)
    for sib in siblings:
        snap_targets.append(sib.timeline_start_frame)
        snap_targets.append(sib.timeline_start_frame + sib.duration_frames)

    snapped_start, snap_guide = _snap_position(
        max(0, int(desired_start_frame)),
        moved.duration_frames,
        snap_targets,
        max(0, int(snap_threshold_frames)),
    )

    # Decide insertion order by comparing moved clip's center against sibling midpoints.
    moved_center = snapped_start + (moved.duration_frames / 2.0)
    insert_index = 0
    for sib in siblings:
        sib_center = sib.timeline_start_frame + (sib.duration_frames / 2.0)
        if moved_center >= sib_center:
            insert_index += 1
        else:
            break

    # Clamp against the preceding sibling's end so moved clip docks cleanly without overlap.
    min_allowed = (
        siblings[insert_index - 1].timeline_start_frame
        + siblings[insert_index - 1].duration_frames
        if insert_index > 0
        else 0
    )
    final_start = max(min_allowed, snapped_start)
    if insert_index > 0 and final_start == min_allowed:
        snap_guide = min_allowed

    placed_moved = moved.model_copy(update={"timeline_start_frame": final_start})
    ordered: list[TimelineClip] = [
        *siblings[:insert_index],
        placed_moved,
        *siblings[insert_index:],
    ]

    # Push any right-hand siblings cleanly rightward if the moved clip intrudes on them.
    resolved_track: list[TimelineClip] = []
    cursor_end = 0
    for clip in ordered:
        start = max(cursor_end, clip.timeline_start_frame)
        resolved_clip = (
            clip
            if start == clip.timeline_start_frame
            else clip.model_copy(update={"timeline_start_frame": start})
        )
        resolved_track.append(resolved_clip)
        cursor_end = start + resolved_clip.duration_frames

    return [*other_tracks, *resolved_track], snap_guide


def pack_track_clips(clips: Sequence[TimelineClip]) -> list[TimelineClip]:
    """Dock all clips on each track flush end-to-end starting at frame 0 (no gaps)."""
    by_track: dict[str, list[TimelineClip]] = {}
    for clip in clips:
        by_track.setdefault(clip.track_id, []).append(clip)

    packed: list[TimelineClip] = []
    for track_clips in by_track.values():
        cursor = 0
        for clip in sorted(track_clips, key=lambda c: c.timeline_start_frame):
            packed.append(clip.model_copy(update={"timeline_start_frame": cursor}))
            cursor += clip.duration_frames
    return packed


def find_non_overlapping_insert_frame(
    clips: Sequence[TimelineClip],
    track_id: str,
    desired_start: int,
    duration_frames: int,
) -> int:
    """Return a non-overlapping start frame at or right after ``desired_start``."""
    same_track = sorted(
        (c for c in clips if c.track_id == track_id),
        key=lambda c: c.timeline_start_frame,
    )
    candidate = max(0, int(desired_start))
    for existing in same_track:
        existing_start = existing.timeline_start_frame
        existing_end = existing_start + existing.duration_frames
        if candidate + duration_frames <= existing_start:
            return candidate
        if candidate < existing_end:
            candidate = existing_end
    return candidate


def prune_invalid_transitions(
    clips: Sequence[TimelineClip], transitions: Sequence[TimelineTransition]
) -> list[TimelineTransition]:
    """Keep only transitions whose referenced clips exist and remain cleanly docked."""
    clips_by_id = {clip.id: clip for clip in clips}
    valid: list[TimelineTransition] = []

    for transition in transitions:
        if transition.kind == "fade_in":
            if transition.incoming_clip_id in clips_by_id:
                valid.append(transition)
        elif transition.kind == "fade_out":
            if transition.outgoing_clip_id in clips_by_id:
                valid.append(transition)
        else:
            out_clip = (
                clips_by_id.get(transition.outgoing_clip_id)
                if transition.outgoing_clip_id
                else None
            )
            in_clip = (
                clips_by_id.get(transition.incoming_clip_id)
                if transition.incoming_clip_id
                else None
            )
            if out_clip is None:
                continue
            if in_clip is None:
                # Allow tail fade_to_black on a lone clip, or require adjacency if both exist.
                if transition.kind == "fade_to_black":
                    valid.append(transition)
                continue
            out_end = out_clip.timeline_start_frame + out_clip.duration_frames
            if abs(in_clip.timeline_start_frame - out_end) <= 1:
                valid.append(transition)
    return valid
