"""Pure stateless NLE timeline operations enforcing non-overlapping magnetic docking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import itertools
from typing import Literal

from app.core.models import (
    PREVIEW_TRACK_ID,
    MediaAsset,
    TimelineClip,
    TimelineTransition,
    new_entity_id,
)

TransitionKind = Literal["fade_in", "fade_out", "fade_to_black", "crossfade"]


def build_preview_clip(
    asset: MediaAsset, track_id: str = PREVIEW_TRACK_ID
) -> TimelineClip:
    """Create a full-length ephemeral clip representing ``asset`` on the Preview lane."""
    duration = max(1, int(asset.frame_count))
    return TimelineClip(
        track_id=track_id,
        asset_id=asset.id,
        timeline_start_frame=0,
        duration_frames=duration,
        source_in_frame=0,
        source_out_frame=max(0, duration - 1),
    )


def build_clip_from_segment(
    track_id: str,
    asset: MediaAsset,
    timeline_start_frame: int,
    source_in_frame: int,
    duration_frames: int,
    *,
    volume: float = 1.0,
    muted: bool = False,
) -> TimelineClip:
    """Build a validated ``TimelineClip`` from a source segment clamped to ``asset``."""
    if asset.kind == "video":
        max_frame_index = max(0, int(asset.frame_count) - 1)
        safe_in = max(0, min(max_frame_index, int(source_in_frame)))
        max_duration = max(1, int(asset.frame_count) - safe_in)
        safe_duration = max(1, min(int(duration_frames), max_duration))
        safe_out = safe_in + safe_duration - 1
    else:
        safe_in = 0
        safe_duration = max(1, int(duration_frames))
        safe_out = safe_duration - 1

    return TimelineClip(
        id=new_entity_id(),
        track_id=track_id,
        asset_id=asset.id,
        timeline_start_frame=max(0, int(timeline_start_frame)),
        duration_frames=safe_duration,
        source_in_frame=safe_in,
        source_out_frame=safe_out,
        volume=float(volume),
        muted=bool(muted),
    )


def trim_clip_edge(
    clips: Sequence[TimelineClip],
    clip_id: str,
    edge: Literal["left", "right"],
    target_frame: int,
    asset: MediaAsset | None,
    transitions: Sequence[TimelineTransition] = (),
) -> list[TimelineClip]:
    """Trim a clip's left or right edge clamped to source bounds and neighbor clips."""
    clip = next((c for c in clips if c.id == clip_id), None)
    if clip is None:
        return list(clips)

    prev_clip, next_clip = find_adjacent_clips(clips, clip)
    clip_start = clip.timeline_start_frame
    clip_end = clip_start + clip.duration_frames
    is_image = asset is not None and asset.kind == "image"

    left_cf = (
        find_crossfade_between(transitions, prev_clip.id, clip.id)
        if prev_clip is not None
        else None
    )
    right_cf = (
        find_crossfade_between(transitions, clip.id, next_clip.id)
        if next_clip is not None
        else None
    )

    if edge == "left":
        if prev_clip is None:
            min_start = 0
        elif left_cf is not None:
            min_start = prev_clip.timeline_start_frame + 1
        else:
            min_start = prev_clip.timeline_start_frame + prev_clip.duration_frames
        min_start = max(0, min_start)
        if not is_image:
            min_start = max(min_start, clip_start - clip.source_in_frame)
        max_start = clip_end - 1
        if left_cf is not None and prev_clip is not None:
            prev_end = prev_clip.timeline_start_frame + prev_clip.duration_frames
            max_start = min(max_start, prev_end - 2)
        if right_cf is not None and next_clip is not None:
            max_start = min(max_start, next_clip.timeline_start_frame - 1)
        max_start = max(min_start, max_start)
        new_start = max(min_start, min(max_start, int(target_frame)))
        delta = new_start - clip_start
        new_duration = max(1, clip_end - new_start)
        new_source_in = 0 if is_image else max(0, clip.source_in_frame + delta)
        updated = clip.model_copy(
            update={
                "timeline_start_frame": new_start,
                "duration_frames": new_duration,
                "source_in_frame": new_source_in,
                "source_out_frame": new_source_in + new_duration - 1,
            }
        )
    else:
        min_end = clip_start + 1
        if left_cf is not None and prev_clip is not None:
            prev_end = prev_clip.timeline_start_frame + prev_clip.duration_frames
            min_end = max(min_end, prev_end + 1)
        if right_cf is not None and next_clip is not None:
            min_end = max(min_end, next_clip.timeline_start_frame + 2)
        max_end: int | None
        if next_clip is None:
            max_end = None
        elif right_cf is not None:
            max_end = next_clip.timeline_start_frame + next_clip.duration_frames - 1
        else:
            max_end = next_clip.timeline_start_frame
        if asset is not None and asset.kind == "video":
            video_max_end = clip_start + max(
                1, int(asset.frame_count) - clip.source_in_frame
            )
            max_end = video_max_end if max_end is None else min(max_end, video_max_end)
        new_end = max(min_end, int(target_frame))
        if max_end is not None:
            new_end = min(new_end, max(min_end, max_end))
        new_duration = max(1, new_end - clip_start)
        updated = clip.model_copy(
            update={
                "duration_frames": new_duration,
                "source_out_frame": clip.source_in_frame + new_duration - 1,
            }
        )

    return [updated if c.id == clip.id else c for c in clips]


def resolve_clip_fps(
    clip: TimelineClip,
    assets_by_id: Mapping[str, MediaAsset],
    fallback_fps: float,
) -> float:
    """Return ``clip``'s native video FPS when valid, otherwise ``fallback_fps``."""
    asset = assets_by_id.get(clip.asset_id)
    if (
        asset is not None
        and asset.kind == "video"
        and 1.0 <= asset.frames_per_second <= 240.0
    ):
        return float(asset.frames_per_second)
    return max(1.0, float(fallback_fps))


def resolve_effective_fps(
    clips: Sequence[TimelineClip],
    assets_by_id: Mapping[str, MediaAsset],
    frame_index: int,
    fallback_fps: float,
) -> float:
    """Resolve display/playback FPS at ``frame_index`` preferring the active video clip."""
    active_clip = resolve_clip_at_frame(clips, frame_index)
    if active_clip is not None:
        asset = assets_by_id.get(active_clip.asset_id)
        if (
            asset is not None
            and asset.kind == "video"
            and 1.0 <= asset.frames_per_second <= 240.0
        ):
            return float(asset.frames_per_second)

    for clip in sorted(clips, key=lambda c: c.timeline_start_frame):
        asset = assets_by_id.get(clip.asset_id)
        if (
            asset is not None
            and asset.kind == "video"
            and 1.0 <= asset.frames_per_second <= 240.0
        ):
            return float(asset.frames_per_second)

    return max(1.0, float(fallback_fps))


def collect_timeline_video_fps_summary(
    clips: Sequence[TimelineClip],
    assets_by_id: Mapping[str, MediaAsset],
) -> tuple[float, float] | None:
    """Return ``(min_fps, max_fps)`` across video clips in ``clips``, or ``None``."""
    video_rates: list[float] = []
    for clip in clips:
        asset = assets_by_id.get(clip.asset_id)
        if (
            asset is not None
            and asset.kind == "video"
            and 1.0 <= asset.frames_per_second <= 240.0
        ):
            video_rates.append(float(asset.frames_per_second))
    if not video_rates:
        return None
    return min(video_rates), max(video_rates)


def resolve_sequence_target_fps(
    clips: Sequence[TimelineClip],
    assets_by_id: Mapping[str, MediaAsset],
    fallback_fps: float,
) -> float:
    """Return highest native video FPS among ``clips``, or ``fallback_fps`` if none."""
    summary = collect_timeline_video_fps_summary(clips, assets_by_id)
    if summary is not None:
        return summary[1]
    return max(1.0, float(fallback_fps))


def compute_timeline_duration_seconds(
    clips: Sequence[TimelineClip],
    assets_by_id: Mapping[str, MediaAsset],
    sequence_fps: float,
) -> float:
    """Compute true wall-clock duration in seconds across mixed-FPS clips, overlaps & gaps."""
    safe_seq_fps = max(1.0, float(sequence_fps))
    ordered = sorted(clips, key=lambda c: c.timeline_start_frame)
    cursor_frame = 0
    total_sec = 0.0
    for clip in ordered:
        if clip.timeline_start_frame > cursor_frame:
            total_sec += (clip.timeline_start_frame - cursor_frame) / safe_seq_fps
        clip_fps = resolve_clip_fps(clip, assets_by_id, safe_seq_fps)
        clip_end = clip.timeline_start_frame + max(0, int(clip.duration_frames))
        # Any portion overlapping the preceding clip is already counted in its span.
        effective_frames = max(
            0, clip_end - max(cursor_frame, clip.timeline_start_frame)
        )
        total_sec += effective_frames / clip_fps
        cursor_frame = max(cursor_frame, clip_end)
    return total_sec


def total_timeline_frames(clips: Sequence[TimelineClip]) -> int:
    """Return total timeline length in frames (at least 1 when empty)."""
    return max(
        (clip.timeline_start_frame + clip.duration_frames for clip in clips),
        default=1,
    )


def find_overlapping_clips_at_frame(
    clips: Sequence[TimelineClip], frame_index: int
) -> list[TimelineClip]:
    """Return all clips covering ``frame_index`` sorted by ``timeline_start_frame``."""
    covering = [
        clip
        for clip in clips
        if clip.timeline_start_frame
        <= frame_index
        < (clip.timeline_start_frame + clip.duration_frames)
    ]
    covering.sort(key=lambda c: c.timeline_start_frame)
    return covering


def resolve_clip_at_frame(
    clips: Sequence[TimelineClip], frame_index: int
) -> TimelineClip | None:
    """Return the active clip covering ``frame_index`` (switching at crossfade midpoint)."""
    covering = find_overlapping_clips_at_frame(clips, frame_index)
    if not covering:
        return None
    if len(covering) == 1:
        return covering[0]
    out_clip, in_clip = covering[0], covering[1]
    overlap_start = in_clip.timeline_start_frame
    overlap_end = out_clip.timeline_start_frame + out_clip.duration_frames
    midpoint = (overlap_start + overlap_end) // 2
    return out_clip if frame_index < midpoint else in_clip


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


def has_unintended_overlap(
    clips: Sequence[TimelineClip],
    transitions: Sequence[TimelineTransition] = (),
) -> bool:
    """Return ``True`` if any two same-track clips overlap without a valid crossfade."""
    ordered = sorted(clips, key=lambda c: (c.track_id, c.timeline_start_frame))
    for prev_clip, next_clip in itertools.pairwise(ordered):
        if prev_clip.track_id != next_clip.track_id:
            continue
        prev_end = prev_clip.timeline_start_frame + prev_clip.duration_frames
        if prev_end <= next_clip.timeline_start_frame:
            continue
        crossfade = find_crossfade_between(transitions, prev_clip.id, next_clip.id)
        next_end = next_clip.timeline_start_frame + next_clip.duration_frames
        if (
            crossfade is not None
            and prev_clip.timeline_start_frame
            < next_clip.timeline_start_frame
            < prev_end
            < next_end
        ):
            continue
        return True
    return False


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
    transitions: Sequence[TimelineTransition] = (),
) -> tuple[list[TimelineClip], int | None]:
    """Dock/reorder ``moved_clip_id`` with magnetic snapping while preserving other crossfades."""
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

    # Push any right-hand siblings cleanly rightward while preserving untouched crossfades.
    resolved_track: list[TimelineClip] = []
    prev_resolved: TimelineClip | None = None
    for clip in ordered:
        if prev_resolved is None:
            start = max(0, clip.timeline_start_frame)
        else:
            prev_end = (
                prev_resolved.timeline_start_frame + prev_resolved.duration_frames
            )
            cf = find_crossfade_between(transitions, prev_resolved.id, clip.id)
            if (
                cf is not None
                and prev_resolved.id != moved_clip_id
                and clip.id != moved_clip_id
            ):
                overlap = max(
                    0,
                    min(
                        int(cf.duration_frames),
                        prev_resolved.duration_frames - 1,
                        clip.duration_frames - 1,
                    ),
                )
                start = max(prev_resolved.timeline_start_frame + 1, prev_end - overlap)
            else:
                start = max(prev_end, clip.timeline_start_frame)
        resolved_clip = (
            clip
            if start == clip.timeline_start_frame
            else clip.model_copy(update={"timeline_start_frame": start})
        )
        resolved_track.append(resolved_clip)
        prev_resolved = resolved_clip

    return [*other_tracks, *resolved_track], snap_guide


def pack_track_clips(
    clips: Sequence[TimelineClip],
    transitions: Sequence[TimelineTransition] = (),
) -> list[TimelineClip]:
    """Dock clips end-to-end starting at frame 0 while preserving crossfade overlaps."""
    by_track: dict[str, list[TimelineClip]] = {}
    for clip in clips:
        by_track.setdefault(clip.track_id, []).append(clip)

    packed: list[TimelineClip] = []
    for track_clips in by_track.values():
        ordered = sorted(track_clips, key=lambda c: c.timeline_start_frame)
        prev_placed: TimelineClip | None = None
        for clip in ordered:
            if prev_placed is None:
                start = 0
            else:
                prev_end = (
                    prev_placed.timeline_start_frame + prev_placed.duration_frames
                )
                cf = find_crossfade_between(transitions, prev_placed.id, clip.id)
                if cf is not None:
                    overlap = max(
                        0,
                        min(
                            int(cf.duration_frames),
                            prev_placed.duration_frames - 1,
                            clip.duration_frames - 1,
                        ),
                    )
                    start = max(
                        prev_placed.timeline_start_frame + 1, prev_end - overlap
                    )
                else:
                    start = prev_end
            placed = clip.model_copy(update={"timeline_start_frame": start})
            packed.append(placed)
            prev_placed = placed
    return packed


def find_crossfade_between(
    transitions: Sequence[TimelineTransition],
    outgoing_clip_id: str,
    incoming_clip_id: str,
) -> TimelineTransition | None:
    """Return the crossfade transition linking ``outgoing_clip_id -> incoming_clip_id``."""
    for transition in transitions:
        if (
            transition.kind == "crossfade"
            and transition.outgoing_clip_id == outgoing_clip_id
            and transition.incoming_clip_id == incoming_clip_id
        ):
            return transition
    return None


def max_crossfade_duration(
    clips: Sequence[TimelineClip],
    transitions: Sequence[TimelineTransition],
    outgoing_clip_id: str,
    incoming_clip_id: str,
    *,
    ignore_transition_id: str | None = None,
) -> int:
    """Return max safe crossfade overlap preventing triple-overlap or clip collapse."""
    clips_by_id = {c.id: c for c in clips}
    out_clip = clips_by_id.get(outgoing_clip_id)
    in_clip = clips_by_id.get(incoming_clip_id)
    if out_clip is None or in_clip is None:
        return 0

    out_used_left = 0
    in_used_right = 0
    for trans in transitions:
        if trans.kind != "crossfade" or trans.id == ignore_transition_id:
            continue
        if trans.incoming_clip_id == outgoing_clip_id:
            out_used_left = max(out_used_left, int(trans.duration_frames))
        if trans.outgoing_clip_id == incoming_clip_id:
            in_used_right = max(in_used_right, int(trans.duration_frames))

    avail_out = max(0, out_clip.duration_frames - out_used_left - 1)
    avail_in = max(0, in_clip.duration_frames - in_used_right - 1)
    return min(avail_out, avail_in)


def apply_crossfade_overlap(
    clips: Sequence[TimelineClip],
    transitions: Sequence[TimelineTransition],
    transition: TimelineTransition,
) -> tuple[list[TimelineClip], TimelineTransition] | None:
    """Slide ``incoming_clip`` (and downstream clips) to overlap ``outgoing_clip`` by duration.

    Returns ``(updated_clips, clamped_transition)`` or ``None`` if clips cannot overlap.
    """
    if (
        transition.kind != "crossfade"
        or transition.outgoing_clip_id is None
        or transition.incoming_clip_id is None
    ):
        return None

    clips_by_id = {c.id: c for c in clips}
    out_clip = clips_by_id.get(transition.outgoing_clip_id)
    in_clip = clips_by_id.get(transition.incoming_clip_id)
    if out_clip is None or in_clip is None or out_clip.track_id != in_clip.track_id:
        return None

    max_safe = max_crossfade_duration(
        clips,
        transitions,
        out_clip.id,
        in_clip.id,
        ignore_transition_id=transition.id,
    )
    if max_safe < 2:
        return None

    eff_duration = max(2, min(int(transition.duration_frames), max_safe))
    clamped_trans = transition.model_copy(update={"duration_frames": eff_duration})

    out_end = out_clip.timeline_start_frame + out_clip.duration_frames
    target_in_start = max(out_clip.timeline_start_frame + 1, out_end - eff_duration)
    delta = target_in_start - in_clip.timeline_start_frame

    same_track = sorted(
        (c for c in clips if c.track_id == out_clip.track_id),
        key=lambda c: c.timeline_start_frame,
    )
    other_tracks = [c for c in clips if c.track_id != out_clip.track_id]

    in_idx = next((i for i, c in enumerate(same_track) if c.id == in_clip.id), -1)
    if in_idx < 0:
        return None

    updated_track: list[TimelineClip] = []
    for idx, clip in enumerate(same_track):
        if idx >= in_idx and delta != 0:
            updated_track.append(
                clip.model_copy(
                    update={
                        "timeline_start_frame": max(
                            0, clip.timeline_start_frame + delta
                        )
                    }
                )
            )
        else:
            updated_track.append(clip)

    return [*other_tracks, *updated_track], clamped_trans


def remove_crossfade_overlap(
    clips: Sequence[TimelineClip],
    transition: TimelineTransition,
) -> list[TimelineClip]:
    """Slide ``incoming_clip`` (and downstream clips) back flush to ``outgoing_clip``'s end."""
    if (
        transition.kind != "crossfade"
        or transition.outgoing_clip_id is None
        or transition.incoming_clip_id is None
    ):
        return list(clips)

    clips_by_id = {c.id: c for c in clips}
    out_clip = clips_by_id.get(transition.outgoing_clip_id)
    in_clip = clips_by_id.get(transition.incoming_clip_id)
    if out_clip is None or in_clip is None or out_clip.track_id != in_clip.track_id:
        return list(clips)

    out_end = out_clip.timeline_start_frame + out_clip.duration_frames
    current_overlap = out_end - in_clip.timeline_start_frame
    if current_overlap <= 0:
        return list(clips)

    same_track = sorted(
        (c for c in clips if c.track_id == out_clip.track_id),
        key=lambda c: c.timeline_start_frame,
    )
    other_tracks = [c for c in clips if c.track_id != out_clip.track_id]
    in_idx = next((i for i, c in enumerate(same_track) if c.id == in_clip.id), -1)
    if in_idx < 0:
        return list(clips)

    updated_track: list[TimelineClip] = []
    for idx, clip in enumerate(same_track):
        if idx >= in_idx:
            updated_track.append(
                clip.model_copy(
                    update={
                        "timeline_start_frame": clip.timeline_start_frame
                        + current_overlap
                    }
                )
            )
        else:
            updated_track.append(clip)
    return [*other_tracks, *updated_track]


def reconcile_crossfade_overlaps(
    clips: Sequence[TimelineClip],
    transitions: Sequence[TimelineTransition],
) -> tuple[list[TimelineClip], list[TimelineTransition]]:
    """Synchronize crossfade transitions with actual clip overlaps (including legacy flush migration)."""
    working_clips = list(clips)
    working_transitions: list[TimelineTransition] = []

    for trans in transitions:
        if (
            trans.kind != "crossfade"
            or trans.outgoing_clip_id is None
            or trans.incoming_clip_id is None
        ):
            working_transitions.append(trans)
            continue

        clips_by_id = {c.id: c for c in working_clips}
        out_clip = clips_by_id.get(trans.outgoing_clip_id)
        in_clip = clips_by_id.get(trans.incoming_clip_id)
        if out_clip is None or in_clip is None or out_clip.track_id != in_clip.track_id:
            continue

        out_end = out_clip.timeline_start_frame + out_clip.duration_frames
        actual_overlap = out_end - in_clip.timeline_start_frame
        if (
            actual_overlap >= 2
            and in_clip.timeline_start_frame > out_clip.timeline_start_frame
        ):
            # Already overlapping: keep transition duration synced to actual overlap.
            synced_dur = min(
                actual_overlap,
                out_clip.duration_frames - 1,
                in_clip.duration_frames - 1,
            )
            if synced_dur >= 2:
                working_transitions.append(
                    trans.model_copy(update={"duration_frames": synced_dur})
                )
        elif abs(actual_overlap) <= 1:
            # Legacy flush crossfade: upgrade automatically to real overlapping crossfade.
            applied = apply_crossfade_overlap(
                working_clips, working_transitions + [trans], trans
            )
            if applied is not None:
                working_clips, clamped = applied
                working_transitions.append(clamped)

    valid_transitions = prune_invalid_transitions(working_clips, working_transitions)
    return working_clips, valid_transitions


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
    """Keep only transitions whose referenced clips exist and remain cleanly docked/overlapped."""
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
            if out_clip.track_id != in_clip.track_id:
                continue
            out_end = out_clip.timeline_start_frame + out_clip.duration_frames
            in_end = in_clip.timeline_start_frame + in_clip.duration_frames
            if transition.kind == "crossfade":
                overlap = out_end - in_clip.timeline_start_frame
                if (
                    overlap >= 2
                    and in_clip.timeline_start_frame > out_clip.timeline_start_frame
                    and in_end > out_end
                ):
                    valid.append(transition)
            elif abs(in_clip.timeline_start_frame - out_end) <= 1:
                valid.append(transition)
    return valid
