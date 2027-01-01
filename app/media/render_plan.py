"""Deterministic time-based render plan supporting CFR resampling and VFR runs."""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from app.core.models import MediaAsset, TimelineClip, TimelineTransition
from app.media.timeline_ops import resolve_clip_fps, resolve_sequence_target_fps

FpsMode = Literal["cfr", "vfr"]
FpsConversionMode = Literal["nearest", "frame_blend"]


@dataclass(frozen=True)
class RenderSegment:
    """One contiguous clip, gap, or overlapping crossfade slice in real output seconds."""

    kind: Literal["clip", "gap", "crossfade"]
    timeline_start_frame: int
    timeline_duration_frames: int
    out_start_sec: float
    out_end_sec: float
    source_fps: float
    clip: TimelineClip | None = None
    asset: MediaAsset | None = None
    secondary_clip: TimelineClip | None = None
    secondary_asset: MediaAsset | None = None
    secondary_fps: float | None = None

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.out_end_sec - self.out_start_sec)


@dataclass(frozen=True)
class CfrFrameSample:
    """Mapping of one constant-rate output frame onto source timeline frame(s)."""

    output_frame_index: int
    output_time_sec: float
    segment: RenderSegment
    primary_timeline_frame: int
    secondary_timeline_frame: int | None
    blend_alpha: float


@dataclass(frozen=True)
class VfrRun:
    """One contiguous constant-FPS segment run for lossless VFR stream-copy concat."""

    fps: float
    segments: tuple[RenderSegment, ...]
    timeline_frames: tuple[int, ...]


@dataclass(frozen=True)
class RenderPlan:
    """Complete time-domain plan shared by video rendering and audio assembly."""

    fps_mode: FpsMode
    output_fps: float
    total_duration_sec: float
    total_output_frames: int
    segments: tuple[RenderSegment, ...]
    segment_end_times: tuple[float, ...]
    vfr_runs: tuple[VfrRun, ...]
    transitions: tuple[TimelineTransition, ...]


def build_render_plan(
    clips: Sequence[TimelineClip],
    transitions: Sequence[TimelineTransition],
    assets_by_id: Mapping[str, MediaAsset],
    sequence_fps: float,
    *,
    fps_mode: FpsMode = "cfr",
    requested_output_fps: float | None = None,
) -> RenderPlan:
    """Build an exact time-domain render plan for CFR resampling or native-rate VFR."""
    safe_seq_fps = max(1.0, float(sequence_fps))
    ordered = sorted(clips, key=lambda c: c.timeline_start_frame)
    segments: list[RenderSegment] = []
    cursor_frame = 0
    cursor_sec = 0.0

    for idx, clip in enumerate(ordered):
        clip_start = clip.timeline_start_frame
        clip_frames = max(1, int(clip.duration_frames))
        clip_end = clip_start + clip_frames
        clip_fps = resolve_clip_fps(clip, assets_by_id, safe_seq_fps)
        clip_asset = assets_by_id.get(clip.asset_id)

        if clip_start > cursor_frame:
            gap_frames = clip_start - cursor_frame
            gap_sec = gap_frames / safe_seq_fps
            segments.append(
                RenderSegment(
                    kind="gap",
                    timeline_start_frame=cursor_frame,
                    timeline_duration_frames=gap_frames,
                    out_start_sec=cursor_sec,
                    out_end_sec=cursor_sec + gap_sec,
                    source_fps=safe_seq_fps,
                )
            )
            cursor_sec += gap_sec
            cursor_frame = clip_start

        next_clip = ordered[idx + 1] if (idx + 1) < len(ordered) else None
        has_overlap = (
            next_clip is not None and next_clip.timeline_start_frame < clip_end
        )

        body_start = max(cursor_frame, clip_start)
        body_end = (
            min(clip_end, next_clip.timeline_start_frame)
            if has_overlap and next_clip is not None
            else clip_end
        )
        if body_end > body_start:
            body_frames = body_end - body_start
            body_sec = body_frames / clip_fps
            segments.append(
                RenderSegment(
                    kind="clip",
                    timeline_start_frame=body_start,
                    timeline_duration_frames=body_frames,
                    out_start_sec=cursor_sec,
                    out_end_sec=cursor_sec + body_sec,
                    source_fps=clip_fps,
                    clip=clip,
                    asset=clip_asset,
                )
            )
            cursor_sec += body_sec
            cursor_frame = body_end

        if has_overlap and next_clip is not None:
            ov_start = max(cursor_frame, next_clip.timeline_start_frame)
            next_end = next_clip.timeline_start_frame + max(
                1, int(next_clip.duration_frames)
            )
            ov_end = min(clip_end, next_end)
            if ov_end > ov_start:
                ov_frames = ov_end - ov_start
                next_fps = resolve_clip_fps(next_clip, assets_by_id, safe_seq_fps)
                ov_sec = ov_frames / clip_fps
                segments.append(
                    RenderSegment(
                        kind="crossfade",
                        timeline_start_frame=ov_start,
                        timeline_duration_frames=ov_frames,
                        out_start_sec=cursor_sec,
                        out_end_sec=cursor_sec + ov_sec,
                        source_fps=clip_fps,
                        clip=clip,
                        asset=clip_asset,
                        secondary_clip=next_clip,
                        secondary_asset=assets_by_id.get(next_clip.asset_id),
                        secondary_fps=next_fps,
                    )
                )
                cursor_sec += ov_sec
                cursor_frame = ov_end

    if (
        fps_mode == "cfr"
        and requested_output_fps is not None
        and 1.0 <= requested_output_fps <= 240.0
    ):
        target_fps = float(requested_output_fps)
    else:
        target_fps = resolve_sequence_target_fps(clips, assets_by_id, safe_seq_fps)

    seg_tuple = tuple(segments)
    end_times = tuple(seg.out_end_sec for seg in seg_tuple)

    if fps_mode == "vfr":
        vfr_runs = _build_vfr_runs(seg_tuple, default_fps=target_fps)
        total_out = max(1, sum(len(run.timeline_frames) for run in vfr_runs))
        return RenderPlan(
            fps_mode="vfr",
            output_fps=target_fps,
            total_duration_sec=cursor_sec,
            total_output_frames=total_out,
            segments=seg_tuple,
            segment_end_times=end_times,
            vfr_runs=vfr_runs,
            transitions=tuple(transitions),
        )

    total_out = max(1, int(round(cursor_sec * target_fps)))
    return RenderPlan(
        fps_mode="cfr",
        output_fps=target_fps,
        total_duration_sec=cursor_sec,
        total_output_frames=total_out,
        segments=seg_tuple,
        segment_end_times=end_times,
        vfr_runs=(),
        transitions=tuple(transitions),
    )


def _build_vfr_runs(
    segments: Sequence[RenderSegment], *, default_fps: float
) -> tuple[VfrRun, ...]:
    """Group contiguous segments into minimal constant-FPS runs for lossless VFR concat."""
    runs: list[tuple[float, list[RenderSegment], list[int]]] = []

    for seg in segments:
        is_video_or_crossfade = seg.kind == "crossfade" or (
            seg.kind == "clip" and seg.asset is not None and seg.asset.kind == "video"
        )
        if is_video_or_crossfade:
            run_fps = seg.source_fps
            seg_frames = list(
                range(
                    seg.timeline_start_frame,
                    seg.timeline_start_frame + seg.timeline_duration_frames,
                )
            )
        else:
            # Keep still images / gaps in the previous video run's FPS to avoid extra splits.
            run_fps = runs[-1][0] if runs else default_fps
            out_count = max(1, int(round(seg.duration_sec * run_fps)))
            max_off = max(0, seg.timeline_duration_frames - 1)
            seg_frames = [
                seg.timeline_start_frame
                + min(
                    max_off,
                    int((idx / float(out_count)) * seg.timeline_duration_frames),
                )
                for idx in range(out_count)
            ]

        if runs and abs(runs[-1][0] - run_fps) <= 0.05:
            runs[-1][1].append(seg)
            runs[-1][2].extend(seg_frames)
        else:
            runs.append((run_fps, [seg], seg_frames))

    return tuple(
        VfrRun(fps=fps, segments=tuple(segs), timeline_frames=tuple(frames))
        for fps, segs, frames in runs
    )


def sample_cfr_frame(
    plan: RenderPlan,
    output_frame_index: int,
    *,
    conversion_mode: FpsConversionMode = "nearest",
) -> CfrFrameSample:
    """Map CFR output frame ``output_frame_index`` onto its source timeline frame(s)."""
    t = max(0.0, float(output_frame_index) / max(1.0, plan.output_fps))
    idx = bisect.bisect_right(plan.segment_end_times, t)
    seg = plan.segments[min(idx, len(plan.segments) - 1)]

    max_off = max(0, seg.timeline_duration_frames - 1)
    if seg.kind == "gap" or (
        seg.kind == "clip" and (seg.asset is None or seg.asset.kind == "image")
    ):
        local_ratio = min(
            1.0, max(0.0, (t - seg.out_start_sec) / max(1e-6, seg.duration_sec))
        )
        tl_frame = seg.timeline_start_frame + min(
            max_off, int(local_ratio * seg.timeline_duration_frames)
        )
        return CfrFrameSample(
            output_frame_index=output_frame_index,
            output_time_sec=t,
            segment=seg,
            primary_timeline_frame=tl_frame,
            secondary_timeline_frame=None,
            blend_alpha=0.0,
        )

    exact_offset = max(0.0, (t - seg.out_start_sec) * seg.source_fps)
    if conversion_mode == "frame_blend":
        f0_off = min(max_off, int(math.floor(exact_offset)))
        f1_off = min(max_off, f0_off + 1)
        alpha = exact_offset - math.floor(exact_offset)
        if f1_off != f0_off and 0.001 < alpha < 0.999:
            return CfrFrameSample(
                output_frame_index=output_frame_index,
                output_time_sec=t,
                segment=seg,
                primary_timeline_frame=seg.timeline_start_frame + f0_off,
                secondary_timeline_frame=seg.timeline_start_frame + f1_off,
                blend_alpha=alpha,
            )

    nearest_off = min(max_off, int(round(exact_offset)))
    return CfrFrameSample(
        output_frame_index=output_frame_index,
        output_time_sec=t,
        segment=seg,
        primary_timeline_frame=seg.timeline_start_frame + nearest_off,
        secondary_timeline_frame=None,
        blend_alpha=0.0,
    )


def has_transition_at_frame(
    frame_index: int,
    clip: TimelineClip | None,
    transitions: Sequence[TimelineTransition],
) -> bool:
    """Return ``True`` when any transition modifies ``clip`` at ``frame_index``."""
    if clip is None or not transitions:
        return False
    clip_start = clip.timeline_start_frame
    clip_end = clip_start + clip.duration_frames

    for trans in transitions:
        dur = max(2, int(trans.duration_frames))
        if trans.kind == "fade_in" and trans.incoming_clip_id == clip.id:
            if 0 <= (frame_index - clip_start) < dur:
                return True
        elif trans.kind == "fade_out" and trans.outgoing_clip_id == clip.id:
            if 0 < (clip_end - frame_index) <= dur:
                return True
        elif trans.kind in ("fade_to_black", "crossfade"):
            half_out = max(1, dur // 2)
            half_in = max(1, dur - half_out)
            if (
                trans.outgoing_clip_id == clip.id
                and 0 < (clip_end - frame_index) <= half_out
            ):
                return True
            if (
                trans.incoming_clip_id == clip.id
                and 0 <= (frame_index - clip_start) < half_in
            ):
                return True
    return False
