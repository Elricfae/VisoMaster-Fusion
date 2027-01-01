"""Deterministic timeline frame compositor evaluating clips, transitions, and PTS."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from app.core.models import MediaAsset, TimelineClip, TimelineTransition
from app.media.frame_source import MediaSourcePool, fit_frame_to_canvas
from app.media.timeline_ops import find_overlapping_clips_at_frame


@dataclass(frozen=True)
class RenderedTimelineFrame:
    """Composed RGB canvas frame paired with clip timing and audio metadata."""

    frame_rgb: np.ndarray
    timeline_frame: int
    clip_id: str | None
    asset_path: str | None
    clip_muted: bool
    clip_has_audio: bool
    clip_fps: float
    media_time_sec: float | None
    has_container_pts: bool


def _scale_frame_brightness(frame_rgb: np.ndarray, alpha: float) -> np.ndarray:
    """Multiply ``frame_rgb`` by ``alpha`` in ``[0.0, 1.0]`` for fade-to/from-black."""
    clamped = max(0.0, min(1.0, float(alpha)))
    if clamped >= 0.999:
        return frame_rgb
    if clamped <= 0.001:
        return np.zeros_like(frame_rgb)
    return np.clip(frame_rgb.astype(np.float32) * clamped, 0.0, 255.0).astype(np.uint8)


def blend_rgb_frames(
    outgoing_rgb: np.ndarray, incoming_rgb: np.ndarray, incoming_weight: float
) -> np.ndarray:
    """Linearly blend two uint8 RGB frames with weight ``incoming_weight``."""
    weight = max(0.0, min(1.0, float(incoming_weight)))
    blended = (outgoing_rgb.astype(np.float32) * (1.0 - weight)) + (
        incoming_rgb.astype(np.float32) * weight
    )
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


class TimelineCompositor:
    """Evaluates any timeline frame index into a canvas-sized RGB frame + metadata."""

    def __init__(self, source_pool: MediaSourcePool) -> None:
        self._source_pool = source_pool

    def render_frame_info(
        self,
        frame_index: int,
        clips: Sequence[TimelineClip],
        transitions: Sequence[TimelineTransition],
        assets_by_id: Mapping[str, MediaAsset],
        canvas_width: int,
        canvas_height: int,
        *,
        default_fps: float = 30.0,
    ) -> RenderedTimelineFrame | None:
        """Render the composed frame at ``frame_index`` with clip FPS and container PTS."""
        covering = find_overlapping_clips_at_frame(clips, frame_index)
        if not covering:
            return None

        clips_by_id = {clip.id: clip for clip in clips}
        safe_default_fps = max(1.0, float(default_fps))

        # Overlapping clips (true crossfade): decode live moving frames from both clips.
        if len(covering) >= 2:
            out_clip, in_clip = covering[0], covering[1]
            out_asset = assets_by_id.get(out_clip.asset_id)
            in_asset = assets_by_id.get(in_clip.asset_id)
            if out_asset is None or in_asset is None:
                return None

            out_rgb, out_pts, out_src = self._read_clip_canvas_frame_info(
                out_clip, out_asset, frame_index, canvas_width, canvas_height
            )
            in_rgb, in_pts, in_src = self._read_clip_canvas_frame_info(
                in_clip, in_asset, frame_index, canvas_width, canvas_height
            )
            if out_rgb is None and in_rgb is None:
                return None

            overlap_start = in_clip.timeline_start_frame
            overlap_end = out_clip.timeline_start_frame + out_clip.duration_frames
            overlap_len = max(1, overlap_end - overlap_start)
            offset = max(0, min(overlap_len - 1, frame_index - overlap_start))
            progress = (offset + 1) / float(overlap_len + 1)

            if out_rgb is not None and in_rgb is not None:
                composed_rgb = blend_rgb_frames(out_rgb, in_rgb, progress)
            elif in_rgb is not None:
                composed_rgb = in_rgb
            else:
                assert out_rgb is not None
                composed_rgb = out_rgb

            # Use outgoing clip metadata for first half, incoming for second half.
            use_incoming = offset >= (overlap_len // 2)
            active_clip = in_clip if use_incoming else out_clip
            asset = in_asset if use_incoming else out_asset
            pts_sec = in_pts if use_incoming else out_pts
            source_frame_index = in_src if use_incoming else out_src

            composed_rgb = self._apply_transitions(
                primary_frame=composed_rgb,
                active_clip=active_clip,
                frame_index=frame_index,
                transitions=transitions,
                clips_by_id=clips_by_id,
                assets_by_id=assets_by_id,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
                skip_crossfade=True,
            )
        else:
            active_clip = covering[0]
            single_asset = assets_by_id.get(active_clip.asset_id)
            if single_asset is None:
                return None
            asset = single_asset

            primary_frame, pts_sec, source_frame_index = (
                self._read_clip_canvas_frame_info(
                    active_clip, asset, frame_index, canvas_width, canvas_height
                )
            )
            if primary_frame is None:
                return None

            composed_rgb = self._apply_transitions(
                primary_frame=primary_frame,
                active_clip=active_clip,
                frame_index=frame_index,
                transitions=transitions,
                clips_by_id=clips_by_id,
                assets_by_id=assets_by_id,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
            )

        clip_fps = (
            float(asset.frames_per_second)
            if asset.kind == "video" and asset.frames_per_second > 0.0
            else safe_default_fps
        )
        has_container_pts = (
            asset.kind == "video"
            and pts_sec is not None
            and (pts_sec > 0.0 or source_frame_index == 0)
        )
        if asset.kind == "video":
            media_time_sec: float | None = (
                pts_sec if has_container_pts else (source_frame_index / clip_fps)
            )
        else:
            media_time_sec = None

        return RenderedTimelineFrame(
            frame_rgb=composed_rgb,
            timeline_frame=frame_index,
            clip_id=active_clip.id,
            asset_path=asset.file_path if asset.kind == "video" else None,
            clip_muted=active_clip.muted,
            clip_has_audio=bool(asset.kind == "video" and asset.has_audio),
            clip_fps=clip_fps,
            media_time_sec=media_time_sec,
            has_container_pts=has_container_pts,
        )

    def render_frame(
        self,
        frame_index: int,
        clips: Sequence[TimelineClip],
        transitions: Sequence[TimelineTransition],
        assets_by_id: Mapping[str, MediaAsset],
        canvas_width: int,
        canvas_height: int,
    ) -> np.ndarray | None:
        """Render the composed RGB frame at ``frame_index`` including transitions."""
        rendered = self.render_frame_info(
            frame_index=frame_index,
            clips=clips,
            transitions=transitions,
            assets_by_id=assets_by_id,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )
        return rendered.frame_rgb if rendered is not None else None

    def _read_clip_canvas_frame_info(
        self,
        clip: TimelineClip,
        asset: MediaAsset,
        timeline_frame_index: int,
        canvas_width: int,
        canvas_height: int,
    ) -> tuple[np.ndarray | None, float | None, int]:
        """Decode ``clip`` at ``timeline_frame_index``, returning ``(canvas_rgb, pts, src_idx)``."""
        local_offset = max(0, timeline_frame_index - clip.timeline_start_frame)
        source_frame_index = clip.source_in_frame + local_offset
        if asset.kind == "video":
            source_frame_index = min(max(0, asset.frame_count - 1), source_frame_index)
        else:
            source_frame_index = 0

        raw_rgb, pts_sec = self._source_pool.read_frame_with_pts(
            asset, source_frame_index
        )
        if raw_rgb is None:
            return None, None, source_frame_index
        return (
            fit_frame_to_canvas(raw_rgb, canvas_width, canvas_height),
            pts_sec,
            source_frame_index,
        )

    def _apply_transitions(
        self,
        primary_frame: np.ndarray,
        active_clip: TimelineClip,
        frame_index: int,
        transitions: Sequence[TimelineTransition],
        clips_by_id: Mapping[str, TimelineClip],
        assets_by_id: Mapping[str, MediaAsset],
        canvas_width: int,
        canvas_height: int,
        *,
        skip_crossfade: bool = False,
    ) -> np.ndarray:
        """Evaluate every transition referencing ``active_clip`` at ``frame_index``."""
        output_frame = primary_frame
        clip_start = active_clip.timeline_start_frame
        clip_end = clip_start + active_clip.duration_frames

        for transition in transitions:
            duration = max(2, transition.duration_frames)

            # Fade-in at the head of incoming_clip_id.
            if (
                transition.kind == "fade_in"
                and transition.incoming_clip_id == active_clip.id
            ):
                offset = frame_index - clip_start
                if 0 <= offset < duration:
                    alpha = (offset + 1) / float(duration)
                    output_frame = _scale_frame_brightness(output_frame, alpha)

            # Fade-out at the tail of outgoing_clip_id.
            elif (
                transition.kind == "fade_out"
                and transition.outgoing_clip_id == active_clip.id
            ):
                remaining = clip_end - frame_index
                if 0 < remaining <= duration:
                    alpha = (remaining - 1) / float(duration)
                    output_frame = _scale_frame_brightness(output_frame, alpha)

            # Fade-to-black splits the transition symmetrically across the cut boundary.
            elif transition.kind == "fade_to_black":
                half_out = max(1, duration // 2)
                half_in = max(1, duration - half_out)
                if transition.outgoing_clip_id == active_clip.id:
                    remaining = clip_end - frame_index
                    if 0 < remaining <= half_out:
                        alpha = (remaining - 1) / float(half_out)
                        output_frame = _scale_frame_brightness(output_frame, alpha)
                elif transition.incoming_clip_id == active_clip.id:
                    offset = frame_index - clip_start
                    if 0 <= offset < half_in:
                        alpha = (offset + 1) / float(half_in)
                        output_frame = _scale_frame_brightness(output_frame, alpha)

            # Fallback for non-overlapping legacy crossfades: read moving handles when available.
            elif (
                not skip_crossfade
                and transition.kind == "crossfade"
                and transition.outgoing_clip_id is not None
                and transition.incoming_clip_id is not None
            ):
                out_clip = clips_by_id.get(transition.outgoing_clip_id)
                in_clip = clips_by_id.get(transition.incoming_clip_id)
                if out_clip is None or in_clip is None:
                    continue
                if in_clip.timeline_start_frame < (
                    out_clip.timeline_start_frame + out_clip.duration_frames
                ):
                    continue

                half_out = max(1, duration // 2)
                half_in = max(1, duration - half_out)
                if active_clip.id == out_clip.id:
                    remaining = clip_end - frame_index
                    if 0 < remaining <= half_out:
                        progress = (half_out - remaining + 1) / float(duration + 1)
                        in_asset = assets_by_id.get(in_clip.asset_id)
                        if in_asset is not None:
                            in_src = max(0, in_clip.source_in_frame - remaining)
                            raw_in, _ = self._source_pool.read_frame_with_pts(
                                in_asset, 0 if in_asset.kind != "video" else in_src
                            )
                            if raw_in is not None:
                                in_frame = fit_frame_to_canvas(
                                    raw_in, canvas_width, canvas_height
                                )
                                output_frame = blend_rgb_frames(
                                    output_frame, in_frame, progress
                                )
                elif active_clip.id == in_clip.id:
                    offset = frame_index - clip_start
                    if 0 <= offset < half_in:
                        progress = (half_out + offset + 1) / float(duration + 1)
                        out_asset = assets_by_id.get(out_clip.asset_id)
                        if out_asset is not None:
                            max_src = max(0, out_asset.frame_count - 1)
                            out_src = min(
                                max_src, out_clip.source_out_frame + offset + 1
                            )
                            raw_out, _ = self._source_pool.read_frame_with_pts(
                                out_asset, 0 if out_asset.kind != "video" else out_src
                            )
                            if raw_out is not None:
                                out_frame = fit_frame_to_canvas(
                                    raw_out, canvas_width, canvas_height
                                )
                                output_frame = blend_rgb_frames(
                                    out_frame, output_frame, progress
                                )

        return output_frame
