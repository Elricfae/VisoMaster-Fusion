"""Pure-Python non-destructive video editor, decoding, compositor, and export engine."""

from __future__ import annotations

from app.media.compositor import TimelineCompositor, blend_rgb_frames
from app.media.exporter import (
    JobQueueRunner,
    VideoExporter,
    probe_available_ffmpeg_encoders,
    resolve_ffmpeg_codec_args,
    snapshot_project_db,
)
from app.media.frame_source import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    MediaSourcePool,
    WebcamSource,
    fit_frame_to_canvas,
    normalize_media_path,
    probe_media_file,
)
from app.media.playback import PlaybackClock
from app.media.thumbnails import (
    ThumbnailWorker,
    encode_rgb_to_jpeg,
    extract_asset_thumbnail_jpeg,
)
from app.media.timeline_ops import (
    build_transition,
    duplicate_clip_at_frame,
    find_adjacent_clips,
    find_non_overlapping_insert_frame,
    has_unintended_overlap,
    pack_track_clips,
    prune_invalid_transitions,
    resolve_clip_at_frame,
    resolve_non_overlapping_move,
    set_clip_duration,
    split_clip_at_frame,
    total_timeline_frames,
)

__all__ = [
    "IMAGE_EXTENSIONS",
    "JobQueueRunner",
    "MediaSourcePool",
    "PlaybackClock",
    "ThumbnailWorker",
    "TimelineCompositor",
    "VIDEO_EXTENSIONS",
    "VideoExporter",
    "WebcamSource",
    "blend_rgb_frames",
    "build_transition",
    "duplicate_clip_at_frame",
    "encode_rgb_to_jpeg",
    "extract_asset_thumbnail_jpeg",
    "find_adjacent_clips",
    "find_non_overlapping_insert_frame",
    "fit_frame_to_canvas",
    "has_unintended_overlap",
    "normalize_media_path",
    "pack_track_clips",
    "probe_available_ffmpeg_encoders",
    "probe_media_file",
    "prune_invalid_transitions",
    "resolve_clip_at_frame",
    "resolve_ffmpeg_codec_args",
    "resolve_non_overlapping_move",
    "set_clip_duration",
    "snapshot_project_db",
    "split_clip_at_frame",
    "total_timeline_frames",
]
