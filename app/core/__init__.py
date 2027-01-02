"""Core pure-Python domain models, paths, timecode utilities, and event bus."""

from __future__ import annotations

from app.core.events import EventBus
from app.core.models import (
    AppSettings,
    DetectedFaceRecord,
    ExportProfile,
    FaceSetRecord,
    JobRecord,
    KeyframeRecord,
    MediaAsset,
    PersonRecord,
    PipelineStageConfig,
    ProjectSettings,
    ThemeRecord,
    ThemeTokens,
    TimelineClip,
    TimelineTrack,
    TimelineTransition,
    decode_embedding_blob,
    encode_embedding_blob,
    new_entity_id,
)
from app.core.paths import (
    get_app_data_dir,
    get_app_db_path,
    get_model_assets_dir,
    get_modules_dir,
    get_project_root,
)
from app.core.timecode import (
    format_timecode,
    frames_to_seconds,
    parse_flexible_timecode,
    parse_timecode,
    seconds_to_frames,
)

__all__ = [
    "AppSettings",
    "DetectedFaceRecord",
    "EventBus",
    "ExportProfile",
    "FaceSetRecord",
    "JobRecord",
    "KeyframeRecord",
    "MediaAsset",
    "PersonRecord",
    "PipelineStageConfig",
    "ProjectSettings",
    "ThemeRecord",
    "ThemeTokens",
    "TimelineClip",
    "TimelineTrack",
    "TimelineTransition",
    "decode_embedding_blob",
    "encode_embedding_blob",
    "format_timecode",
    "frames_to_seconds",
    "get_app_data_dir",
    "get_app_db_path",
    "get_model_assets_dir",
    "get_modules_dir",
    "get_project_root",
    "new_entity_id",
    "parse_flexible_timecode",
    "parse_timecode",
    "seconds_to_frames",
]
