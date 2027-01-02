"""Pydantic v2 domain models shared across storage, media, engine, and UI layers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

TimelineTarget = Literal["preview", "editor"]
PREVIEW_TRACK_ID: str = "__preview__"


def new_entity_id() -> str:
    """Generate a collision-free UUID4 hex string for database primary keys."""
    return uuid4().hex


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def encode_embedding_blob(embedding_vector: np.ndarray) -> bytes:
    """Serialize a 1-D face embedding array into compact little-endian float32 bytes."""
    normalized_array = np.asarray(embedding_vector, dtype="<f4").reshape(-1)
    return normalized_array.tobytes()


def decode_embedding_blob(embedding_blob: bytes) -> np.ndarray:
    """Deserialize compact little-endian float32 bytes back into a 1-D float32 array."""
    # Copy ensures the returned array owns its memory and is writable.
    return np.frombuffer(embedding_blob, dtype="<f4").copy()


class DomainModel(BaseModel):
    """Base Pydantic model configured for forward-compatible schema loading."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)


class UiLayoutState(DomainModel):
    """Persisted window geometry, dock reductions, and panel layout preferences."""

    window_geometry_b64: str | None = None
    window_maximized: bool = False
    dock_state_b64: str | None = None
    reduced_docks: dict[str, list[list[str]]] = Field(default_factory=dict)
    viewport_auto_fit: bool = True
    viewport_split_compare: bool = False
    timeline_preview_expanded: bool = True
    timeline_splitter_sizes: list[int] = Field(default_factory=list)
    media_card_size: str = "Medium"
    media_card_custom_width: int | None = None
    media_group_by_folder: bool = False
    media_sort_mode: str = "Name"
    media_sort_descending: bool = False
    persons_card_size: str = "Medium"
    persons_card_custom_width: int | None = None


class ProjectSettings(DomainModel):
    """Top-level configuration and serialized UI layout stored inside a ``.viso`` project."""

    name: str = "Untitled Project"
    canvas_width: int = 1920
    canvas_height: int = 1080
    frames_per_second: float = 30.0
    ui_layout_b64: str | None = None
    ui_layout_state: UiLayoutState | None = None


class MediaAsset(DomainModel):
    """Registered video, still image, or webcam source referenced by timeline clips."""

    id: str = Field(default_factory=new_entity_id)
    kind: Literal["video", "image", "webcam"]
    file_path: str
    width: int = 0
    height: int = 0
    frames_per_second: float = 30.0
    frame_count: int = 1
    has_audio: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class TimelineTrack(DomainModel):
    """Ordered video or audio track inside a project timeline."""

    id: str = Field(default_factory=new_entity_id)
    kind: Literal["video", "audio"] = "video"
    index_order: int = 0
    name: str = "Video 1"
    muted: bool = False
    locked: bool = False


class TimelineClip(DomainModel):
    """Non-destructive placement of a ``MediaAsset`` segment on a timeline track."""

    id: str = Field(default_factory=new_entity_id)
    track_id: str
    asset_id: str
    timeline_start_frame: int = 0
    duration_frames: int = 1
    source_in_frame: int = 0
    source_out_frame: int = 0
    volume: float = 1.0
    muted: bool = False


class TimelineTransition(DomainModel):
    """Fade or crossfade joint attached to clip boundaries on a track."""

    id: str = Field(default_factory=new_entity_id)
    track_id: str
    outgoing_clip_id: str | None = None
    incoming_clip_id: str | None = None
    kind: Literal["fade_in", "fade_out", "fade_to_black", "crossfade"]
    duration_frames: int = 15


class PersonRecord(DomainModel):
    """Named identity grouping visually distinct face detections across clips."""

    id: str = Field(default_factory=new_entity_id)
    name: str
    color_hex: str = "#4090a3"
    source_identity: dict[str, Any] = Field(default_factory=dict)
    match_threshold: float = 0.6
    enabled: bool = True


class DetectedFaceRecord(DomainModel):
    """Face sample discovered during quick scan and optionally linked to a Person."""

    id: str = Field(default_factory=new_entity_id)
    person_id: str | None = None
    clip_id: str
    frame_index: int
    bbox_xyxy: tuple[float, float, float, float]
    score: float = 0.0
    embedding_blob: bytes | None = None
    thumbnail_blob: bytes | None = None


class PipelineStageConfig(DomainModel):
    """One sequential stage configured inside the Global or per-Person pipeline."""

    id: str = Field(default_factory=new_entity_id)
    scope: Literal["global_pre", "person", "global_post"] = "global_pre"
    person_id: str | None = None
    module_id: str
    position: int = 0
    enabled: bool = True
    collapsed: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class KeyframeRecord(DomainModel):
    """Frame-specific parameter override attached to a pipeline stage."""

    id: str = Field(default_factory=new_entity_id)
    stage_id: str
    frame_index: int
    param_key: str
    value: Any
    interpolation: Literal["step", "linear"] = "step"


class ThemeTokens(DomainModel):
    """Minimal 13-token palette and typography contract for the Theme Manager."""

    bg_base: str = "#121417"
    bg_surface: str = "#1a1d22"
    bg_header: str = "#20252d"
    bg_elevated: str = "#242931"
    text_primary: str = "#e8ecf1"
    text_secondary: str = "#a6b0bd"
    text_muted: str = "#6f7a88"
    accent: str = "#4090a3"
    danger: str = "#d9534f"
    border: str = "#2f3640"
    font_family: str = "Segoe UI"
    font_size_base: int = 10
    font_mono: str = "Consolas"


class ThemeRecord(DomainModel):
    """Named built-in or user-customized theme persisted in ``app_data.db``."""

    id: str = Field(default_factory=new_entity_id)
    name: str
    is_builtin: bool = False
    tokens: ThemeTokens = Field(default_factory=ThemeTokens)


class FaceSetRecord(DomainModel):
    """Reusable global source identity stored in ``app_data.db``."""

    id: str = Field(default_factory=new_entity_id)
    name: str
    source_paths: list[str] = Field(default_factory=list)
    embedding_blob: bytes | None = None
    thumbnail_blob: bytes | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class ExportProfile(DomainModel):
    """Serializable encoding configuration for timeline export and Jobs."""

    output_path: str
    container: str = "mp4"
    video_codec: str = "h264"
    quality_crf: int = 18
    include_audio: bool = True
    fps_mode: Literal["cfr", "vfr"] = "cfr"
    output_fps: float | None = None
    fps_conversion_mode: Literal["nearest", "frame_blend"] = "nearest"
    preview_during_export: bool = True


class JobRecord(DomainModel):
    """Queued or completed headless render job stored in ``app_data.db``."""

    id: str = Field(default_factory=new_entity_id)
    name: str
    project_path: str
    snapshot_path: str | None = None
    export_profile: ExportProfile
    status: Literal["queued", "running", "completed", "failed", "canceled"] = "queued"
    progress: float = 0.0
    error_text: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    finished_at: str | None = None


class AppSettings(DomainModel):
    """Global application performance, provider, decoding, and UI settings."""

    execution_provider: Literal[
        "auto", "trt_rtx", "tensorrt", "cuda", "coreml", "cpu"
    ] = "auto"
    gpu_id: int = 0
    ort_intra_op_threads: int = 0
    ort_inter_op_threads: int = 0
    video_decoder_backend: Literal["auto", "nvdec", "opencv"] = "auto"
    opencv_decode_threads: int = 0
    max_open_video_handles: int = 6
    thumbnail_jpeg_quality: int = 80
    thumbnail_max_queue: int = 48
    timeline_max_zoom_visible_frames: int = 30
    default_image_duration_sec: float = 3.0
    audio_enabled_by_default: bool = True
    confirm_delete_to_trash: bool = True
    show_media_card_labels: bool = True
    default_output_dir: str = ""
