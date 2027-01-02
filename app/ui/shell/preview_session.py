"""Ephemeral in-memory Preview timeline session isolated from ``.viso`` persistence."""

from __future__ import annotations

from typing import Literal

from app.core.models import MediaAsset, TimelineClip
from app.media.timeline_ops import (
    build_preview_clip,
    split_clip_at_frame,
    total_timeline_frames,
    trim_clip_edge,
)
from app.ui.shell.playback_controller import ProjectSnapshot


class PreviewTimelineSession:
    """Manages source-preview clips purely in memory (never written to SQLite)."""

    def __init__(self) -> None:
        self.asset: MediaAsset | None = None
        self.clips: list[TimelineClip] = []
        self.playhead_frame: int = 0

    def load_asset(self, asset: MediaAsset) -> bool:
        """Load ``asset`` into Preview, preserving existing cuts if already loaded.

        Returns ``True`` when a fresh asset session was initialized, or ``False``
        when the same asset was already active and its splits were preserved.
        """
        if self.asset is not None and self.asset.id == asset.id and self.clips:
            self.asset = asset
            return False

        self.asset = asset
        self.clips = [build_preview_clip(asset)]
        self.playhead_frame = 0
        return True

    def reset_to_full_asset(self) -> bool:
        """Restore the currently loaded asset to a single full-length uncut clip."""
        if self.asset is None:
            return False
        self.clips = [build_preview_clip(self.asset)]
        self.playhead_frame = 0
        return True

    def clear(self) -> None:
        """Unload the current preview asset and drop all ephemeral clips."""
        self.asset = None
        self.clips = []
        self.playhead_frame = 0

    def get_clip(self, clip_id: str) -> TimelineClip | None:
        """Return the preview clip matching ``clip_id``, if present."""
        return next((clip for clip in self.clips if clip.id == clip_id), None)

    def split_clip(self, clip_id: str, split_frame: int) -> bool:
        """Split ``clip_id`` at ``split_frame`` into two flush adjacent segments."""
        for index, clip in enumerate(self.clips):
            if clip.id != clip_id:
                continue
            parts = split_clip_at_frame(clip, split_frame)
            if parts is None:
                return False
            self.clips[index : index + 1] = [parts[0], parts[1]]
            return True
        return False

    def trim_clip(
        self,
        clip_id: str,
        edge: Literal["left", "right"],
        target_frame: int,
    ) -> bool:
        """Trim the left or right edge of ``clip_id`` within source and neighbor bounds."""
        if self.get_clip(clip_id) is None:
            return False
        self.clips = trim_clip_edge(self.clips, clip_id, edge, target_frame, self.asset)
        self._clamp_playhead()
        return True

    def delete_clip(self, clip_id: str) -> bool:
        """Remove ``clip_id`` from the Preview lane."""
        before = len(self.clips)
        self.clips = [clip for clip in self.clips if clip.id != clip_id]
        if len(self.clips) == before:
            return False
        self._clamp_playhead()
        return True

    def toggle_clip_mute(self, clip_id: str) -> bool:
        """Flip the audio mute flag on ``clip_id``."""
        for index, clip in enumerate(self.clips):
            if clip.id == clip_id:
                self.clips[index] = clip.model_copy(update={"muted": not clip.muted})
                return True
        return False

    def native_fps(self, fallback_fps: float) -> float:
        """Return the loaded video's native FPS, or ``fallback_fps`` for still images."""
        if (
            self.asset is not None
            and self.asset.kind == "video"
            and 1.0 <= self.asset.frames_per_second <= 240.0
        ):
            return float(self.asset.frames_per_second)
        return max(1.0, float(fallback_fps))

    def build_snapshot(
        self, editor_snapshot: ProjectSnapshot
    ) -> ProjectSnapshot | None:
        """Build an immutable ``ProjectSnapshot`` using native WxH/FPS and live pipeline."""
        if self.asset is None:
            return None

        preview_width = (
            int(self.asset.width)
            if self.asset.width > 0
            else editor_snapshot.settings.canvas_width
        )
        preview_height = (
            int(self.asset.height)
            if self.asset.height > 0
            else editor_snapshot.settings.canvas_height
        )
        preview_fps = self.native_fps(editor_snapshot.settings.frames_per_second)
        preview_settings = editor_snapshot.settings.model_copy(
            update={
                "canvas_width": preview_width,
                "canvas_height": preview_height,
                "frames_per_second": preview_fps,
            }
        )
        return ProjectSnapshot(
            settings=preview_settings,
            clips=tuple(self.clips),
            transitions=(),
            assets_by_id={self.asset.id: self.asset},
            stages=editor_snapshot.stages,
            persons=editor_snapshot.persons,
            # Omit Editor timeline keyframes so source preview tests base pipeline params cleanly.
            keyframes=(),
            detected_faces=editor_snapshot.detected_faces,
        )

    def _clamp_playhead(self) -> None:
        max_frame = max(0, total_timeline_frames(self.clips) - 1) if self.clips else 0
        self.playhead_frame = max(0, min(max_frame, self.playhead_frame))
