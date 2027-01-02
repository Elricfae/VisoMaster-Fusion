"""NLE timeline canvas: interval thumbnails, viewport-fit scale, docking, and transitions."""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Literal

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import (
    MediaAsset,
    ThemeTokens,
    TimelineClip,
    TimelineTarget,
    TimelineTransition,
)
from app.core.timecode import format_timecode
from app.media.timeline_ops import (
    resolve_clip_at_frame,
    resolve_non_overlapping_move,
    trim_clip_edge,
)
from app.ui.widgets.media_panel import ASSET_MIME_TYPE
from app.ui.widgets.timeline_transitions import (
    TRANSITION_MENU_PRESETS,
    paint_timeline_transitions,
)

PREVIEW_CLIP_MIME_TYPE = "application/x-visomaster-preview-clip"

_RULER_HEIGHT_PX = 24
_TRACK_TOP_PX = 28
_TRACK_HEIGHT_PX = 58
_LABEL_BAR_HEIGHT_PX = 18
_EDGE_HIT_PX = 6
_MAX_TIMELINE_THUMB_CACHE = 600
_MIN_PPF = 1e-6
_MIN_TILE_ASPECT = 0.45
_MAX_TILE_ASPECT = 2.5
_MIN_TILE_WIDTH_PX = 18
_MAX_TILE_WIDTH_PX = 104
_THUMB_ENCODE_SCALE = 2
_TILE_ASPECT_FILL_TOLERANCE = 0.05

_RULER_FRAME_STEPS: tuple[int, ...] = (1, 2, 5, 10, 15)
_RULER_SECOND_STEPS: tuple[int, ...] = (
    1,
    2,
    5,
    10,
    15,
    30,
    60,
    120,
    300,
    600,
    900,
    1800,
    3600,
    7200,
)


class TimelineCanvas(QtWidgets.QWidget):
    """Visual NLE canvas with interval thumbnails, magnetic docking, and transitions."""

    activated = QtCore.Signal()
    playhead_scrubbed = QtCore.Signal(int)
    clip_selected = QtCore.Signal(str)
    transition_selected = QtCore.Signal(object)
    clips_layout_changed = QtCore.Signal(list)
    clip_edge_trimmed = QtCore.Signal(str, str, int)
    clip_split_requested = QtCore.Signal(str, int)
    clip_copy_requested = QtCore.Signal(str)
    clip_duplicate_requested = QtCore.Signal(str)
    clip_paste_requested = QtCore.Signal(int)
    clip_mute_toggled = QtCore.Signal(str)
    clip_reveal_requested = QtCore.Signal(str)
    clip_deleted = QtCore.Signal(str)
    transition_requested = QtCore.Signal(str, str, int)
    transition_updated = QtCore.Signal(object)
    transition_deleted = QtCore.Signal(str)
    transitions_clear_requested = QtCore.Signal(str)
    asset_dropped_at_frame = QtCore.Signal(str, int)
    clip_segment_dropped_at_frame = QtCore.Signal(dict, int)
    preview_send_to_editor_requested = QtCore.Signal(str, str)
    preview_reset_requested = QtCore.Signal()
    clear_stale_thumbnails_requested = QtCore.Signal()
    timeline_thumbnails_requested = QtCore.Signal(list)
    wheel_zoom_requested = QtCore.Signal(int, float)

    def __init__(
        self,
        theme_tokens: ThemeTokens | None = None,
        lane_role: TimelineTarget = "editor",
        empty_hint: str = "",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)

        self._tokens = theme_tokens or ThemeTokens()
        self._lane_role: TimelineTarget = lane_role
        self._empty_hint = empty_hint
        self._clips: list[TimelineClip] = []
        self._transitions: list[TimelineTransition] = []
        self._transition_rects: dict[str, QtCore.QRect] = {}
        self._assets_by_id: dict[str, MediaAsset] = {}
        self._fps = 30.0
        self._playhead_frame = 0
        self._selected_clip_id: str | None = None
        self._selected_transition_id: str | None = None
        self._pixels_per_frame = 1.0
        self._visible_x_provider: Callable[[], tuple[int, int]] | None = None

        self._scrubbing = False
        self._dragging_clip_id: str | None = None
        self._drag_origin_x = 0
        self._drag_origin_start_frame = 0
        self._drag_baseline_clips: list[TimelineClip] = []
        self._drag_modified = False
        self._snap_guide_frame: int | None = None
        self._drop_guide_frame: int | None = None
        self._drop_hover_active = False

        self._trimming_clip_id: str | None = None
        self._trim_edge: Literal["left", "right"] | None = None
        self._trim_target_frame = 0
        self._pending_preview_drag_clip: TimelineClip | None = None
        self._pending_preview_drag_pos = QtCore.QPoint()

        self._thumb_cache: dict[str, dict[int, QtGui.QPixmap]] = {}
        self._cached_frames_sorted: dict[str, list[int]] = {}
        self._total_cached_thumbs = 0

        self._thumb_flush_timer = QtCore.QTimer(self)
        self._thumb_flush_timer.setSingleShot(True)
        self._thumb_flush_timer.setInterval(140)
        self._thumb_flush_timer.timeout.connect(self._flush_visible_thumbnails)

        self.setMinimumHeight(_TRACK_TOP_PX + _TRACK_HEIGHT_PX + 12)
        self.setMouseTracking(True)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(
            max(0, self.minimumWidth()), _TRACK_TOP_PX + _TRACK_HEIGHT_PX + 12
        )

    @property
    def lane_role(self) -> TimelineTarget:
        return self._lane_role

    def has_asset(self, asset_id: str) -> bool:
        """Return ``True`` when this canvas currently references ``asset_id``."""
        return asset_id in self._assets_by_id

    def set_empty_hint(self, hint: str) -> None:
        self._empty_hint = hint
        if not self._clips:
            self.update()

    @property
    def selected_clip_id(self) -> str | None:
        return self._selected_clip_id

    @property
    def selected_transition_id(self) -> str | None:
        return self._selected_transition_id

    @property
    def pixels_per_frame(self) -> float:
        return self._pixels_per_frame

    def set_theme_tokens(self, theme_tokens: ThemeTokens) -> None:
        self._tokens = theme_tokens
        self.update()

    def set_visible_x_provider(self, provider: Callable[[], tuple[int, int]]) -> None:
        """Register callback returning ``(visible_left_x, visible_right_x)`` in canvas coords."""
        self._visible_x_provider = provider

    def set_viewport_scale(self, pixels_per_frame: float, canvas_width: int) -> None:
        """Update canvas horizontal scale and minimum width driven by ``TimelinePanel``."""
        new_ppf = max(_MIN_PPF, float(pixels_per_frame))
        new_width = max(0, int(canvas_width))
        if (
            abs(new_ppf - self._pixels_per_frame) <= 1e-9
            and new_width == self.minimumWidth()
        ):
            return
        self._pixels_per_frame = new_ppf
        self.setMinimumWidth(new_width)
        self.updateGeometry()
        self.update()
        self.schedule_thumbnail_refresh()

    def schedule_thumbnail_refresh(self) -> None:
        """Debounce visible-strip thumbnail scanning across scroll, zoom, and resize."""
        self._thumb_flush_timer.start()

    def set_playhead(self, frame_index: int) -> None:
        clamped = max(0, int(frame_index))
        old_x = self.frame_to_x(self._playhead_frame)
        new_x = self.frame_to_x(clamped)
        self._playhead_frame = clamped
        if old_x == new_x:
            return
        canvas_h = max(1, self.height())
        self.update(QtCore.QRect(old_x - 10, 0, 21, canvas_h))
        self.update(QtCore.QRect(new_x - 10, 0, 21, canvas_h))

    def set_data(
        self,
        clips: Sequence[TimelineClip],
        transitions: Sequence[TimelineTransition],
        assets: Sequence[MediaAsset],
        frames_per_second: float,
    ) -> None:
        self._clips = list(clips)
        self._transitions = list(transitions)
        self._assets_by_id = {asset.id: asset for asset in assets}
        self._fps = max(1.0, float(frames_per_second))
        if self._selected_transition_id not in {t.id for t in self._transitions}:
            self._selected_transition_id = None
        if self._selected_clip_id not in {c.id for c in self._clips}:
            self._selected_clip_id = (
                self._clips[0].id
                if self._clips and self._selected_transition_id is None
                else None
            )

        # Drop cached pixmaps belonging to assets removed from the project.
        stale_asset_ids = [
            aid for aid in self._thumb_cache if aid not in self._assets_by_id
        ]
        for aid in stale_asset_ids:
            removed = self._thumb_cache.pop(aid, {})
            self._cached_frames_sorted.pop(aid, None)
            self._total_cached_thumbs = max(0, self._total_cached_thumbs - len(removed))

        self.update()
        self.schedule_thumbnail_refresh()

    def store_thumbnail_bytes(
        self, asset_id: str, frame_index: int, jpeg_bytes: bytes
    ) -> None:
        pixmap = QtGui.QPixmap()
        if not pixmap.loadFromData(jpeg_bytes):
            return
        asset_map = self._thumb_cache.setdefault(asset_id, {})
        sorted_keys = self._cached_frames_sorted.setdefault(asset_id, [])
        is_new = frame_index not in asset_map
        asset_map[frame_index] = pixmap
        if is_new:
            bisect.insort(sorted_keys, frame_index)
            self._total_cached_thumbs += 1
            if self._total_cached_thumbs > _MAX_TIMELINE_THUMB_CACHE:
                self._evict_distant_thumbnails()
        self.update()

    def _find_nearest_cached_frame(
        self,
        asset_id: str,
        target_frame: int,
        max_distance: float | None = None,
    ) -> int | None:
        """Return the cached frame for ``asset_id`` closest to ``target_frame``."""
        asset_map = self._thumb_cache.get(asset_id)
        if not asset_map:
            return None
        if target_frame in asset_map:
            return target_frame

        keys = self._cached_frames_sorted.get(asset_id)
        if not keys or len(keys) != len(asset_map):
            keys = sorted(asset_map.keys())
            self._cached_frames_sorted[asset_id] = keys

        idx = bisect.bisect_left(keys, target_frame)
        best_frame: int | None = None
        best_dist = float("inf")
        if idx > 0:
            left = keys[idx - 1]
            best_frame = left
            best_dist = float(target_frame - left)
        if idx < len(keys):
            right = keys[idx]
            right_dist = float(right - target_frame)
            if right_dist < best_dist:
                best_frame = right
                best_dist = right_dist

        if best_frame is None:
            return None
        if max_distance is not None and best_dist > max_distance:
            return None
        return best_frame

    def _visible_x_bounds(self) -> tuple[int, int]:
        if self._visible_x_provider is not None:
            left_x, right_x = self._visible_x_provider()
            if right_x > left_x:
                return left_x, right_x
        return 0, max(1, self.width())

    def _evict_distant_thumbnails(self) -> None:
        """Evict cached pixmaps farthest from currently visible clip ranges."""
        vis_left, vis_right = self._visible_x_bounds()
        visible_centers: dict[str, float] = {}
        protected: set[tuple[str, int]] = set()
        for clip in self._clips:
            rect = self._clip_rect(clip)
            if rect.right() < vis_left or rect.left() > vis_right:
                continue
            asset = self._assets_by_id.get(clip.asset_id)
            if asset is None:
                continue
            center_x = (max(rect.left(), vis_left) + min(rect.right(), vis_right)) * 0.5
            clip_w_px = max(1.0, clip.duration_frames * self._pixels_per_frame)
            center_src = clip.source_in_frame + (
                ((center_x - rect.left()) / clip_w_px) * clip.duration_frames
            )
            visible_centers[asset.id] = center_src
            for _tx, _tw, _th, target_frame, reuse_tol in self._iter_visible_clip_slots(
                clip, asset, vis_left, vis_right, overscan_tiles=1
            ):
                hit = self._find_nearest_cached_frame(
                    asset.id, target_frame, max_distance=reuse_tol or None
                )
                if hit is not None:
                    protected.add((asset.id, hit))

        evictable: list[tuple[float, str, int]] = []
        for asset_id, frame_map in self._thumb_cache.items():
            center = visible_centers.get(asset_id)
            for frame_idx in frame_map:
                if (asset_id, frame_idx) in protected:
                    continue
                priority = float("inf") if center is None else abs(frame_idx - center)
                evictable.append((priority, asset_id, frame_idx))

        evictable.sort(key=lambda item: item[0], reverse=True)
        excess = self._total_cached_thumbs - _MAX_TIMELINE_THUMB_CACHE
        touched_assets: set[str] = set()
        for _prio, asset_id, frame_idx in evictable[: max(0, excess)]:
            asset_map = self._thumb_cache.get(asset_id)
            if asset_map is not None and frame_idx in asset_map:
                del asset_map[frame_idx]
                self._total_cached_thumbs = max(0, self._total_cached_thumbs - 1)
                touched_assets.add(asset_id)

        for asset_id in touched_assets:
            self._cached_frames_sorted[asset_id] = sorted(
                self._thumb_cache.get(asset_id, {}).keys()
            )

    def _tile_dimensions_for_asset(self, asset: MediaAsset) -> tuple[int, int]:
        """Return ``(tile_width_px, tile_height_px)`` matching track height & aspect."""
        thumb_h = max(24, _TRACK_HEIGHT_PX - _LABEL_BAR_HEIGHT_PX)
        if asset.width > 0 and asset.height > 0:
            raw_aspect = asset.width / float(asset.height)
            aspect = max(_MIN_TILE_ASPECT, min(_MAX_TILE_ASPECT, raw_aspect))
        else:
            aspect = 16.0 / 9.0
        tile_w = max(
            _MIN_TILE_WIDTH_PX,
            min(_MAX_TILE_WIDTH_PX, int(round(thumb_h * aspect))),
        )
        return tile_w, thumb_h

    def _iter_visible_clip_slots(
        self,
        clip: TimelineClip,
        asset: MediaAsset,
        vis_left: int,
        vis_right: int,
        overscan_tiles: int = 1,
    ) -> Iterator[tuple[int, int, int, int, float]]:
        """Yield ``(tile_x, tile_w, tile_h, target_frame, reuse_tolerance)`` for a clip."""
        rect = self._clip_rect(clip)
        if rect.width() <= 0:
            return
        tile_w, tile_h = self._tile_dimensions_for_asset(asset)
        clip_w_px = max(1.0, clip.duration_frames * self._pixels_per_frame)
        slot_span = (tile_w / clip_w_px) * clip.duration_frames
        reuse_tol = slot_span * 0.5

        total_slots = max(1, math.ceil(rect.width() / float(tile_w)))
        first_slot = max(0, int((vis_left - rect.left()) // tile_w) - overscan_tiles)
        last_slot = min(
            total_slots,
            int((vis_right - rect.left()) // tile_w) + 1 + overscan_tiles,
        )
        max_source_frame = min(
            max(0, asset.frame_count - 1),
            max(clip.source_in_frame, clip.source_out_frame),
        )

        for slot_idx in range(first_slot, last_slot):
            local_x = slot_idx * tile_w
            tile_x = rect.left() + local_x
            if asset.kind == "image":
                yield tile_x, tile_w, tile_h, 0, 0.0
            else:
                frame_offset = int((local_x / clip_w_px) * clip.duration_frames)
                target_frame = max(
                    clip.source_in_frame,
                    min(max_source_frame, clip.source_in_frame + frame_offset),
                )
                yield tile_x, tile_w, tile_h, target_frame, reuse_tol

    def _flush_visible_thumbnails(self) -> None:
        """Compute all visible missing strip tiles and dispatch one cancellable batch."""
        if not self._clips:
            self.clear_stale_thumbnails_requested.emit()
            return

        vis_left, vis_right = self._visible_x_bounds()
        batch: list[tuple[str, int, int, int, int]] = []
        seen: set[tuple[str, int, int]] = set()

        for clip in self._clips:
            rect = self._clip_rect(clip)
            if rect.right() < vis_left or rect.left() > vis_right:
                continue
            asset = self._assets_by_id.get(clip.asset_id)
            if asset is None:
                continue

            if asset.kind == "image":
                tile_w, tile_h = self._tile_dimensions_for_asset(asset)
                encode_w = tile_w * _THUMB_ENCODE_SCALE
                encode_h = tile_h * _THUMB_ENCODE_SCALE
                if 0 not in self._thumb_cache.get(asset.id, {}):
                    key = (asset.id, 0, encode_w)
                    if key not in seen:
                        seen.add(key)
                        batch.append((asset.id, 0, encode_w, encode_h, 0))
                continue

            for (
                _tile_x,
                tile_w,
                tile_h,
                target_frame,
                reuse_tol,
            ) in self._iter_visible_clip_slots(
                clip, asset, vis_left, vis_right, overscan_tiles=1
            ):
                hit = self._find_nearest_cached_frame(
                    asset.id, target_frame, max_distance=reuse_tol
                )
                if hit is not None:
                    continue
                encode_w = tile_w * _THUMB_ENCODE_SCALE
                encode_h = tile_h * _THUMB_ENCODE_SCALE
                key = (asset.id, target_frame, encode_w)
                if key not in seen:
                    seen.add(key)
                    batch.append(
                        (
                            asset.id,
                            target_frame,
                            encode_w,
                            encode_h,
                            max(0, int(reuse_tol)),
                        )
                    )

        if batch:
            self.timeline_thumbnails_requested.emit(batch)
        else:
            self.clear_stale_thumbnails_requested.emit()

    def frame_to_x(self, frame_index: int) -> int:
        """Convert timeline ``frame_index`` into canvas pixel X coordinate."""
        return int(round(frame_index * self._pixels_per_frame))

    def x_to_frame(self, pixel_x: float) -> int:
        """Convert canvas pixel X coordinate into clamped timeline frame index."""
        return max(0, int(round(pixel_x / max(_MIN_PPF, self._pixels_per_frame))))

    def _clip_rect(self, clip: TimelineClip) -> QtCore.QRect:
        left_x = self.frame_to_x(clip.timeline_start_frame)
        width = max(4, int(round(clip.duration_frames * self._pixels_per_frame)))
        return QtCore.QRect(left_x, _TRACK_TOP_PX, width, _TRACK_HEIGHT_PX)

    # --- Painting -------------------------------------------------------------

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        visible_rect = event.rect()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(visible_rect, QtGui.QColor(self._tokens.bg_base))

        self._paint_ruler(painter, visible_rect)
        self._paint_clips(painter, visible_rect)
        if self._lane_role == "editor" and self._transitions:
            clips_by_id = {clip.id: clip for clip in self._clips}
            self._transition_rects = paint_timeline_transitions(
                painter=painter,
                transitions=self._transitions,
                clips_by_id=clips_by_id,
                selected_transition_id=self._selected_transition_id,
                tokens=self._tokens,
                frame_to_x=self.frame_to_x,
                pixels_per_frame=self._pixels_per_frame,
                track_top_px=_TRACK_TOP_PX,
                track_height_px=_TRACK_HEIGHT_PX,
            )
        else:
            self._transition_rects = {}
        self._paint_snap_guide(painter)
        self._paint_drop_guide(painter)
        self._paint_playhead(painter)
        painter.end()

    def _choose_ruler_step_frames(self) -> int:
        """Select a readable frame interval (~100 px spacing) from 1f up to hours."""
        min_step = max(1, int(math.ceil(100.0 / max(_MIN_PPF, self._pixels_per_frame))))
        candidates = sorted(
            {
                *_RULER_FRAME_STEPS,
                *(max(1, int(round(sec * self._fps))) for sec in _RULER_SECOND_STEPS),
            }
        )
        for step in candidates:
            if step >= min_step:
                return step
        hour_frames = max(1, int(round(3600.0 * self._fps)))
        return ((min_step + hour_frames - 1) // hour_frames) * hour_frames

    def _paint_ruler(self, painter: QtGui.QPainter, visible_rect: QtCore.QRect) -> None:
        ruler_rect = QtCore.QRect(
            visible_rect.left(), 0, visible_rect.width(), _RULER_HEIGHT_PX
        )
        painter.fillRect(ruler_rect, QtGui.QColor(self._tokens.bg_surface))
        painter.setPen(QtGui.QColor(self._tokens.border))
        painter.drawLine(
            visible_rect.left(),
            _RULER_HEIGHT_PX - 1,
            visible_rect.right(),
            _RULER_HEIGHT_PX - 1,
        )

        frame_step = self._choose_ruler_step_frames()
        # Pad left so timecode labels beginning left of a narrow playhead dirty rect redraw cleanly.
        ruler_left = max(0, visible_rect.left() - 96)
        start_frame = (self.x_to_frame(ruler_left) // frame_step) * frame_step
        end_frame = self.x_to_frame(visible_rect.right()) + frame_step
        painter.setFont(QtGui.QFont(self._tokens.font_mono, 8))
        for frame in range(max(0, start_frame), end_frame, frame_step):
            tick_x = self.frame_to_x(frame)
            painter.setPen(QtGui.QColor(self._tokens.border))
            painter.drawLine(tick_x, _RULER_HEIGHT_PX - 7, tick_x, _RULER_HEIGHT_PX - 1)
            painter.setPen(QtGui.QColor(self._tokens.text_secondary))
            painter.drawText(tick_x + 3, 14, format_timecode(frame, self._fps))

    def _paint_clips(self, painter: QtGui.QPainter, visible_rect: QtCore.QRect) -> None:
        if not self._clips and self._empty_hint:
            hint_rect = QtCore.QRect(
                visible_rect.left() + 12,
                _TRACK_TOP_PX,
                max(40, visible_rect.width() - 24),
                _TRACK_HEIGHT_PX,
            )
            painter.setPen(QtGui.QColor(self._tokens.text_muted))
            painter.setFont(QtGui.QFont(self._tokens.font_family, 9))
            painter.drawText(
                hint_rect,
                int(Qt.AlignmentFlag.AlignCenter),
                self._empty_hint,
            )
            return

        accent = QtGui.QColor(self._tokens.accent)
        danger = QtGui.QColor(self._tokens.danger)
        border = QtGui.QColor(self._tokens.border)
        surface = QtGui.QColor(self._tokens.bg_elevated)
        tile_divider = QtGui.QColor(self._tokens.border)
        tile_divider.setAlpha(110)

        for clip in self._clips:
            rect = self._clip_rect(clip)
            if not rect.intersects(visible_rect):
                continue

            is_selected = clip.id == self._selected_clip_id
            path = QtGui.QPainterPath()
            path.addRoundedRect(QtCore.QRectF(rect), 4.0, 4.0)
            painter.fillPath(path, surface)

            asset = self._assets_by_id.get(clip.asset_id)
            if asset is not None:
                painter.save()
                painter.setClipPath(path)

                asset_map = self._thumb_cache.get(asset.id, {})
                for (
                    tile_x,
                    tile_w,
                    tile_h,
                    target_frame,
                    reuse_tol,
                ) in self._iter_visible_clip_slots(
                    clip,
                    asset,
                    visible_rect.left(),
                    visible_rect.right(),
                    overscan_tiles=0,
                ):
                    if asset.kind == "image":
                        pixmap = asset_map.get(0)
                    else:
                        matched = self._find_nearest_cached_frame(
                            asset.id, target_frame, max_distance=reuse_tol
                        )
                        if matched is None:
                            # Instant nearest-cached placeholder while zoomed tiles decode.
                            matched = self._find_nearest_cached_frame(
                                asset.id, target_frame, max_distance=None
                            )
                        pixmap = asset_map.get(matched) if matched is not None else None

                    target_rect = QtCore.QRect(tile_x, rect.top(), tile_w, tile_h)
                    if pixmap is not None:
                        self._paint_tile_pixmap(painter, target_rect, pixmap)
                        if tile_x > rect.left():
                            painter.setPen(tile_divider)
                            painter.drawLine(
                                tile_x, rect.top(), tile_x, target_rect.bottom()
                            )
                    else:
                        painter.setPen(tile_divider)
                        painter.drawRect(target_rect.adjusted(0, 0, -1, -1))

                label_bar = QtCore.QRect(
                    rect.left(),
                    rect.bottom() - _LABEL_BAR_HEIGHT_PX,
                    rect.width(),
                    _LABEL_BAR_HEIGHT_PX + 1,
                )
                bar_bg = QtGui.QColor(self._tokens.bg_base)
                bar_bg.setAlpha(210 if clip.muted else 195)
                painter.fillRect(label_bar, bar_bg)
                if clip.muted:
                    danger_tint = QtGui.QColor(danger)
                    danger_tint.setAlpha(68)
                    painter.fillRect(label_bar, danger_tint)
                    painter.fillRect(
                        QtCore.QRect(
                            label_bar.left(),
                            label_bar.bottom() - 1,
                            label_bar.width(),
                            2,
                        ),
                        danger,
                    )

                label_prefix = "🔇 " if clip.muted else ""
                painter.setPen(
                    danger
                    if clip.muted and rect.width() < 76
                    else QtGui.QColor(self._tokens.text_primary)
                )
                painter.drawText(
                    label_bar.adjusted(4, 0, -4, 0),
                    int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                    f"{label_prefix}{Path(asset.file_path).name} ({clip.duration_frames}f)",
                )

                if clip.muted and rect.width() >= 24:
                    pill_text = "🔇 MUTED" if rect.width() >= 76 else "🔇"
                    pill_font = QtGui.QFont(self._tokens.font_family, 7)
                    pill_font.setBold(True)
                    metrics = QtGui.QFontMetrics(pill_font)
                    pill_w = min(
                        rect.width() - 6, metrics.horizontalAdvance(pill_text) + 10
                    )
                    pill_h = 15
                    pill_rect = QtCore.QRectF(
                        rect.right() - pill_w - 3,
                        rect.top() + 3,
                        pill_w,
                        pill_h,
                    )
                    pill_bg = QtGui.QColor(34, 14, 16, 225)
                    painter.setBrush(pill_bg)
                    painter.setPen(QtGui.QPen(danger, 1.0))
                    painter.drawRoundedRect(pill_rect, 3.0, 3.0)
                    painter.setFont(pill_font)
                    painter.setPen(danger)
                    painter.drawText(
                        pill_rect,
                        int(Qt.AlignmentFlag.AlignCenter),
                        pill_text,
                    )
                painter.restore()

            if is_selected:
                clip_pen = QtGui.QPen(accent, 2.0)
            elif clip.muted:
                muted_border = QtGui.QColor(danger)
                muted_border.setAlpha(185)
                clip_pen = QtGui.QPen(muted_border, 1.4)
            else:
                clip_pen = QtGui.QPen(border, 1.0)
            painter.setPen(clip_pen)
            painter.drawPath(path)

            if is_selected and rect.width() >= _EDGE_HIT_PX * 3:
                grip_top = rect.top() + 8
                grip_bottom = rect.bottom() - _LABEL_BAR_HEIGHT_PX - 6
                if grip_bottom > grip_top:
                    painter.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 2.0))
                    painter.drawLine(
                        rect.left() + 3, grip_top, rect.left() + 3, grip_bottom
                    )
                    painter.drawLine(
                        rect.right() - 3, grip_top, rect.right() - 3, grip_bottom
                    )

    def _paint_tile_pixmap(
        self,
        painter: QtGui.QPainter,
        target_rect: QtCore.QRect,
        pixmap: QtGui.QPixmap,
    ) -> None:
        """Paint ``pixmap`` inside ``target_rect`` preserving its native aspect ratio."""
        pm_w = pixmap.width()
        pm_h = pixmap.height()
        if (
            pm_w <= 0
            or pm_h <= 0
            or target_rect.width() <= 0
            or target_rect.height() <= 0
        ):
            return

        pm_aspect = pm_w / float(pm_h)
        tile_aspect = target_rect.width() / float(target_rect.height())
        aspect_diff = abs(pm_aspect - tile_aspect) / max(pm_aspect, tile_aspect)

        if aspect_diff <= _TILE_ASPECT_FILL_TOLERANCE:
            # Aspects match within rounding tolerance (~1 px): fill edge-to-edge cleanly
            # with a tiny centered source trim so there are no 1 px seams between tiles.
            if pm_aspect > tile_aspect:
                src_w = max(1, int(round(pm_h * tile_aspect)))
                src_x = max(0, (pm_w - src_w) // 2)
                src_rect = QtCore.QRect(src_x, 0, min(pm_w, src_w), pm_h)
            else:
                src_h = max(1, int(round(pm_w / tile_aspect)))
                src_y = max(0, (pm_h - src_h) // 2)
                src_rect = QtCore.QRect(0, src_y, pm_w, min(pm_h, src_h))
            painter.drawPixmap(target_rect, pixmap, src_rect)
            return

        # Extreme aspect ratios beyond tile bounds (or legacy mismatched metadata):
        # letterbox/pillarbox cleanly so subjects are never heavily cropped or stretched.
        painter.fillRect(target_rect, QtGui.QColor(self._tokens.bg_base))
        fit_size = pixmap.size().scaled(
            target_rect.size(), Qt.AspectRatioMode.KeepAspectRatio
        )
        draw_x = target_rect.x() + (target_rect.width() - fit_size.width()) // 2
        draw_y = target_rect.y() + (target_rect.height() - fit_size.height()) // 2
        painter.drawPixmap(
            QtCore.QRect(draw_x, draw_y, fit_size.width(), fit_size.height()),
            pixmap,
        )

    def _paint_snap_guide(self, painter: QtGui.QPainter) -> None:
        if self._snap_guide_frame is None:
            return
        guide_x = self.frame_to_x(self._snap_guide_frame)
        pen = QtGui.QPen(QtGui.QColor("#ffffff"), 1.5, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(guide_x, _RULER_HEIGHT_PX, guide_x, self.height())

    def _paint_drop_guide(self, painter: QtGui.QPainter) -> None:
        accent = QtGui.QColor(self._tokens.accent)
        if self._drop_hover_active and (
            self._lane_role == "preview" or not self._clips
        ):
            track_rect = QtCore.QRectF(
                2.0,
                float(_TRACK_TOP_PX),
                float(max(12, self.width() - 4)),
                float(_TRACK_HEIGHT_PX),
            )
            fill = QtGui.QColor(accent)
            fill.setAlpha(28)
            painter.fillRect(track_rect, fill)
            painter.setPen(QtGui.QPen(accent, 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(track_rect, 4.0, 4.0)

        if self._drop_guide_frame is None:
            return
        guide_x = self.frame_to_x(self._drop_guide_frame)
        painter.setPen(QtGui.QPen(accent, 2.0, Qt.PenStyle.DashLine))
        painter.drawLine(guide_x, _RULER_HEIGHT_PX, guide_x, self.height())
        painter.setBrush(accent)
        painter.drawPolygon(
            QtGui.QPolygon(
                [
                    QtCore.QPoint(guide_x - 5, _RULER_HEIGHT_PX),
                    QtCore.QPoint(guide_x + 5, _RULER_HEIGHT_PX),
                    QtCore.QPoint(guide_x, _RULER_HEIGHT_PX + 7),
                ]
            )
        )

    def _paint_playhead(self, painter: QtGui.QPainter) -> None:
        head_x = self.frame_to_x(self._playhead_frame)
        accent = QtGui.QColor(self._tokens.accent)
        painter.setPen(QtGui.QPen(accent, 2.0))
        painter.drawLine(head_x, 0, head_x, self.height())
        painter.setBrush(accent)
        painter.drawPolygon(
            QtGui.QPolygon(
                [
                    QtCore.QPoint(head_x - 6, 0),
                    QtCore.QPoint(head_x + 6, 0),
                    QtCore.QPoint(head_x, 10),
                ]
            )
        )

    # --- Hit Testing, Wheel Zoom, Keyboard, Drag-Drop & Context Menus ---------

    def event(self, event: QtCore.QEvent) -> bool:
        """Show contextual hover tooltips for muted clips, clips, and transitions."""
        if event.type() == QtCore.QEvent.Type.ToolTip and isinstance(
            event, QtGui.QHelpEvent
        ):
            pos = event.pos()
            if self._lane_role == "editor":
                hit_trans = self._transition_at_point(pos)
                if hit_trans is not None:
                    kind_label = hit_trans.kind.replace("_", " ").title()
                    QtWidgets.QToolTip.showText(
                        event.globalPos(),
                        f"{kind_label} ({hit_trans.duration_frames} frames)\n"
                        "Click to edit duration or right-click to change/remove.",
                        self,
                    )
                    return True
            hit_clip = self._clip_at_point(pos)
            if hit_clip is not None:
                asset = self._assets_by_id.get(hit_clip.asset_id)
                clip_name = Path(asset.file_path).name if asset is not None else "Clip"
                if hit_clip.muted:
                    if self._lane_role == "editor":
                        tip = (
                            f"{clip_name} ({hit_clip.duration_frames}f)\n"
                            "🔇 Clip audio muted — excluded from both playback and export.\n"
                            "Click 'Muted' in the toolbar or right-click to unmute."
                        )
                    else:
                        tip = (
                            f"{clip_name} ({hit_clip.duration_frames}f)\n"
                            "🔇 Preview clip audio muted (right-click to unmute)."
                        )
                else:
                    tip = f"{clip_name} ({hit_clip.duration_frames}f)"
                QtWidgets.QToolTip.showText(event.globalPos(), tip, self)
                return True
            QtWidgets.QToolTip.hideText()
            event.ignore()
            return True
        return super().event(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Zoom timeline smoothly around cursor on ``Ctrl+Wheel``."""
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta_y = event.angleDelta().y()
            if delta_y != 0:
                steps = int(round(delta_y / 120.0)) or (1 if delta_y > 0 else -1)
                self.wheel_zoom_requested.emit(steps, float(event.position().x()))
            event.accept()
            return
        super().wheelEvent(event)

    def _transition_at_point(self, point: QtCore.QPoint) -> TimelineTransition | None:
        for transition in self._transitions:
            rect = self._transition_rects.get(transition.id)
            if rect is not None and rect.contains(point):
                return transition
        return None

    def _clip_at_point(self, point: QtCore.QPoint) -> TimelineClip | None:
        for clip in self._clips:
            if self._clip_rect(clip).contains(point):
                return clip
        return None

    def _clip_edge_at_point(
        self, point: QtCore.QPoint
    ) -> tuple[TimelineClip, Literal["left", "right"]] | None:
        for clip in self._clips:
            rect = self._clip_rect(clip)
            if not (rect.top() <= point.y() <= rect.bottom()):
                continue
            if rect.width() < _EDGE_HIT_PX * 2:
                continue
            if abs(point.x() - rect.left()) <= _EDGE_HIT_PX:
                return clip, "left"
            if abs(point.x() - rect.right()) <= _EDGE_HIT_PX:
                return clip, "right"
        return None

    def focusInEvent(self, event: QtGui.QFocusEvent) -> None:
        self.activated.emit()
        super().focusInEvent(event)

    @staticmethod
    def _is_splittable_at(clip: TimelineClip, frame: int) -> bool:
        return (
            clip.timeline_start_frame
            < frame
            < (clip.timeline_start_frame + clip.duration_frames)
        )

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Support Split (S) at playhead (even on unselected clip) and Delete."""
        if event.key() == Qt.Key.Key_S:
            playhead_clip = resolve_clip_at_frame(self._clips, self._playhead_frame)
            if playhead_clip is not None:
                self.clip_split_requested.emit(playhead_clip.id, self._playhead_frame)
                event.accept()
                return
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._selected_transition_id is not None:
                self.transition_deleted.emit(self._selected_transition_id)
                event.accept()
                return
            if self._selected_clip_id is not None:
                self.clip_deleted.emit(self._selected_clip_id)
                event.accept()
                return
        super().keyPressEvent(event)

    def _accepts_drop_mime(self, mime: QtCore.QMimeData) -> bool:
        if self._lane_role == "preview":
            return mime.hasFormat(ASSET_MIME_TYPE)
        return mime.hasFormat(ASSET_MIME_TYPE) or mime.hasFormat(PREVIEW_CLIP_MIME_TYPE)

    def _drop_frame_for_x(self, pixel_x: float) -> int:
        """Resolve drop target frame, snapping cleanly to frame 0 on an empty track."""
        if not self._clips:
            return 0
        return self.x_to_frame(pixel_x)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if self._accepts_drop_mime(event.mimeData()):
            self._drop_hover_active = True
            if self._lane_role == "editor":
                self._drop_guide_frame = self._drop_frame_for_x(event.position().x())
            self.update()
            event.acceptProposedAction()

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent) -> None:
        if self._accepts_drop_mime(event.mimeData()):
            self._drop_hover_active = True
            if self._lane_role == "editor":
                self._drop_guide_frame = self._drop_frame_for_x(event.position().x())
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        if self._drop_guide_frame is not None or self._drop_hover_active:
            self._drop_guide_frame = None
            self._drop_hover_active = False
            self.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        self._drop_guide_frame = None
        self._drop_hover_active = False
        self.update()
        mime = event.mimeData()
        drop_frame = self._drop_frame_for_x(event.position().x())

        if self._lane_role == "editor" and mime.hasFormat(PREVIEW_CLIP_MIME_TYPE):
            raw = bytes(mime.data(PREVIEW_CLIP_MIME_TYPE).data())
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return
            if isinstance(payload, dict) and payload.get("asset_id"):
                self.clip_segment_dropped_at_frame.emit(payload, drop_frame)
                event.acceptProposedAction()
            return

        if mime.hasFormat(ASSET_MIME_TYPE):
            raw = bytes(mime.data(ASSET_MIME_TYPE).data())
            asset_id = raw.decode("utf-8", errors="ignore")
            if asset_id:
                self.asset_dropped_at_frame.emit(asset_id, drop_frame)
                event.acceptProposedAction()

    def _start_preview_clip_drag(self, clip: TimelineClip) -> None:
        """Start a Qt drag-and-drop carrying ``clip``'s source range onto the Editor lane."""
        payload = {
            "asset_id": clip.asset_id,
            "source_in_frame": clip.source_in_frame,
            "source_out_frame": clip.source_out_frame,
            "duration_frames": clip.duration_frames,
            "volume": clip.volume,
            "muted": clip.muted,
        }
        mime = QtCore.QMimeData()
        mime.setData(PREVIEW_CLIP_MIME_TYPE, json.dumps(payload).encode("utf-8"))

        asset = self._assets_by_id.get(clip.asset_id)
        clip_name = Path(asset.file_path).name if asset is not None else "Clip"
        card_pix = QtGui.QPixmap(230, 44)
        card_pix.fill(Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(card_pix)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        bg = QtGui.QColor(self._tokens.bg_surface)
        bg.setAlpha(235)
        painter.setBrush(bg)
        painter.setPen(QtGui.QPen(QtGui.QColor(self._tokens.accent), 2.0))
        painter.drawRoundedRect(QtCore.QRectF(1, 1, 228, 42), 5.0, 5.0)
        painter.setPen(QtGui.QColor(self._tokens.text_primary))
        painter.setFont(
            QtGui.QFont(self._tokens.font_family, 8, QtGui.QFont.Weight.Bold)
        )
        elided = QtGui.QFontMetrics(painter.font()).elidedText(
            clip_name, Qt.TextElideMode.ElideRight, 214
        )
        painter.drawText(8, 17, elided)
        painter.setPen(QtGui.QColor(self._tokens.text_secondary))
        painter.setFont(QtGui.QFont(self._tokens.font_mono, 8))
        painter.drawText(
            8,
            34,
            f"[{clip.source_in_frame}-{clip.source_out_frame}] ({clip.duration_frames}f)",
        )
        painter.end()

        drag = QtGui.QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(card_pix)
        drag.setHotSpot(QtCore.QPoint(18, 22))
        drag.exec(Qt.DropAction.CopyAction)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        self.activated.emit()
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position().toPoint()
        if pos.y() > _RULER_HEIGHT_PX:
            if self._lane_role == "editor":
                hit_trans = self._transition_at_point(pos)
                if hit_trans is not None:
                    self._selected_transition_id = hit_trans.id
                    self._selected_clip_id = None
                    self.transition_selected.emit(hit_trans)
                    self.update()
                    return

            edge_hit = self._clip_edge_at_point(pos)
            if edge_hit is not None:
                edge_clip, edge = edge_hit
                self._selected_clip_id = edge_clip.id
                self._selected_transition_id = None
                self._trimming_clip_id = edge_clip.id
                self._trim_edge = edge
                self._trim_target_frame = self.x_to_frame(pos.x())
                self._drag_baseline_clips = [
                    c.model_copy(deep=True) for c in self._clips
                ]
                self._drag_modified = False
                self.transition_selected.emit(None)
                self.clip_selected.emit(edge_clip.id)
                self.update()
                return

            hit_clip = self._clip_at_point(pos)
            if hit_clip is not None:
                self._selected_clip_id = hit_clip.id
                self._selected_transition_id = None
                self.transition_selected.emit(None)
                self.clip_selected.emit(hit_clip.id)
                if self._lane_role == "preview":
                    self._pending_preview_drag_clip = hit_clip
                    self._pending_preview_drag_pos = pos
                else:
                    self._dragging_clip_id = hit_clip.id
                    self._drag_origin_x = pos.x()
                    self._drag_origin_start_frame = hit_clip.timeline_start_frame
                    self._drag_baseline_clips = [
                        c.model_copy(deep=True) for c in self._clips
                    ]
                    self._drag_modified = False
                self.update()
                return

        self._scrubbing = True
        self._jump_to_frame(self.x_to_frame(pos.x()))

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position().toPoint()
        if self._scrubbing:
            self._jump_to_frame(self.x_to_frame(pos.x()))
            return
        if self._trimming_clip_id is not None and self._trim_edge is not None:
            target_frame = self.x_to_frame(pos.x())
            base_clip = next(
                (
                    c
                    for c in self._drag_baseline_clips
                    if c.id == self._trimming_clip_id
                ),
                None,
            )
            asset = (
                self._assets_by_id.get(base_clip.asset_id)
                if base_clip is not None
                else None
            )
            self._clips = trim_clip_edge(
                self._drag_baseline_clips,
                self._trimming_clip_id,
                self._trim_edge,
                target_frame,
                asset,
                transitions=self._transitions,
            )
            self._trim_target_frame = target_frame
            self._drag_modified = True
            self.update()
            return
        if self._pending_preview_drag_clip is not None:
            drag_dist = (pos - self._pending_preview_drag_pos).manhattanLength()
            if drag_dist >= QtWidgets.QApplication.startDragDistance():
                clip_to_drag = self._pending_preview_drag_clip
                self._pending_preview_drag_clip = None
                self._start_preview_clip_drag(clip_to_drag)
            return
        if self._dragging_clip_id is not None:
            delta_frames = int(
                round(
                    (pos.x() - self._drag_origin_x)
                    / max(_MIN_PPF, self._pixels_per_frame)
                )
            )
            desired_start = max(0, self._drag_origin_start_frame + delta_frames)
            snap_frames = max(
                1, int(round(10.0 / max(_MIN_PPF, self._pixels_per_frame)))
            )
            resolved, snap_guide = resolve_non_overlapping_move(
                self._drag_baseline_clips,
                self._dragging_clip_id,
                desired_start,
                playhead_frame=self._playhead_frame,
                snap_threshold_frames=snap_frames,
                transitions=self._transitions,
            )
            self._clips = resolved
            self._snap_guide_frame = snap_guide
            self._drag_modified = True
            self.update()
            return

        if self._clip_edge_at_point(pos) is not None:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.unsetCursor()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._scrubbing = False
        self._snap_guide_frame = None
        self._pending_preview_drag_clip = None
        if self._trimming_clip_id is not None and self._trim_edge is not None:
            cid = self._trimming_clip_id
            edge = self._trim_edge
            target_frame = self._trim_target_frame
            self._trimming_clip_id = None
            self._trim_edge = None
            if self._drag_modified:
                self._drag_modified = False
                self.clip_edge_trimmed.emit(cid, edge, target_frame)
            self.update()
        if self._dragging_clip_id is not None:
            self._dragging_clip_id = None
            if self._drag_modified:
                self._drag_modified = False
                self.clips_layout_changed.emit(
                    [c.model_copy(deep=True) for c in self._clips]
                )
            self.update()
        super().mouseReleaseEvent(event)

    def _jump_to_frame(self, target_frame: int) -> None:
        self.set_playhead(target_frame)
        self.playhead_scrubbed.emit(target_frame)

    def _on_context_menu(self, point: QtCore.QPoint) -> None:
        self.activated.emit()
        menu = QtWidgets.QMenu(self)
        click_frame = self.x_to_frame(point.x())
        playhead_clip = resolve_clip_at_frame(self._clips, self._playhead_frame)
        can_split_playhead = playhead_clip is not None and self._is_splittable_at(
            playhead_clip, self._playhead_frame
        )

        if self._lane_role == "preview":
            hit_clip = self._clip_at_point(point)
            if hit_clip is not None:
                self._selected_clip_id = hit_clip.id
                self._selected_transition_id = None
                self.clip_selected.emit(hit_clip.id)
                self.update()
                split_action = menu.addAction("Split at Playhead")
                if split_action is not None:
                    if can_split_playhead and playhead_clip is not None:
                        split_action.triggered.connect(
                            lambda _c=False, cid=playhead_clip.id: (
                                self.clip_split_requested.emit(
                                    cid, self._playhead_frame
                                )
                            )
                        )
                    else:
                        split_action.setEnabled(False)
                if (
                    self._is_splittable_at(hit_clip, click_frame)
                    and click_frame != self._playhead_frame
                ):
                    menu.addAction(
                        f"Split Here (frame {click_frame})",
                        partial(
                            self.clip_split_requested.emit, hit_clip.id, click_frame
                        ),
                    )
                menu.addAction(
                    "Send to Editor (at End)",
                    partial(
                        self.preview_send_to_editor_requested.emit, hit_clip.id, "end"
                    ),
                )
                menu.addAction(
                    "Send to Editor (at Playhead)",
                    partial(
                        self.preview_send_to_editor_requested.emit,
                        hit_clip.id,
                        "playhead",
                    ),
                )
                menu.addAction(
                    "🔊 Unmute Preview Clip Audio"
                    if hit_clip.muted
                    else "🔇 Mute Preview Clip Audio",
                    partial(self.clip_mute_toggled.emit, hit_clip.id),
                )
                menu.addSeparator()
                menu.addAction(
                    "Delete Segment",
                    partial(self.clip_deleted.emit, hit_clip.id),
                )
                menu.addAction(
                    "Reset Preview to Full Video",
                    self.preview_reset_requested.emit,
                )
            else:
                menu.addAction(
                    f"Jump Playhead Here (frame {click_frame})",
                    partial(self._jump_to_frame, click_frame),
                )
                if can_split_playhead and playhead_clip is not None:
                    menu.addAction(
                        "Split at Playhead",
                        partial(
                            self.clip_split_requested.emit,
                            playhead_clip.id,
                            self._playhead_frame,
                        ),
                    )
                menu.addAction(
                    "Reset Preview to Full Video",
                    self.preview_reset_requested.emit,
                )
            menu.exec(self.mapToGlobal(point))
            return

        hit_trans = self._transition_at_point(point)
        if hit_trans is not None:
            self._selected_transition_id = hit_trans.id
            self._selected_clip_id = None
            self.transition_selected.emit(hit_trans)
            self.update()

            kind_menu = menu.addMenu("Change Type")
            for label, kind in (
                ("Fade In", "fade_in"),
                ("Fade Out", "fade_out"),
                ("Fade to Black", "fade_to_black"),
                ("Crossfade", "crossfade"),
            ):
                kind_menu.addAction(
                    label,
                    partial(
                        self.transition_updated.emit,
                        hit_trans.model_copy(update={"kind": kind}),
                    ),
                )
            dur_menu = menu.addMenu("Set Duration")
            for frames in (10, 15, 20, 30, 45):
                dur_menu.addAction(
                    f"{frames} frames",
                    partial(
                        self.transition_updated.emit,
                        hit_trans.model_copy(update={"duration_frames": frames}),
                    ),
                )
            menu.addSeparator()
            menu.addAction(
                "Remove Transition",
                partial(self.transition_deleted.emit, hit_trans.id),
            )
            menu.exec(self.mapToGlobal(point))
            return

        hit_clip = self._clip_at_point(point)
        click_frame = self.x_to_frame(point.x())
        if hit_clip is not None:
            self._selected_clip_id = hit_clip.id
            self._selected_transition_id = None
            self.transition_selected.emit(None)
            self.clip_selected.emit(hit_clip.id)
            self.update()
            split_action = menu.addAction("Split at Playhead")
            if split_action is not None:
                if can_split_playhead and playhead_clip is not None:
                    split_action.triggered.connect(
                        lambda _c=False, cid=playhead_clip.id: (
                            self.clip_split_requested.emit(cid, self._playhead_frame)
                        )
                    )
                else:
                    split_action.setEnabled(False)
            if (
                self._is_splittable_at(hit_clip, click_frame)
                and click_frame != self._playhead_frame
            ):
                menu.addAction(
                    f"Split Here (frame {click_frame})",
                    partial(self.clip_split_requested.emit, hit_clip.id, click_frame),
                )
            menu.addAction(
                "Copy Clip", partial(self.clip_copy_requested.emit, hit_clip.id)
            )
            menu.addAction(
                "Duplicate Clip",
                partial(self.clip_duplicate_requested.emit, hit_clip.id),
            )
            trans_menu = menu.addMenu("Add Transition")
            for label, kind, dur in TRANSITION_MENU_PRESETS:
                trans_menu.addAction(
                    label,
                    partial(self.transition_requested.emit, hit_clip.id, kind, dur),
                )
            trans_menu.addSeparator()
            trans_menu.addAction(
                "Clear Clip Transitions",
                partial(self.transitions_clear_requested.emit, hit_clip.id),
            )
            menu.addAction(
                "🔊 Unmute Clip Audio (Playback & Export)"
                if hit_clip.muted
                else "🔇 Mute Clip Audio (Playback & Export)",
                partial(self.clip_mute_toggled.emit, hit_clip.id),
            )
            menu.addAction(
                "Open Source File Location",
                partial(self.clip_reveal_requested.emit, hit_clip.id),
            )
            menu.addSeparator()
            menu.addAction("Delete Clip", partial(self.clip_deleted.emit, hit_clip.id))
        else:
            menu.addAction(
                f"Jump Playhead Here (frame {click_frame})",
                partial(self._jump_to_frame, click_frame),
            )
            if can_split_playhead and playhead_clip is not None:
                menu.addAction(
                    "Split at Playhead",
                    partial(
                        self.clip_split_requested.emit,
                        playhead_clip.id,
                        self._playhead_frame,
                    ),
                )
            menu.addAction(
                "Paste Clip Here",
                partial(self.clip_paste_requested.emit, click_frame),
            )
        menu.exec(self.mapToGlobal(point))
