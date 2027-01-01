"""NLE timeline canvas: interval thumbnails, viewport-fit scale, docking, and transitions."""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import MediaAsset, ThemeTokens, TimelineClip, TimelineTransition
from app.core.timecode import format_timecode
from app.media.timeline_ops import resolve_non_overlapping_move
from app.ui.widgets.media_panel import ASSET_MIME_TYPE
from app.ui.widgets.timeline_transitions import paint_timeline_transitions

_RULER_HEIGHT_PX = 24
_TRACK_TOP_PX = 30
_TRACK_HEIGHT_PX = 72
_LABEL_BAR_HEIGHT_PX = 18
_MAX_TIMELINE_THUMB_CACHE = 600
_MIN_PPF = 1e-6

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

    playhead_scrubbed = QtCore.Signal(int)
    clip_selected = QtCore.Signal(str)
    transition_selected = QtCore.Signal(object)
    clips_layout_changed = QtCore.Signal(list)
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
    clear_stale_thumbnails_requested = QtCore.Signal()
    timeline_thumbnails_requested = QtCore.Signal(list)
    wheel_zoom_requested = QtCore.Signal(int, float)

    def __init__(
        self,
        theme_tokens: ThemeTokens | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)

        self._tokens = theme_tokens or ThemeTokens()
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

        self._playback_active = False
        self._pending_refresh_after_playback = False
        self._thumb_cache: dict[str, dict[int, QtGui.QPixmap]] = {}
        self._cached_frames_sorted: dict[str, list[int]] = {}
        self._total_cached_thumbs = 0

        self._thumb_flush_timer = QtCore.QTimer(self)
        self._thumb_flush_timer.setSingleShot(True)
        self._thumb_flush_timer.setInterval(140)
        self._thumb_flush_timer.timeout.connect(self._flush_visible_thumbnails)

        self.setMinimumHeight(_TRACK_TOP_PX + _TRACK_HEIGHT_PX + 16)
        self.setMouseTracking(True)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(
            max(0, self.minimumWidth()), _TRACK_TOP_PX + _TRACK_HEIGHT_PX + 16
        )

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

    def set_visible_x_provider(
        self, provider: Callable[[], tuple[int, int]]
    ) -> None:
        """Register callback returning ``(visible_left_x, visible_right_x)`` in canvas coords."""
        self._visible_x_provider = provider

    def set_viewport_scale(self, pixels_per_frame: float, canvas_width: int) -> None:
        """Update canvas horizontal scale and minimum width driven by ``TimelinePanel``."""
        self._pixels_per_frame = max(_MIN_PPF, float(pixels_per_frame))
        self.setMinimumWidth(max(0, int(canvas_width)))
        self.updateGeometry()
        self.update()
        self.schedule_thumbnail_refresh()

    def set_playback_active(self, active: bool) -> None:
        """Pause strip decoding during playback and resume automatically when stopped."""
        is_active = bool(active)
        if is_active == self._playback_active:
            return
        self._playback_active = is_active
        if is_active:
            self._thumb_flush_timer.stop()
            self.clear_stale_thumbnails_requested.emit()
        elif self._pending_refresh_after_playback:
            self._pending_refresh_after_playback = False
            self.schedule_thumbnail_refresh()

    def schedule_thumbnail_refresh(self) -> None:
        """Debounce visible-strip thumbnail scanning across scroll, zoom, and resize."""
        if self._playback_active:
            self._pending_refresh_after_playback = True
            return
        self._thumb_flush_timer.start()

    def set_playhead(self, frame_index: int) -> None:
        self._playhead_frame = max(0, int(frame_index))
        self.update()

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
        if max_distance is not None and not (best_dist < max_distance):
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
                priority = (
                    float("inf") if center is None else abs(frame_idx - center)
                )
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
            aspect = max(0.75, min(2.2, asset.width / float(asset.height)))
        else:
            aspect = 16.0 / 9.0
        # Quantize width to multiples of 8 px so SQLite thumbnail cache keys stay stable.
        tile_w = max(48, int(round((thumb_h * aspect) / 8.0)) * 8)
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
        if self._playback_active:
            self._pending_refresh_after_playback = True
            return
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
                if 0 not in self._thumb_cache.get(asset.id, {}):
                    key = (asset.id, 0, tile_w)
                    if key not in seen:
                        seen.add(key)
                        batch.append((asset.id, 0, tile_w, tile_h, 0))
                continue

            for _tile_x, tile_w, tile_h, target_frame, reuse_tol in (
                self._iter_visible_clip_slots(
                    clip, asset, vis_left, vis_right, overscan_tiles=1
                )
            ):
                hit = self._find_nearest_cached_frame(
                    asset.id, target_frame, max_distance=reuse_tol
                )
                if hit is not None:
                    continue
                key = (asset.id, target_frame, tile_w)
                if key not in seen:
                    seen.add(key)
                    batch.append(
                        (
                            asset.id,
                            target_frame,
                            tile_w,
                            tile_h,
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

    def _frame_to_x(self, frame_index: int) -> int:
        return self.frame_to_x(frame_index)

    def _x_to_frame(self, pixel_x: float) -> int:
        return self.x_to_frame(pixel_x)

    def _clip_rect(self, clip: TimelineClip) -> QtCore.QRect:
        left_x = self.frame_to_x(clip.timeline_start_frame)
        width = max(4, int(round(clip.duration_frames * self._pixels_per_frame)))
        return QtCore.QRect(left_x, _TRACK_TOP_PX, width, _TRACK_HEIGHT_PX)

    # --- Painting -------------------------------------------------------------

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        visible_rect = event.rect()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(visible_rect, QtGui.QColor(self._tokens.bg_base))

        self._paint_ruler(painter, visible_rect)
        self._paint_clips(painter, visible_rect)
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
        self._paint_snap_guide(painter)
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
        start_frame = (self.x_to_frame(visible_rect.left()) // frame_step) * frame_step
        end_frame = self.x_to_frame(visible_rect.right()) + frame_step
        painter.setFont(QtGui.QFont(self._tokens.font_mono, 8))
        for frame in range(max(0, start_frame), end_frame, frame_step):
            tick_x = self.frame_to_x(frame)
            painter.setPen(QtGui.QColor(self._tokens.border))
            painter.drawLine(tick_x, _RULER_HEIGHT_PX - 7, tick_x, _RULER_HEIGHT_PX - 1)
            painter.setPen(QtGui.QColor(self._tokens.text_secondary))
            painter.drawText(tick_x + 3, 14, format_timecode(frame, self._fps))

    def _paint_clips(self, painter: QtGui.QPainter, visible_rect: QtCore.QRect) -> None:
        accent = QtGui.QColor(self._tokens.accent)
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
                for tile_x, tile_w, tile_h, target_frame, reuse_tol in (
                    self._iter_visible_clip_slots(
                        clip,
                        asset,
                        visible_rect.left(),
                        visible_rect.right(),
                        overscan_tiles=0,
                    )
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
                        scaled = pixmap.scaled(
                            target_rect.size(),
                            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                        src_x = max(0, (scaled.width() - target_rect.width()) // 2)
                        src_y = max(0, (scaled.height() - target_rect.height()) // 2)
                        painter.drawPixmap(
                            target_rect,
                            scaled,
                            QtCore.QRect(
                                src_x, src_y, target_rect.width(), target_rect.height()
                            ),
                        )
                    else:
                        painter.setPen(tile_divider)
                        painter.drawRect(target_rect.adjusted(0, 0, -1, -1))

                mute_tag = " [M]" if clip.muted else ""
                label_bar = QtCore.QRect(
                    rect.left(),
                    rect.bottom() - _LABEL_BAR_HEIGHT_PX,
                    rect.width(),
                    _LABEL_BAR_HEIGHT_PX + 1,
                )
                bar_bg = QtGui.QColor(self._tokens.bg_base)
                bar_bg.setAlpha(195)
                painter.fillRect(label_bar, bar_bg)
                painter.setPen(QtGui.QColor(self._tokens.text_primary))
                painter.drawText(
                    label_bar.adjusted(4, 0, -4, 0),
                    int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                    f"{Path(asset.file_path).name} ({clip.duration_frames}f){mute_tag}",
                )
                painter.restore()

            painter.setPen(
                QtGui.QPen(
                    accent if is_selected else border, 2.0 if is_selected else 1.0
                )
            )
            painter.drawPath(path)

    def _paint_snap_guide(self, painter: QtGui.QPainter) -> None:
        if self._snap_guide_frame is None:
            return
        guide_x = self.frame_to_x(self._snap_guide_frame)
        pen = QtGui.QPen(QtGui.QColor("#ffffff"), 1.5, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(guide_x, _RULER_HEIGHT_PX, guide_x, self.height())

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

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Delete the selected transition or clip cleanly with Delete / Backspace."""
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

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(ASSET_MIME_TYPE):
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        if event.mimeData().hasFormat(ASSET_MIME_TYPE):
            raw = bytes(event.mimeData().data(ASSET_MIME_TYPE).data())
            asset_id = raw.decode("utf-8", errors="ignore")
            if asset_id:
                self.asset_dropped_at_frame.emit(
                    asset_id, self.x_to_frame(event.position().x())
                )
                event.acceptProposedAction()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position().toPoint()
        if pos.y() > _RULER_HEIGHT_PX:
            # Check transition hit-boxes first so clicking a transition selects it cleanly.
            hit_trans = self._transition_at_point(pos)
            if hit_trans is not None:
                self._selected_transition_id = hit_trans.id
                self._selected_clip_id = None
                self.transition_selected.emit(hit_trans)
                self.update()
                return

            hit_clip = self._clip_at_point(pos)
            if hit_clip is not None:
                self._selected_clip_id = hit_clip.id
                self._selected_transition_id = None
                self._dragging_clip_id = hit_clip.id
                self._drag_origin_x = pos.x()
                self._drag_origin_start_frame = hit_clip.timeline_start_frame
                self._drag_baseline_clips = [
                    c.model_copy(deep=True) for c in self._clips
                ]
                self._drag_modified = False
                self.transition_selected.emit(None)
                self.clip_selected.emit(hit_clip.id)
                self.update()
                return

        self._scrubbing = True
        self._jump_to_frame(self.x_to_frame(pos.x()))

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position().toPoint()
        if self._scrubbing:
            self._jump_to_frame(self.x_to_frame(pos.x()))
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
            )
            self._clips = resolved
            self._snap_guide_frame = snap_guide
            self._drag_modified = True
            self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._scrubbing = False
        self._snap_guide_frame = None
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
        menu = QtWidgets.QMenu(self)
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
                    lambda t=hit_trans, k=kind: self.transition_updated.emit(
                        t.model_copy(update={"kind": k})
                    ),
                )
            dur_menu = menu.addMenu("Set Duration")
            for frames in (10, 15, 20, 30, 45):
                dur_menu.addAction(
                    f"{frames} frames",
                    lambda t=hit_trans, f=frames: self.transition_updated.emit(
                        t.model_copy(update={"duration_frames": f})
                    ),
                )
            menu.addSeparator()
            menu.addAction(
                "Remove Transition",
                lambda tid=hit_trans.id: self.transition_deleted.emit(tid),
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
            menu.addAction(
                "Split at Playhead",
                lambda cid=hit_clip.id: self.clip_split_requested.emit(
                    cid, self._playhead_frame
                ),
            )
            menu.addAction(
                "Copy Clip", lambda cid=hit_clip.id: self.clip_copy_requested.emit(cid)
            )
            menu.addAction(
                "Duplicate Clip",
                lambda cid=hit_clip.id: self.clip_duplicate_requested.emit(cid),
            )
            trans_menu = menu.addMenu("Add Transition")
            for label, kind, dur in (
                ("Fade In (15f)", "fade_in", 15),
                ("Fade Out (15f)", "fade_out", 15),
                ("Fade to Black (20f)", "fade_to_black", 20),
                ("Crossfade (20f)", "crossfade", 20),
            ):
                trans_menu.addAction(
                    label,
                    lambda cid=hit_clip.id, k=kind, d=dur: (
                        self.transition_requested.emit(cid, k, d)
                    ),
                )
            trans_menu.addSeparator()
            trans_menu.addAction(
                "Clear Clip Transitions",
                lambda cid=hit_clip.id: self.transitions_clear_requested.emit(cid),
            )
            menu.addAction(
                "Unmute Clip Audio" if hit_clip.muted else "Mute Clip Audio",
                lambda cid=hit_clip.id: self.clip_mute_toggled.emit(cid),
            )
            menu.addAction(
                "Open Source File Location",
                lambda cid=hit_clip.id: self.clip_reveal_requested.emit(cid),
            )
            menu.addSeparator()
            menu.addAction(
                "Delete Clip", lambda cid=hit_clip.id: self.clip_deleted.emit(cid)
            )
        else:
            menu.addAction(
                f"Jump Playhead Here (frame {click_frame})",
                lambda f=click_frame: self._jump_to_frame(f),
            )
            menu.addAction(
                "Paste Clip Here",
                lambda f=click_frame: self.clip_paste_requested.emit(f),
            )
        menu.exec(self.mapToGlobal(point))
