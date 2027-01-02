"""Controller mediating between ``.viso`` repositories, UI panels, and off-thread previews."""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
import threading
import time
from typing import Literal

import numpy as np
from PySide6 import QtCore

from app.core.models import (
    DetectedFaceRecord,
    ExportProfile,
    MediaAsset,
    PersonRecord,
    PipelineStageConfig,
    ProjectSettings,
    TimelineClip,
    TimelineTarget,
    TimelineTransition,
)
from app.engine.contracts import PipelineContext
from app.engine.enrollment import FaceEnrollmentService
from app.engine.helpers.embedding import encode_embedding_b64
from app.engine.pipeline import (
    PipelineExecutor,
    build_default_person_pipeline,
    build_default_pipeline,
    capabilities_after_stages,
)
from app.engine.workers import PreviewWorker
from app.media.frame_source import normalize_media_path
from app.media.timeline_ops import (
    TransitionKind,
    apply_crossfade_overlap,
    build_clip_from_segment,
    build_transition,
    duplicate_clip_at_frame,
    find_adjacent_clips,
    find_crossfade_between,
    find_non_overlapping_insert_frame,
    has_unintended_overlap,
    pack_track_clips,
    prune_invalid_transitions,
    reconcile_crossfade_overlaps,
    remove_crossfade_overlap,
    resolve_clip_at_frame,
    set_clip_duration,
    split_clip_at_frame,
    trim_clip_edge,
)
from app.storage.app_repo import AppRepository
from app.storage.project_repo import ProjectRepository
from app.ui.shell.playback_controller import PlaybackController, ProjectSnapshot
from app.ui.shell.preview_session import PreviewTimelineSession
from app.ui.viewport.viewport import PreviewViewport
from app.ui.widgets.export_panel import ExportPanel
from app.ui.widgets.media_panel import MediaPanel
from app.ui.widgets.os_actions import reveal_in_file_explorer
from app.ui.widgets.persons_panel import PersonsPanel
from app.ui.widgets.pipeline_panel import PipelinePanel
from app.ui.widgets.timeline_panel import TimelinePanel


class _WorkerSignalBridge(QtCore.QObject):
    """Marshals background ``PreviewWorker`` callbacks onto the Qt main thread."""

    frame_ready = QtCore.Signal(object, object, float, int)
    error_occurred = QtCore.Signal(str)
    source_enrolled = QtCore.Signal(str, str, object, bytes)
    frame_face_captured = QtCore.Signal(str, object)
    quick_scan_progress = QtCore.Signal(int, int)
    quick_scan_finished = QtCore.Signal(object)
    enrollment_error = QtCore.Signal(str)


class ProjectController(QtCore.QObject):
    """Coordinates ``.viso`` persistence, in-memory snapshot caching, and off-thread previews."""

    status_message = QtCore.Signal(str)
    project_opened = QtCore.Signal(str, object)

    def __init__(
        self,
        app_repo: AppRepository,
        executor: PipelineExecutor,
        playback: PlaybackController,
        viewport: PreviewViewport,
        media_panel: MediaPanel,
        persons_panel: PersonsPanel,
        pipeline_panel: PipelinePanel,
        timeline_panel: TimelinePanel,
        export_panel: ExportPanel,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._app_repo = app_repo
        self._executor = executor
        self.playback = playback
        self._viewport = viewport
        self._media_panel = media_panel
        self._persons_panel = persons_panel
        self._pipeline_panel = pipeline_panel
        self._timeline_panel = timeline_panel
        self._export_panel = export_panel

        self.project_repo: ProjectRepository | None = None
        self._snapshot: ProjectSnapshot | None = None
        self._preview_session = PreviewTimelineSession()
        self._clipboard_clip: TimelineClip | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._last_frame_index = 0
        self._last_playback_status_sec = 0.0
        self._refit_next_frame = False
        self._export_in_progress = False
        self._scan_in_progress = False
        self._scan_cancel_event = threading.Event()
        self._enrollment_service = FaceEnrollmentService(self._executor)
        self._pending_pipeline_stages: list[PipelineStageConfig] | None = None
        self._pipeline_save_timer = QtCore.QTimer(self)
        self._pipeline_save_timer.setSingleShot(True)
        self._pipeline_save_timer.setInterval(350)
        self._pipeline_save_timer.timeout.connect(self.flush_pending_pipeline_save)

        self._worker_bridge = _WorkerSignalBridge(self)
        self._worker_bridge.frame_ready.connect(self._on_preview_ready)
        self._worker_bridge.error_occurred.connect(self._on_preview_error)
        self._worker_bridge.source_enrolled.connect(self._on_source_enrolled)
        self._worker_bridge.frame_face_captured.connect(self._on_frame_face_captured)
        self._worker_bridge.quick_scan_progress.connect(self._on_quick_scan_progress)
        self._worker_bridge.quick_scan_finished.connect(self._on_quick_scan_finished)
        self._worker_bridge.enrollment_error.connect(self._on_enrollment_error)
        self._preview_worker = PreviewWorker(
            executor=self._executor,
            on_result=self._worker_bridge.frame_ready.emit,
            on_error=self._worker_bridge.error_occurred.emit,
        )

        self._connect_signals()

    def _connect_signals(self) -> None:
        """Connect UI panels and ``PlaybackController`` signals."""
        self._media_panel.assets_batch_imported.connect(self._on_assets_batch_imported)
        self._media_panel.asset_selected.connect(self._on_preview_asset_selected)
        self._media_panel.add_to_timeline_requested.connect(
            self._on_add_asset_to_timeline
        )
        self._media_panel.asset_deleted.connect(self._on_asset_deleted)
        self._media_panel.folder_assets_deleted.connect(self._on_folder_assets_deleted)
        self._media_panel.clear_all_requested.connect(self._on_clear_all_media)
        self._media_panel.visible_thumbnails_needed.connect(
            self.playback.request_visible_card_thumbnails
        )
        self._media_panel.webcam_toggled.connect(self.playback.set_webcam_enabled)
        self._media_panel.status_message.connect(self.status_message.emit)

        self._persons_panel.person_created.connect(self._on_person_upserted)
        self._persons_panel.person_updated.connect(self._on_person_upserted)
        self._persons_panel.person_deleted.connect(self._on_person_deleted)
        self._persons_panel.person_selected.connect(self._on_person_selected)
        self._persons_panel.source_face_selected.connect(self._on_source_face_selected)
        self._persons_panel.capture_frame_face_requested.connect(
            self._on_capture_frame_face_requested
        )
        self._persons_panel.quick_scan_requested.connect(self._on_quick_scan_requested)

        self._pipeline_panel.pipeline_changed.connect(self._on_pipeline_changed)
        self._pipeline_panel.pipeline_ui_state_changed.connect(
            self._on_pipeline_ui_state_changed
        )

        self._timeline_panel.active_target_changed.connect(
            self._on_active_target_requested
        )
        self._timeline_panel.play_toggled.connect(self.playback.set_playing)
        self._timeline_panel.step_requested.connect(self.playback.step_frame)
        self._timeline_panel.loop_toggled.connect(self.playback.set_looping)
        self._timeline_panel.audio_mute_toggled.connect(self.playback.set_audio_muted)
        self._timeline_panel.audio_volume_changed.connect(
            self.playback.set_audio_volume
        )
        self._timeline_panel.preview_playhead_changed.connect(
            lambda f: self.playback.seek_to_frame(f, target="preview")
        )
        self._timeline_panel.preview_clip_split_requested.connect(
            self._on_preview_clip_split
        )
        self._timeline_panel.preview_clip_edge_trimmed.connect(
            self._on_preview_clip_edge_trimmed
        )
        self._timeline_panel.preview_clip_deleted.connect(self._on_preview_clip_deleted)
        self._timeline_panel.preview_clip_mute_toggled.connect(
            self._on_preview_clip_mute_toggled
        )
        self._timeline_panel.preview_reset_requested.connect(self._on_preview_reset)
        self._timeline_panel.preview_clear_requested.connect(self._on_preview_clear)
        self._timeline_panel.preview_send_to_editor_requested.connect(
            self._on_preview_send_to_editor
        )
        self._timeline_panel.preview_asset_dropped.connect(
            self._on_preview_asset_dropped
        )

        self._timeline_panel.playhead_changed.connect(
            lambda f: self.playback.seek_to_frame(f, target="editor")
        )
        self._timeline_panel.clip_updated.connect(self._on_clip_updated)
        self._timeline_panel.clips_layout_changed.connect(self._on_clips_layout_changed)
        self._timeline_panel.clip_edge_trimmed.connect(self._on_clip_edge_trimmed)
        self._timeline_panel.pack_clips_requested.connect(self._on_pack_clips)
        self._timeline_panel.clip_split_requested.connect(self._on_clip_split)
        self._timeline_panel.clip_copy_requested.connect(self._on_clip_copy)
        self._timeline_panel.clip_duplicate_requested.connect(self._on_clip_duplicate)
        self._timeline_panel.clip_paste_requested.connect(self._on_clip_paste)
        self._timeline_panel.clip_mute_toggled.connect(self._on_clip_mute_toggled)
        self._timeline_panel.clip_reveal_requested.connect(self._on_clip_reveal)
        self._timeline_panel.clip_deleted.connect(self._on_clip_deleted)
        self._timeline_panel.transition_requested.connect(self._on_transition_requested)
        self._timeline_panel.transition_updated.connect(self._on_transition_updated)
        self._timeline_panel.transition_deleted.connect(self._on_transition_deleted)
        self._timeline_panel.transitions_clear_requested.connect(
            self._on_clear_transitions
        )
        self._timeline_panel.asset_dropped_at_frame.connect(
            self._on_asset_dropped_at_frame
        )
        self._timeline_panel.clip_segment_dropped_at_frame.connect(
            self._on_clip_segment_dropped_at_frame
        )
        self._timeline_panel.clear_stale_thumbnails_requested.connect(
            self.playback.clear_stale_timeline_thumbnails
        )
        self._timeline_panel.timeline_thumbnails_requested.connect(
            self.playback.request_timeline_thumbnails_batch
        )

        self._export_panel.export_now_requested.connect(self._on_export_now)
        self._export_panel.export_cancel_requested.connect(
            self.playback.cancel_direct_export
        )
        self._export_panel.enqueue_job_requested.connect(self._on_enqueue_job)
        self._export_panel.run_queue_requested.connect(
            self.playback.job_runner.start_queue
        )
        self._export_panel.cancel_queue_requested.connect(
            self.playback.job_runner.cancel_current
        )
        self._export_panel.clear_finished_jobs_requested.connect(
            self._on_clear_finished_jobs
        )

        self.playback.timeline_frame_requested.connect(self._on_lazy_frame_requested)
        self.playback.direct_frame_requested.connect(self._on_direct_frame_requested)
        self.playback.playback_frame_ready.connect(self._on_playback_frame_ready)
        self.playback.active_target_changed.connect(self._on_playback_target_changed)
        self.playback.fps_metrics_updated.connect(self._timeline_panel.set_fps_metrics)
        self.playback.playhead_updated.connect(self._timeline_panel.set_playhead_frame)
        self.playback.playing_state_changed.connect(
            self._timeline_panel.set_playing_state
        )
        self.playback.thumbnail_ready.connect(self._on_thumbnail_ready)
        self.playback.export_progress.connect(self._on_export_progress)
        self.playback.export_frame_preview.connect(self._on_export_frame_preview)
        self.playback.export_finished.connect(self._on_export_finished)
        self.playback.jobs_updated.connect(self._refresh_jobs_panel)
        self.playback.status_message.connect(self.status_message.emit)

    def _build_snapshot(self) -> ProjectSnapshot:
        """Read project state once from SQLite into an immutable in-memory snapshot."""
        assert self.project_repo is not None
        assets = self.project_repo.list_media_assets()
        return ProjectSnapshot(
            settings=self.project_repo.load_settings(),
            clips=tuple(self.project_repo.list_clips()),
            transitions=tuple(self.project_repo.list_transitions()),
            assets_by_id={asset.id: asset for asset in assets},
            stages=tuple(self.project_repo.list_pipeline_stages()),
            persons=tuple(self.project_repo.list_persons()),
            keyframes=tuple(self.project_repo.list_keyframes()),
            detected_faces=tuple(self.project_repo.list_detected_faces()),
        )

    def _reconcile_editor_project_fps(self) -> None:
        """Keep ``ProjectSettings.frames_per_second`` aligned with timeline video clips.

        If the project's stored FPS does not match any video clip on the Editor
        timeline (for example a legacy ``30 fps`` default on a ``60 + 50 fps``
        sequence, or after deleting the last clip at the previous project FPS),
        adopt the highest video clip FPS on the timeline.
        """
        if self.project_repo is None or self._snapshot is None:
            return
        video_fps_values = [
            float(asset.frames_per_second)
            for clip in self._snapshot.clips
            if (asset := self._snapshot.assets_by_id.get(clip.asset_id)) is not None
            and asset.kind == "video"
            and 1.0 <= asset.frames_per_second <= 240.0
        ]
        if not video_fps_values:
            return
        current_fps = float(self._snapshot.settings.frames_per_second)
        if not any(abs(fps - current_fps) <= 0.05 for fps in video_fps_values):
            target_fps = max(video_fps_values)
            updated_settings = self._snapshot.settings.model_copy(
                update={"frames_per_second": target_fps}
            )
            self.project_repo.save_settings(updated_settings)
            self._snapshot = self._build_snapshot()

    def _reconcile_editor_crossfades(self) -> None:
        """Upgrade legacy flush crossfades to true clip overlaps and sync durations."""
        if self.project_repo is None or self._snapshot is None:
            return
        if not any(t.kind == "crossfade" for t in self._snapshot.transitions):
            return
        updated_clips, updated_transitions = reconcile_crossfade_overlaps(
            self._snapshot.clips, self._snapshot.transitions
        )
        old_clips_by_id = {c.id: c for c in self._snapshot.clips}
        old_trans_by_id = {t.id: t for t in self._snapshot.transitions}
        new_trans_ids = {t.id for t in updated_transitions}
        changed = False
        for clip in updated_clips:
            prev = old_clips_by_id.get(clip.id)
            if prev is None or prev.timeline_start_frame != clip.timeline_start_frame:
                self.project_repo.upsert_clip(clip)
                changed = True
        for trans in updated_transitions:
            prev_t = old_trans_by_id.get(trans.id)
            if prev_t is None or prev_t.duration_frames != trans.duration_frames:
                self.project_repo.upsert_transition(trans)
                changed = True
        for old_t in self._snapshot.transitions:
            if old_t.id not in new_trans_ids:
                self.project_repo.delete_transition(old_t.id)
                changed = True
        if changed:
            self._snapshot = self._build_snapshot()

    def open_project(self, project_path: Path) -> None:
        """Open or create a ``.viso`` project and refresh every panel."""
        self.flush_pending_pipeline_save()
        self.project_repo = ProjectRepository(project_path)
        self._preview_session.clear()
        self._last_raw_frame = None
        self._refit_next_frame = True
        self._snapshot = self._build_snapshot()
        self._reconcile_editor_project_fps()
        self._reconcile_editor_crossfades()
        self.playback.bind_project(self.project_repo, self._snapshot)
        if not self._export_in_progress:
            active_module_ids = {s.module_id for s in self._snapshot.stages if s.enabled}
            self._unload_unused_async(active_module_ids)
        self._app_repo.record_recent_project(project_path, self._snapshot.settings.name)
        self._sync_preview_state()
        self._push_snapshot_to_panels()
        self._timeline_panel.reset_zoom_to_fit()
        self._refresh_jobs_panel()
        if self._snapshot.clips:
            self.playback.request_timeline_frame(0)
        else:
            self._viewport.clear_frame(
                "Open an image/video or click a media item to preview"
            )
        self.project_opened.emit(
            self._snapshot.settings.name, self._snapshot.settings.ui_layout_b64
        )
        self.status_message.emit(f"Opened {project_path.name}")

    def refresh_panels(
        self,
        selected_person_id: str | None = None,
        *,
        media: bool = True,
        persons: bool = True,
        pipeline: bool = True,
        timeline: bool = True,
    ) -> None:
        """Rebuild the in-memory snapshot after a DB mutation and update affected views."""
        if self.project_repo is None:
            return
        self.flush_pending_pipeline_save()
        self._snapshot = self._build_snapshot()
        self.playback.update_editor_snapshot(self._snapshot)

        # Keep Preview session synchronized if its asset was deleted or updated.
        if self._preview_session.asset is not None:
            refreshed = self._snapshot.assets_by_id.get(self._preview_session.asset.id)
            if refreshed is None:
                self._preview_session.clear()
                self._sync_preview_state()
                if self.playback.active_target == "preview":
                    self.playback.set_active_target(
                        "editor", request_frame=True, force_emit=True
                    )
            elif media or persons or pipeline:
                self._preview_session.asset = refreshed
                preview_snap = self._preview_session.build_snapshot(self._snapshot)
                self.playback.update_preview_snapshot(preview_snap)
                if media:
                    self._sync_preview_state()

        self._push_snapshot_to_panels(
            selected_person_id=selected_person_id,
            media=media,
            persons=persons,
            pipeline=pipeline,
            timeline=timeline,
        )

    def _push_snapshot_to_panels(
        self,
        selected_person_id: str | None = None,
        *,
        media: bool = True,
        persons: bool = True,
        pipeline: bool = True,
        timeline: bool = True,
    ) -> None:
        """Render the cached snapshot onto affected panels (thumbnails stay lazy)."""
        if self._snapshot is None:
            return
        assets_list = list(self._snapshot.assets_by_id.values())
        if media:
            self._media_panel.set_assets(assets_list)
        if persons:
            self._persons_panel.set_persons(
                self._snapshot.persons, self._snapshot.detected_faces
            )
        if pipeline:
            self._pipeline_panel.set_data(
                stages=self._snapshot.stages,
                persons=self._snapshot.persons,
                selected_person_id=selected_person_id,
            )
        if timeline:
            self._timeline_panel.set_timeline_data(
                clips=self._snapshot.clips,
                assets=assets_list,
                frames_per_second=self._snapshot.settings.frames_per_second,
                transitions=self._snapshot.transitions,
            )

    @property
    def is_export_in_progress(self) -> bool:
        """Return ``True`` while a direct export is actively reading the workspace."""
        return self._export_in_progress

    def refresh_jobs_panel(self) -> None:
        """Reload the SQLite Jobs list from ``settings/app_data.db``."""
        self._refresh_jobs_panel()

    def reload_from_active_db(self) -> ProjectSettings | None:
        """Reload in-memory snapshot and UI panels after external SQLite edits."""
        if self.project_repo is None:
            return None
        self._pipeline_save_timer.stop()
        self._pending_pipeline_stages = None
        self._snapshot = self._build_snapshot()
        self._reconcile_editor_project_fps()
        self._reconcile_editor_crossfades()
        self.refresh_panels()
        self._refresh_editor_frame_if_idle()
        return self._snapshot.settings if self._snapshot is not None else None

    def flush_pending_pipeline_save(self) -> None:
        """Immediately persist any debounced pipeline stage edits into SQLite."""
        self._pipeline_save_timer.stop()
        pending = self._pending_pipeline_stages
        self._pending_pipeline_stages = None
        if pending is not None and self.project_repo is not None:
            self.project_repo.sync_pipeline_stages(pending)

    def _schedule_pipeline_save(self, stages: Sequence[PipelineStageConfig]) -> None:
        self._pending_pipeline_stages = [stage.model_copy(deep=True) for stage in stages]
        self._pipeline_save_timer.start()

    def _unload_unused_async(self, active_module_ids: set[str]) -> None:
        """Unload unused models off the Qt main thread so inference locks never stall UI."""
        if not self._executor.has_unused_modules(active_module_ids):
            return
        ids_copy = set(active_module_ids)
        threading.Thread(
            target=self._executor.unload_unused,
            args=(ids_copy,),
            name="VisoMasterUnloadUnused",
            daemon=True,
        ).start()

    def reprocess_current_frame(self) -> None:
        """Re-run the active pipeline on the currently displayed frame when paused."""
        if self._last_raw_frame is not None and not self.playback.clock.is_playing:
            self._on_direct_frame_requested(
                self._last_raw_frame, self._last_frame_index
            )

    def shutdown(self) -> None:
        self.flush_pending_pipeline_save()
        self._scan_cancel_event.set()
        self._media_panel.shutdown_scanner()
        self.playback.shutdown()
        self._preview_worker.shutdown()

    # --- Media Bin (Decoupled & Strictly Deduplicated) ------------------------

    def _on_assets_batch_imported(self, assets: Sequence[MediaAsset]) -> None:
        """Import only non-duplicate assets into the Media Bin (never adds clips)."""
        if self.project_repo is None or self._snapshot is None:
            return
        existing_paths = {
            normalize_media_path(a.file_path)
            for a in self._snapshot.assets_by_id.values()
        }
        added_assets: list[MediaAsset] = []
        for asset in assets:
            norm_key = normalize_media_path(asset.file_path)
            if norm_key in existing_paths:
                continue
            existing_paths.add(norm_key)
            self.project_repo.upsert_media_asset(asset)
            added_assets.append(asset)

        if added_assets:
            self.refresh_panels(
                media=True, persons=False, pipeline=False, timeline=False
            )

    def _on_asset_deleted(self, asset_id: str) -> None:
        if self.project_repo is not None:
            self.project_repo.delete_media_asset(asset_id)
            self.refresh_panels()

    def _on_folder_assets_deleted(self, asset_ids: Sequence[str]) -> None:
        if self.project_repo is None:
            return
        for asset_id in asset_ids:
            self.project_repo.delete_media_asset(asset_id)
        self.refresh_panels()

    def _on_clear_all_media(self) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        for asset_id in list(self._snapshot.assets_by_id.keys()):
            self.project_repo.delete_media_asset(asset_id)
        self.refresh_panels()

    # --- Dual-Timeline Preview Session & Target Switching ---------------------

    def _update_viewport_badge(self, target: TimelineTarget) -> None:
        if target == "preview":
            if self._preview_session.asset is not None:
                name = Path(self._preview_session.asset.file_path).name
                self._viewport.set_source_badge(f"PREVIEW · {name}", is_preview=True)
            else:
                self._viewport.set_source_badge("PREVIEW", is_preview=True)
        else:
            self._viewport.set_source_badge("EDITOR", is_preview=False)

    def _sync_preview_state(self, *, reset_zoom: bool = False) -> None:
        if self._snapshot is None:
            return
        preview_snap = self._preview_session.build_snapshot(self._snapshot)
        self.playback.update_preview_snapshot(preview_snap)
        preview_fps = self._preview_session.native_fps(
            self._snapshot.settings.frames_per_second
        )
        self._timeline_panel.set_preview_data(
            asset=self._preview_session.asset,
            clips=self._preview_session.clips,
            frames_per_second=preview_fps,
            reset_zoom=reset_zoom,
        )
        if self.playback.active_target == "preview":
            self._update_viewport_badge("preview")

    def _on_active_target_requested(self, target_str: str) -> None:
        target: TimelineTarget = "preview" if target_str == "preview" else "editor"
        self.playback.set_active_target(target, request_frame=True)

    def _on_playback_target_changed(self, target_str: str) -> None:
        target: TimelineTarget = "preview" if target_str == "preview" else "editor"
        self._timeline_panel.set_active_target(target)
        self._update_viewport_badge(target)
        self._refit_next_frame = True
        if target == "editor" and (self._snapshot is None or not self._snapshot.clips):
            self._last_raw_frame = None
            self._viewport.clear_frame(
                "Editor timeline is empty — drag clips from Media or Preview"
            )
        elif target == "preview" and not self._preview_session.clips:
            self._last_raw_frame = None
            self._viewport.clear_frame(
                "Preview timeline is empty — click any video or image in Media"
            )

    def _on_preview_asset_selected(self, asset: MediaAsset) -> None:
        if self._snapshot is None:
            return
        is_new_asset = self._preview_session.load_asset(asset)
        self._timeline_panel.set_preview_expanded(True)
        self._sync_preview_state(reset_zoom=is_new_asset)
        if is_new_asset:
            self.playback.reset_target_playhead("preview", 0)
            self._refit_next_frame = True
        self.playback.set_active_target("preview", request_frame=True, force_emit=True)
        fps = self._preview_session.native_fps(
            self._snapshot.settings.frames_per_second
        )
        self.status_message.emit(
            f"Previewing '{Path(asset.file_path).name}' "
            f"({asset.width}x{asset.height} @ {fps:.2f} fps)"
        )

    def _on_preview_asset_dropped(self, asset_id: str) -> None:
        if self._snapshot is None:
            return
        asset = self._snapshot.assets_by_id.get(asset_id)
        if asset is not None:
            self._on_preview_asset_selected(asset)

    def _refresh_active_preview_viewport(self) -> None:
        if self.playback.active_target != "preview":
            return
        if self._preview_session.clips:
            if not self.playback.clock.is_playing:
                self.playback.request_timeline_frame(
                    self.playback.playhead_for("preview")
                )
        else:
            self._last_raw_frame = None
            self._viewport.clear_frame(
                "Preview timeline is empty — click any video or image in Media"
            )

    def _on_preview_clip_split(self, clip_id: str, split_frame: int) -> None:
        if not self._preview_session.split_clip(clip_id, split_frame):
            fallback = resolve_clip_at_frame(self._preview_session.clips, split_frame)
            if fallback is None or not self._preview_session.split_clip(
                fallback.id, split_frame
            ):
                self.status_message.emit("Move playhead inside a clip to split")
                return
        self._sync_preview_state()
        self._refresh_active_preview_viewport()

    def _on_preview_clip_edge_trimmed(
        self, clip_id: str, edge: str, target_frame: int
    ) -> None:
        trim_edge: Literal["left", "right"] = "left" if edge == "left" else "right"
        if self._preview_session.trim_clip(clip_id, trim_edge, target_frame):
            self._sync_preview_state()
            self._refresh_active_preview_viewport()

    def _on_preview_clip_deleted(self, clip_id: str) -> None:
        if self.playback.active_target == "preview" and self.playback.clock.is_playing:
            self.playback.stop_playback()
        if self._preview_session.delete_clip(clip_id):
            self._sync_preview_state()
            self._refresh_active_preview_viewport()

    def _on_preview_clip_mute_toggled(self, clip_id: str) -> None:
        if self._preview_session.toggle_clip_mute(clip_id):
            self._sync_preview_state()

    def _on_preview_reset(self) -> None:
        if self.playback.active_target == "preview" and self.playback.clock.is_playing:
            self.playback.stop_playback()
        if self._preview_session.reset_to_full_asset():
            self.playback.reset_target_playhead("preview", 0)
            self._sync_preview_state(reset_zoom=True)
            self._refresh_active_preview_viewport()
            self.status_message.emit("Reset Preview to full uncut media")

    def _on_preview_clear(self) -> None:
        if self.playback.active_target == "preview" and self.playback.clock.is_playing:
            self.playback.stop_playback()
        self._preview_session.clear()
        self.playback.reset_target_playhead("preview", 0)
        self._sync_preview_state()
        self._refresh_active_preview_viewport()

    def _on_preview_send_to_editor(self, clip_id: str, placement: str) -> None:
        if self._snapshot is None:
            return
        clip = self._preview_session.get_clip(clip_id)
        if clip is None:
            return
        asset = self._snapshot.assets_by_id.get(clip.asset_id)
        if asset is None:
            return
        if placement == "playhead":
            desired_frame = self.playback.playhead_for("editor")
        else:
            desired_frame = max(
                (
                    c.timeline_start_frame + c.duration_frames
                    for c in self._snapshot.clips
                ),
                default=0,
            )
        self._insert_segment_into_editor(
            asset=asset,
            source_in_frame=clip.source_in_frame,
            duration_frames=clip.duration_frames,
            desired_frame=desired_frame,
            volume=clip.volume,
            muted=clip.muted,
            activate_editor=False,
        )

    # --- Explicit Non-Overlapping Timeline Clip Creation & Editing ------------

    def _persist_clips_and_prune_transitions(
        self, updated_clips: Sequence[TimelineClip]
    ) -> None:
        """Persist relocated clips, sync crossfade durations, and prune broken transitions."""
        if self.project_repo is None or self._snapshot is None:
            return
        for clip in updated_clips:
            self.project_repo.upsert_clip(clip)
        valid_transitions = prune_invalid_transitions(
            updated_clips, self._snapshot.transitions
        )
        valid_ids = {t.id for t in valid_transitions}
        for existing_t in self._snapshot.transitions:
            if existing_t.id not in valid_ids:
                self.project_repo.delete_transition(existing_t.id)
        clips_by_id = {c.id: c for c in updated_clips}
        for trans in valid_transitions:
            if (
                trans.kind == "crossfade"
                and trans.outgoing_clip_id is not None
                and trans.incoming_clip_id is not None
            ):
                out_c = clips_by_id.get(trans.outgoing_clip_id)
                in_c = clips_by_id.get(trans.incoming_clip_id)
                if out_c is not None and in_c is not None:
                    actual_ov = (
                        out_c.timeline_start_frame + out_c.duration_frames
                    ) - in_c.timeline_start_frame
                    if actual_ov >= 2 and actual_ov != trans.duration_frames:
                        self.project_repo.upsert_transition(
                            trans.model_copy(update={"duration_frames": actual_ov})
                        )
        self.refresh_panels(
            media=False, persons=False, pipeline=False, timeline=True
        )

    def _insert_segment_into_editor(
        self,
        asset: MediaAsset,
        source_in_frame: int,
        duration_frames: int,
        desired_frame: int,
        *,
        volume: float = 1.0,
        muted: bool = False,
        activate_editor: bool = False,
    ) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        tracks = self.project_repo.list_tracks()
        if not tracks:
            return

        # When inserting the first video clip onto an Editor timeline with no prior
        # video clips (even if still images exist), adopt its native FPS and canvas size.
        has_existing_video = any(
            (existing_asset := self._snapshot.assets_by_id.get(c.asset_id)) is not None
            and existing_asset.kind == "video"
            for c in self._snapshot.clips
        )
        if not has_existing_video and asset.kind == "video":
            updates: dict[str, object] = {}
            if 1.0 <= asset.frames_per_second <= 240.0:
                updates["frames_per_second"] = float(asset.frames_per_second)
            if asset.width > 0 and asset.height > 0:
                updates["canvas_width"] = int(asset.width)
                updates["canvas_height"] = int(asset.height)
            if updates:
                updated_settings = self._snapshot.settings.model_copy(update=updates)
                self.project_repo.save_settings(updated_settings)

        clamped_preview = build_clip_from_segment(
            track_id=tracks[0].id,
            asset=asset,
            timeline_start_frame=0,
            source_in_frame=source_in_frame,
            duration_frames=duration_frames,
            volume=volume,
            muted=muted,
        )
        safe_start = find_non_overlapping_insert_frame(
            self._snapshot.clips,
            tracks[0].id,
            desired_frame,
            clamped_preview.duration_frames,
        )
        final_clip = clamped_preview.model_copy(
            update={"timeline_start_frame": safe_start}
        )
        self.project_repo.upsert_clip(final_clip)
        self.refresh_panels(
            media=False, persons=False, pipeline=False, timeline=True
        )
        if activate_editor:
            self.playback.set_active_target("editor", request_frame=False)
            self.playback.seek_to_frame(safe_start, target="editor")
        else:
            self.status_message.emit(
                f"Added segment [{final_clip.source_in_frame}-"
                f"{final_clip.source_out_frame}] ({final_clip.duration_frames}f) "
                f"of '{Path(asset.file_path).name}' to Editor"
            )

    def _insert_asset_clip(self, asset: MediaAsset, desired_frame: int) -> None:
        duration_frames = max(1, asset.frame_count)
        if asset.kind == "image" and self._snapshot is not None:
            base_fps = max(1.0, float(asset.frames_per_second or 30.0))
            seq_fps = max(1.0, float(self._snapshot.settings.frames_per_second))
            duration_frames = max(1, int(round((duration_frames / base_fps) * seq_fps)))
        self._insert_segment_into_editor(
            asset=asset,
            source_in_frame=0,
            duration_frames=duration_frames,
            desired_frame=desired_frame,
            activate_editor=True,
        )

    def _on_add_asset_to_timeline(self, asset: MediaAsset, placement: str) -> None:
        if self._snapshot is None:
            return
        if placement == "playhead":
            target_frame = self.playback.playhead_for("editor")
        else:
            target_frame = max(
                (
                    c.timeline_start_frame + c.duration_frames
                    for c in self._snapshot.clips
                ),
                default=0,
            )
        self._insert_asset_clip(asset, target_frame)
        self.status_message.emit(f"Added '{Path(asset.file_path).name}' to Editor")

    def _on_asset_dropped_at_frame(self, asset_id: str, drop_frame: int) -> None:
        if self._snapshot is None:
            return
        asset = self._snapshot.assets_by_id.get(asset_id)
        if asset is not None:
            self._insert_asset_clip(asset, drop_frame)

    def _on_clip_segment_dropped_at_frame(
        self, payload: dict[str, object], drop_frame: int
    ) -> None:
        if self._snapshot is None:
            return
        asset_id = str(payload.get("asset_id") or "")
        asset = self._snapshot.assets_by_id.get(asset_id)
        if asset is None:
            return
        raw_in = payload.get("source_in_frame", 0)
        raw_dur = payload.get("duration_frames", asset.frame_count)
        raw_vol = payload.get("volume", 1.0)
        source_in = int(raw_in) if isinstance(raw_in, (int, float, str)) else 0
        duration = (
            int(raw_dur)
            if isinstance(raw_dur, (int, float, str))
            else asset.frame_count
        )
        volume = float(raw_vol) if isinstance(raw_vol, (int, float, str)) else 1.0
        muted = bool(payload.get("muted", False))
        self._insert_segment_into_editor(
            asset=asset,
            source_in_frame=source_in,
            duration_frames=duration,
            desired_frame=drop_frame,
            volume=volume,
            muted=muted,
            activate_editor=False,
        )

    def _on_clip_edge_trimmed(self, clip_id: str, edge: str, target_frame: int) -> None:
        if self._snapshot is None:
            return
        clip = next((c for c in self._snapshot.clips if c.id == clip_id), None)
        if clip is None:
            return
        asset = self._snapshot.assets_by_id.get(clip.asset_id)
        trim_edge: Literal["left", "right"] = "left" if edge == "left" else "right"
        trimmed = trim_clip_edge(
            self._snapshot.clips,
            clip_id,
            trim_edge,
            target_frame,
            asset,
            transitions=self._snapshot.transitions,
        )
        self._persist_clips_and_prune_transitions(trimmed)

    def _on_clip_updated(self, clip: TimelineClip) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        adjusted = set_clip_duration(
            clip, clip.duration_frames, self._snapshot.assets_by_id.get(clip.asset_id)
        )
        # Re-pack any right-hand clips if extending duration causes an unintended overlap.
        replaced = [
            adjusted if c.id == adjusted.id else c for c in self._snapshot.clips
        ]
        packed = (
            pack_track_clips(replaced, self._snapshot.transitions)
            if has_unintended_overlap(replaced, self._snapshot.transitions)
            else replaced
        )
        self._persist_clips_and_prune_transitions(packed)

    def _on_clips_layout_changed(self, updated_clips: Sequence[TimelineClip]) -> None:
        self._persist_clips_and_prune_transitions(updated_clips)

    def _on_pack_clips(self) -> None:
        if self._snapshot is None:
            return
        self._persist_clips_and_prune_transitions(
            pack_track_clips(self._snapshot.clips, self._snapshot.transitions)
        )
        self.status_message.emit("Docked all clips flush with zero gaps")

    def _on_clip_split(self, clip_id: str, split_frame: int) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        target = next((c for c in self._snapshot.clips if c.id == clip_id), None)
        parts = split_clip_at_frame(target, split_frame) if target is not None else None
        if parts is None:
            fallback = resolve_clip_at_frame(self._snapshot.clips, split_frame)
            parts = (
                split_clip_at_frame(fallback, split_frame)
                if fallback is not None
                else None
            )
        if parts is not None:
            self.project_repo.upsert_clip(parts[0])
            self.project_repo.upsert_clip(parts[1])
            self.refresh_panels(
                media=False, persons=False, pipeline=False, timeline=True
            )
        else:
            self.status_message.emit("Move playhead inside a clip to split")

    def _on_clip_copy(self, clip_id: str) -> None:
        if self._snapshot is None:
            return
        for clip in self._snapshot.clips:
            if clip.id == clip_id:
                self._clipboard_clip = clip.model_copy(deep=True)
                self.status_message.emit("Copied clip to clipboard")
                break

    def _on_clip_duplicate(self, clip_id: str) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        for clip in self._snapshot.clips:
            if clip.id == clip_id:
                safe_start = find_non_overlapping_insert_frame(
                    self._snapshot.clips,
                    clip.track_id,
                    clip.timeline_start_frame + clip.duration_frames,
                    clip.duration_frames,
                )
                self.project_repo.upsert_clip(duplicate_clip_at_frame(clip, safe_start))
                self.refresh_panels(
                    media=False, persons=False, pipeline=False, timeline=True
                )
                break

    def _on_clip_paste(self, target_frame: int) -> None:
        if (
            self.project_repo is None
            or self._clipboard_clip is None
            or self._snapshot is None
        ):
            return
        safe_start = find_non_overlapping_insert_frame(
            self._snapshot.clips,
            self._clipboard_clip.track_id,
            target_frame,
            self._clipboard_clip.duration_frames,
        )
        self.project_repo.upsert_clip(
            duplicate_clip_at_frame(self._clipboard_clip, safe_start)
        )
        self.refresh_panels(
            media=False, persons=False, pipeline=False, timeline=True
        )

    def _on_clip_mute_toggled(self, clip_id: str) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        for clip in self._snapshot.clips:
            if clip.id == clip_id:
                self.project_repo.upsert_clip(
                    clip.model_copy(update={"muted": not clip.muted})
                )
                self.refresh_panels(
                    media=False, persons=False, pipeline=False, timeline=True
                )
                break

    def _on_clip_reveal(self, clip_id: str) -> None:
        if self._snapshot is None:
            return
        for clip in self._snapshot.clips:
            if clip.id == clip_id:
                asset = self._snapshot.assets_by_id.get(clip.asset_id)
                if asset is not None:
                    reveal_in_file_explorer(Path(asset.file_path))
                break

    def _on_clip_deleted(self, clip_id: str) -> None:
        if self.project_repo is not None:
            self.project_repo.delete_clip(clip_id)
            self._snapshot = self._build_snapshot()
            self._reconcile_editor_project_fps()
            self.refresh_panels(
                media=False, persons=False, pipeline=False, timeline=True
            )

    def _refresh_editor_frame_if_idle(self) -> None:
        if (
            self.playback.active_target == "editor"
            and not self.playback.clock.is_playing
            and self._snapshot is not None
            and self._snapshot.clips
        ):
            self.playback.request_timeline_frame(self.playback.playhead_for("editor"))

    def _on_transition_requested(
        self, clip_id: str, kind: str, duration_frames: int
    ) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        selected = next((c for c in self._snapshot.clips if c.id == clip_id), None)
        if selected is None:
            return
        _, next_clip = find_adjacent_clips(self._snapshot.clips, selected)
        trans_kind: TransitionKind = kind  # type: ignore[assignment]
        if trans_kind == "fade_in":
            transition = build_transition(
                selected.track_id,
                "fade_in",
                duration_frames,
                incoming_clip_id=selected.id,
            )
            self.project_repo.upsert_transition(transition)
            self.refresh_panels(
                media=False, persons=False, pipeline=False, timeline=True
            )
            self._refresh_editor_frame_if_idle()
            return
        if trans_kind == "fade_out":
            transition = build_transition(
                selected.track_id,
                "fade_out",
                duration_frames,
                outgoing_clip_id=selected.id,
            )
            self.project_repo.upsert_transition(transition)
            self.refresh_panels(
                media=False, persons=False, pipeline=False, timeline=True
            )
            self._refresh_editor_frame_if_idle()
            return

        if trans_kind == "crossfade":
            if next_clip is None:
                self.status_message.emit(
                    "Select a clip followed by another clip to add a Crossfade"
                )
                return
            seam_existing = [
                t
                for t in self._snapshot.transitions
                if t.outgoing_clip_id == selected.id
                and t.incoming_clip_id == next_clip.id
            ]
            remaining_transitions = [
                t for t in self._snapshot.transitions if t not in seam_existing
            ]
            transition = build_transition(
                selected.track_id,
                "crossfade",
                duration_frames,
                outgoing_clip_id=selected.id,
                incoming_clip_id=next_clip.id,
            )
            applied = apply_crossfade_overlap(
                self._snapshot.clips, remaining_transitions, transition
            )
            if applied is None:
                self.status_message.emit(
                    "Adjacent clips are too short for an overlapping Crossfade"
                )
                return
            updated_clips, clamped_trans = applied
            for old_t in seam_existing:
                self.project_repo.delete_transition(old_t.id)
            for clip in updated_clips:
                self.project_repo.upsert_clip(clip)
            self.project_repo.upsert_transition(clamped_trans)
            self.refresh_panels(
                media=False, persons=False, pipeline=False, timeline=True
            )
            self._refresh_editor_frame_if_idle()
            return

        # fade_to_black: if replacing an active crossfade on the same seam, un-overlap first.
        working_clips = list(self._snapshot.clips)
        if next_clip is not None:
            existing_cf = find_crossfade_between(
                self._snapshot.transitions, selected.id, next_clip.id
            )
            if existing_cf is not None:
                working_clips = remove_crossfade_overlap(working_clips, existing_cf)
                for clip in working_clips:
                    self.project_repo.upsert_clip(clip)
                self.project_repo.delete_transition(existing_cf.id)

        transition = build_transition(
            selected.track_id,
            trans_kind,
            duration_frames,
            outgoing_clip_id=selected.id,
            incoming_clip_id=next_clip.id if next_clip else None,
        )
        self.project_repo.upsert_transition(transition)
        self.refresh_panels(
            media=False, persons=False, pipeline=False, timeline=True
        )
        self._refresh_editor_frame_if_idle()

    def _on_transition_updated(self, transition: TimelineTransition) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        existing = next(
            (t for t in self._snapshot.transitions if t.id == transition.id), None
        )
        if transition.kind == "crossfade":
            applied = apply_crossfade_overlap(
                self._snapshot.clips, self._snapshot.transitions, transition
            )
            if applied is None:
                self.status_message.emit(
                    "Cannot apply or resize Crossfade beyond available clip length"
                )
                return
            updated_clips, clamped_trans = applied
            for clip in updated_clips:
                self.project_repo.upsert_clip(clip)
            self.project_repo.upsert_transition(clamped_trans)
            self.refresh_panels(
                media=False, persons=False, pipeline=False, timeline=True
            )
            self._refresh_editor_frame_if_idle()
            return

        if existing is not None and existing.kind == "crossfade":
            restored_clips = remove_crossfade_overlap(self._snapshot.clips, existing)
            for clip in restored_clips:
                self.project_repo.upsert_clip(clip)
        self.project_repo.upsert_transition(transition)
        self.refresh_panels(
            media=False, persons=False, pipeline=False, timeline=True
        )
        self._refresh_editor_frame_if_idle()

    def _on_transition_deleted(self, transition_id: str) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        existing = next(
            (t for t in self._snapshot.transitions if t.id == transition_id), None
        )
        if existing is not None and existing.kind == "crossfade":
            restored_clips = remove_crossfade_overlap(self._snapshot.clips, existing)
            for clip in restored_clips:
                self.project_repo.upsert_clip(clip)
        self.project_repo.delete_transition(transition_id)
        self.refresh_panels(
            media=False, persons=False, pipeline=False, timeline=True
        )
        self._refresh_editor_frame_if_idle()

    def _on_clear_transitions(self, clip_id: str) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        working_clips = list(self._snapshot.clips)
        clips_changed = False
        for transition in self._snapshot.transitions:
            if (
                transition.outgoing_clip_id == clip_id
                or transition.incoming_clip_id == clip_id
            ):
                if transition.kind == "crossfade":
                    working_clips = remove_crossfade_overlap(working_clips, transition)
                    clips_changed = True
                self.project_repo.delete_transition(transition.id)
        if clips_changed:
            for clip in working_clips:
                self.project_repo.upsert_clip(clip)
        self.refresh_panels(
            media=False, persons=False, pipeline=False, timeline=True
        )
        self._refresh_editor_frame_if_idle()

    # --- Persons, Pipeline, Thumbnails, Export & Off-Thread Previews ----------

    def _on_person_upserted(self, person: PersonRecord) -> None:
        if self.project_repo is not None:
            self.project_repo.upsert_person(person)
            self.refresh_panels(
                selected_person_id=person.id,
                media=False,
                persons=True,
                pipeline=True,
                timeline=False,
            )
            if self._last_raw_frame is not None and not self.playback.clock.is_playing:
                self._on_direct_frame_requested(
                    self._last_raw_frame, self._last_frame_index
                )

    def _on_person_deleted(self, person_id: str) -> None:
        if self.project_repo is not None:
            self.project_repo.delete_person(person_id)
            self.refresh_panels()

    def _on_person_selected(self, person_id: str) -> None:
        if self._snapshot is not None:
            self._pipeline_panel.set_data(
                stages=self._snapshot.stages,
                persons=self._snapshot.persons,
                selected_person_id=person_id,
            )

    def _on_source_face_selected(self, person_id: str, image_path: str) -> None:
        """Extract ArcFace source embedding and face crop off the Qt main thread."""
        self.status_message.emit(
            f"Extracting source face identity from '{Path(image_path).name}'..."
        )

        def _worker() -> None:
            try:
                embedding, thumb_jpeg, _bbox = (
                    self._enrollment_service.extract_source_identity(Path(image_path))
                )
                self._worker_bridge.source_enrolled.emit(
                    person_id, image_path, embedding, thumb_jpeg
                )
            except Exception as exc:
                self._worker_bridge.enrollment_error.emit(str(exc))

        threading.Thread(
            target=_worker, name="VisoMasterSourceEnroll", daemon=True
        ).start()

    def _on_source_enrolled(
        self,
        person_id: str,
        image_path: str,
        embedding: np.ndarray,
        thumb_jpeg: bytes,
    ) -> None:
        """Persist source embedding, auto-seed swap pipeline if empty, and re-render."""
        if self.project_repo is None or self._snapshot is None:
            return
        person = next((p for p in self._snapshot.persons if p.id == person_id), None)
        if person is None:
            return

        updated_identity = dict(person.source_identity)
        updated_identity["reference_image_path"] = image_path
        updated_identity["thumbnail_b64"] = base64.b64encode(thumb_jpeg).decode("ascii")
        updated_identity["embedding_b64"] = encode_embedding_b64(embedding)
        updated_identity["embedding_model_id"] = "inswapper-arcface"
        has_targets = any(
            df.person_id == person_id for df in self._snapshot.detected_faces
        )
        if "match_any_face" not in updated_identity:
            updated_identity["match_any_face"] = not has_targets

        self.project_repo.upsert_person(
            person.model_copy(update={"source_identity": updated_identity})
        )

        # Ensure global_pre provides faces, landmarks_5, and embeddings for swapping.
        existing_global_pre = sorted(
            (s for s in self._snapshot.stages if s.scope == "global_pre"),
            key=lambda s: s.position,
        )
        global_caps = capabilities_after_stages(
            existing_global_pre, self._executor.registry, {"frame"}
        )
        updated_global_pre = list(existing_global_pre)
        global_changed = False

        if not existing_global_pre:
            default_global = build_default_pipeline(self._executor.registry)
            if default_global:
                updated_global_pre = default_global
                global_changed = True
        else:
            if "faces" not in global_caps or "landmarks_5" not in global_caps:
                det_cls = self._executor.registry.get_module_class("retinaface")
                if det_cls is not None and not any(
                    s.module_id == "retinaface" for s in updated_global_pre
                ):
                    updated_global_pre.insert(
                        0,
                        PipelineStageConfig(
                            scope="global_pre",
                            module_id="retinaface",
                            position=0,
                            params=det_cls.get_default_params(),
                        ),
                    )
                    global_changed = True
            if "embeddings" not in global_caps:
                rec_cls = self._executor.registry.get_module_class("inswapper-arcface")
                if rec_cls is not None and not any(
                    s.module_id == "inswapper-arcface" for s in updated_global_pre
                ):
                    updated_global_pre.append(
                        PipelineStageConfig(
                            scope="global_pre",
                            module_id="inswapper-arcface",
                            position=len(updated_global_pre),
                            params=rec_cls.get_default_params(),
                        ),
                    )
                    global_changed = True

        if global_changed:
            for pos, stage in enumerate(updated_global_pre):
                stage.position = pos
            self.project_repo.replace_pipeline_stages(
                "global_pre", None, updated_global_pre
            )

        has_person_stages = any(
            s.scope == "person" and s.person_id == person_id
            for s in self._snapshot.stages
        )
        if not has_person_stages:
            default_person = build_default_person_pipeline(
                self._executor.registry, person_id
            )
            if default_person:
                self.project_repo.replace_pipeline_stages(
                    "person", person_id, default_person
                )

        self.refresh_panels(selected_person_id=person_id)
        self.status_message.emit(
            f"Source identity enrolled for '{person.name}' ({Path(image_path).name})"
        )
        if self._last_raw_frame is not None and not self.playback.clock.is_playing:
            self._on_direct_frame_requested(
                self._last_raw_frame, self._last_frame_index
            )

    def _on_capture_frame_face_requested(self, person_id: str) -> None:
        """Capture the primary face from the current frame as a target identity sample."""
        if self._last_raw_frame is None or self._snapshot is None:
            self.status_message.emit(
                "No frame displayed yet — open a video or image first."
            )
            return
        frame_copy = self._last_raw_frame.copy()
        frame_idx = int(self._last_frame_index)
        active_clip = resolve_clip_at_frame(self._snapshot.clips, frame_idx)
        clip_id = active_clip.id if active_clip is not None else "__preview__"
        self.status_message.emit("Capturing target face from current frame...")

        def _worker() -> None:
            try:
                records = self._enrollment_service.capture_faces_from_frame(
                    frame_copy, clip_id=clip_id, frame_index=frame_idx
                )
                if not records:
                    self._worker_bridge.enrollment_error.emit(
                        "No face detected in the current frame."
                    )
                    return
                self._worker_bridge.frame_face_captured.emit(person_id, records[0])
            except Exception as exc:
                self._worker_bridge.enrollment_error.emit(str(exc))

        threading.Thread(
            target=_worker, name="VisoMasterCaptureFace", daemon=True
        ).start()

    def _on_frame_face_captured(
        self, person_id: str, face_record: DetectedFaceRecord
    ) -> None:
        """Link a captured target face to ``person_id`` and switch to identity matching."""
        if self.project_repo is None or self._snapshot is None:
            return
        linked_record = face_record.model_copy(update={"person_id": person_id})
        self.project_repo.upsert_detected_face(linked_record)

        person = next((p for p in self._snapshot.persons if p.id == person_id), None)
        if person is not None:
            updated_identity = dict(person.source_identity)
            updated_identity["match_any_face"] = False
            self.project_repo.upsert_person(
                person.model_copy(update={"source_identity": updated_identity})
            )
            self.status_message.emit(
                f"Locked '{person.name}' onto captured face from frame {face_record.frame_index}"
            )

        self.refresh_panels(
            selected_person_id=person_id,
            media=False,
            persons=True,
            pipeline=True,
            timeline=False,
        )
        if self._last_raw_frame is not None and not self.playback.clock.is_playing:
            self._on_direct_frame_requested(
                self._last_raw_frame, self._last_frame_index
            )

    def _on_quick_scan_requested(self) -> None:
        """Scan Editor timeline clips off-thread and cluster faces into suggested Persons."""
        if self._scan_in_progress or self._snapshot is None:
            return
        if not self._snapshot.clips:
            self.status_message.emit(
                "Editor timeline is empty — add clips before running Quick Scan."
            )
            return

        self._scan_in_progress = True
        self._scan_cancel_event.clear()
        self._persons_panel.set_scan_busy(True)
        self.status_message.emit("Scanning timeline clips for faces...")

        snap = self._snapshot

        def _sample_generator() -> list[tuple[str, int]]:
            sample_points: list[tuple[str, int]] = []
            max_samples = 40
            for clip in snap.clips:
                asset = snap.assets_by_id.get(clip.asset_id)
                if asset is None:
                    continue
                if asset.kind == "image":
                    sample_points.append((clip.id, clip.timeline_start_frame))
                else:
                    fps = max(1.0, float(asset.frames_per_second or 30.0))
                    step = max(1, int(round(fps)))
                    for offset in range(0, max(1, clip.duration_frames), step):
                        sample_points.append(
                            (clip.id, clip.timeline_start_frame + offset)
                        )
            if len(sample_points) > max_samples:
                stride = len(sample_points) / float(max_samples)
                sample_points = [
                    sample_points[int(i * stride)] for i in range(max_samples)
                ]
            return sample_points

        def _worker() -> None:
            try:
                sample_points = _sample_generator()
                total = len(sample_points)

                def _iter_frames():
                    for clip_id, frame_idx in sample_points:
                        if self._scan_cancel_event.is_set():
                            break
                        frame_rgb = self.playback.compositor.render_frame(
                            frame_index=frame_idx,
                            clips=snap.clips,
                            transitions=snap.transitions,
                            assets_by_id=snap.assets_by_id,
                            canvas_width=snap.settings.canvas_width,
                            canvas_height=snap.settings.canvas_height,
                        )
                        if frame_rgb is not None:
                            yield (clip_id, frame_idx, frame_rgb)

                clusters = self._enrollment_service.scan_frames_and_cluster(
                    _iter_frames(),
                    total_samples=total,
                    on_progress=self._worker_bridge.quick_scan_progress.emit,
                    cancel_event=self._scan_cancel_event,
                )
                self._worker_bridge.quick_scan_finished.emit(clusters)
            except Exception as exc:
                self._worker_bridge.enrollment_error.emit(str(exc))

        threading.Thread(
            target=_worker, name="VisoMasterQuickScan", daemon=True
        ).start()

    def _on_quick_scan_progress(self, current: int, total: int) -> None:
        self.status_message.emit(f"Quick Scan: analyzed {current}/{total} frames...")

    def _on_quick_scan_finished(
        self, clusters: list[list[DetectedFaceRecord]]
    ) -> None:
        self._scan_in_progress = False
        self._persons_panel.set_scan_busy(False)
        if self.project_repo is None or self._snapshot is None:
            return
        if not clusters:
            self.status_message.emit("Quick Scan finished: no faces detected.")
            return

        existing_count = len(self._snapshot.persons)
        created_count = 0
        for idx, cluster_records in enumerate(clusters):
            person = PersonRecord(
                name=f"Person {existing_count + idx + 1}",
                source_identity={"match_any_face": False},
            )
            self.project_repo.upsert_person(person)
            for face_rec in cluster_records:
                self.project_repo.upsert_detected_face(
                    face_rec.model_copy(update={"person_id": person.id})
                )
            default_person_stages = build_default_person_pipeline(
                self._executor.registry, person.id
            )
            if default_person_stages:
                self.project_repo.replace_pipeline_stages(
                    "person", person.id, default_person_stages
                )
            created_count += 1

        self.refresh_panels()
        self.status_message.emit(
            f"Quick Scan created {created_count} Person group(s). Assign a Source Face to start swapping."
        )

    def _on_enrollment_error(self, error_message: str) -> None:
        self._scan_in_progress = False
        self._persons_panel.set_scan_busy(False)
        self.status_message.emit(f"Face enrollment: {error_message}")

    def _on_pipeline_ui_state_changed(
        self, stages: Sequence[PipelineStageConfig]
    ) -> None:
        """Persist UI-only stage changes (e.g., collapse) without re-running inference."""
        if self.project_repo is None or self._snapshot is None:
            return
        stages_copy = tuple(stage.model_copy(deep=True) for stage in stages)
        self._snapshot = replace(self._snapshot, stages=stages_copy)
        self._schedule_pipeline_save(stages_copy)

    def _on_pipeline_changed(self, stages: Sequence[PipelineStageConfig]) -> None:
        """Apply pipeline edits immediately in memory, debounce SQLite, and unload async."""
        if self.project_repo is None or self._snapshot is None:
            return
        prev_active_ids = {s.module_id for s in self._snapshot.stages if s.enabled}
        stages_copy = tuple(stage.model_copy(deep=True) for stage in stages)
        new_active_ids = {s.module_id for s in stages_copy if s.enabled}

        self._snapshot = replace(self._snapshot, stages=stages_copy)
        self.playback.update_pipeline_stages(stages_copy)
        self._schedule_pipeline_save(stages_copy)

        if (prev_active_ids - new_active_ids) and not self._export_in_progress:
            self._unload_unused_async(new_active_ids)

        if self._last_raw_frame is not None and not self.playback.clock.is_playing:
            self._on_direct_frame_requested(
                self._last_raw_frame, self._last_frame_index
            )

    def _on_thumbnail_ready(
        self, asset_id: str, frame_index: int, _width: int, jpeg_bytes: bytes
    ) -> None:
        if frame_index < 0:
            self._media_panel.update_asset_thumbnail(asset_id, jpeg_bytes)
        else:
            self._timeline_panel.store_thumbnail(asset_id, frame_index, jpeg_bytes)

    def _on_export_now(self, export_profile: ExportProfile) -> None:
        self.flush_pending_pipeline_save()
        self._export_in_progress = True
        self._export_panel.set_export_running(True, "Starting export...")
        self._viewport.set_source_badge(
            "RECORDING · 0%", is_preview=False, is_recording=True
        )
        self.playback.start_direct_export(export_profile)

    def _on_export_progress(
        self, current_frame: int, total_frames: int, eta_seconds: float
    ) -> None:
        self._export_panel.set_export_progress(current_frame, total_frames, eta_seconds)
        if self._export_in_progress:
            pct = int(round((current_frame / float(max(1, total_frames))) * 100.0))
            pct = max(0, min(100, pct))
            self._viewport.set_source_badge(
                f"RECORDING · {pct}%", is_preview=False, is_recording=True
            )

    def _on_export_frame_preview(
        self,
        raw_frame_rgb: np.ndarray,
        processed_frame_rgb: np.ndarray,
        out_frame_index: int,
        total_out_frames: int,
        timeline_frame: int,
    ) -> None:
        """Stream live export frames into the viewport and advance the Editor playhead."""
        if not self._export_in_progress:
            return
        pct = int(
            round(((out_frame_index + 1) / float(max(1, total_out_frames))) * 100.0)
        )
        pct = max(0, min(100, pct))
        self._last_raw_frame = raw_frame_rgb
        self._last_frame_index = timeline_frame
        self._viewport.set_frames(raw_frame_rgb, processed_frame_rgb)
        self._viewport.set_source_badge(
            f"RECORDING · {pct}%", is_preview=False, is_recording=True
        )
        self._timeline_panel.set_playhead_frame("editor", timeline_frame)

    def _on_export_finished(self, _succeeded: bool, message: str) -> None:
        self._export_in_progress = False
        self._export_panel.set_export_running(False, message)
        self._update_viewport_badge(self.playback.active_target)
        self.status_message.emit(message)

    def _on_enqueue_job(self, job_name: str, export_profile: ExportProfile) -> None:
        if self.project_repo is not None:
            self.flush_pending_pipeline_save()
            self.playback.job_runner.enqueue_project_job(
                self.project_repo.db_path, job_name, export_profile
            )
            self.status_message.emit(f"Queued job '{job_name}'")

    def _on_clear_finished_jobs(self) -> None:
        for job in self._app_repo.list_jobs():
            if job.status in ("completed", "failed", "canceled"):
                self._app_repo.delete_job(job.id)
        self._refresh_jobs_panel()

    def _refresh_jobs_panel(self) -> None:
        self._export_panel.set_jobs(self._app_repo.list_jobs())

    def _on_lazy_frame_requested(
        self,
        frame_provider: Callable[[], np.ndarray | None],
        frame_index: int,
        render_gen: int,
    ) -> None:
        """Dispatch off-thread video decode + pipeline using cached snapshot (zero DB I/O)."""
        if self._snapshot is None:
            return
        keyframes = (
            () if self.playback.active_target == "preview" else self._snapshot.keyframes
        )
        self._preview_worker.submit(
            frame_rgb=None,
            frame_index=frame_index,
            stages=self._snapshot.stages,
            persons=self._snapshot.persons,
            keyframes=keyframes,
            detected_faces=self._snapshot.detected_faces,
            frame_provider=frame_provider,
            request_token=render_gen,
        )

    def _on_direct_frame_requested(
        self, frame_rgb: np.ndarray, frame_index: int
    ) -> None:
        """Dispatch an already-decoded frame (webcam or pipeline re-run) off-thread."""
        if self._snapshot is None:
            return
        keyframes = (
            () if self.playback.active_target == "preview" else self._snapshot.keyframes
        )
        self._preview_worker.submit(
            frame_rgb=frame_rgb,
            frame_index=frame_index,
            stages=self._snapshot.stages,
            persons=self._snapshot.persons,
            keyframes=keyframes,
            detected_faces=self._snapshot.detected_faces,
            request_token=self.playback.render_generation,
        )

    def _on_playback_frame_ready(
        self,
        raw_frame_rgb: np.ndarray,
        processed_frame_rgb: np.ndarray,
        frame_index: int,
        face_count: int,
        elapsed_ms: float,
        render_gen: int,
    ) -> None:
        """Display a prerolled playback frame directly and throttle status text updates."""
        if (
            render_gen != self.playback.render_generation
            or not self.playback.clock.is_playing
        ):
            return
        self._last_raw_frame = raw_frame_rgb
        self._last_frame_index = frame_index
        refit = self._refit_next_frame
        self._refit_next_frame = False
        self._viewport.set_frames(
            raw_frame_rgb, processed_frame_rgb, refit_on_size_change=refit
        )
        now = time.perf_counter()
        if now - self._last_playback_status_sec >= 0.25:
            self._last_playback_status_sec = now
            self.status_message.emit(
                f"Frame {frame_index} | Faces: {face_count} | {elapsed_ms:.1f} ms"
            )

    def _on_preview_ready(
        self,
        raw_frame_rgb: np.ndarray,
        context: PipelineContext,
        elapsed_ms: float,
        request_token: int,
    ) -> None:
        if request_token != self.playback.render_generation:
            return
        self._last_raw_frame = raw_frame_rgb
        self._last_frame_index = context.frame_index
        refit = self._refit_next_frame
        self._refit_next_frame = False
        self._viewport.set_frames(
            raw_frame_rgb, context.frame_rgb, refit_on_size_change=refit
        )
        self.status_message.emit(
            f"Frame {context.frame_index} | Faces: {len(context.faces)} | {elapsed_ms:.1f} ms"
        )

    def _on_preview_error(self, error_message: str) -> None:
        self.status_message.emit(f"Pipeline error: {error_message}")
