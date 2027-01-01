"""Controller mediating between ``.viso`` repositories, UI panels, and off-thread previews."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import time

import numpy as np
from PySide6 import QtCore

from app.core.models import (
    ExportProfile,
    MediaAsset,
    PersonRecord,
    PipelineStageConfig,
    TimelineClip,
    TimelineTransition,
)
from app.engine.contracts import PipelineContext
from app.engine.pipeline import PipelineExecutor
from app.engine.workers import PreviewWorker
from app.media.frame_source import normalize_media_path
from app.media.timeline_ops import (
    TransitionKind,
    build_transition,
    duplicate_clip_at_frame,
    find_adjacent_clips,
    find_non_overlapping_insert_frame,
    pack_track_clips,
    prune_invalid_transitions,
    set_clip_duration,
    split_clip_at_frame,
)
from app.storage.app_repo import AppRepository
from app.storage.project_repo import ProjectRepository
from app.ui.shell.playback_controller import PlaybackController, ProjectSnapshot
from app.ui.viewport.viewport import PreviewViewport
from app.ui.widgets.export_panel import ExportPanel
from app.ui.widgets.media_panel import MediaPanel
from app.ui.widgets.os_actions import reveal_in_file_explorer
from app.ui.widgets.persons_panel import PersonsPanel
from app.ui.widgets.pipeline_panel import PipelinePanel
from app.ui.widgets.timeline_panel import TimelinePanel


class _WorkerSignalBridge(QtCore.QObject):
    """Marshals background ``PreviewWorker`` callbacks onto the Qt main thread."""

    frame_ready = QtCore.Signal(object, object, float)
    error_occurred = QtCore.Signal(str)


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
        self._clipboard_clip: TimelineClip | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._last_frame_index = 0
        self._last_playback_status_sec = 0.0

        self._worker_bridge = _WorkerSignalBridge(self)
        self._worker_bridge.frame_ready.connect(self._on_preview_ready)
        self._worker_bridge.error_occurred.connect(self._on_preview_error)
        self._preview_worker = PreviewWorker(
            executor=self._executor,
            on_result=self._worker_bridge.frame_ready.emit,
            on_error=self._worker_bridge.error_occurred.emit,
        )

        self._connect_signals()

    def _connect_signals(self) -> None:
        """Connect UI panels and ``PlaybackController`` signals."""
        self._media_panel.assets_batch_imported.connect(self._on_assets_batch_imported)
        self._media_panel.asset_selected.connect(self.playback.request_asset_preview)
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

        self._pipeline_panel.pipeline_changed.connect(self._on_pipeline_changed)

        self._timeline_panel.play_toggled.connect(self.playback.set_playing)
        self._timeline_panel.step_requested.connect(self.playback.step_frame)
        self._timeline_panel.loop_toggled.connect(self.playback.set_looping)
        self._timeline_panel.audio_mute_toggled.connect(self.playback.set_audio_muted)
        self._timeline_panel.playhead_changed.connect(self.playback.seek_to_frame)
        self._timeline_panel.clip_updated.connect(self._on_clip_updated)
        self._timeline_panel.clips_layout_changed.connect(self._on_clips_layout_changed)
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
        self.playback.fps_metrics_updated.connect(self._timeline_panel.set_fps_metrics)
        self.playback.playhead_updated.connect(self._timeline_panel.set_playhead_frame)
        self.playback.playing_state_changed.connect(
            self._timeline_panel.set_playing_state
        )
        self.playback.thumbnail_ready.connect(self._on_thumbnail_ready)
        self.playback.export_progress.connect(self._export_panel.set_export_progress)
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
        )

    def open_project(self, project_path: Path) -> None:
        """Open or create a ``.viso`` project and refresh every panel."""
        self.project_repo = ProjectRepository(project_path)
        self._snapshot = self._build_snapshot()
        self.playback.bind_project(self.project_repo, self._snapshot)
        self._app_repo.record_recent_project(project_path, self._snapshot.settings.name)
        self._push_snapshot_to_panels()
        self._timeline_panel.reset_zoom_to_fit()
        self._refresh_jobs_panel()
        self.project_opened.emit(
            self._snapshot.settings.name, self._snapshot.settings.ui_layout_b64
        )
        self.status_message.emit(f"Opened {project_path.name}")

    def refresh_panels(self, selected_person_id: str | None = None) -> None:
        """Rebuild the in-memory snapshot after a DB mutation and update UI views."""
        if self.project_repo is None:
            return
        self._snapshot = self._build_snapshot()
        self.playback.update_snapshot(self._snapshot)
        self._push_snapshot_to_panels(selected_person_id=selected_person_id)

    def _push_snapshot_to_panels(self, selected_person_id: str | None = None) -> None:
        """Render the cached snapshot onto panels (thumbnails stay strictly lazy!)."""
        if self._snapshot is None:
            return
        assets_list = list(self._snapshot.assets_by_id.values())
        self._media_panel.set_assets(assets_list)
        self._persons_panel.set_persons(self._snapshot.persons)
        self._pipeline_panel.set_data(
            stages=self._snapshot.stages,
            persons=self._snapshot.persons,
            selected_person_id=selected_person_id,
        )
        self._timeline_panel.set_timeline_data(
            clips=self._snapshot.clips,
            assets=assets_list,
            frames_per_second=self._snapshot.settings.frames_per_second,
            transitions=self._snapshot.transitions,
        )

    def shutdown(self) -> None:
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
            self.refresh_panels()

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

    # --- Explicit Non-Overlapping Timeline Clip Creation & Editing ------------

    def _persist_clips_and_prune_transitions(
        self, updated_clips: Sequence[TimelineClip]
    ) -> None:
        """Persist relocated clips and prune any transitions invalidated by gaps."""
        if self.project_repo is None or self._snapshot is None:
            return
        for clip in updated_clips:
            self.project_repo.upsert_clip(clip)
        valid_ids = {
            t.id
            for t in prune_invalid_transitions(
                updated_clips, self._snapshot.transitions
            )
        }
        for existing_t in self._snapshot.transitions:
            if existing_t.id not in valid_ids:
                self.project_repo.delete_transition(existing_t.id)
        self.refresh_panels()

    def _insert_asset_clip(self, asset: MediaAsset, desired_frame: int) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        tracks = self.project_repo.list_tracks()
        if not tracks:
            return

        # When inserting the first video clip onto an empty timeline, adopt its native
        # FPS and canvas resolution so 60fps / 4K footage plays at 1.0x with zero resize.
        if not self._snapshot.clips and asset.kind == "video":
            updates: dict[str, object] = {}
            if 1.0 <= asset.frames_per_second <= 240.0:
                updates["frames_per_second"] = float(asset.frames_per_second)
            if asset.width > 0 and asset.height > 0:
                updates["canvas_width"] = int(asset.width)
                updates["canvas_height"] = int(asset.height)
            if updates:
                updated_settings = self._snapshot.settings.model_copy(update=updates)
                self.project_repo.save_settings(updated_settings)

        duration = max(1, asset.frame_count)
        safe_start = find_non_overlapping_insert_frame(
            self._snapshot.clips, tracks[0].id, desired_frame, duration
        )
        self.project_repo.upsert_clip(
            TimelineClip(
                track_id=tracks[0].id,
                asset_id=asset.id,
                timeline_start_frame=safe_start,
                duration_frames=duration,
                source_in_frame=0,
                source_out_frame=max(0, duration - 1),
            )
        )
        self.refresh_panels()
        self.playback.seek_to_frame(safe_start)

    def _on_add_asset_to_timeline(self, asset: MediaAsset, placement: str) -> None:
        if self._snapshot is None:
            return
        if placement == "playhead":
            target_frame = self.playback.clock.current_frame
        else:
            target_frame = max(
                (
                    c.timeline_start_frame + c.duration_frames
                    for c in self._snapshot.clips
                ),
                default=0,
            )
        self._insert_asset_clip(asset, target_frame)
        self.status_message.emit(f"Added '{Path(asset.file_path).name}' to Timeline")

    def _on_asset_dropped_at_frame(self, asset_id: str, drop_frame: int) -> None:
        if self._snapshot is None:
            return
        asset = self._snapshot.assets_by_id.get(asset_id)
        if asset is not None:
            self._insert_asset_clip(asset, drop_frame)

    def _on_clip_updated(self, clip: TimelineClip) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        adjusted = set_clip_duration(
            clip, clip.duration_frames, self._snapshot.assets_by_id.get(clip.asset_id)
        )
        # Re-pack any right-hand clips if extending duration would overlap a neighbor.
        replaced = [
            adjusted if c.id == adjusted.id else c for c in self._snapshot.clips
        ]
        packed = pack_track_clips(replaced) if self._has_overlap(replaced) else replaced
        self._persist_clips_and_prune_transitions(packed)

    @staticmethod
    def _has_overlap(clips: Sequence[TimelineClip]) -> bool:
        ordered = sorted(clips, key=lambda c: (c.track_id, c.timeline_start_frame))
        for prev_c, next_c in zip(ordered, ordered[1:], strict=False):
            if (
                prev_c.track_id == next_c.track_id
                and prev_c.timeline_start_frame + prev_c.duration_frames
                > next_c.timeline_start_frame
            ):
                return True
        return False

    def _on_clips_layout_changed(self, updated_clips: Sequence[TimelineClip]) -> None:
        self._persist_clips_and_prune_transitions(updated_clips)

    def _on_pack_clips(self) -> None:
        if self._snapshot is None:
            return
        self._persist_clips_and_prune_transitions(
            pack_track_clips(self._snapshot.clips)
        )
        self.status_message.emit("Docked all clips flush with zero gaps")

    def _on_clip_split(self, clip_id: str, split_frame: int) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        for clip in self._snapshot.clips:
            if clip.id == clip_id:
                parts = split_clip_at_frame(clip, split_frame)
                if parts is not None:
                    self.project_repo.upsert_clip(parts[0])
                    self.project_repo.upsert_clip(parts[1])
                    self.refresh_panels()
                break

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
                self.refresh_panels()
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
        self.refresh_panels()

    def _on_clip_mute_toggled(self, clip_id: str) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        for clip in self._snapshot.clips:
            if clip.id == clip_id:
                self.project_repo.upsert_clip(
                    clip.model_copy(update={"muted": not clip.muted})
                )
                self.refresh_panels()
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
            self.refresh_panels()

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
        elif trans_kind == "fade_out":
            transition = build_transition(
                selected.track_id,
                "fade_out",
                duration_frames,
                outgoing_clip_id=selected.id,
            )
        else:
            transition = build_transition(
                selected.track_id,
                trans_kind,
                duration_frames,
                outgoing_clip_id=selected.id,
                incoming_clip_id=next_clip.id if next_clip else None,
            )
        self.project_repo.upsert_transition(transition)
        self.refresh_panels()

    def _on_transition_updated(self, transition: TimelineTransition) -> None:
        if self.project_repo is not None:
            self.project_repo.upsert_transition(transition)
            self.refresh_panels()

    def _on_transition_deleted(self, transition_id: str) -> None:
        if self.project_repo is not None:
            self.project_repo.delete_transition(transition_id)
            self.refresh_panels()

    def _on_clear_transitions(self, clip_id: str) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        for transition in self._snapshot.transitions:
            if (
                transition.outgoing_clip_id == clip_id
                or transition.incoming_clip_id == clip_id
            ):
                self.project_repo.delete_transition(transition.id)
        self.refresh_panels()

    # --- Persons, Pipeline, Thumbnails, Export & Off-Thread Previews ----------

    def _on_person_upserted(self, person: PersonRecord) -> None:
        if self.project_repo is not None:
            self.project_repo.upsert_person(person)
            self.refresh_panels(selected_person_id=person.id)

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

    def _on_pipeline_changed(self, stages: Sequence[PipelineStageConfig]) -> None:
        if self.project_repo is None or self._snapshot is None:
            return
        partitions: dict[tuple[str, str | None], list[PipelineStageConfig]] = {
            ("global_pre", None): [],
            ("global_post", None): [],
        }
        for person in self._snapshot.persons:
            partitions[("person", person.id)] = []
        for stage in stages:
            partitions.setdefault((stage.scope, stage.person_id), []).append(stage)
        for (scope, person_id), slice_stages in partitions.items():
            self.project_repo.replace_pipeline_stages(scope, person_id, slice_stages)
        self._snapshot = self._build_snapshot()
        self.playback.update_snapshot(self._snapshot)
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
        self._export_panel.set_export_running(True, "Starting export...")
        self.playback.start_direct_export(export_profile)

    def _on_export_finished(self, _succeeded: bool, message: str) -> None:
        self._export_panel.set_export_running(False, message)
        self.status_message.emit(message)

    def _on_enqueue_job(self, job_name: str, export_profile: ExportProfile) -> None:
        if self.project_repo is not None:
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
        self, frame_provider: Callable[[], np.ndarray | None], frame_index: int
    ) -> None:
        """Dispatch off-thread video decode + pipeline using cached snapshot (zero DB I/O)."""
        if self._snapshot is None:
            return
        self._preview_worker.submit(
            frame_rgb=None,
            frame_index=frame_index,
            stages=self._snapshot.stages,
            persons=self._snapshot.persons,
            keyframes=self._snapshot.keyframes,
            frame_provider=frame_provider,
        )

    def _on_direct_frame_requested(
        self, frame_rgb: np.ndarray, frame_index: int
    ) -> None:
        """Dispatch an already-decoded frame (webcam or pipeline re-run) off-thread."""
        if self._snapshot is None:
            return
        self._preview_worker.submit(
            frame_rgb=frame_rgb,
            frame_index=frame_index,
            stages=self._snapshot.stages,
            persons=self._snapshot.persons,
            keyframes=self._snapshot.keyframes,
        )

    def _on_playback_frame_ready(
        self,
        raw_frame_rgb: np.ndarray,
        processed_frame_rgb: np.ndarray,
        frame_index: int,
        face_count: int,
        elapsed_ms: float,
    ) -> None:
        """Display a prerolled playback frame directly and throttle status text updates."""
        self._last_raw_frame = raw_frame_rgb
        self._last_frame_index = frame_index
        self._viewport.set_frames(raw_frame_rgb, processed_frame_rgb)
        now = time.perf_counter()
        if now - self._last_playback_status_sec >= 0.25:
            self._last_playback_status_sec = now
            self.status_message.emit(
                f"Frame {frame_index} | Faces: {face_count} | {elapsed_ms:.1f} ms"
            )

    def _on_preview_ready(
        self, raw_frame_rgb: np.ndarray, context: PipelineContext, elapsed_ms: float
    ) -> None:
        self._last_raw_frame = raw_frame_rgb
        self._last_frame_index = context.frame_index
        self._viewport.set_frames(raw_frame_rgb, context.frame_rgb)
        self.status_message.emit(
            f"Frame {context.frame_index} | Faces: {len(context.faces)} | {elapsed_ms:.1f} ms"
        )

    def _on_preview_error(self, error_message: str) -> None:
        self.status_message.emit(f"Pipeline error: {error_message}")
