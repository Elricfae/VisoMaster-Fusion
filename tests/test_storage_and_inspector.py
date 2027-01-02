"""Tests for portable project-root paths, WAL backups, and DatabaseInspectorService."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.core.models import (
    AppSettings,
    DetectedFaceRecord,
    ExportProfile,
    JobRecord,
    KeyframeRecord,
    MediaAsset,
    PersonRecord,
    PipelineStageConfig,
    ProjectSettings,
    TimelineClip,
    TimelineTransition,
    encode_embedding_blob,
)
from app.core.paths import (
    get_app_data_dir,
    get_app_db_path,
    get_default_workspace_path,
    get_job_snapshots_dir,
    get_project_root,
    get_recordings_dir,
    get_settings_dir,
    get_temp_files_dir,
    get_workspaces_dir,
    resolve_default_output_dir,
)
from app.storage.app_repo import AppRepository
from app.storage.database import backup_sqlite_database
from app.storage.inspector import DatabaseInspectorService
from app.storage.project_repo import ProjectRepository


def _make_jpeg_bytes(width: int = 40, height: int = 24) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(64, 144, 163))
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_project_root_storage_paths(tmp_path: Path) -> None:
    root = get_project_root()
    assert get_settings_dir() == root / "settings"
    assert get_app_data_dir() == root / "settings"
    assert get_app_db_path() == root / "settings" / "app_data.db"
    assert get_workspaces_dir() == root / "workspaces"
    assert get_default_workspace_path() == root / "workspaces" / "default_workspace.viso"
    assert get_recordings_dir() == root / "recordings"
    assert get_job_snapshots_dir() == root / "settings" / "job_snapshots"
    assert get_temp_files_dir() == root / "temp_files"
    assert get_temp_files_dir().is_dir()

    assert resolve_default_output_dir("") == get_recordings_dir()
    custom_out = tmp_path / "custom_exports"
    resolved = resolve_default_output_dir(str(custom_out))
    assert resolved == custom_out
    assert custom_out.is_dir()


def test_backup_sqlite_database_preserves_wal_data(tmp_path: Path) -> None:
    src_path = tmp_path / "source.viso"
    repo = ProjectRepository(src_path)
    repo.save_settings(ProjectSettings(name="My Workspace", frames_per_second=60.0))
    repo.upsert_person(PersonRecord(name="Alice"))

    dst_path = tmp_path / "backups" / "copy.viso"
    backup_sqlite_database(src_path, dst_path)

    copied_repo = ProjectRepository(dst_path)
    assert copied_repo.load_settings().name == "My Workspace"
    assert copied_repo.load_settings().frames_per_second == 60.0
    assert [p.name for p in copied_repo.list_persons()] == ["Alice"]

    # Overwriting an existing WAL-mode DB clears stale sidecars cleanly.
    repo.save_settings(ProjectSettings(name="Updated Workspace", frames_per_second=50.0))
    backup_sqlite_database(src_path, dst_path)
    assert ProjectRepository(dst_path).load_settings().name == "Updated Workspace"

    # Self-backup must be rejected.
    with pytest.raises(ValueError, match="must differ"):
        backup_sqlite_database(src_path, src_path)


def test_list_workspace_files_orders_default_first(tmp_path: Path) -> None:
    (tmp_path / "zebra.viso").write_bytes(b"")
    (tmp_path / "alpha.viso").write_bytes(b"")
    (tmp_path / "default_workspace.viso").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    listed = DatabaseInspectorService.list_workspace_files(tmp_path)
    assert [p.name for p in listed] == [
        "default_workspace.viso",
        "alpha.viso",
        "zebra.viso",
    ]


def test_inspector_overview_and_blob_summaries(tmp_path: Path) -> None:
    service = DatabaseInspectorService()

    app_db = tmp_path / "app_data.db"
    app_repo = AppRepository(app_db)
    app_repo.save_app_settings(AppSettings(execution_provider="cpu", gpu_id=1))

    settings_overview = service.inspect_overview(app_db)
    assert settings_overview.db_kind == "settings"
    assert settings_overview.schema_version >= 1
    assert settings_overview.tables[0].name == "app_prefs"
    assert {t.name for t in settings_overview.tables} >= {
        "app_prefs",
        "themes",
        "face_sets",
        "recent_projects",
        "jobs",
    }

    ws_db = tmp_path / "demo.viso"
    proj_repo = ProjectRepository(ws_db)
    asset = MediaAsset(kind="video", file_path="/videos/clip.mp4", width=1920, height=1080)
    proj_repo.upsert_media_asset(asset)
    track = proj_repo.list_tracks()[0]
    clip = TimelineClip(track_id=track.id, asset_id=asset.id, duration_frames=100)
    proj_repo.upsert_clip(clip)

    jpeg_bytes = _make_jpeg_bytes(48, 32)
    proj_repo.put_cached_thumbnail(asset.id, 0, 48, jpeg_bytes)

    emb_vec = np.linspace(-0.5, 0.5, 512, dtype=np.float32)
    proj_repo.upsert_detected_face(
        DetectedFaceRecord(
            clip_id=clip.id,
            frame_index=5,
            bbox_xyxy=(10.0, 20.0, 110.0, 140.0),
            score=0.98,
            embedding_blob=encode_embedding_blob(emb_vec),
            thumbnail_blob=jpeg_bytes,
        )
    )

    ws_overview = service.inspect_overview(ws_db)
    assert ws_overview.db_kind == "workspace"
    assert ws_overview.schema_version >= 1
    assert ws_overview.tables[0].name == "project_meta"
    assert ws_overview.tables[1].name == "media_assets"
    tables_by_name = {t.name: t for t in ws_overview.tables}
    assert tables_by_name["media_assets"].row_count == 1
    assert tables_by_name["thumbnail_cache"].approx_blob_bytes == len(jpeg_bytes)

    thumb_page = service.fetch_table_rows(ws_db, "thumbnail_cache")
    assert thumb_page.total_rows == 1
    thumb_blob = thumb_page.rows[0].blob_summaries["image_blob"]
    assert thumb_blob.kind == "image"
    assert thumb_blob.width == 48
    assert thumb_blob.height == 32
    assert thumb_blob.preview_bytes == jpeg_bytes

    face_page = service.fetch_table_rows(ws_db, "detected_faces")
    assert face_page.total_rows == 1
    emb_summary = face_page.rows[0].blob_summaries["embedding"]
    assert emb_summary.kind == "embedding"
    assert "float32[512]" in emb_summary.summary_text

    # Search filtering across non-BLOB columns + literal LIKE wildcard escaping
    proj_repo.upsert_media_asset(
        MediaAsset(kind="video", file_path="/videos/clipXmp4", width=640, height=480)
    )
    proj_repo.upsert_media_asset(
        MediaAsset(kind="video", file_path="/videos/clip_mp4", width=640, height=480)
    )
    filtered = service.fetch_table_rows(ws_db, "media_assets", search="clip.mp4")
    assert filtered.total_rows == 1
    literal_underscore = service.fetch_table_rows(ws_db, "media_assets", search="clip_mp4")
    assert literal_underscore.total_rows == 1
    assert literal_underscore.rows[0].values["file_path"] == "/videos/clip_mp4"
    empty = service.fetch_table_rows(ws_db, "media_assets", search="nonexistent")
    assert empty.total_rows == 0


def test_inspector_safe_editing_validation_and_protections(tmp_path: Path) -> None:
    service = DatabaseInspectorService()

    # 1. Settings DB: valid AppSettings edit syncs execution_provider; invalid rejected.
    app_db = tmp_path / "app_data.db"
    app_repo = AppRepository(app_db)
    app_repo.save_app_settings(AppSettings(execution_provider="cuda", gpu_id=0))

    new_settings = AppSettings(
        execution_provider="cpu",
        gpu_id=2,
        default_output_dir=str(tmp_path / "out"),
    ).model_dump(mode="json")
    service.update_cell(
        app_db, "app_prefs", {"key": "app_settings"}, "value_json", json.dumps(new_settings)
    )
    loaded = app_repo.load_app_settings()
    assert loaded.execution_provider == "cpu"
    assert loaded.gpu_id == 2
    assert app_repo.get_pref("execution_provider") == "cpu"

    with pytest.raises(ValueError, match="Invalid JSON"):
        service.update_cell(
            app_db, "app_prefs", {"key": "app_settings"}, "value_json", "{not valid"
        )

    bad_provider = dict(new_settings, execution_provider="invalid_backend")
    with pytest.raises(ValueError, match="Schema validation failed"):
        service.update_cell(
            app_db, "app_prefs", {"key": "app_settings"}, "value_json", json.dumps(bad_provider)
        )

    # Direct edit of execution_provider validates and syncs back into app_settings
    service.update_cell(
        app_db, "app_prefs", {"key": "execution_provider"}, "value_json", '"auto"'
    )
    assert app_repo.load_app_settings().execution_provider == "auto"
    with pytest.raises(ValueError, match="execution_provider must be one of"):
        service.update_cell(
            app_db, "app_prefs", {"key": "execution_provider"}, "value_json", '"bogus"'
        )
    with pytest.raises(ValueError, match="active_theme_id"):
        service.update_cell(
            app_db, "app_prefs", {"key": "active_theme_id"}, "value_json", '""'
        )

    # Built-in theme cannot be edited or deleted
    with pytest.raises(ValueError, match="Built-in themes"):
        service.update_cell(app_db, "themes", {"id": "dark"}, "name", "Hacked")
    with pytest.raises(ValueError, match="Built-in theme"):
        service.delete_row(app_db, "themes", {"id": "dark"})

    # Job export_profile_json validates against ExportProfile
    job = JobRecord(
        name="Render 1",
        project_path=str(tmp_path / "demo.viso"),
        export_profile=ExportProfile(output_path=str(tmp_path / "out.mp4")),
    )
    app_repo.upsert_job(job)
    with pytest.raises(ValueError, match="Schema validation failed"):
        service.update_cell(
            app_db,
            "jobs",
            {"id": job.id},
            "export_profile_json",
            json.dumps({"output_path": "a.mp4", "fps_mode": "invalid"}),
        )
    with pytest.raises(ValueError, match="jobs.status must be one of"):
        service.update_cell(app_db, "jobs", {"id": job.id}, "status", "invalid_status")
    with pytest.raises(ValueError, match="jobs.progress must be between"):
        service.update_cell(app_db, "jobs", {"id": job.id}, "progress", "1.5")

    # 2. Workspace DB: ProjectSettings, scalar edits, PK/FK/BLOB protection, cascade delete
    ws_db = tmp_path / "project.viso"
    proj_repo = ProjectRepository(ws_db)
    asset = MediaAsset(kind="video", file_path="/old/path.mp4", width=1280, height=720)
    proj_repo.upsert_media_asset(asset)
    track = proj_repo.list_tracks()[0]
    clip = TimelineClip(track_id=track.id, asset_id=asset.id, duration_frames=50)
    proj_repo.upsert_clip(clip)
    proj_repo.put_cached_thumbnail(asset.id, 0, 48, _make_jpeg_bytes())

    # Edit ProjectSettings JSON
    updated_proj = ProjectSettings(
        name="Renamed Project", canvas_width=1280, canvas_height=720, frames_per_second=60.0
    )
    service.update_cell(
        ws_db,
        "project_meta",
        {"key": "settings"},
        "value_json",
        updated_proj.model_dump_json(),
    )
    assert proj_repo.load_settings().name == "Renamed Project"

    # Edit media_assets.file_path and timeline_clips.muted boolean
    service.update_cell(
        ws_db, "media_assets", {"id": asset.id}, "file_path", "/new/path.mp4"
    )
    assert proj_repo.list_media_assets()[0].file_path == "/new/path.mp4"

    service.update_cell(ws_db, "timeline_clips", {"id": clip.id}, "muted", "true")
    assert proj_repo.list_clips()[0].muted is True

    # Domain invariants for clips, transitions, persons, and keyframes
    with pytest.raises(ValueError, match="duration_frames must be >= 1"):
        service.update_cell(ws_db, "timeline_clips", {"id": clip.id}, "duration_frames", "0")
    person = PersonRecord(name="Bob", match_threshold=0.6)
    proj_repo.upsert_person(person)
    with pytest.raises(ValueError, match="match_threshold must be between"):
        service.update_cell(ws_db, "persons", {"id": person.id}, "match_threshold", "2.0")
    trans = TimelineTransition(
        track_id=track.id, incoming_clip_id=clip.id, kind="fade_in", duration_frames=10
    )
    proj_repo.upsert_transition(trans)
    with pytest.raises(ValueError, match="timeline_transitions.kind must be one of"):
        service.update_cell(ws_db, "timeline_transitions", {"id": trans.id}, "kind", "wipe")
    stage = PipelineStageConfig(scope="global_pre", module_id="retinaface")
    proj_repo.replace_pipeline_stages("global_pre", None, [stage])
    kf = KeyframeRecord(stage_id=stage.id, frame_index=0, param_key="score", value=0.5)
    proj_repo.upsert_keyframe(kf)
    with pytest.raises(ValueError, match="keyframes.interpolation must be one of"):
        service.update_cell(ws_db, "keyframes", {"id": kf.id}, "interpolation", "cubic")

    # Reject PK edit, FK edit, thumbnail_cache edit, and protected project_meta delete
    with pytest.raises(ValueError, match="Primary key"):
        service.update_cell(ws_db, "media_assets", {"id": asset.id}, "id", "new-id")
    with pytest.raises(ValueError, match="Foreign key"):
        service.update_cell(
            ws_db, "timeline_clips", {"id": clip.id}, "asset_id", "other-asset"
        )
    with pytest.raises(ValueError, match="Thumbnail cache"):
        service.update_cell(
            ws_db,
            "thumbnail_cache",
            {"asset_id": asset.id, "frame_index": 0, "width": 48},
            "image_blob",
            "abc",
        )
    with pytest.raises(ValueError, match="cannot be deleted"):
        service.delete_row(ws_db, "project_meta", {"key": "settings"})

    # Deleting media_asset cascades to timeline_clips
    assert service.delete_row(ws_db, "media_assets", {"id": asset.id}) is True
    assert proj_repo.list_media_assets() == []
    assert proj_repo.list_clips() == []


def test_inspector_maintenance_and_readable_json_export(tmp_path: Path) -> None:
    service = DatabaseInspectorService()
    ws_db = tmp_path / "maint.viso"
    proj_repo = ProjectRepository(ws_db)
    proj_repo.save_settings(
        ProjectSettings(name="Maint Test", ui_layout_b64="ZmFrZV9sYXlvdXQ=")
    )
    asset = MediaAsset(kind="image", file_path="/img/sample.png", width=640, height=480)
    proj_repo.upsert_media_asset(asset)
    proj_repo.put_cached_thumbnail(asset.id, 0, 64, _make_jpeg_bytes(64, 36))

    # Export readable JSON before clearing thumbnails
    json_out = tmp_path / "maint_dump.json"
    service.export_readable_json(ws_db, json_out)
    exported = json.loads(json_out.read_text(encoding="utf-8"))
    assert exported["_meta"]["db_kind"] == "workspace"
    # Nested *_json column should be decoded into a real dict
    meta_rows = exported["tables"]["project_meta"]
    assert isinstance(meta_rows[0]["value_json"], dict)
    assert meta_rows[0]["value_json"]["name"] == "Maint Test"
    # Binary BLOB should be summarized, never raw bytes
    thumb_rows = exported["tables"]["thumbnail_cache"]
    assert thumb_rows[0]["image_blob"]["__blob__"] is True
    assert thumb_rows[0]["image_blob"]["kind"] == "image"

    # Reset UI layout
    assert service.reset_workspace_ui_layout(ws_db) is True
    assert proj_repo.load_settings().ui_layout_b64 is None

    # Clear thumbnail cache
    cleared = service.clear_thumbnail_cache(ws_db)
    assert cleared == 1
    assert service.fetch_table_rows(ws_db, "thumbnail_cache").total_rows == 0

    # Compact DB via VACUUM
    before, after = service.vacuum_database(ws_db)
    assert before > 0
    assert after > 0
