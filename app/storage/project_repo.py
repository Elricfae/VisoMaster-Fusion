"""Repository for reading and writing per-project ``.viso`` SQLite databases."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from app.core.models import (
    DetectedFaceRecord,
    KeyframeRecord,
    PersonRecord,
    PipelineStageConfig,
    ProjectSettings,
    TimelineTrack,
)
from app.storage.database import SQLiteDatabase
from app.storage.migrations_project import PROJECT_MIGRATIONS
from app.storage.project_timeline_repo import TimelineStorageMixin


class ProjectRepository(TimelineStorageMixin):
    """Typed repository backed by a single ``.viso`` SQLite file."""

    def __init__(self, project_db_path: Path) -> None:
        self.db_path = Path(project_db_path)
        self._db = SQLiteDatabase(self.db_path)
        self._db.apply_migrations(PROJECT_MIGRATIONS)
        self._ensure_initial_records()

    def _ensure_initial_records(self) -> None:
        """Seed default settings and a primary video track for brand-new projects."""
        with self._db.transaction() as connection:
            settings_row = connection.execute(
                "SELECT 1 FROM project_meta WHERE key = 'settings'"
            ).fetchone()
            if settings_row is None:
                default_settings = ProjectSettings(name=self.db_path.stem)
                connection.execute(
                    "INSERT INTO project_meta (key, value_json) VALUES ('settings', ?)",
                    (default_settings.model_dump_json(),),
                )

            track_count_row = connection.execute(
                "SELECT COUNT(*) AS total FROM timeline_tracks"
            ).fetchone()
            if track_count_row is None or int(track_count_row["total"]) == 0:
                default_track = TimelineTrack(
                    kind="video", index_order=0, name="Video 1"
                )
                connection.execute(
                    """
                    INSERT INTO timeline_tracks (id, kind, index_order, name, muted, locked)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        default_track.id,
                        default_track.kind,
                        default_track.index_order,
                        default_track.name,
                        int(default_track.muted),
                        int(default_track.locked),
                    ),
                )

    # --- Project Settings -----------------------------------------------------

    def load_settings(self) -> ProjectSettings:
        """Load project canvas settings and serialized UI dock layout."""
        with self._db.read_connection() as connection:
            row = connection.execute(
                "SELECT value_json FROM project_meta WHERE key = 'settings'"
            ).fetchone()
        if row is None:
            return ProjectSettings(name=self.db_path.stem)
        return ProjectSettings.model_validate_json(row["value_json"])

    def save_settings(self, settings: ProjectSettings) -> None:
        """Persist updated project settings into ``project_meta``."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO project_meta (key, value_json) VALUES ('settings', ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (settings.model_dump_json(),),
            )

    # --- Persons & Detected Faces ---------------------------------------------

    def list_persons(self) -> list[PersonRecord]:
        """Return all user-defined Persons ordered by creation."""
        with self._db.read_connection() as connection:
            rows = connection.execute(
                "SELECT * FROM persons ORDER BY rowid ASC"
            ).fetchall()
        return [
            PersonRecord(
                id=row["id"],
                name=row["name"],
                color_hex=row["color_hex"],
                source_identity=json.loads(row["source_identity_json"]),
                match_threshold=row["match_threshold"],
                enabled=bool(row["enabled"]),
            )
            for row in rows
        ]

    def upsert_person(self, person: PersonRecord) -> None:
        """Insert or update a ``PersonRecord``."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO persons
                    (id, name, color_hex, source_identity_json, match_threshold, enabled)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, color_hex = excluded.color_hex,
                    source_identity_json = excluded.source_identity_json,
                    match_threshold = excluded.match_threshold, enabled = excluded.enabled
                """,
                (
                    person.id,
                    person.name,
                    person.color_hex,
                    json.dumps(person.source_identity),
                    person.match_threshold,
                    int(person.enabled),
                ),
            )

    def delete_person(self, person_id: str) -> None:
        """Delete a Person (cascading its sub-pipeline and unlinking detected faces)."""
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM persons WHERE id = ?", (person_id,))

    def list_detected_faces(
        self, person_id: str | None = None
    ) -> list[DetectedFaceRecord]:
        """Return detected faces, optionally filtered to a single ``person_id``."""
        with self._db.read_connection() as connection:
            if person_id is None:
                rows = connection.execute(
                    "SELECT * FROM detected_faces ORDER BY clip_id, frame_index ASC"
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM detected_faces
                    WHERE person_id = ?
                    ORDER BY clip_id, frame_index ASC
                    """,
                    (person_id,),
                ).fetchall()
        return [
            DetectedFaceRecord(
                id=row["id"],
                person_id=row["person_id"],
                clip_id=row["clip_id"],
                frame_index=row["frame_index"],
                bbox_xyxy=tuple(json.loads(row["bbox_json"])),
                score=row["score"],
                embedding_blob=row["embedding"],
                thumbnail_blob=row["thumbnail"],
            )
            for row in rows
        ]

    def upsert_detected_face(self, face_record: DetectedFaceRecord) -> None:
        """Insert or update a ``DetectedFaceRecord`` with binary BLOB fields."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO detected_faces
                    (id, person_id, clip_id, frame_index, bbox_json, score, embedding, thumbnail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    person_id = excluded.person_id, clip_id = excluded.clip_id,
                    frame_index = excluded.frame_index, bbox_json = excluded.bbox_json,
                    score = excluded.score, embedding = excluded.embedding,
                    thumbnail = excluded.thumbnail
                """,
                (
                    face_record.id,
                    face_record.person_id,
                    face_record.clip_id,
                    face_record.frame_index,
                    json.dumps(list(face_record.bbox_xyxy)),
                    face_record.score,
                    face_record.embedding_blob,
                    face_record.thumbnail_blob,
                ),
            )

    def assign_face_to_person(self, face_id: str, person_id: str | None) -> None:
        """Link or unlink a detected face sample to/from a Person."""
        with self._db.transaction() as connection:
            connection.execute(
                "UPDATE detected_faces SET person_id = ? WHERE id = ?",
                (person_id, face_id),
            )

    # --- Pipeline Stages & Keyframes ------------------------------------------

    def list_pipeline_stages(
        self, scope: str | None = None, person_id: str | None = None
    ) -> list[PipelineStageConfig]:
        """Return ordered pipeline stages, optionally filtered by scope and/or person."""
        query = "SELECT * FROM pipeline_stages WHERE 1=1"
        query_params: list[str] = []
        if scope is not None:
            query += " AND scope = ?"
            query_params.append(scope)
        if person_id is not None:
            query += " AND person_id = ?"
            query_params.append(person_id)
        query += " ORDER BY scope, position ASC"

        with self._db.read_connection() as connection:
            rows = connection.execute(query, query_params).fetchall()
        return [
            PipelineStageConfig(
                id=row["id"],
                scope=row["scope"],
                person_id=row["person_id"],
                module_id=row["module_id"],
                position=row["position"],
                enabled=bool(row["enabled"]),
                collapsed=bool(row["collapsed"]),
                params=json.loads(row["params_json"]),
            )
            for row in rows
        ]

    def replace_pipeline_stages(
        self,
        scope: str,
        person_id: str | None,
        stages: Sequence[PipelineStageConfig],
    ) -> None:
        """Atomically replace all ordered stages for one scope (and optional person)."""
        with self._db.transaction() as connection:
            if person_id is None:
                connection.execute(
                    "DELETE FROM pipeline_stages WHERE scope = ? AND person_id IS NULL",
                    (scope,),
                )
            else:
                connection.execute(
                    "DELETE FROM pipeline_stages WHERE scope = ? AND person_id = ?",
                    (scope, person_id),
                )

            for stage_index, stage in enumerate(stages):
                connection.execute(
                    """
                    INSERT INTO pipeline_stages
                        (id, scope, person_id, module_id, position, enabled, collapsed, params_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        stage.id,
                        scope,
                        person_id,
                        stage.module_id,
                        stage_index,
                        int(stage.enabled),
                        int(stage.collapsed),
                        json.dumps(stage.params),
                    ),
                )

    def sync_pipeline_stages(self, stages: Sequence[PipelineStageConfig]) -> None:
        """Sync all pipeline stages in one atomic transaction without wiping keyframes."""
        grouped: dict[tuple[str, str | None], list[PipelineStageConfig]] = {}
        for stage in stages:
            grouped.setdefault((stage.scope, stage.person_id), []).append(stage)

        ordered_rows: list[tuple[PipelineStageConfig, int]] = []
        for slice_stages in grouped.values():
            slice_sorted = sorted(slice_stages, key=lambda item: item.position)
            for idx, stage in enumerate(slice_sorted):
                ordered_rows.append((stage, idx))

        kept_ids = [stage.id for stage, _idx in ordered_rows]
        with self._db.transaction() as connection:
            if not kept_ids:
                connection.execute("DELETE FROM pipeline_stages")
            else:
                placeholders = ",".join("?" for _ in kept_ids)
                connection.execute(
                    f"DELETE FROM pipeline_stages WHERE id NOT IN ({placeholders})",
                    kept_ids,
                )

            for stage, position in ordered_rows:
                connection.execute(
                    """
                    INSERT INTO pipeline_stages
                        (id, scope, person_id, module_id, position, enabled, collapsed, params_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        scope = excluded.scope,
                        person_id = excluded.person_id,
                        module_id = excluded.module_id,
                        position = excluded.position,
                        enabled = excluded.enabled,
                        collapsed = excluded.collapsed,
                        params_json = excluded.params_json
                    """,
                    (
                        stage.id,
                        stage.scope,
                        stage.person_id,
                        stage.module_id,
                        position,
                        int(stage.enabled),
                        int(stage.collapsed),
                        json.dumps(stage.params),
                    ),
                )

    def list_keyframes(self, stage_id: str | None = None) -> list[KeyframeRecord]:
        """Return parameter keyframes sorted by frame index."""
        with self._db.read_connection() as connection:
            if stage_id is None:
                rows = connection.execute(
                    "SELECT * FROM keyframes ORDER BY frame_index ASC"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM keyframes WHERE stage_id = ? ORDER BY frame_index ASC",
                    (stage_id,),
                ).fetchall()
        return [
            KeyframeRecord(
                id=row["id"],
                stage_id=row["stage_id"],
                frame_index=row["frame_index"],
                param_key=row["param_key"],
                value=json.loads(row["value_json"]),
                interpolation=row["interpolation"],
            )
            for row in rows
        ]

    def upsert_keyframe(self, keyframe: KeyframeRecord) -> None:
        """Insert or update a parameter keyframe."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO keyframes
                    (id, stage_id, frame_index, param_key, value_json, interpolation)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    stage_id = excluded.stage_id, frame_index = excluded.frame_index,
                    param_key = excluded.param_key, value_json = excluded.value_json,
                    interpolation = excluded.interpolation
                """,
                (
                    keyframe.id,
                    keyframe.stage_id,
                    keyframe.frame_index,
                    keyframe.param_key,
                    json.dumps(keyframe.value),
                    keyframe.interpolation,
                ),
            )

    def delete_keyframe(self, keyframe_id: str) -> None:
        """Delete a keyframe by ID."""
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM keyframes WHERE id = ?", (keyframe_id,))
