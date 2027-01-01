"""Repository for global application preferences, themes, face sets, and Jobs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from app.core.models import (
    AppSettings,
    ExportProfile,
    FaceSetRecord,
    JobRecord,
    ThemeRecord,
    ThemeTokens,
    utc_now_iso,
)
from app.core.paths import get_app_db_path
from app.storage.database import SQLiteDatabase
from app.storage.migrations_app import APP_MIGRATIONS


class AppRepository:
    """Typed repository backed by the global ``app_data.db`` SQLite database."""

    def __init__(self, app_db_path: Path | None = None) -> None:
        self.db_path = (
            Path(app_db_path) if app_db_path is not None else get_app_db_path()
        )
        self._db = SQLiteDatabase(self.db_path)
        self._db.apply_migrations(APP_MIGRATIONS)

    # --- Preferences ----------------------------------------------------------

    def get_pref(self, pref_key: str, default: Any = None) -> Any:
        """Read a JSON-decoded preference value, returning ``default`` if absent."""
        with self._db.read_connection() as connection:
            row = connection.execute(
                "SELECT value_json FROM app_prefs WHERE key = ?", (pref_key,)
            ).fetchone()
        return json.loads(row["value_json"]) if row is not None else default

    def set_pref(self, pref_key: str, pref_value: Any) -> None:
        """Persist a JSON-serializable preference value."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO app_prefs (key, value_json) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (pref_key, json.dumps(pref_value)),
            )

    def load_app_settings(self) -> AppSettings:
        """Load global ``AppSettings``, seeding platform defaults on first run."""
        raw_settings = self.get_pref("app_settings")
        if isinstance(raw_settings, dict):
            return AppSettings.model_validate(raw_settings)

        # Migrate any standalone execution_provider pref written in earlier builds.
        default_provider = "auto" if sys.platform == "darwin" else "cuda"
        legacy_provider = self.get_pref("execution_provider", default_provider)
        return AppSettings(execution_provider=str(legacy_provider or default_provider))  # type: ignore[arg-type]

    def save_app_settings(self, app_settings: AppSettings) -> None:
        """Persist global ``AppSettings`` into ``app_data.db``."""
        self.set_pref("app_settings", app_settings.model_dump(mode="json"))
        self.set_pref("execution_provider", app_settings.execution_provider)

    # --- Themes ---------------------------------------------------------------

    def list_themes(self) -> list[ThemeRecord]:
        """Return built-in themes first, followed by user-defined custom themes."""
        with self._db.read_connection() as connection:
            rows = connection.execute(
                "SELECT * FROM themes ORDER BY is_builtin DESC, name ASC"
            ).fetchall()
        return [
            ThemeRecord(
                id=row["id"],
                name=row["name"],
                is_builtin=bool(row["is_builtin"]),
                tokens=ThemeTokens.model_validate_json(row["tokens_json"]),
            )
            for row in rows
        ]

    def get_theme(self, theme_id: str) -> ThemeRecord | None:
        """Fetch a single theme by ID or return ``None`` if not found."""
        with self._db.read_connection() as connection:
            row = connection.execute(
                "SELECT * FROM themes WHERE id = ?", (theme_id,)
            ).fetchone()
        if row is None:
            return None
        return ThemeRecord(
            id=row["id"],
            name=row["name"],
            is_builtin=bool(row["is_builtin"]),
            tokens=ThemeTokens.model_validate_json(row["tokens_json"]),
        )

    def upsert_theme(self, theme: ThemeRecord) -> None:
        """Insert or update a theme record in ``app_data.db``."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO themes (id, name, is_builtin, tokens_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    tokens_json = excluded.tokens_json
                """,
                (
                    theme.id,
                    theme.name,
                    int(theme.is_builtin),
                    theme.tokens.model_dump_json(),
                ),
            )

    def delete_theme(self, theme_id: str) -> bool:
        """Delete a user theme by ID; built-in themes are protected and never deleted."""
        with self._db.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM themes WHERE id = ? AND is_builtin = 0", (theme_id,)
            )
            return cursor.rowcount > 0

    def get_active_theme_id(self) -> str:
        """Return the active theme ID stored in preferences (defaults to ``'dark'``)."""
        stored_id = self.get_pref("active_theme_id", "dark")
        return str(stored_id) if stored_id else "dark"

    def set_active_theme_id(self, theme_id: str) -> None:
        """Persist the active theme ID."""
        self.set_pref("active_theme_id", theme_id)

    # --- Reusable Face Sets ---------------------------------------------------

    def list_face_sets(self) -> list[FaceSetRecord]:
        """Return all global reusable source face sets."""
        with self._db.read_connection() as connection:
            rows = connection.execute(
                "SELECT * FROM face_sets ORDER BY created_at DESC"
            ).fetchall()
        return [
            FaceSetRecord(
                id=row["id"],
                name=row["name"],
                source_paths=json.loads(row["source_paths_json"]),
                embedding_blob=row["embedding"],
                thumbnail_blob=row["thumbnail"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def upsert_face_set(self, face_set: FaceSetRecord) -> None:
        """Insert or update a global reusable face set."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO face_sets
                    (id, name, embedding, thumbnail, source_paths_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, embedding = excluded.embedding,
                    thumbnail = excluded.thumbnail,
                    source_paths_json = excluded.source_paths_json
                """,
                (
                    face_set.id,
                    face_set.name,
                    face_set.embedding_blob,
                    face_set.thumbnail_blob,
                    json.dumps(face_set.source_paths),
                    face_set.created_at,
                ),
            )

    def delete_face_set(self, face_set_id: str) -> None:
        """Delete a global face set by ID."""
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM face_sets WHERE id = ?", (face_set_id,))

    # --- Recent Projects ------------------------------------------------------

    def list_recent_projects(self, limit: int = 10) -> list[tuple[Path, str]]:
        """Return up to ``limit`` recently opened ``(path, name)`` pairs."""
        with self._db.read_connection() as connection:
            rows = connection.execute(
                """
                SELECT path, name FROM recent_projects
                ORDER BY last_opened_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [(Path(row["path"]), row["name"]) for row in rows]

    def record_recent_project(self, project_path: Path, project_name: str) -> None:
        """Insert or bump a project in the recent projects history."""
        normalized_path = str(Path(project_path).resolve())
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO recent_projects (path, name, last_opened_at)
                VALUES (?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    name = excluded.name, last_opened_at = excluded.last_opened_at
                """,
                (normalized_path, project_name, utc_now_iso()),
            )

    # --- Batch Render Jobs ----------------------------------------------------

    def list_jobs(self) -> list[JobRecord]:
        """Return all batch export jobs ordered newest first."""
        with self._db.read_connection() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC"
            ).fetchall()
        return [
            JobRecord(
                id=row["id"],
                name=row["name"],
                project_path=row["project_path"],
                snapshot_path=row["snapshot_path"],
                export_profile=ExportProfile.model_validate_json(
                    row["export_profile_json"]
                ),
                status=row["status"],
                progress=row["progress"],
                error_text=row["error_text"],
                created_at=row["created_at"],
                finished_at=row["finished_at"],
            )
            for row in rows
        ]

    def upsert_job(self, job: JobRecord) -> None:
        """Insert or update a render ``JobRecord``."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO jobs
                    (id, name, project_path, snapshot_path, export_profile_json,
                     status, progress, error_text, created_at, finished_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, project_path = excluded.project_path,
                    snapshot_path = excluded.snapshot_path,
                    export_profile_json = excluded.export_profile_json,
                    status = excluded.status, progress = excluded.progress,
                    error_text = excluded.error_text, finished_at = excluded.finished_at
                """,
                (
                    job.id,
                    job.name,
                    job.project_path,
                    job.snapshot_path,
                    job.export_profile.model_dump_json(),
                    job.status,
                    job.progress,
                    job.error_text,
                    job.created_at,
                    job.finished_at,
                ),
            )

    def update_job_status(
        self,
        job_id: str,
        status: str,
        progress: float,
        error_text: str = "",
    ) -> None:
        """Update execution state for a queued/running job."""
        finished_at = (
            utc_now_iso() if status in ("completed", "failed", "canceled") else None
        )
        with self._db.transaction() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, progress = ?, error_text = ?, finished_at = ?
                WHERE id = ?
                """,
                (status, float(progress), error_text, finished_at, job_id),
            )

    def delete_job(self, job_id: str) -> None:
        """Remove a job entry from the queue."""
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
