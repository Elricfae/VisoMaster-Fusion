# VisoMaster Overhaul — SQLite Database Schema

VisoMaster replaces legacy JSON workspaces with two portable SQLite databases stored directly at the project root via Python's stdlib `sqlite3` and Pydantic v2 models (`app/storage/`).

## Portable Project-Root Storage Layout (`app/core/paths.py`)
- `settings/app_data.db` — Global application settings, recent workspaces, face sets, and render jobs.
- `settings/job_snapshots/` — Frozen WAL-safe `.viso` snapshots used by the background Jobs runner.
- `workspaces/` — Per-workspace `.viso` SQLite databases (including `workspaces/default_workspace.viso`).
- `recordings/` — Default output folder for video exports and saved frame screenshots (overridable via `AppSettings.default_output_dir`).
- `temp_files/` — Local scratch folder for temporary FFmpeg export intermediates and future crash-resume state (never writes into OS `%TEMP%`).
- `themes/` — Shareable UTF-8 JSON theme files.

## Connection & Migration Standards
- Every connection enables `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, and `PRAGMA synchronous = NORMAL`.
- Connections are opened per transaction/query (`SQLiteDatabase.transaction()` / `read_connection()`) so background workers and UI threads never share a handle.
- Forward-only schema migrations are tracked via `PRAGMA user_version` (`migrations_project.py` and `migrations_app.py`).
- Live local WAL-safe file copies use `backup_sqlite_database()` (`sqlite3.Connection.backup`, 100% local on disk with no network access).

## 1. Per-Workspace Database (`workspaces/*.viso`)
- `project_meta` — Canvas dimensions, FPS, workspace name, and base64 Qt dock state (`ProjectSettings`).
- `media_assets` — Imported videos, still images, and webcam sources.
- `timeline_tracks` — Ordered video/audio tracks (`Video 1` seeded by default).
- `timeline_clips` — Non-destructive clip placements (including image duration frames).
- `timeline_transitions` — Boundary joints (`fade_in`, `fade_out`, `fade_to_black`, `crossfade`).
- `persons` — Named Person identity groups with color tags and matching thresholds.
- `detected_faces` — Face scan samples with little-endian `float32` `embedding` BLOBs and `thumbnail` BLOBs.
- `pipeline_stages` — Ordered `global_pre`, `person`, and `global_post` stages with JSON params.
- `keyframes` — Per-frame parameter overrides bound to `pipeline_stages`.
- `thumbnail_cache` — Cached encoded timeline strip thumbnails keyed by `(asset_id, frame_index, width)`.

## 2. Global App Database (`settings/app_data.db`)
- `app_prefs` — Active theme ID, global `AppSettings`, and persisted UI overlay dimensions.
- `themes` — Built-in (`dark`, `midnight`, `light`) seed rows (active & custom themes are managed as `.json` files in `themes/`).
- `face_sets` — Cross-workspace reusable source identities.
- `recent_projects` — Recently opened `.viso` workspace history.
- `jobs` — Batch render queue referencing `.viso` workspace/snapshot paths and `ExportProfile` JSON.

## 3. Database Inspector & Safe Editor (`Database` Menu)
- `DatabaseInspectorService` (`app/storage/inspector.py`) provides zero-Qt schema inspection, filtered pagination, image/embedding BLOB summaries, validated safe cell/row editing (protecting PKs, FKs, BLOBs, `thumbnail_cache`, and built-in themes), maintenance actions (`Reset UI Layout`, `Clear Thumbnail Cache`, `VACUUM`), and readable JSON export.
- `DatabaseInspectorDialog` (`app/ui/widgets/database_inspector_dialog.py`), accessible from the top-level **Database** menu, opens read-only by default with an **Edit Mode** unlock toggle and syncs validated changes live back into `MainWindow` / `ProjectController`.
