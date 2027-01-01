# VisoMaster Overhaul — SQLite Database Schema

VisoMaster replaces legacy JSON workspaces with two SQLite databases managed via Python's stdlib `sqlite3` and Pydantic v2 models (`app/storage/`).

## Connection & Migration Standards
- Every connection enables `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, and `PRAGMA synchronous = NORMAL`.
- Connections are opened per transaction/query (`SQLiteDatabase.transaction()` / `read_connection()`) so background workers and UI threads never share a handle.
- Forward-only schema migrations are tracked via `PRAGMA user_version` (`migrations_project.py` and `migrations_app.py`).

## 1. Per-Project Database (`*.viso`)
- `project_meta` — Canvas dimensions, FPS, project name, and base64 Qt dock state (`ProjectSettings`).
- `media_assets` — Imported videos, still images, and webcam sources.
- `timeline_tracks` — Ordered video/audio tracks (`Video 1` seeded by default).
- `timeline_clips` — Non-destructive clip placements (including image duration frames).
- `timeline_transitions` — Boundary joints (`fade_in`, `fade_out`, `fade_to_black`, `crossfade`).
- `persons` — Named Person identity groups with color tags and matching thresholds.
- `detected_faces` — Face scan samples with little-endian `float32` `embedding` BLOBs and `thumbnail` BLOBs.
- `pipeline_stages` — Ordered `global_pre`, `person`, and `global_post` stages with JSON params.
- `keyframes` — Per-frame parameter overrides bound to `pipeline_stages`.
- `thumbnail_cache` — Cached encoded timeline strip thumbnails keyed by `(asset_id, frame_index, width)`.

## 2. Global App Database (`app_data.db`)
Stored in the OS user data directory (`app/core/paths.py`):
- `app_prefs` — Active theme ID and global user preferences.
- `themes` — Built-in (`dark`, `midnight`, `light`) and user-customized token themes.
- `face_sets` — Cross-project reusable source identities.
- `recent_projects` — Recently opened `.viso` file history.
- `jobs` — Simplified batch render queue referencing `.viso` project/snapshot paths and `ExportProfile` JSON.
