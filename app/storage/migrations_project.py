"""Forward SQLite schema migrations for per-project ``.viso`` database files."""

from __future__ import annotations

import sqlite3

from app.storage.database import MigrationStep

_SCHEMA_V1_SQL = """
CREATE TABLE IF NOT EXISTS project_meta (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_assets (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    file_path TEXT NOT NULL,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    fps REAL NOT NULL DEFAULT 30.0,
    frame_count INTEGER NOT NULL DEFAULT 1,
    has_audio INTEGER NOT NULL DEFAULT 0,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS timeline_tracks (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    index_order INTEGER NOT NULL,
    name TEXT NOT NULL,
    muted INTEGER NOT NULL DEFAULT 0,
    locked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS timeline_clips (
    id TEXT PRIMARY KEY,
    track_id TEXT NOT NULL REFERENCES timeline_tracks(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES media_assets(id) ON DELETE CASCADE,
    timeline_start_frame INTEGER NOT NULL,
    duration_frames INTEGER NOT NULL,
    source_in_frame INTEGER NOT NULL DEFAULT 0,
    source_out_frame INTEGER NOT NULL DEFAULT 0,
    volume REAL NOT NULL DEFAULT 1.0,
    muted INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_timeline_clips_track_start
    ON timeline_clips(track_id, timeline_start_frame);

CREATE TABLE IF NOT EXISTS timeline_transitions (
    id TEXT PRIMARY KEY,
    track_id TEXT NOT NULL REFERENCES timeline_tracks(id) ON DELETE CASCADE,
    outgoing_clip_id TEXT REFERENCES timeline_clips(id) ON DELETE CASCADE,
    incoming_clip_id TEXT REFERENCES timeline_clips(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    duration_frames INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS persons (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    color_hex TEXT NOT NULL DEFAULT '#4090a3',
    source_identity_json TEXT NOT NULL DEFAULT '{}',
    match_threshold REAL NOT NULL DEFAULT 0.6,
    enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS detected_faces (
    id TEXT PRIMARY KEY,
    person_id TEXT REFERENCES persons(id) ON DELETE SET NULL,
    clip_id TEXT NOT NULL REFERENCES timeline_clips(id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    bbox_json TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 0.0,
    embedding BLOB,
    thumbnail BLOB
);

CREATE INDEX IF NOT EXISTS idx_detected_faces_clip_frame
    ON detected_faces(clip_id, frame_index);

CREATE TABLE IF NOT EXISTS pipeline_stages (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    person_id TEXT REFERENCES persons(id) ON DELETE CASCADE,
    module_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    collapsed INTEGER NOT NULL DEFAULT 0,
    params_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_pipeline_stages_scope_order
    ON pipeline_stages(scope, person_id, position);

CREATE TABLE IF NOT EXISTS keyframes (
    id TEXT PRIMARY KEY,
    stage_id TEXT NOT NULL REFERENCES pipeline_stages(id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    param_key TEXT NOT NULL,
    value_json TEXT NOT NULL,
    interpolation TEXT NOT NULL DEFAULT 'step'
);

CREATE TABLE IF NOT EXISTS thumbnail_cache (
    asset_id TEXT NOT NULL REFERENCES media_assets(id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    width INTEGER NOT NULL,
    image_blob BLOB NOT NULL,
    PRIMARY KEY (asset_id, frame_index, width)
);
"""


def _migrate_to_v1(connection: sqlite3.Connection) -> None:
    """Create initial ``.viso`` project tables and indexes."""
    connection.executescript(_SCHEMA_V1_SQL)


PROJECT_MIGRATIONS: tuple[MigrationStep, ...] = ((1, _migrate_to_v1),)
