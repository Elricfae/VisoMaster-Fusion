"""Forward SQLite schema migrations for the global ``app_data.db`` database."""

from __future__ import annotations

import sqlite3

from app.core.models import ThemeRecord, ThemeTokens
from app.storage.database import MigrationStep

_APP_SCHEMA_V1_SQL = """
CREATE TABLE IF NOT EXISTS app_prefs (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS themes (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    is_builtin INTEGER NOT NULL DEFAULT 0,
    tokens_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS face_sets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    embedding BLOB,
    thumbnail BLOB,
    source_paths_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recent_projects (
    path TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    last_opened_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    project_path TEXT NOT NULL,
    snapshot_path TEXT,
    export_profile_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0.0,
    error_text TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    finished_at TEXT
);
"""

# Built-in themes seeded on first creation so the Theme Manager always has clean defaults.
BUILTIN_THEMES: tuple[ThemeRecord, ...] = (
    ThemeRecord(
        id="dark",
        name="VisoMaster Dark",
        is_builtin=True,
        tokens=ThemeTokens(),
    ),
    ThemeRecord(
        id="midnight",
        name="Midnight Slate",
        is_builtin=True,
        tokens=ThemeTokens(
            bg_base="#0b0f17",
            bg_surface="#131926",
            bg_header="#182032",
            bg_elevated="#1d2638",
            text_primary="#edf2fa",
            text_secondary="#9aa7bd",
            text_muted="#637089",
            accent="#5b8def",
            danger="#e05a6d",
            border="#26324a",
        ),
    ),
    ThemeRecord(
        id="light",
        name="Studio Light",
        is_builtin=True,
        tokens=ThemeTokens(
            bg_base="#eef1f5",
            bg_surface="#ffffff",
            bg_header="#dce2ea",
            bg_elevated="#e2e7ee",
            text_primary="#18202c",
            text_secondary="#475569",
            text_muted="#7a8799",
            accent="#2b7a91",
            danger="#c93b3b",
            border="#cbd4e1",
        ),
    ),
)


def _migrate_to_v1(connection: sqlite3.Connection) -> None:
    """Create global application tables and seed built-in themes."""
    connection.executescript(_APP_SCHEMA_V1_SQL)
    for theme_record in BUILTIN_THEMES:
        connection.execute(
            """
            INSERT OR IGNORE INTO themes (id, name, is_builtin, tokens_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                theme_record.id,
                theme_record.name,
                int(theme_record.is_builtin),
                theme_record.tokens.model_dump_json(),
            ),
        )
    connection.execute(
        "INSERT OR IGNORE INTO app_prefs (key, value_json) VALUES (?, ?)",
        ("active_theme_id", '"dark"'),
    )


APP_MIGRATIONS: tuple[MigrationStep, ...] = ((1, _migrate_to_v1),)
