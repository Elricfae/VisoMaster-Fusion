"""File-based JSON theme storage in the app-root ``themes/`` directory.

Themes are stored as human-readable UTF-8 JSON files so users can easily inspect,
back up, and exchange custom themes by dropping ``.json`` files into ``themes/``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from app.core.models import ThemeRecord, ThemeTokens
from app.core.paths import get_themes_dir
from app.storage.migrations_app import BUILTIN_THEMES

if TYPE_CHECKING:
    from app.storage.app_repo import AppRepository

logger = logging.getLogger(__name__)

BUILTIN_THEME_IDS: frozenset[str] = frozenset(theme.id for theme in BUILTIN_THEMES)
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9]+")


def _slugify_filename(name: str, fallback: str = "custom_theme") -> str:
    """Convert a theme name into a clean, cross-platform lowercase filename stem."""
    cleaned = _SLUG_INVALID_RE.sub("_", name.strip().lower()).strip("_")
    return cleaned or fallback


def _write_json_atomic(target_path: Path, payload: dict[str, object]) -> None:
    """Write pretty-printed UTF-8 JSON atomically via a temporary sibling file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(f"{target_path.suffix}.tmp")
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path.write_text(serialized, encoding="utf-8")
    tmp_path.replace(target_path)


class ThemeStore:
    """Manages built-in and user-shared ``ThemeRecord`` JSON files in ``themes/``."""

    def __init__(self, themes_dir: Path | None = None) -> None:
        self._themes_dir = (
            Path(themes_dir) if themes_dir is not None else get_themes_dir()
        )
        self._themes_dir.mkdir(parents=True, exist_ok=True)

    @property
    def themes_dir(self) -> Path:
        """Return the directory where theme ``.json`` files are stored."""
        return self._themes_dir

    def ensure_builtin_themes(self) -> None:
        """Seed built-in theme JSON files if missing without overwriting user edits."""
        self._themes_dir.mkdir(parents=True, exist_ok=True)
        for builtin_theme in BUILTIN_THEMES:
            target_path = self._themes_dir / f"{builtin_theme.id}.json"
            if not target_path.exists():
                _write_json_atomic(
                    target_path, builtin_theme.model_dump(mode="json")
                )

    def migrate_from_app_repo(self, app_repo: AppRepository) -> int:
        """One-time non-destructive export of custom DB themes into ``themes/``."""
        existing_ids = set(self._scan_theme_files().keys())
        migrated_count = 0
        for db_theme in app_repo.list_themes():
            if db_theme.is_builtin or db_theme.id in existing_ids:
                continue
            self.save_theme(db_theme)
            existing_ids.add(db_theme.id)
            migrated_count += 1
        return migrated_count

    def _parse_theme_file(self, file_path: Path) -> ThemeRecord | None:
        """Parse one ``.json`` theme file tolerantly, skipping corrupt entries."""
        try:
            raw_text = file_path.read_text(encoding="utf-8")
            raw_data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping invalid theme file %s: %s", file_path, exc)
            return None

        if not isinstance(raw_data, dict):
            logger.warning("Skipping non-object theme file %s", file_path)
            return None

        stem = file_path.stem
        raw_id = raw_data.get("id")
        theme_id = str(raw_id).strip() if isinstance(raw_id, str) and raw_id.strip() else stem

        raw_name = raw_data.get("name")
        if isinstance(raw_name, str) and raw_name.strip():
            theme_name = raw_name.strip()
        else:
            theme_name = stem.replace("_", " ").replace("-", " ").title()

        raw_tokens = raw_data.get("tokens")
        tokens_payload = raw_tokens if isinstance(raw_tokens, dict) else {}

        try:
            validated_tokens = ThemeTokens.model_validate(tokens_payload)
            return ThemeRecord(
                id=theme_id,
                name=theme_name,
                is_builtin=theme_id in BUILTIN_THEME_IDS,
                tokens=validated_tokens,
            )
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning("Skipping invalid theme tokens in %s: %s", file_path, exc)
            return None

    def _scan_theme_files(self) -> dict[str, tuple[ThemeRecord, Path]]:
        """Scan ``themes/*.json`` and return ``{theme_id: (ThemeRecord, Path)}``."""
        self._themes_dir.mkdir(parents=True, exist_ok=True)
        discovered: dict[str, tuple[ThemeRecord, Path]] = {}

        for file_path in sorted(self._themes_dir.glob("*.json")):
            record = self._parse_theme_file(file_path)
            if record is None:
                continue

            resolved_id = record.id
            if resolved_id in discovered:
                base_id = f"{record.id}_{file_path.stem}"
                resolved_id = base_id
                suffix = 2
                while resolved_id in discovered:
                    resolved_id = f"{base_id}_{suffix}"
                    suffix += 1
                record = record.model_copy(
                    update={
                        "id": resolved_id,
                        "is_builtin": resolved_id in BUILTIN_THEME_IDS,
                    }
                )
            discovered[resolved_id] = (record, file_path)

        return discovered

    def list_themes(self) -> list[ThemeRecord]:
        """Return built-in themes first, followed by custom/shared themes by name."""
        entries = [record for record, _path in self._scan_theme_files().values()]
        entries.sort(key=lambda theme: (not theme.is_builtin, theme.name.lower()))
        return entries

    def get_theme(self, theme_id: str) -> ThemeRecord | None:
        """Look up one theme by ID or return ``None`` if absent."""
        entry = self._scan_theme_files().get(theme_id)
        return entry[0] if entry is not None else None

    def save_theme(self, theme: ThemeRecord) -> Path:
        """Write a theme record to ``themes/<slug>.json`` (or overwrite existing)."""
        existing = self._scan_theme_files()
        if theme.id in existing:
            target_path = existing[theme.id][1]
        else:
            slug = _slugify_filename(theme.name or theme.id)
            target_path = self._themes_dir / f"{slug}.json"
            counter = 2
            while target_path.exists():
                target_path = self._themes_dir / f"{slug}_{counter}.json"
                counter += 1

        normalized = theme.model_copy(
            update={"is_builtin": theme.id in BUILTIN_THEME_IDS}
        )
        _write_json_atomic(target_path, normalized.model_dump(mode="json"))
        return target_path

    def delete_theme(self, theme_id: str) -> bool:
        """Delete a non-built-in theme file; built-in presets are never removed."""
        entry = self._scan_theme_files().get(theme_id)
        if entry is None:
            return False
        record, file_path = entry
        if record.is_builtin:
            return False
        try:
            file_path.unlink()
            return True
        except OSError as exc:
            logger.warning("Failed to delete theme file %s: %s", file_path, exc)
            return False
