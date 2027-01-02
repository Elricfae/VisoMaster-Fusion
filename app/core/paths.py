"""Cross-platform filesystem path helpers for VisoMaster Overhaul.

All functions return ``pathlib.Path`` instances and avoid importing Qt so
storage, media, and engine layers can resolve locations headlessly.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    """Return the repository root directory (parent of ``app/``)."""
    return Path(__file__).resolve().parent.parent.parent


def get_model_assets_dir() -> Path:
    """Return the directory containing downloaded ONNX/PyTorch model weights."""
    return get_project_root() / "model_assets"


def get_modules_dir() -> Path:
    """Return the root directory scanned for drop-in pipeline modules."""
    return get_project_root() / "modules"


def get_themes_dir() -> Path:
    """Return the app-root ``themes/`` directory for accessible, shareable themes."""
    themes_dir = get_project_root() / "themes"
    themes_dir.mkdir(parents=True, exist_ok=True)
    return themes_dir


def get_settings_dir() -> Path:
    """Return the project-root ``settings/`` directory storing global app settings."""
    settings_dir = get_project_root() / "settings"
    settings_dir.mkdir(parents=True, exist_ok=True)
    return settings_dir


def get_workspaces_dir() -> Path:
    """Return the project-root ``workspaces/`` directory storing ``.viso`` workspaces."""
    workspaces_dir = get_project_root() / "workspaces"
    workspaces_dir.mkdir(parents=True, exist_ok=True)
    return workspaces_dir


def get_default_workspace_path() -> Path:
    """Return the full path to the default workspace database inside ``workspaces/``."""
    return get_workspaces_dir() / "default_workspace.viso"


def get_recordings_dir() -> Path:
    """Return the project-root ``recordings/`` default output folder for exports & images."""
    recordings_dir = get_project_root() / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    return recordings_dir


def get_job_snapshots_dir() -> Path:
    """Return the ``settings/job_snapshots/`` directory storing frozen job DB copies."""
    snapshots_dir = get_settings_dir() / "job_snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    return snapshots_dir


def get_temp_files_dir() -> Path:
    """Return the project-root ``temp_files/`` directory for export/recovery scratch files."""
    temp_dir = get_project_root() / "temp_files"
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir


def resolve_default_output_dir(configured_dir: str = "") -> Path:
    """Resolve user-configured output folder or fall back to project-root ``recordings/``."""
    cleaned = configured_dir.strip()
    if cleaned:
        try:
            resolved = Path(cleaned).expanduser()
            resolved.mkdir(parents=True, exist_ok=True)
            return resolved
        except OSError as exc:
            logger.warning(
                "Configured output directory %r is unavailable (%s); falling back to recordings/",
                cleaned,
                exc,
            )
    return get_recordings_dir()


def get_app_data_dir() -> Path:
    """Return the portable application data directory (``<project_root>/settings/``)."""
    return get_settings_dir()


def get_app_db_path() -> Path:
    """Return the full path to the global application SQLite database."""
    return get_settings_dir() / "app_data.db"
