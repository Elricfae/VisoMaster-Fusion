"""Cross-platform filesystem path helpers for VisoMaster Overhaul.

All functions return ``pathlib.Path`` instances and avoid importing Qt so
storage, media, and engine layers can resolve locations headlessly.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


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


def get_app_data_dir() -> Path:
    """Return the OS-appropriate user data directory, creating it if missing."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base_dir = (
            Path(local_app_data)
            if local_app_data
            else Path.home() / "AppData" / "Local"
        )
        resolved_dir = base_dir / "VisoMaster"
    elif sys.platform == "darwin":
        resolved_dir = Path.home() / "Library" / "Application Support" / "VisoMaster"
    else:
        xdg_data_home = os.environ.get("XDG_DATA_HOME")
        base_dir = (
            Path(xdg_data_home) if xdg_data_home else Path.home() / ".local" / "share"
        )
        resolved_dir = base_dir / "visomaster"

    resolved_dir.mkdir(parents=True, exist_ok=True)
    return resolved_dir


def get_app_db_path() -> Path:
    """Return the full path to the global application SQLite database."""
    return get_app_data_dir() / "app_data.db"
