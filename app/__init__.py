"""Top-level package metadata for VisoMaster Overhaul."""

from __future__ import annotations

import json
from pathlib import Path

APP_NAME = "VisoMaster"


def get_app_version() -> str:
    """Return the application version from ``version.json`` or a dev fallback."""
    version_file_path = Path(__file__).resolve().parent.parent / "version.json"
    try:
        version_payload = json.loads(version_file_path.read_text(encoding="utf-8"))
        version_value = version_payload.get("version")
        if isinstance(version_value, str) and version_value.strip():
            return version_value.strip()
    except (OSError, json.JSONDecodeError):
        pass
    return "0.0.0-dev"


__all__ = ["APP_NAME", "get_app_version"]
