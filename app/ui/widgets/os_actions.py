"""Cross-platform OS file explorer reveal and safe recycle-bin deletion helpers."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def reveal_in_file_explorer(file_path: Path) -> None:
    """Open the OS file manager highlighting ``file_path`` (or its parent folder)."""
    target = Path(file_path)
    if not target.exists():
        logger.warning("Cannot reveal missing path: %s", target)
        return
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", f"/select,{target}"])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target.parent)])
    except Exception as exc:
        logger.warning("Failed to reveal %s in file manager: %s", target, exc)


def trash_file_safely(file_path: Path) -> bool:
    """Move ``file_path`` to the OS recycle bin / trash using ``send2trash``."""
    target = Path(file_path)
    if not target.exists():
        return False
    try:
        from send2trash import send2trash

        send2trash(str(target))
        return True
    except Exception as exc:
        logger.warning("Failed to move %s to recycle bin: %s", target, exc)
        return False
