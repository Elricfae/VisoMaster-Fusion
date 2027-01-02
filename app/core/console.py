"""Structured, flushed terminal logging helper using ``print()``.

Pure standard-library utility with zero Qt, engine, or storage imports so every
subsystem can emit clear, human-readable progress messages to the terminal.
"""

from __future__ import annotations

import os
import threading
import time

_PRINT_LOCK = threading.Lock()
_DEBUG_FLAG = os.environ.get("VISO_DEBUG", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def is_debug_enabled() -> bool:
    """Return ``True`` when verbose ``VISO_DEBUG`` terminal output is enabled."""
    return _DEBUG_FLAG


def _emit(level: str, scope: str, message: str) -> None:
    timestamp = time.strftime("%H:%M:%S")
    line = f"[{timestamp}] [{level}] [{scope}] {message}"
    with _PRINT_LOCK:
        print(line, flush=True)


def log_info(scope: str, message: str) -> None:
    """Print an informational status line to stdout and flush immediately."""
    _emit("INFO", scope, message)


def log_warn(scope: str, message: str) -> None:
    """Print a warning line to stdout and flush immediately."""
    _emit("WARN", scope, message)


def log_error(scope: str, message: str) -> None:
    """Print an error line to stdout and flush immediately."""
    _emit("ERROR", scope, message)


def log_debug(scope: str, message: str) -> None:
    """Print a debug line when ``VISO_DEBUG=1`` is set in the environment."""
    if _DEBUG_FLAG:
        _emit("DEBUG", scope, message)
