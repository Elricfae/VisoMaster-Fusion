"""Background recursive media folder scanner with parallel probing and deduplication."""

from __future__ import annotations

import logging
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

from PySide6 import QtCore

from app.core.models import MediaAsset
from app.media.frame_source import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    normalize_media_path,
    probe_media_file,
)

logger = logging.getLogger(__name__)

_SKIPPED_DIR_NAMES: frozenset[str] = frozenset(
    {".git", ".thumbnails", "__pycache__", ".venv", "node_modules"}
)


def collect_media_files(
    root_paths: list[Path],
    *,
    include_subfolders: bool = True,
    existing_normalized_paths: set[str] | None = None,
) -> tuple[list[Path], int]:
    """Discover supported media files with optional recursion and path deduplication.

    Returns ``(new_file_paths, duplicate_count)`` sorted deterministically by folder/name.
    """
    supported_exts = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    seen_paths: set[str] = set(existing_normalized_paths or ())
    discovered: list[Path] = []
    duplicate_count = 0

    for root in root_paths:
        if root.is_file():
            if root.suffix.lower() not in supported_exts:
                continue
            norm_key = normalize_media_path(root)
            if norm_key in seen_paths:
                duplicate_count += 1
                continue
            seen_paths.add(norm_key)
            discovered.append(root)
            continue

        if not root.is_dir():
            continue

        if include_subfolders:
            for dirpath, dirnames, filenames in os.walk(str(root), topdown=True):
                dirnames[:] = sorted(
                    (
                        d
                        for d in dirnames
                        if not d.startswith(".") and d not in _SKIPPED_DIR_NAMES
                    ),
                    key=str.lower,
                )
                for filename in sorted(filenames, key=str.lower):
                    candidate = Path(dirpath) / filename
                    if candidate.suffix.lower() not in supported_exts:
                        continue
                    norm_key = normalize_media_path(candidate)
                    if norm_key in seen_paths:
                        duplicate_count += 1
                        continue
                    seen_paths.add(norm_key)
                    discovered.append(candidate)
        else:
            for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
                if not child.is_file() or child.suffix.lower() not in supported_exts:
                    continue
                norm_key = normalize_media_path(child)
                if norm_key in seen_paths:
                    duplicate_count += 1
                    continue
                seen_paths.add(norm_key)
                discovered.append(child)

    return discovered, duplicate_count


class MediaFolderScanWorker(QtCore.QThread):
    """Probes discovered media files concurrently off the UI thread."""

    scan_progress = QtCore.Signal(int, int)
    assets_batch_ready = QtCore.Signal(list)
    scan_finished = QtCore.Signal(int, int)

    def __init__(
        self,
        root_paths: list[Path],
        *,
        include_subfolders: bool,
        existing_normalized_paths: set[str],
        default_image_duration_sec: float = 3.0,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._root_paths = list(root_paths)
        self._include_subfolders = include_subfolders
        self._existing_paths = set(existing_normalized_paths)
        self._default_image_duration_sec = default_image_duration_sec
        self._cancel_requested = False

    def cancel(self) -> None:
        """Request cooperative cancellation of an active scan."""
        self._cancel_requested = True

    def _probe_one(self, file_path: Path) -> MediaAsset | None:
        if self._cancel_requested:
            return None
        try:
            return probe_media_file(
                file_path,
                default_image_duration_sec=self._default_image_duration_sec,
            )
        except Exception as exc:
            logger.warning("Skipping unreadable media %s: %s", file_path, exc)
            return None

    def run(self) -> None:
        """Walk folders, probe concurrently in deterministic order, and emit batches."""
        new_files, duplicate_count = collect_media_files(
            self._root_paths,
            include_subfolders=self._include_subfolders,
            existing_normalized_paths=self._existing_paths,
        )
        total_new = len(new_files)
        if total_new == 0:
            self.scan_finished.emit(0, duplicate_count)
            return

        max_workers = min(8, (os.cpu_count() or 2) + 2)
        max_in_flight = max_workers * 2
        batch: list[MediaAsset] = []
        imported_count = 0
        processed_count = 0

        pending: deque[Future[MediaAsset | None]] = deque()
        file_iter = iter(new_files)

        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="VisoMasterProbe"
        ) as executor:

            def _refill() -> None:
                while len(pending) < max_in_flight and not self._cancel_requested:
                    try:
                        next_path = next(file_iter)
                    except StopIteration:
                        break
                    pending.append(executor.submit(self._probe_one, next_path))

            try:
                _refill()
                while pending and not self._cancel_requested:
                    head = pending[0]
                    while not head.done():
                        if self._cancel_requested:
                            break
                        wait({head}, timeout=0.05)
                    if self._cancel_requested:
                        break
                    pending.popleft()
                    processed_count += 1
                    asset = head.result()
                    if asset is not None:
                        batch.append(asset)
                        imported_count += 1

                    if len(batch) >= 12 or processed_count == total_new:
                        if batch:
                            self.assets_batch_ready.emit(list(batch))
                            batch.clear()
                        self.scan_progress.emit(processed_count, total_new)
                    _refill()
            finally:
                for fut in pending:
                    fut.cancel()

        if batch and not self._cancel_requested:
            self.assets_batch_ready.emit(list(batch))
        self.scan_finished.emit(imported_count, duplicate_count)
