"""Model asset inspection, SHA-256 verification, and on-demand downloading."""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from app.core.events import EventBus
from app.engine.contracts import ModelAsset

logger = logging.getLogger(__name__)

_HASH_CHUNK_BYTES = 1024 * 1024
_DOWNLOAD_CHUNK_BYTES = 256 * 1024


@dataclass(frozen=True)
class AssetStatus:
    """Presence and size summary for a single module ``ModelAsset``."""

    asset: ModelAsset
    local_path: Path
    exists: bool
    size_bytes: int


def inspect_asset(model_assets_dir: Path, asset: ModelAsset) -> AssetStatus:
    """Check whether ``asset`` exists under ``model_assets_dir``."""
    local_path = Path(model_assets_dir) / asset.relative_path
    if local_path.is_file():
        return AssetStatus(
            asset=asset,
            local_path=local_path,
            exists=True,
            size_bytes=local_path.stat().st_size,
        )
    return AssetStatus(asset=asset, local_path=local_path, exists=False, size_bytes=0)


def verify_sha256(file_path: Path, expected_sha256: str) -> bool:
    """Verify ``file_path`` against ``expected_sha256`` (returns True if empty)."""
    cleaned = expected_sha256.strip().lower()
    if not cleaned:
        return True
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest().lower() == cleaned


def download_asset(
    model_assets_dir: Path,
    asset: ModelAsset,
    event_bus: EventBus | None = None,
) -> Path:
    """Download ``asset`` to ``model_assets_dir`` atomically and verify its SHA-256."""
    target_path = Path(model_assets_dir) / asset.relative_path
    if target_path.is_file():
        return target_path
    if not asset.download_url:
        raise ValueError(
            f"Model asset '{asset.relative_path}' is missing and has no download_url."
        )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    try:
        with urllib.request.urlopen(asset.download_url, timeout=60) as response:
            total_bytes = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            with tmp_path.open("wb") as out_file:
                while chunk := response.read(_DOWNLOAD_CHUNK_BYTES):
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    if event_bus is not None:
                        event_bus.emit(
                            "engine.asset_download",
                            {
                                "model_id": asset.cache_key,
                                "downloaded_bytes": downloaded,
                                "total_bytes": total_bytes,
                            },
                        )

        if asset.sha256 and not verify_sha256(tmp_path, asset.sha256):
            raise ValueError(
                f"SHA-256 verification failed for downloaded asset '{asset.relative_path}'."
            )
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
