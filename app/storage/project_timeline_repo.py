"""Timeline, media asset, and thumbnail cache queries for ``ProjectRepository``."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence

from app.core.models import (
    MediaAsset,
    TimelineClip,
    TimelineTrack,
    TimelineTransition,
)
from app.storage.database import SQLiteDatabase


class TimelineStorageMixin:
    """Mixin supplying media asset, timeline track/clip/transition, and thumbnail CRUD."""

    _db: SQLiteDatabase

    def list_media_assets(self) -> list[MediaAsset]:
        """Return all registered video, image, and webcam assets."""
        with self._db.read_connection() as connection:
            rows = connection.execute(
                "SELECT * FROM media_assets ORDER BY rowid ASC"
            ).fetchall()
        return [self._row_to_media_asset(row) for row in rows]

    def upsert_media_asset(self, asset: MediaAsset) -> None:
        """Insert or update a ``MediaAsset`` record."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO media_assets
                    (id, kind, file_path, width, height, fps, frame_count, has_audio, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    kind = excluded.kind, file_path = excluded.file_path,
                    width = excluded.width, height = excluded.height, fps = excluded.fps,
                    frame_count = excluded.frame_count, has_audio = excluded.has_audio,
                    meta_json = excluded.meta_json
                """,
                (
                    asset.id,
                    asset.kind,
                    asset.file_path,
                    asset.width,
                    asset.height,
                    asset.frames_per_second,
                    asset.frame_count,
                    int(asset.has_audio),
                    json.dumps(asset.metadata),
                ),
            )

    def delete_media_asset(self, asset_id: str) -> None:
        """Delete a media asset (cascading to clips and cached thumbnails)."""
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM media_assets WHERE id = ?", (asset_id,))

    def list_tracks(self) -> list[TimelineTrack]:
        """Return timeline tracks ordered by ``index_order``."""
        with self._db.read_connection() as connection:
            rows = connection.execute(
                "SELECT * FROM timeline_tracks ORDER BY index_order ASC"
            ).fetchall()
        return [
            TimelineTrack(
                id=row["id"],
                kind=row["kind"],
                index_order=row["index_order"],
                name=row["name"],
                muted=bool(row["muted"]),
                locked=bool(row["locked"]),
            )
            for row in rows
        ]

    def list_clips(self) -> list[TimelineClip]:
        """Return all timeline clips sorted by track and start frame."""
        with self._db.read_connection() as connection:
            rows = connection.execute(
                "SELECT * FROM timeline_clips ORDER BY track_id, timeline_start_frame ASC"
            ).fetchall()
        return [
            TimelineClip(
                id=row["id"],
                track_id=row["track_id"],
                asset_id=row["asset_id"],
                timeline_start_frame=row["timeline_start_frame"],
                duration_frames=row["duration_frames"],
                source_in_frame=row["source_in_frame"],
                source_out_frame=row["source_out_frame"],
                volume=row["volume"],
                muted=bool(row["muted"]),
            )
            for row in rows
        ]

    def upsert_clip(self, clip: TimelineClip) -> None:
        """Insert or update a ``TimelineClip``."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO timeline_clips
                    (id, track_id, asset_id, timeline_start_frame, duration_frames,
                     source_in_frame, source_out_frame, volume, muted)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    track_id = excluded.track_id, asset_id = excluded.asset_id,
                    timeline_start_frame = excluded.timeline_start_frame,
                    duration_frames = excluded.duration_frames,
                    source_in_frame = excluded.source_in_frame,
                    source_out_frame = excluded.source_out_frame,
                    volume = excluded.volume, muted = excluded.muted
                """,
                (
                    clip.id,
                    clip.track_id,
                    clip.asset_id,
                    clip.timeline_start_frame,
                    clip.duration_frames,
                    clip.source_in_frame,
                    clip.source_out_frame,
                    clip.volume,
                    int(clip.muted),
                ),
            )

    def delete_clip(self, clip_id: str) -> None:
        """Delete a clip by ID."""
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM timeline_clips WHERE id = ?", (clip_id,))

    def list_transitions(self) -> list[TimelineTransition]:
        """Return all timeline transitions."""
        with self._db.read_connection() as connection:
            rows = connection.execute("SELECT * FROM timeline_transitions").fetchall()
        return [
            TimelineTransition(
                id=row["id"],
                track_id=row["track_id"],
                outgoing_clip_id=row["outgoing_clip_id"],
                incoming_clip_id=row["incoming_clip_id"],
                kind=row["kind"],
                duration_frames=row["duration_frames"],
            )
            for row in rows
        ]

    def upsert_transition(self, transition: TimelineTransition) -> None:
        """Insert or update a ``TimelineTransition``."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO timeline_transitions
                    (id, track_id, outgoing_clip_id, incoming_clip_id, kind, duration_frames)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    track_id = excluded.track_id,
                    outgoing_clip_id = excluded.outgoing_clip_id,
                    incoming_clip_id = excluded.incoming_clip_id,
                    kind = excluded.kind, duration_frames = excluded.duration_frames
                """,
                (
                    transition.id,
                    transition.track_id,
                    transition.outgoing_clip_id,
                    transition.incoming_clip_id,
                    transition.kind,
                    transition.duration_frames,
                ),
            )

    def delete_transition(self, transition_id: str) -> None:
        """Delete a transition by ID."""
        with self._db.transaction() as connection:
            connection.execute(
                "DELETE FROM timeline_transitions WHERE id = ?", (transition_id,)
            )

    def get_cached_thumbnail(
        self, asset_id: str, frame_index: int, width: int
    ) -> bytes | None:
        """Retrieve a cached encoded timeline thumbnail blob if present."""
        with self._db.read_connection() as connection:
            row = connection.execute(
                """
                SELECT image_blob FROM thumbnail_cache
                WHERE asset_id = ? AND frame_index = ? AND width = ?
                """,
                (asset_id, frame_index, width),
            ).fetchone()
        return bytes(row["image_blob"]) if row is not None else None

    def get_nearest_cached_thumbnail(
        self,
        asset_id: str,
        target_frame: int,
        width: int,
        tolerance_frames: int,
    ) -> tuple[int, bytes] | None:
        """Return ``(cached_frame, image_blob)`` closest to ``target_frame`` within tolerance."""
        tol = max(0, int(tolerance_frames))
        low_frame = max(0, int(target_frame) - tol)
        high_frame = int(target_frame) + tol
        with self._db.read_connection() as connection:
            row = connection.execute(
                """
                SELECT frame_index, image_blob FROM thumbnail_cache
                WHERE asset_id = ? AND width = ? AND frame_index BETWEEN ? AND ?
                ORDER BY ABS(frame_index - ?) ASC
                LIMIT 1
                """,
                (asset_id, int(width), low_frame, high_frame, int(target_frame)),
            ).fetchone()
        if row is None:
            return None
        return int(row["frame_index"]), bytes(row["image_blob"])

    def get_cached_thumbnails_range(
        self,
        asset_id: str,
        width: int,
        min_frame: int,
        max_frame: int,
    ) -> list[tuple[int, bytes]]:
        """Return all cached ``(frame_index, image_blob)`` rows in ``[min_frame, max_frame]``."""
        low_frame = max(0, int(min_frame))
        high_frame = max(low_frame, int(max_frame))
        with self._db.read_connection() as connection:
            rows = connection.execute(
                """
                SELECT frame_index, image_blob FROM thumbnail_cache
                WHERE asset_id = ? AND width = ? AND frame_index BETWEEN ? AND ?
                ORDER BY frame_index ASC
                """,
                (asset_id, int(width), low_frame, high_frame),
            ).fetchall()
        return [(int(row["frame_index"]), bytes(row["image_blob"])) for row in rows]

    def put_cached_thumbnail(
        self, asset_id: str, frame_index: int, width: int, image_blob: bytes
    ) -> None:
        """Store or overwrite an encoded timeline thumbnail blob."""
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO thumbnail_cache (asset_id, frame_index, width, image_blob)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(asset_id, frame_index, width)
                DO UPDATE SET image_blob = excluded.image_blob
                """,
                (asset_id, frame_index, width, image_blob),
            )

    def put_cached_thumbnails_batch(
        self, entries: Sequence[tuple[str, int, int, bytes]]
    ) -> None:
        """Store multiple encoded thumbnail blobs inside one SQLite transaction."""
        if not entries:
            return
        with self._db.transaction() as connection:
            connection.executemany(
                """
                INSERT INTO thumbnail_cache (asset_id, frame_index, width, image_blob)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(asset_id, frame_index, width)
                DO UPDATE SET image_blob = excluded.image_blob
                """,
                entries,
            )

    @staticmethod
    def _row_to_media_asset(row: sqlite3.Row) -> MediaAsset:
        """Convert a ``media_assets`` SQLite row into a typed ``MediaAsset``."""
        return MediaAsset(
            id=row["id"],
            kind=row["kind"],
            file_path=row["file_path"],
            width=row["width"],
            height=row["height"],
            frames_per_second=row["fps"],
            frame_count=row["frame_count"],
            has_audio=bool(row["has_audio"]),
            metadata=json.loads(row["meta_json"]),
        )
