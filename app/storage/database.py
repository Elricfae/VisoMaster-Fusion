"""Core SQLite connection wrapper, PRAGMA enforcement, and schema migration runner.

Connections are created per transaction/query rather than shared long-term across
threads, ensuring UI actions and background workers never collide on a single handle.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

MigrationStep = tuple[int, Callable[[sqlite3.Connection], None]]


def backup_sqlite_database(source_path: Path, target_path: Path) -> Path:
    """Safely back up a WAL-mode SQLite file atomically via ``sqlite3.Connection.backup``."""
    source = Path(source_path)
    target = Path(target_path)
    try:
        same_target = source.resolve() == target.resolve()
    except OSError:
        same_target = str(source) == str(target)
    if same_target:
        raise ValueError("Source and target database paths must differ.")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid4().hex[:8]}.backup.tmp")

    source_conn = sqlite3.connect(str(source), timeout=15.0)
    target_conn = sqlite3.connect(str(tmp_path))
    try:
        # SQLite's live local backup API merges any pending WAL frames cleanly on disk (no network).
        source_conn.backup(target_conn)
    except Exception:
        target_conn.close()
        source_conn.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    else:
        target_conn.close()
        source_conn.close()

    # Clear any stale WAL/SHM sidecars from an overwritten destination DB before swap.
    for sidecar_suffix in ("-wal", "-shm"):
        sidecar = Path(f"{target}{sidecar_suffix}")
        if sidecar.exists():
            sidecar.unlink(missing_ok=True)

    tmp_path.replace(target)
    return target


class SQLiteDatabase:
    """Thin, thread-safe helper around stdlib ``sqlite3`` for a single DB file."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._wal_lock = threading.Lock()
        self._wal_configured = False

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with WAL mode and foreign keys enabled."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path), timeout=15.0)
        connection.row_factory = sqlite3.Row

        # Enforce connection-scoped pragmas; journal_mode=WAL is persistent per DB file
        # and only needs to be negotiated once per SQLiteDatabase instance.
        connection.execute("PRAGMA foreign_keys = ON;")
        connection.execute("PRAGMA synchronous = NORMAL;")
        if not self._wal_configured:
            with self._wal_lock:
                if not self._wal_configured:
                    connection.execute("PRAGMA journal_mode = WAL;")
                    self._wal_configured = True
        return connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection inside an atomic transaction and always close it."""
        connection = self.connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a short-lived read connection and always close it cleanly."""
        connection = self.connect()
        try:
            yield connection
        finally:
            connection.close()

    def get_schema_version(self) -> int:
        """Return the current ``PRAGMA user_version`` integer stored in the database."""
        with self.read_connection() as connection:
            version_row = connection.execute("PRAGMA user_version;").fetchone()
            return int(version_row[0]) if version_row else 0

    def apply_migrations(self, migrations: Sequence[MigrationStep]) -> int:
        """Run all forward migration steps newer than ``PRAGMA user_version``."""
        ordered_steps = sorted(migrations, key=lambda step: step[0])
        current_version = self.get_schema_version()

        for target_version, migration_fn in ordered_steps:
            if target_version <= current_version:
                continue
            with self.transaction() as connection:
                migration_fn(connection)
                # PRAGMA user_version does not accept bound parameters in SQLite.
                connection.execute(f"PRAGMA user_version = {int(target_version)};")
            current_version = target_version

        return current_version
