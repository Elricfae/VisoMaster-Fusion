"""Core SQLite connection wrapper, PRAGMA enforcement, and schema migration runner.

Connections are created per transaction/query rather than shared long-term across
threads, ensuring UI actions and background workers never collide on a single handle.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

MigrationStep = tuple[int, Callable[[sqlite3.Connection], None]]


class SQLiteDatabase:
    """Thin, thread-safe helper around stdlib ``sqlite3`` for a single DB file."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with WAL mode and foreign keys enabled."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path), timeout=15.0)
        connection.row_factory = sqlite3.Row

        # Enforce referential integrity and concurrent-reader WAL behavior on every handle.
        connection.execute("PRAGMA foreign_keys = ON;")
        connection.execute("PRAGMA journal_mode = WAL;")
        connection.execute("PRAGMA synchronous = NORMAL;")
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
