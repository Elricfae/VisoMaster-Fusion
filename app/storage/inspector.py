"""Pure-Python SQLite inspection, validated safe editing, maintenance, and JSON export.

Strictly decoupled from Qt so storage inspection and validation logic can be
tested headlessly and reused across UI and CLI tooling.
"""

from __future__ import annotations

import io
import json
import math
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import ValidationError

from app.core.models import (
    AppSettings,
    ExportProfile,
    ProjectSettings,
    ThemeTokens,
    utc_now_iso,
)
from app.core.paths import get_workspaces_dir
from app.storage.database import SQLiteDatabase

DatabaseKind = Literal["settings", "workspace", "unknown"]
ExpectedValueKind = Literal["json", "text", "int", "float", "bool", "readonly"]

_MAX_PREVIEW_BLOB_BYTES = 4 * 1024 * 1024

_WORKSPACE_TABLE_ORDER: tuple[str, ...] = (
    "project_meta",
    "media_assets",
    "timeline_tracks",
    "timeline_clips",
    "timeline_transitions",
    "persons",
    "pipeline_stages",
    "detected_faces",
    "keyframes",
    "thumbnail_cache",
)

_SETTINGS_TABLE_ORDER: tuple[str, ...] = (
    "app_prefs",
    "recent_projects",
    "jobs",
    "face_sets",
    "themes",
)

_VALID_EXECUTION_PROVIDERS: frozenset[str] = frozenset(
    {"cuda", "auto", "trt_rtx", "tensorrt", "coreml", "cpu"}
)
_VALID_JOB_STATUSES: frozenset[str] = frozenset(
    {"queued", "running", "completed", "failed", "canceled"}
)
_VALID_TRANSITION_KINDS: frozenset[str] = frozenset(
    {"fade_in", "fade_out", "fade_to_black", "crossfade"}
)
_VALID_KEYFRAME_INTERPOLATIONS: frozenset[str] = frozenset({"step", "linear"})

_BOOL_INT_COLUMNS: frozenset[tuple[str, str]] = frozenset(
    {
        ("themes", "is_builtin"),
        ("media_assets", "has_audio"),
        ("timeline_tracks", "muted"),
        ("timeline_tracks", "locked"),
        ("timeline_clips", "muted"),
        ("persons", "enabled"),
        ("pipeline_stages", "enabled"),
        ("pipeline_stages", "collapsed"),
    }
)


def format_byte_size(num_bytes: int) -> str:
    """Format a byte count into a compact human-readable string."""
    size = max(0, int(num_bytes))
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024.0:.1f} KB"
    if size < 1024 * 1024 * 1024:
        return f"{size / (1024.0 * 1024.0):.2f} MB"
    return f"{size / (1024.0 * 1024.0 * 1024.0):.2f} GB"


def _quote_ident(identifier: str) -> str:
    """Double-quote a whitelisted SQLite table or column identifier safely."""
    return '"' + identifier.replace('"', '""') + '"'


def _infer_is_json(col_name: str) -> bool:
    """Return ``True`` when a column stores JSON-encoded text by naming convention."""
    return col_name.endswith("_json")


def _summarize_blob(col_name: str, data: bytes) -> BlobSummary:
    """Inspect a raw SQLite BLOB and return a compact human-readable summary."""
    byte_length = len(data)
    size_str = format_byte_size(byte_length)

    is_jpeg = data.startswith(b"\xff\xd8\xff")
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    if is_jpeg or is_png:
        fmt_label = "JPEG" if is_jpeg else "PNG"
        width: int | None = None
        height: int | None = None
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
                if img.format:
                    fmt_label = str(img.format).upper()
        except Exception:
            pass
        dims = f" {width}x{height}" if (width is not None and height is not None) else ""
        preview = data if byte_length <= _MAX_PREVIEW_BLOB_BYTES else None
        return BlobSummary(
            byte_length=byte_length,
            kind="image",
            summary_text=f"{fmt_label}{dims} ({size_str})",
            preview_bytes=preview,
            width=width,
            height=height,
        )

    if (col_name == "embedding" or "embed" in col_name.lower()) and (
        byte_length >= 4 and byte_length % 4 == 0
    ):
        arr: Any = np.frombuffer(data, dtype="<f4")
        dim = int(arr.shape[0])
        norm = float(np.linalg.norm(arr)) if dim > 0 else 0.0
        min_v = float(np.min(arr)) if dim > 0 else 0.0
        max_v = float(np.max(arr)) if dim > 0 else 0.0
        sample = ", ".join(f"{float(v):.4f}" for v in arr[:4])
        suffix = ", ..." if dim > 4 else ""
        summary = (
            f"float32[{dim}] ({size_str}) · norm={norm:.3f} "
            f"range=[{min_v:.3f}, {max_v:.3f}] [{sample}{suffix}]"
        )
        return BlobSummary(
            byte_length=byte_length,
            kind="embedding",
            summary_text=summary,
            preview_bytes=None,
        )

    return BlobSummary(
        byte_length=byte_length,
        kind="binary",
        summary_text=f"Binary BLOB ({size_str})",
        preview_bytes=None,
    )


def _db_file_sizes(db_path: Path) -> tuple[int, int]:
    """Return ``(main_db_bytes, wal_bytes)`` for ``db_path``."""
    main_bytes = db_path.stat().st_size if db_path.is_file() else 0
    wal_path = Path(f"{db_path}-wal")
    wal_bytes = wal_path.stat().st_size if wal_path.is_file() else 0
    return main_bytes, wal_bytes


@dataclass(frozen=True)
class ColumnInfo:
    """Schema metadata for a single SQLite column."""

    name: str
    col_type: str
    not_null: bool
    is_pk: bool
    is_fk: bool
    default_value: Any
    is_json: bool
    is_blob: bool


@dataclass(frozen=True)
class TableSummary:
    """Overview metrics and schema for one SQLite table."""

    name: str
    row_count: int
    columns: tuple[ColumnInfo, ...]
    approx_blob_bytes: int


@dataclass(frozen=True)
class DatabaseOverview:
    """Top-level schema and size summary for a Settings or Workspace SQLite DB."""

    db_path: Path
    db_kind: DatabaseKind
    schema_version: int
    file_size_bytes: int
    wal_size_bytes: int
    tables: tuple[TableSummary, ...]


@dataclass(frozen=True)
class BlobSummary:
    """Human-readable metadata and optional preview payload for a binary BLOB cell."""

    byte_length: int
    kind: str
    summary_text: str
    preview_bytes: bytes | None = None
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class RowRecord:
    """One fetched row with its primary key tuple, decoded values, and BLOB summaries."""

    pk_values: dict[str, Any]
    values: dict[str, Any]
    blob_summaries: dict[str, BlobSummary]


@dataclass(frozen=True)
class RowPage:
    """One paginated slice of rows from a single table."""

    table_name: str
    columns: tuple[ColumnInfo, ...]
    rows: tuple[RowRecord, ...]
    total_rows: int
    limit: int
    offset: int


@dataclass(frozen=True)
class EditabilityInfo:
    """Policy verdict describing whether and how a cell may be edited safely."""

    editable: bool
    reason: str
    expected_kind: ExpectedValueKind


class DatabaseInspectorService:
    """Stateless service for inspecting, safely editing, and exporting SQLite DBs."""

    @staticmethod
    def list_workspace_files(workspaces_dir: Path | None = None) -> list[Path]:
        """List ``*.viso`` files in ``workspaces/`` with ``default_workspace.viso`` first."""
        root = Path(workspaces_dir) if workspaces_dir is not None else get_workspaces_dir()
        if not root.is_dir():
            return []
        files = [p for p in root.glob("*.viso") if p.is_file()]
        files.sort(
            key=lambda p: (
                0 if p.name.lower() == "default_workspace.viso" else 1,
                p.name.lower(),
            )
        )
        return files

    @staticmethod
    def _require_existing_db(db_path: Path) -> Path:
        resolved = Path(db_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Database file not found: {resolved}")
        return resolved

    @staticmethod
    def _read_table_schema(
        connection: sqlite3.Connection, table_name: str
    ) -> tuple[tuple[ColumnInfo, ...], tuple[str, ...]]:
        """Read columns and ordered primary-key names for a whitelisted table."""
        quoted = _quote_ident(table_name)
        fk_rows = connection.execute(f"PRAGMA foreign_key_list({quoted});").fetchall()
        fk_cols = {str(row["from"]) for row in fk_rows}

        info_rows = connection.execute(f"PRAGMA table_info({quoted});").fetchall()
        columns: list[ColumnInfo] = []
        pk_pairs: list[tuple[int, str]] = []
        for row in info_rows:
            col_name = str(row["name"])
            col_type = str(row["type"] or "").strip()
            pk_index = int(row["pk"] or 0)
            is_pk = pk_index > 0
            if is_pk:
                pk_pairs.append((pk_index, col_name))
            columns.append(
                ColumnInfo(
                    name=col_name,
                    col_type=col_type,
                    not_null=bool(row["notnull"]),
                    is_pk=is_pk,
                    is_fk=col_name in fk_cols,
                    default_value=row["dflt_value"],
                    is_json=_infer_is_json(col_name),
                    is_blob=col_type.upper() == "BLOB",
                )
            )
        pk_pairs.sort(key=lambda item: item[0])
        pk_cols = tuple(col for _idx, col in pk_pairs)
        return tuple(columns), pk_cols

    @staticmethod
    def _list_table_names(connection: sqlite3.Connection) -> list[str]:
        rows = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name ASC
            """
        ).fetchall()
        return [str(row["name"]) for row in rows]

    @staticmethod
    def _infer_db_kind(table_names: set[str]) -> DatabaseKind:
        if "app_prefs" in table_names:
            return "settings"
        if "project_meta" in table_names:
            return "workspace"
        return "unknown"

    @staticmethod
    def _order_table_names(db_kind: DatabaseKind, table_names: list[str]) -> list[str]:
        preferred = (
            _WORKSPACE_TABLE_ORDER
            if db_kind == "workspace"
            else (_SETTINGS_TABLE_ORDER if db_kind == "settings" else ())
        )
        rank = {name: idx for idx, name in enumerate(preferred)}
        return sorted(
            table_names,
            key=lambda name: (rank.get(name, len(preferred)), name.lower()),
        )

    def inspect_overview(self, db_path: Path) -> DatabaseOverview:
        """Inspect schema version, file sizes, tables, row counts, and BLOB sizes."""
        target = self._require_existing_db(db_path)
        file_bytes, wal_bytes = _db_file_sizes(target)
        db = SQLiteDatabase(target)
        with db.read_connection() as connection:
            version_row = connection.execute("PRAGMA user_version;").fetchone()
            schema_version = int(version_row[0]) if version_row else 0
            raw_table_names = self._list_table_names(connection)
            db_kind = self._infer_db_kind(set(raw_table_names))
            table_names = self._order_table_names(db_kind, raw_table_names)

            summaries: list[TableSummary] = []
            for table_name in table_names:
                columns, _pk_cols = self._read_table_schema(connection, table_name)
                quoted_table = _quote_ident(table_name)
                count_row = connection.execute(
                    f"SELECT COUNT(*) AS total FROM {quoted_table};"
                ).fetchone()
                row_count = int(count_row["total"]) if count_row else 0

                blob_cols = [col.name for col in columns if col.is_blob]
                approx_blob_bytes = 0
                if blob_cols and row_count > 0:
                    sum_expr = " + ".join(
                        f"COALESCE(SUM(LENGTH({_quote_ident(col)})), 0)"
                        for col in blob_cols
                    )
                    blob_row = connection.execute(
                        f"SELECT ({sum_expr}) AS total_blob FROM {quoted_table};"
                    ).fetchone()
                    approx_blob_bytes = (
                        int(blob_row["total_blob"])
                        if blob_row and blob_row["total_blob"] is not None
                        else 0
                    )

                summaries.append(
                    TableSummary(
                        name=table_name,
                        row_count=row_count,
                        columns=columns,
                        approx_blob_bytes=approx_blob_bytes,
                    )
                )

        return DatabaseOverview(
            db_path=target,
            db_kind=db_kind,
            schema_version=schema_version,
            file_size_bytes=file_bytes,
            wal_size_bytes=wal_bytes,
            tables=tuple(summaries),
        )

    def fetch_table_rows(
        self,
        db_path: Path,
        table_name: str,
        *,
        search: str = "",
        limit: int = 500,
        offset: int = 0,
    ) -> RowPage:
        """Fetch a paginated, optionally filtered page of rows from ``table_name``."""
        target = self._require_existing_db(db_path)
        clamped_limit = max(1, min(2000, int(limit)))
        clamped_offset = max(0, int(offset))
        db = SQLiteDatabase(target)

        with db.read_connection() as connection:
            table_names = self._list_table_names(connection)
            if table_name not in table_names:
                raise ValueError(f"Unknown table '{table_name}' in {target.name}")

            columns, pk_cols = self._read_table_schema(connection, table_name)
            quoted_table = _quote_ident(table_name)
            use_rowid_pk = len(pk_cols) == 0

            where_sql = ""
            params: list[Any] = []
            cleaned_search = search.strip()
            if cleaned_search:
                searchable_cols = [col.name for col in columns if not col.is_blob]
                if searchable_cols:
                    escaped = (
                        cleaned_search.replace("\\", "\\\\")
                        .replace("%", "\\%")
                        .replace("_", "\\_")
                    )
                    like_val = f"%{escaped}%"
                    predicates = [
                        f"CAST({_quote_ident(col)} AS TEXT) LIKE ? ESCAPE '\\'"
                        for col in searchable_cols
                    ]
                    where_sql = " WHERE " + " OR ".join(predicates)
                    params.extend([like_val] * len(searchable_cols))

            count_row = connection.execute(
                f"SELECT COUNT(*) AS total FROM {quoted_table}{where_sql};",
                params,
            ).fetchone()
            total_rows = int(count_row["total"]) if count_row else 0

            select_cols = ", ".join(_quote_ident(col.name) for col in columns)
            if use_rowid_pk:
                select_expr = f"rowid AS __inspector_rowid__, {select_cols}"
            else:
                select_expr = select_cols

            raw_rows = connection.execute(
                f"SELECT {select_expr} FROM {quoted_table}{where_sql} LIMIT ? OFFSET ?;",
                [*params, clamped_limit, clamped_offset],
            ).fetchall()

            records: list[RowRecord] = []
            for raw in raw_rows:
                if use_rowid_pk:
                    pk_values: dict[str, Any] = {"rowid": raw["__inspector_rowid__"]}
                else:
                    pk_values = {col: raw[col] for col in pk_cols}

                values: dict[str, Any] = {}
                blob_summaries: dict[str, BlobSummary] = {}
                for col in columns:
                    val = raw[col.name]
                    if isinstance(val, (bytes, bytearray, memoryview)):
                        raw_bytes = bytes(val)
                        blob_summaries[col.name] = _summarize_blob(col.name, raw_bytes)
                        values[col.name] = None
                    else:
                        values[col.name] = val
                records.append(
                    RowRecord(
                        pk_values=pk_values,
                        values=values,
                        blob_summaries=blob_summaries,
                    )
                )

        return RowPage(
            table_name=table_name,
            columns=columns,
            rows=tuple(records),
            total_rows=total_rows,
            limit=clamped_limit,
            offset=clamped_offset,
        )

    @staticmethod
    def describe_editability(
        db_kind: str,
        table_name: str,
        column: ColumnInfo,
        row_values: Mapping[str, Any],
    ) -> EditabilityInfo:
        """Determine whether ``column`` on ``row_values`` may be safely edited."""
        _ = db_kind
        if table_name == "thumbnail_cache":
            return EditabilityInfo(
                editable=False,
                reason="Thumbnail cache is managed automatically; use Clear Thumbnail Cache instead.",
                expected_kind="readonly",
            )
        if column.is_pk:
            return EditabilityInfo(
                editable=False,
                reason="Primary key columns cannot be edited directly.",
                expected_kind="readonly",
            )
        if column.is_fk:
            return EditabilityInfo(
                editable=False,
                reason="Foreign key reference columns cannot be edited directly.",
                expected_kind="readonly",
            )
        if column.is_blob:
            return EditabilityInfo(
                editable=False,
                reason="Binary BLOB columns cannot be edited directly.",
                expected_kind="readonly",
            )
        if table_name == "themes" and bool(row_values.get("is_builtin")):
            return EditabilityInfo(
                editable=False,
                reason="Built-in themes are protected and cannot be modified.",
                expected_kind="readonly",
            )

        if column.is_json:
            return EditabilityInfo(
                editable=True,
                reason="Editable JSON value (validated before saving).",
                expected_kind="json",
            )
        if (table_name, column.name) in _BOOL_INT_COLUMNS:
            return EditabilityInfo(
                editable=True,
                reason="Editable boolean flag (0/1 or true/false).",
                expected_kind="bool",
            )
        upper_type = column.col_type.upper()
        if "INT" in upper_type:
            return EditabilityInfo(
                editable=True,
                reason="Editable integer value.",
                expected_kind="int",
            )
        if any(token in upper_type for token in ("REAL", "FLOA", "DOUB")):
            return EditabilityInfo(
                editable=True,
                reason="Editable floating-point value.",
                expected_kind="float",
            )
        return EditabilityInfo(
            editable=True,
            reason="Editable text value.",
            expected_kind="text",
        )

    @staticmethod
    def can_delete_row(
        db_kind: str,
        table_name: str,
        row_values: Mapping[str, Any],
    ) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for deleting a row from ``table_name``."""
        _ = db_kind
        if table_name == "project_meta" and row_values.get("key") == "settings":
            return False, "Core workspace 'settings' metadata row cannot be deleted."
        if table_name == "themes" and bool(row_values.get("is_builtin")):
            return False, "Built-in theme rows are protected and cannot be deleted."
        return True, "Row can be deleted (cascading foreign keys will apply)."

    @staticmethod
    def _build_pk_where(
        pk_cols: tuple[str, ...], pk_values: Mapping[str, Any]
    ) -> tuple[str, list[Any]]:
        if pk_cols:
            missing = [col for col in pk_cols if col not in pk_values]
            if missing:
                raise ValueError(f"Missing primary key values: {', '.join(missing)}")
            clauses = [f"{_quote_ident(col)} = ?" for col in pk_cols]
            return " AND ".join(clauses), [pk_values[col] for col in pk_cols]
        if "rowid" not in pk_values:
            raise ValueError("Missing rowid for keyless table operation.")
        return "rowid = ?", [pk_values["rowid"]]

    @staticmethod
    def _coerce_and_validate_value(
        table_name: str,
        pk_values: Mapping[str, Any],
        column: ColumnInfo,
        expected_kind: ExpectedValueKind,
        raw_value: Any,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Validate and coerce ``raw_value`` into a SQLite-ready value.

        Returns ``(db_value, validated_json_dict_or_none)``.
        """
        if raw_value is None:
            if column.not_null:
                raise ValueError(f"Column '{column.name}' cannot be NULL.")
            return None, None

        if expected_kind == "json":
            if isinstance(raw_value, str):
                text = raw_value.strip()
                if not text:
                    raise ValueError("JSON value cannot be empty.")
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON: {exc}") from exc
            else:
                parsed = raw_value

            validated_dict: dict[str, Any] | None = None
            try:
                if table_name == "app_prefs" and pk_values.get("key") == "app_settings":
                    if not isinstance(parsed, dict):
                        raise ValueError("app_settings must be a JSON object.")
                    validated = AppSettings.model_validate(parsed).model_dump(
                        mode="json"
                    )
                    validated_dict = validated
                    return json.dumps(validated), validated_dict

                if (
                    table_name == "app_prefs"
                    and pk_values.get("key") == "execution_provider"
                ):
                    if not isinstance(parsed, str) or (
                        parsed not in _VALID_EXECUTION_PROVIDERS
                    ):
                        allowed = ", ".join(sorted(_VALID_EXECUTION_PROVIDERS))
                        raise ValueError(
                            f"execution_provider must be one of: {allowed}"
                        )
                    return json.dumps(parsed), {"execution_provider": parsed}

                if (
                    table_name == "app_prefs"
                    and pk_values.get("key") == "active_theme_id"
                ):
                    if not isinstance(parsed, str) or not parsed.strip():
                        raise ValueError(
                            "active_theme_id must be a non-empty JSON string."
                        )
                    return json.dumps(parsed.strip()), None

                if table_name == "project_meta" and pk_values.get("key") == "settings":
                    if not isinstance(parsed, dict):
                        raise ValueError("project_meta.settings must be a JSON object.")
                    validated = ProjectSettings.model_validate(parsed).model_dump(
                        mode="json"
                    )
                    validated_dict = validated
                    return json.dumps(validated), validated_dict

                if table_name == "jobs" and column.name == "export_profile_json":
                    if not isinstance(parsed, dict):
                        raise ValueError("export_profile_json must be a JSON object.")
                    validated = ExportProfile.model_validate(parsed).model_dump(
                        mode="json"
                    )
                    validated_dict = validated
                    return json.dumps(validated), validated_dict

                if table_name == "themes" and column.name == "tokens_json":
                    if not isinstance(parsed, dict):
                        raise ValueError("tokens_json must be a JSON object.")
                    validated = ThemeTokens.model_validate(parsed).model_dump(
                        mode="json"
                    )
                    validated_dict = validated
                    return json.dumps(validated), validated_dict

                if table_name == "detected_faces" and column.name == "bbox_json":
                    if not isinstance(parsed, list) or len(parsed) != 4:
                        raise ValueError("bbox_json must be a list of 4 numbers.")
                    coords: list[float] = []
                    for item in parsed:
                        if isinstance(item, bool) or not isinstance(item, (int, float)):
                            raise ValueError("bbox_json elements must be numbers.")
                        fval = float(item)
                        if not math.isfinite(fval):
                            raise ValueError("bbox_json elements must be finite.")
                        coords.append(fval)
                    return json.dumps(coords), None
            except ValidationError as exc:
                first_err = exc.errors()[0] if exc.errors() else {"msg": str(exc)}
                loc = ".".join(str(p) for p in first_err.get("loc", ()))
                msg = str(first_err.get("msg", str(exc)))
                detail = f"{loc}: {msg}" if loc else msg
                raise ValueError(f"Schema validation failed ({detail})") from exc

            return json.dumps(parsed), None

        if expected_kind == "bool":
            if isinstance(raw_value, bool):
                return int(raw_value), None
            if isinstance(raw_value, int) and raw_value in (0, 1):
                return raw_value, None
            if isinstance(raw_value, str):
                lowered = raw_value.strip().lower()
                if lowered in ("1", "true", "yes", "on"):
                    return 1, None
                if lowered in ("0", "false", "no", "off"):
                    return 0, None
            raise ValueError(
                f"Column '{column.name}' expects a boolean (true/false or 0/1)."
            )

        if expected_kind == "int":
            if isinstance(raw_value, bool):
                raise ValueError(f"Column '{column.name}' expects an integer.")
            if isinstance(raw_value, int):
                int_val: int | None = raw_value
            elif isinstance(raw_value, str):
                stripped = raw_value.strip()
                if not stripped:
                    if not column.not_null:
                        return None, None
                    raise ValueError(f"Column '{column.name}' expects an integer.")
                try:
                    int_val = int(stripped)
                except ValueError as exc:
                    raise ValueError(
                        f"Column '{column.name}' expects an integer."
                    ) from exc
            else:
                raise ValueError(f"Column '{column.name}' expects an integer.")
            DatabaseInspectorService._validate_scalar_domain(
                table_name, column.name, int_val
            )
            return int_val, None

        if expected_kind == "float":
            if isinstance(raw_value, bool):
                raise ValueError(f"Column '{column.name}' expects a number.")
            if isinstance(raw_value, (int, float)):
                fval = float(raw_value)
                if not math.isfinite(fval):
                    raise ValueError(f"Column '{column.name}' must be finite.")
            elif isinstance(raw_value, str):
                stripped = raw_value.strip()
                if not stripped:
                    if not column.not_null:
                        return None, None
                    raise ValueError(f"Column '{column.name}' expects a number.")
                try:
                    fval = float(stripped)
                except ValueError as exc:
                    raise ValueError(
                        f"Column '{column.name}' expects a number."
                    ) from exc
                if not math.isfinite(fval):
                    raise ValueError(f"Column '{column.name}' must be finite.")
            else:
                raise ValueError(f"Column '{column.name}' expects a number.")
            DatabaseInspectorService._validate_scalar_domain(
                table_name, column.name, fval
            )
            return fval, None

        text_val = str(raw_value)
        DatabaseInspectorService._validate_scalar_domain(
            table_name, column.name, text_val
        )
        return text_val, None

    @staticmethod
    def _validate_scalar_domain(
        table_name: str, column_name: str, value: Any
    ) -> None:
        """Enforce domain enum and numeric range invariants on scalar column edits."""
        if table_name == "jobs":
            if column_name == "status" and value not in _VALID_JOB_STATUSES:
                allowed = ", ".join(sorted(_VALID_JOB_STATUSES))
                raise ValueError(f"jobs.status must be one of: {allowed}")
            if column_name == "progress" and not (0.0 <= float(value) <= 1.0):
                raise ValueError("jobs.progress must be between 0.0 and 1.0.")
        elif table_name == "timeline_transitions":
            if column_name == "kind" and value not in _VALID_TRANSITION_KINDS:
                allowed = ", ".join(sorted(_VALID_TRANSITION_KINDS))
                raise ValueError(f"timeline_transitions.kind must be one of: {allowed}")
            if column_name == "duration_frames" and int(value) < 1:
                raise ValueError("timeline_transitions.duration_frames must be >= 1.")
        elif table_name == "timeline_clips":
            if column_name == "duration_frames" and int(value) < 1:
                raise ValueError("timeline_clips.duration_frames must be >= 1.")
            if (
                column_name
                in ("timeline_start_frame", "source_in_frame", "source_out_frame")
                and int(value) < 0
            ):
                raise ValueError(f"timeline_clips.{column_name} must be >= 0.")
            if column_name == "volume" and float(value) < 0.0:
                raise ValueError("timeline_clips.volume must be >= 0.0.")
        elif table_name == "persons":
            if column_name == "match_threshold" and not (0.0 <= float(value) <= 1.0):
                raise ValueError("persons.match_threshold must be between 0.0 and 1.0.")
        elif table_name == "keyframes":
            if (
                column_name == "interpolation"
                and value not in _VALID_KEYFRAME_INTERPOLATIONS
            ):
                allowed = ", ".join(sorted(_VALID_KEYFRAME_INTERPOLATIONS))
                raise ValueError(f"keyframes.interpolation must be one of: {allowed}")

    def update_cell(
        self,
        db_path: Path,
        table_name: str,
        pk_values: Mapping[str, Any],
        column_name: str,
        raw_value: Any,
    ) -> Any:
        """Validate and persist a single cell edit inside a SQLite transaction."""
        target = self._require_existing_db(db_path)
        db = SQLiteDatabase(target)

        with db.transaction() as connection:
            table_names = self._list_table_names(connection)
            if table_name not in table_names:
                raise ValueError(f"Unknown table '{table_name}'")
            db_kind = self._infer_db_kind(set(table_names))
            columns, pk_cols = self._read_table_schema(connection, table_name)
            col_by_name = {col.name: col for col in columns}
            column = col_by_name.get(column_name)
            if column is None:
                raise ValueError(
                    f"Unknown column '{column_name}' on table '{table_name}'"
                )

            quoted_table = _quote_ident(table_name)
            where_clause, pk_params = self._build_pk_where(pk_cols, pk_values)
            existing_row = connection.execute(
                f"SELECT * FROM {quoted_table} WHERE {where_clause};",
                pk_params,
            ).fetchone()
            if existing_row is None:
                raise ValueError("Target row no longer exists in the database.")

            row_dict = {col.name: existing_row[col.name] for col in columns}
            policy = self.describe_editability(db_kind, table_name, column, row_dict)
            if not policy.editable:
                raise ValueError(policy.reason)

            db_value, validated_json = self._coerce_and_validate_value(
                table_name=table_name,
                pk_values=pk_values,
                column=column,
                expected_kind=policy.expected_kind,
                raw_value=raw_value,
            )

            connection.execute(
                f"UPDATE {quoted_table} SET {_quote_ident(column_name)} = ? WHERE {where_clause};",
                [db_value, *pk_params],
            )

            # Keep app_settings and standalone execution_provider preference synchronized.
            if (
                table_name == "app_prefs"
                and pk_values.get("key") == "app_settings"
                and validated_json is not None
                and "execution_provider" in validated_json
            ):
                connection.execute(
                    """
                    INSERT INTO app_prefs (key, value_json) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                    """,
                    (
                        "execution_provider",
                        json.dumps(validated_json["execution_provider"]),
                    ),
                )
            elif (
                table_name == "app_prefs"
                and pk_values.get("key") == "execution_provider"
                and validated_json is not None
                and "execution_provider" in validated_json
            ):
                settings_row = connection.execute(
                    "SELECT value_json FROM app_prefs WHERE key = 'app_settings'"
                ).fetchone()
                if settings_row is not None:
                    try:
                        current_settings = AppSettings.model_validate_json(
                            settings_row["value_json"]
                        )
                    except ValidationError:
                        current_settings = AppSettings()
                    synced = current_settings.model_copy(
                        update={
                            "execution_provider": validated_json["execution_provider"]
                        }
                    )
                    connection.execute(
                        "UPDATE app_prefs SET value_json = ? WHERE key = 'app_settings'",
                        (json.dumps(synced.model_dump(mode="json")),),
                    )

        return db_value

    def delete_row(
        self,
        db_path: Path,
        table_name: str,
        pk_values: Mapping[str, Any],
    ) -> bool:
        """Delete a non-protected row by primary key inside a foreign-key transaction."""
        target = self._require_existing_db(db_path)
        db = SQLiteDatabase(target)

        with db.transaction() as connection:
            table_names = self._list_table_names(connection)
            if table_name not in table_names:
                raise ValueError(f"Unknown table '{table_name}'")
            db_kind = self._infer_db_kind(set(table_names))
            columns, pk_cols = self._read_table_schema(connection, table_name)
            quoted_table = _quote_ident(table_name)
            where_clause, pk_params = self._build_pk_where(pk_cols, pk_values)

            existing_row = connection.execute(
                f"SELECT * FROM {quoted_table} WHERE {where_clause};",
                pk_params,
            ).fetchone()
            if existing_row is None:
                return False

            row_dict = {col.name: existing_row[col.name] for col in columns}
            allowed, reason = self.can_delete_row(db_kind, table_name, row_dict)
            if not allowed:
                raise ValueError(reason)

            cursor = connection.execute(
                f"DELETE FROM {quoted_table} WHERE {where_clause};",
                pk_params,
            )
            return cursor.rowcount > 0

    def clear_thumbnail_cache(self, db_path: Path) -> int:
        """Remove all rows from ``thumbnail_cache`` in a workspace ``.viso`` DB."""
        target = self._require_existing_db(db_path)
        db = SQLiteDatabase(target)
        with db.transaction() as connection:
            table_names = self._list_table_names(connection)
            if "thumbnail_cache" not in table_names:
                return 0
            cursor = connection.execute("DELETE FROM thumbnail_cache;")
            return int(cursor.rowcount)

    def reset_workspace_ui_layout(self, db_path: Path) -> bool:
        """Clear persisted Qt dock layout (``ui_layout_b64``) inside ``project_meta``."""
        target = self._require_existing_db(db_path)
        db = SQLiteDatabase(target)
        with db.transaction() as connection:
            table_names = self._list_table_names(connection)
            if "project_meta" not in table_names:
                return False
            row = connection.execute(
                "SELECT value_json FROM project_meta WHERE key = 'settings'"
            ).fetchone()
            if row is None:
                return False
            settings = ProjectSettings.model_validate_json(row["value_json"])
            updated = settings.model_copy(
                update={"ui_layout_b64": None, "ui_layout_state": None}
            )
            connection.execute(
                "UPDATE project_meta SET value_json = ? WHERE key = 'settings'",
                (updated.model_dump_json(),),
            )
            return True

    def vacuum_database(self, db_path: Path) -> tuple[int, int]:
        """Checkpoint WAL and run ``VACUUM`` to reclaim disk space.

        Returns ``(total_bytes_before, total_bytes_after)``.
        """
        target = self._require_existing_db(db_path)
        before_main, before_wal = _db_file_sizes(target)
        before_total = before_main + before_wal

        connection = sqlite3.connect(
            str(target), timeout=15.0, isolation_level=None
        )
        try:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            connection.execute("VACUUM;")
        finally:
            connection.close()

        after_main, after_wal = _db_file_sizes(target)
        return before_total, after_main + after_wal

    def export_readable_json(self, db_path: Path, output_path: Path) -> Path:
        """Export an entire SQLite database into a human-readable JSON snapshot.

        Nested ``*_json`` columns are decoded into real JSON structures and binary
        BLOB columns are replaced with compact descriptive metadata objects.
        """
        target = self._require_existing_db(db_path)
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        overview = self.inspect_overview(target)
        tables_payload: dict[str, list[dict[str, Any]]] = {}

        db = SQLiteDatabase(target)
        with db.read_connection() as connection:
            for table in overview.tables:
                quoted_table = _quote_ident(table.name)
                rows = connection.execute(f"SELECT * FROM {quoted_table};").fetchall()
                exported_rows: list[dict[str, Any]] = []
                for row in rows:
                    entry: dict[str, Any] = {}
                    for col in table.columns:
                        val = row[col.name]
                        if isinstance(val, (bytes, bytearray, memoryview)):
                            blob = _summarize_blob(col.name, bytes(val))
                            entry[col.name] = {
                                "__blob__": True,
                                "bytes": blob.byte_length,
                                "kind": blob.kind,
                                "summary": blob.summary_text,
                            }
                        elif col.is_json and isinstance(val, str):
                            try:
                                entry[col.name] = json.loads(val)
                            except json.JSONDecodeError:
                                entry[col.name] = val
                        else:
                            entry[col.name] = val
                    exported_rows.append(entry)
                tables_payload[table.name] = exported_rows

        document: dict[str, Any] = {
            "_meta": {
                "source_path": str(target),
                "db_kind": overview.db_kind,
                "schema_version": overview.schema_version,
                "file_size_bytes": overview.file_size_bytes,
                "wal_size_bytes": overview.wal_size_bytes,
                "exported_at": utc_now_iso(),
            },
            "tables": tables_payload,
        }

        tmp_path = out_file.with_suffix(f"{out_file.suffix}.tmp")
        tmp_path.write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(out_file)
        return out_file
