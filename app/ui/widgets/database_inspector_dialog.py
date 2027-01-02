"""Non-modal Database Inspector & Safe Editor window for Settings and Workspaces."""

from __future__ import annotations

import base64
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.paths import get_workspaces_dir
from app.storage.inspector import (
    BlobSummary,
    ColumnInfo,
    DatabaseInspectorService,
    DatabaseOverview,
    EditabilityInfo,
    RowPage,
    RowRecord,
    format_byte_size,
)
from app.ui.widgets.responsive_layout import ElidedLabel

InspectorMode = Literal["workspace", "settings"]

_MAX_CELL_PREVIEW_CHARS = 140
_PAGE_SIZE = 500


def _same_path(first: Path | None, second: Path | None) -> bool:
    if first is None or second is None:
        return False
    try:
        return first.resolve() == second.resolve()
    except OSError:
        return str(first) == str(second)


def _format_cell_preview(
    column: ColumnInfo,
    value: Any,
    blob: BlobSummary | None,
) -> tuple[str, bool]:
    """Return ``(display_text, is_muted)`` for a grid cell."""
    if blob is not None:
        return f"<{blob.summary_text}>", True
    if value is None:
        return "NULL", True
    if column.is_json and isinstance(value, str):
        try:
            compact = json.dumps(json.loads(value), ensure_ascii=False)
        except json.JSONDecodeError:
            compact = value
        if len(compact) > _MAX_CELL_PREVIEW_CHARS:
            return compact[: _MAX_CELL_PREVIEW_CHARS - 1] + "…", False
        return compact, False
    text = str(value).replace("\r", " ").replace("\n", " ")
    if len(text) > _MAX_CELL_PREVIEW_CHARS:
        return text[: _MAX_CELL_PREVIEW_CHARS - 1] + "…", False
    return text, False


def _format_editor_value(column: ColumnInfo, value: Any) -> str:
    """Format a scalar or JSON cell value for the right-hand inspector editor."""
    if value is None:
        return ""
    if column.is_json and isinstance(value, str):
        try:
            parsed = json.loads(value)
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            return value
    return str(value)


def _format_pk_summary(pk_values: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in pk_values.items())


class DatabaseInspectorDialog(QtWidgets.QDialog):
    """Inspects and safely edits ``settings/app_data.db`` and ``workspaces/*.viso``."""

    settings_db_modified = QtCore.Signal()
    workspace_db_modified = QtCore.Signal(object)
    open_workspace_requested = QtCore.Signal(object)
    ui_layout_reset = QtCore.Signal(object)
    geometry_saved = QtCore.Signal(str)

    def __init__(
        self,
        app_db_path: Path,
        active_workspace_path: Path | None = None,
        is_export_running_fn: Callable[[], bool] | None = None,
        parent: QtWidgets.QWidget | None = None,
        workspaces_dir: Path | None = None,
        initial_geometry_b64: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Database Inspector")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinMaxButtonsHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.resize(1160, 720)

        self._service = DatabaseInspectorService()
        self._app_db_path = Path(app_db_path)
        self._active_workspace_path = (
            Path(active_workspace_path) if active_workspace_path is not None else None
        )
        self._workspaces_dir = Path(workspaces_dir) if workspaces_dir else None
        self._is_export_running_fn = is_export_running_fn
        self._custom_workspace_paths: list[Path] = []

        self._mode: InspectorMode = "workspace"
        self._last_workspace_path: Path | None = self._active_workspace_path
        self._current_db_path: Path | None = None
        self._overview: DatabaseOverview | None = None
        self._current_table: str | None = None
        self._current_page: RowPage | None = None
        self._page_offset = 0
        self._selected_row_idx = -1
        self._selected_col_idx = -1
        self._selected_editability: EditabilityInfo | None = None
        self._original_editor_text = ""
        self._original_is_null = False
        self._edit_mode = False
        self._loading_editor = False

        self._build_ui()
        if initial_geometry_b64:
            try:
                self.restoreGeometry(base64.b64decode(initial_geometry_b64))
            except Exception:
                pass
        self._populate_workspace_combo(select_path=self._active_workspace_path)
        self._load_current_database()

    # --- Public API -----------------------------------------------------------

    @property
    def edit_mode_enabled(self) -> bool:
        """Return ``True`` when Edit Mode is unlocked."""
        return self._edit_mode

    @property
    def current_db_path(self) -> Path | None:
        """Return the SQLite file currently open in the inspector."""
        return self._current_db_path

    def set_active_workspace(self, workspace_path: Path | None) -> None:
        """Update the workspace currently active in the main application."""
        previous_active = self._active_workspace_path
        self._active_workspace_path = (
            Path(workspace_path) if workspace_path is not None else None
        )
        keep_selection = (
            self._active_workspace_path
            if _same_path(self._current_db_path, previous_active)
            else self._current_db_path
        )
        self._populate_workspace_combo(select_path=keep_selection)
        if self._mode == "workspace":
            self._load_current_database()

    def show_mode(self, mode: InspectorMode = "workspace") -> None:
        """Switch to Workspaces or Settings tab, refresh, and raise the window."""
        target_index = 0 if mode == "workspace" else 1
        if self._mode_tabs.currentIndex() != target_index:
            self._mode_tabs.setCurrentIndex(target_index)
        else:
            self.refresh()
        self.show()
        self.raise_()
        self.activateWindow()

    def set_edit_mode(self, enabled: bool) -> None:
        """Programmatically toggle Read-Only vs. Edit Mode."""
        self._edit_toggle_btn.setChecked(bool(enabled))

    def select_table(self, table_name: str) -> bool:
        """Select a table in the left list by name."""
        for idx in range(self._table_list.count()):
            item = self._table_list.item(idx)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == table_name:
                self._table_list.setCurrentRow(idx)
                return True
        return False

    def refresh(self) -> None:
        """Reload workspace list, schema overview, and current table rows."""
        if self._mode == "workspace":
            self._populate_workspace_combo(select_path=self._current_db_path)
        self._load_current_database(preserve_table=self._current_table)

    def sync_export_state(self) -> None:
        """Refresh edit controls when an active export starts or finishes."""
        self._update_edit_controls()

    def export_current_to_json(self, output_path: Path) -> Path:
        """Export the currently inspected SQLite database to readable JSON."""
        if self._current_db_path is None:
            raise ValueError("No database selected.")
        out = self._service.export_readable_json(self._current_db_path, output_path)
        self._set_status(f"Exported readable JSON to {out.name}")
        return out

    # --- UI Construction ------------------------------------------------------

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Top mode switcher anchored cleanly above a crisp 1px divider
        tabs_wrap = QtWidgets.QWidget(self)
        tabs_layout = QtWidgets.QVBoxLayout(tabs_wrap)
        tabs_layout.setContentsMargins(0, 0, 0, 0)
        tabs_layout.setSpacing(0)

        self._mode_tabs = QtWidgets.QTabBar(tabs_wrap)
        self._mode_tabs.setExpanding(False)
        self._mode_tabs.setDrawBase(False)
        self._mode_tabs.setUsesScrollButtons(False)
        self._mode_tabs.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mode_tabs.addTab("Workspaces (.viso)")
        self._mode_tabs.addTab("Settings (app_data.db)")
        self._mode_tabs.currentChanged.connect(self._on_mode_tab_changed)
        tabs_layout.addWidget(self._mode_tabs, alignment=Qt.AlignmentFlag.AlignLeft)

        tabs_divider = QtWidgets.QFrame(tabs_wrap)
        tabs_divider.setProperty("role", "inspector_divider")
        tabs_layout.addWidget(tabs_divider)
        root.addWidget(tabs_wrap)

        # Workspace selector bar (shown on Workspaces tab)
        self._workspace_bar = QtWidgets.QWidget(self)
        ws_layout = QtWidgets.QHBoxLayout(self._workspace_bar)
        ws_layout.setContentsMargins(0, 0, 0, 0)
        ws_layout.setSpacing(6)
        ws_layout.addWidget(QtWidgets.QLabel("Workspace:"))

        self._workspace_combo = QtWidgets.QComboBox(self._workspace_bar)
        self._workspace_combo.currentIndexChanged.connect(self._on_workspace_selected)
        ws_layout.addWidget(self._workspace_combo, stretch=1)

        browse_ws_btn = QtWidgets.QPushButton("Browse .viso...", self._workspace_bar)
        browse_ws_btn.clicked.connect(self._on_browse_workspace)
        ws_layout.addWidget(browse_ws_btn)

        self._open_in_app_btn = QtWidgets.QPushButton(
            "Open in App", self._workspace_bar
        )
        self._open_in_app_btn.setToolTip(
            "Switch the main window to open this workspace file"
        )
        self._open_in_app_btn.clicked.connect(self._on_open_in_app)
        ws_layout.addWidget(self._open_in_app_btn)
        root.addWidget(self._workspace_bar)

        # Settings info hint bar (shown on Settings tab)
        self._settings_hint_bar = QtWidgets.QLabel(
            "Global application settings stored in settings/app_data.db. "
            "Themes are stored separately as human-readable JSON files in themes/.",
            self,
        )
        self._settings_hint_bar.setProperty("role", "muted")
        self._settings_hint_bar.setWordWrap(True)
        self._settings_hint_bar.hide()
        root.addWidget(self._settings_hint_bar)

        # Shared DB info & actions header strip
        header_row = QtWidgets.QHBoxLayout()
        header_row.setSpacing(6)

        self._path_label = ElidedLabel(
            "No database loaded", Qt.TextElideMode.ElideMiddle, self
        )
        header_row.addWidget(self._path_label, stretch=1)

        self._meta_label = QtWidgets.QLabel("", self)
        self._meta_label.setProperty("role", "muted")
        header_row.addWidget(self._meta_label)

        refresh_btn = QtWidgets.QPushButton("Refresh", self)
        refresh_btn.clicked.connect(self.refresh)
        header_row.addWidget(refresh_btn)

        open_folder_btn = QtWidgets.QPushButton("Open Folder", self)
        open_folder_btn.clicked.connect(self._on_open_folder)
        header_row.addWidget(open_folder_btn)

        export_json_btn = QtWidgets.QPushButton("Export JSON...", self)
        export_json_btn.setToolTip(
            "Dump this SQLite database to a readable pretty-printed JSON file"
        )
        export_json_btn.clicked.connect(self._on_export_json)
        header_row.addWidget(export_json_btn)

        self._edit_toggle_btn = QtWidgets.QToolButton(self)
        self._edit_toggle_btn.setText("Read-Only")
        self._edit_toggle_btn.setCheckable(True)
        self._edit_toggle_btn.setChecked(False)
        self._edit_toggle_btn.setProperty("role", "danger_toggle")
        self._edit_toggle_btn.setToolTip(
            "Unlock validated direct editing for non-key, non-BLOB database fields"
        )
        self._edit_toggle_btn.toggled.connect(self._on_edit_mode_toggled)
        header_row.addWidget(self._edit_toggle_btn)
        root.addLayout(header_row)

        # Warning banner visible only while Edit Mode is ON
        self._edit_banner = QtWidgets.QLabel("", self)
        self._edit_banner.setProperty("role", "warning")
        self._edit_banner.setWordWrap(True)
        self._edit_banner.hide()
        root.addWidget(self._edit_banner)

        # Main 3-pane splitter
        splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(6)
        splitter.setChildrenCollapsible(False)

        # Left pane: Tables list + maintenance controls
        left_pane = QtWidgets.QWidget(splitter)
        left_layout = QtWidgets.QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        left_layout.addWidget(QtWidgets.QLabel("Tables"))

        self._table_list = QtWidgets.QListWidget(left_pane)
        self._table_list.setProperty("role", "inspector_list")
        self._table_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._table_list.currentItemChanged.connect(self._on_table_selected)
        left_layout.addWidget(self._table_list, stretch=1)

        maint_box = QtWidgets.QGroupBox("Maintenance", left_pane)
        maint_layout = QtWidgets.QVBoxLayout(maint_box)
        maint_layout.setContentsMargins(6, 6, 6, 6)
        maint_layout.setSpacing(4)

        self._reset_layout_btn = QtWidgets.QPushButton("Reset UI Layout", maint_box)
        self._reset_layout_btn.setToolTip(
            "Clears the saved window & dock arrangement (ui_layout_b64) in "
            "project_meta.settings and immediately restores the default panel "
            "layout when this workspace is active."
        )
        self._reset_layout_btn.clicked.connect(
            lambda _checked=False: self._on_reset_ui_layout(confirm=True)
        )
        maint_layout.addWidget(self._reset_layout_btn)

        self._clear_thumbs_btn = QtWidgets.QPushButton(
            "Clear Thumbnail Cache", maint_box
        )
        self._clear_thumbs_btn.setToolTip(
            "Deletes all cached video/image preview thumbnails from the "
            "thumbnail_cache table to free space or fix stale previews. "
            "Thumbnails regenerate automatically as needed."
        )
        self._clear_thumbs_btn.clicked.connect(
            lambda _checked=False: self._on_clear_thumbnail_cache(confirm=True)
        )
        maint_layout.addWidget(self._clear_thumbs_btn)

        self._vacuum_btn = QtWidgets.QPushButton("Compact DB (VACUUM)", maint_box)
        self._vacuum_btn.setToolTip(
            "Flushes the SQLite WAL journal and rebuilds the database file "
            "locally on disk (VACUUM) to reclaim unused space after deleting "
            "rows or clearing thumbnails."
        )
        self._vacuum_btn.clicked.connect(self._on_vacuum_db)
        maint_layout.addWidget(self._vacuum_btn)
        left_layout.addWidget(maint_box)

        # Center pane: Filter, rows table, pagination, delete row
        center_pane = QtWidgets.QWidget(splitter)
        center_layout = QtWidgets.QVBoxLayout(center_pane)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(6)

        filter_row = QtWidgets.QHBoxLayout()
        filter_row.setSpacing(4)
        self._search_edit = QtWidgets.QLineEdit(center_pane)
        self._search_edit.setPlaceholderText("Filter rows...")
        self._search_edit.textChanged.connect(self._on_search_changed)
        filter_row.addWidget(self._search_edit, stretch=1)

        clear_search_btn = QtWidgets.QPushButton("Clear", center_pane)
        clear_search_btn.clicked.connect(self._search_edit.clear)
        filter_row.addWidget(clear_search_btn)

        self._prev_page_btn = QtWidgets.QPushButton("Prev", center_pane)
        self._prev_page_btn.clicked.connect(self._on_prev_page)
        filter_row.addWidget(self._prev_page_btn)

        self._page_label = QtWidgets.QLabel("0 rows", center_pane)
        self._page_label.setProperty("role", "muted")
        filter_row.addWidget(self._page_label)

        self._next_page_btn = QtWidgets.QPushButton("Next", center_pane)
        self._next_page_btn.clicked.connect(self._on_next_page)
        filter_row.addWidget(self._next_page_btn)
        center_layout.addLayout(filter_row)

        self._table_widget = QtWidgets.QTableWidget(center_pane)
        self._table_widget.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._table_widget.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self._table_widget.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectItems
        )
        self._table_widget.setAlternatingRowColors(True)
        self._table_widget.setWordWrap(False)
        self._table_widget.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._table_widget.verticalHeader().setVisible(False)
        self._table_widget.verticalHeader().setDefaultSectionSize(26)
        self._table_widget.horizontalHeader().setStretchLastSection(True)
        self._table_widget.horizontalHeader().setHighlightSections(False)
        self._table_widget.currentCellChanged.connect(self._on_grid_cell_changed)
        center_layout.addWidget(self._table_widget, stretch=1)

        row_actions = QtWidgets.QHBoxLayout()
        self._table_hint_label = QtWidgets.QLabel(
            "Select a cell to inspect its full value.", center_pane
        )
        self._table_hint_label.setProperty("role", "muted")
        row_actions.addWidget(self._table_hint_label, stretch=1)

        self._delete_row_btn = QtWidgets.QPushButton("Delete Selected Row", center_pane)
        self._delete_row_btn.clicked.connect(
            lambda _checked=False: self.delete_selected_row(confirm=True)
        )
        row_actions.addWidget(self._delete_row_btn)
        center_layout.addLayout(row_actions)

        # Right pane: Cell / Value inspector & safe editor
        right_pane = QtWidgets.QWidget(splitter)
        right_layout = QtWidgets.QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        right_layout.addWidget(QtWidgets.QLabel("Cell Inspector & Editor"))

        meta_card = QtWidgets.QFrame(right_pane)
        meta_card.setProperty("role", "card")
        meta_form = QtWidgets.QFormLayout(meta_card)
        meta_form.setContentsMargins(8, 6, 8, 6)
        meta_form.setSpacing(4)
        self._field_title_label = QtWidgets.QLabel("—", meta_card)
        self._field_title_label.setWordWrap(True)
        self._field_title_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._field_pk_label = QtWidgets.QLabel("—", meta_card)
        self._field_pk_label.setProperty("role", "mono")
        self._field_pk_label.setWordWrap(True)
        self._field_pk_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._field_policy_label = QtWidgets.QLabel("—", meta_card)
        self._field_policy_label.setProperty("role", "muted")
        self._field_policy_label.setWordWrap(True)
        meta_form.addRow("Field:", self._field_title_label)
        meta_form.addRow("Key:", self._field_pk_label)
        meta_form.addRow("Policy:", self._field_policy_label)
        right_layout.addWidget(meta_card)

        self._inspector_stack = QtWidgets.QStackedWidget(right_pane)

        # Page 0: Text / JSON / Scalar editor
        text_page = QtWidgets.QWidget(self._inspector_stack)
        text_layout = QtWidgets.QVBoxLayout(text_page)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(6)

        self._value_editor = QtWidgets.QPlainTextEdit(text_page)
        self._value_editor.setProperty("role", "mono")
        self._value_editor.setReadOnly(True)
        self._value_editor.textChanged.connect(self._on_editor_text_changed)
        text_layout.addWidget(self._value_editor, stretch=1)

        self._set_null_cb = QtWidgets.QCheckBox("Set value to NULL", text_page)
        self._set_null_cb.toggled.connect(self._on_null_checkbox_toggled)
        self._set_null_cb.hide()
        text_layout.addWidget(self._set_null_cb)

        self._error_label = QtWidgets.QLabel("", text_page)
        self._error_label.setProperty("role", "warning")
        self._error_label.setWordWrap(True)
        self._error_label.hide()
        text_layout.addWidget(self._error_label)

        editor_btns = QtWidgets.QHBoxLayout()
        copy_btn = QtWidgets.QPushButton("Copy", text_page)
        copy_btn.clicked.connect(self._on_copy_value)
        editor_btns.addWidget(copy_btn)
        editor_btns.addStretch(1)

        self._revert_btn = QtWidgets.QPushButton("Revert", text_page)
        self._revert_btn.clicked.connect(self._on_revert_edit)
        editor_btns.addWidget(self._revert_btn)

        self._apply_btn = QtWidgets.QPushButton("Apply Change", text_page)
        self._apply_btn.clicked.connect(lambda _c=False: self.apply_current_edit())
        editor_btns.addWidget(self._apply_btn)
        text_layout.addLayout(editor_btns)
        self._inspector_stack.addWidget(text_page)

        # Page 1: Binary BLOB preview
        blob_page = QtWidgets.QWidget(self._inspector_stack)
        blob_layout = QtWidgets.QVBoxLayout(blob_page)
        blob_layout.setContentsMargins(0, 0, 0, 0)
        blob_layout.setSpacing(8)

        self._blob_preview_label = QtWidgets.QLabel(blob_page)
        self._blob_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._blob_preview_label.setMinimumHeight(180)
        self._blob_preview_label.setProperty("role", "card")
        blob_layout.addWidget(self._blob_preview_label)

        self._blob_info_label = QtWidgets.QLabel("", blob_page)
        self._blob_info_label.setProperty("role", "mono")
        self._blob_info_label.setWordWrap(True)
        self._blob_info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        blob_layout.addWidget(self._blob_info_label)
        blob_layout.addStretch(1)
        self._inspector_stack.addWidget(blob_page)

        right_layout.addWidget(self._inspector_stack, stretch=1)

        splitter.addWidget(left_pane)
        splitter.addWidget(center_pane)
        splitter.addWidget(right_pane)
        splitter.setSizes([220, 520, 400])
        root.addWidget(splitter, stretch=1)

        # Footer status line
        self._status_label = QtWidgets.QLabel("Ready (Read-Only mode)", self)
        self._status_label.setProperty("role", "muted")
        root.addWidget(self._status_label)

        self._update_edit_controls()

    # --- Mode & Workspace Selection -------------------------------------------

    def _is_active_export_blocking(self) -> bool:
        """Return ``True`` if direct export is active on the currently inspected DB."""
        if self._is_export_running_fn is None or not self._is_export_running_fn():
            return False
        return _same_path(self._current_db_path, self._active_workspace_path)

    def _populate_workspace_combo(self, select_path: Path | None = None) -> None:
        self._workspace_combo.blockSignals(True)
        self._workspace_combo.clear()

        candidates: list[Path] = []
        seen_resolved: set[str] = set()

        def _append_unique(path: Path | None) -> None:
            if path is None or not path.is_file():
                return
            try:
                key = str(path.resolve()).lower()
            except OSError:
                key = str(path).lower()
            if key not in seen_resolved:
                seen_resolved.add(key)
                candidates.append(path)

        _append_unique(self._active_workspace_path)
        for ws in self._service.list_workspace_files(self._workspaces_dir):
            _append_unique(ws)
        for custom in self._custom_workspace_paths:
            _append_unique(custom)

        selected_idx = 0
        for idx, path in enumerate(candidates):
            suffix = (
                " (Active)" if _same_path(path, self._active_workspace_path) else ""
            )
            label = f"{path.name}{suffix}"
            self._workspace_combo.addItem(label, str(path))
            if select_path is not None and _same_path(path, select_path):
                selected_idx = idx

        if self._workspace_combo.count() > 0:
            self._workspace_combo.setCurrentIndex(selected_idx)
        self._workspace_combo.blockSignals(False)

    def _on_mode_tab_changed(self, tab_index: int) -> None:
        if self._mode == "workspace" and self._current_db_path is not None:
            self._last_workspace_path = self._current_db_path
        self._mode = "workspace" if tab_index == 0 else "settings"
        self._workspace_bar.setVisible(self._mode == "workspace")
        self._settings_hint_bar.setVisible(self._mode == "settings")
        self._page_offset = 0
        self._search_edit.blockSignals(True)
        self._search_edit.clear()
        self._search_edit.blockSignals(False)
        if self._mode == "workspace":
            preferred_ws = (
                self._last_workspace_path
                if self._last_workspace_path is not None
                and self._last_workspace_path.is_file()
                else self._active_workspace_path
            )
            self._populate_workspace_combo(select_path=preferred_ws)
        self._load_current_database()

    def _on_workspace_selected(self, _index: int) -> None:
        if self._mode == "workspace":
            self._page_offset = 0
            data = self._workspace_combo.currentData()
            if isinstance(data, str) and data:
                self._last_workspace_path = Path(data)
            self._load_current_database()

    def _on_browse_workspace(self) -> None:
        start_dir = str(self._workspaces_dir or get_workspaces_dir())
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Inspect Workspace Database",
            start_dir,
            "VisoMaster Workspace (*.viso);;SQLite Databases (*.db *.sqlite);;All Files (*.*)",
        )
        if not selected:
            return
        picked = Path(selected)
        if picked not in self._custom_workspace_paths:
            self._custom_workspace_paths.append(picked)
        self._populate_workspace_combo(select_path=picked)
        self._load_current_database()

    def _on_open_in_app(self) -> None:
        if self._current_db_path is not None and self._current_db_path.is_file():
            self.open_workspace_requested.emit(self._current_db_path)

    # --- Database Loading -----------------------------------------------------

    def _resolve_target_db_path(self) -> Path | None:
        if self._mode == "settings":
            return self._app_db_path
        data = self._workspace_combo.currentData()
        if isinstance(data, str) and data:
            return Path(data)
        return self._active_workspace_path

    def _load_current_database(self, *, preserve_table: str | None = None) -> None:
        target_path = self._resolve_target_db_path()
        self._current_db_path = target_path
        self._overview = None
        self._current_page = None
        self._selected_row_idx = -1
        self._selected_col_idx = -1
        self._selected_editability = None

        self._table_list.blockSignals(True)
        self._table_list.clear()
        self._table_list.blockSignals(False)
        self._clear_grid_and_inspector()

        if target_path is None or not target_path.is_file():
            self._path_label.setText(
                str(target_path) if target_path is not None else "No workspace found"
            )
            self._meta_label.setText("Missing")
            self._open_in_app_btn.setEnabled(False)
            self._update_edit_controls()
            return

        try:
            overview = self._service.inspect_overview(target_path)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._path_label.setText(str(target_path))
            self._meta_label.setText("Error")
            self._set_status(f"Failed to inspect database: {exc}")
            self._update_edit_controls()
            return

        self._overview = overview
        self._path_label.setText(str(overview.db_path))
        self._path_label.setToolTip(str(overview.db_path))
        wal_part = (
            f" (+{format_byte_size(overview.wal_size_bytes)} WAL)"
            if overview.wal_size_bytes > 0
            else ""
        )
        self._meta_label.setText(
            f"Schema v{overview.schema_version} · "
            f"{format_byte_size(overview.file_size_bytes)}{wal_part}"
        )

        is_other_workspace = (
            self._mode == "workspace"
            and not _same_path(target_path, self._active_workspace_path)
        )
        self._open_in_app_btn.setEnabled(is_other_workspace)

        self._table_list.blockSignals(True)
        select_row = 0
        for idx, tbl in enumerate(overview.tables):
            item = QtWidgets.QListWidgetItem(f"{tbl.name} ({tbl.row_count})")
            item.setData(Qt.ItemDataRole.UserRole, tbl.name)
            if tbl.approx_blob_bytes > 0:
                item.setToolTip(
                    f"{tbl.row_count} rows · BLOB payload: "
                    f"{format_byte_size(tbl.approx_blob_bytes)}"
                )
            self._table_list.addItem(item)
            if preserve_table is not None and tbl.name == preserve_table:
                select_row = idx
        self._table_list.blockSignals(False)

        if self._table_list.count() > 0:
            self._table_list.setCurrentRow(select_row)
            self._load_selected_table()
        self._update_edit_controls()

    def _on_table_selected(
        self,
        _current: QtWidgets.QListWidgetItem | None,
        _previous: QtWidgets.QListWidgetItem | None,
    ) -> None:
        self._page_offset = 0
        self._load_selected_table()

    def _on_search_changed(self, _text: str) -> None:
        self._page_offset = 0
        self._load_selected_table()

    def _on_prev_page(self) -> None:
        self._page_offset = max(0, self._page_offset - _PAGE_SIZE)
        self._load_selected_table()

    def _on_next_page(self) -> None:
        if self._current_page is None:
            return
        if self._page_offset + _PAGE_SIZE < self._current_page.total_rows:
            self._page_offset += _PAGE_SIZE
            self._load_selected_table()

    def _load_selected_table(self) -> None:
        item = self._table_list.currentItem()
        if item is None or self._current_db_path is None:
            self._clear_grid_and_inspector()
            return
        table_name = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not table_name:
            return
        self._current_table = table_name

        try:
            page = self._service.fetch_table_rows(
                self._current_db_path,
                table_name,
                search=self._search_edit.text(),
                limit=_PAGE_SIZE,
                offset=self._page_offset,
            )
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._set_status(f"Failed to query '{table_name}': {exc}")
            self._clear_grid_and_inspector()
            return

        self._current_page = page
        self._render_table_page(page)

    def _render_table_page(self, page: RowPage) -> None:
        self._table_widget.blockSignals(True)
        self._table_widget.clear()
        self._table_widget.setColumnCount(len(page.columns))
        self._table_widget.setRowCount(len(page.rows))
        self._table_widget.setHorizontalHeaderLabels([col.name for col in page.columns])

        for row_idx, record in enumerate(page.rows):
            for col_idx, col in enumerate(page.columns):
                preview_text, is_muted = _format_cell_preview(
                    col,
                    record.values.get(col.name),
                    record.blob_summaries.get(col.name),
                )
                cell = QtWidgets.QTableWidgetItem(preview_text)
                if is_muted:
                    font = cell.font()
                    font.setItalic(True)
                    cell.setFont(font)
                self._table_widget.setItem(row_idx, col_idx, cell)

        self._table_widget.resizeColumnsToContents()
        last_col = len(page.columns) - 1
        for col_idx in range(len(page.columns)):
            width = self._table_widget.columnWidth(col_idx)
            if col_idx < last_col:
                self._table_widget.setColumnWidth(col_idx, max(64, min(width, 280)))
            else:
                self._table_widget.setColumnWidth(col_idx, max(120, min(width, 320)))
        self._table_widget.blockSignals(False)

        total = page.total_rows
        if total == 0:
            self._page_label.setText("0 rows")
        else:
            start = page.offset + 1
            end = min(total, page.offset + len(page.rows))
            self._page_label.setText(f"{start}–{end} of {total}")
        self._prev_page_btn.setEnabled(page.offset > 0)
        self._next_page_btn.setEnabled(page.offset + len(page.rows) < total)

        if page.rows and page.columns:
            self._table_widget.setCurrentCell(0, 0)
            self._inspect_cell(0, 0)
        else:
            self._selected_row_idx = -1
            self._selected_col_idx = -1
            self._clear_inspector_pane()
            self._update_edit_controls()

    def _clear_grid_and_inspector(self) -> None:
        self._table_widget.blockSignals(True)
        self._table_widget.clear()
        self._table_widget.setRowCount(0)
        self._table_widget.setColumnCount(0)
        self._table_widget.blockSignals(False)
        self._page_label.setText("0 rows")
        self._prev_page_btn.setEnabled(False)
        self._next_page_btn.setEnabled(False)
        self._clear_inspector_pane()

    def _clear_inspector_pane(self) -> None:
        self._selected_editability = None
        self._original_editor_text = ""
        self._original_is_null = False
        self._field_title_label.setText("—")
        self._field_pk_label.setText("—")
        self._field_policy_label.setText("—")
        self._loading_editor = True
        self._value_editor.clear()
        self._value_editor.setPlaceholderText("")
        self._value_editor.setReadOnly(True)
        self._set_null_cb.setChecked(False)
        self._set_null_cb.hide()
        self._loading_editor = False
        self._error_label.hide()
        self._inspector_stack.setCurrentIndex(0)

    # --- Cell Selection & Safe Editing ----------------------------------------

    def _on_grid_cell_changed(
        self, current_row: int, current_col: int, _prev_row: int, _prev_col: int
    ) -> None:
        self._inspect_cell(current_row, current_col)

    def _selected_record_and_column(self) -> tuple[RowRecord, ColumnInfo] | None:
        if self._current_page is None:
            return None
        if not (0 <= self._selected_row_idx < len(self._current_page.rows)):
            return None
        if not (0 <= self._selected_col_idx < len(self._current_page.columns)):
            return None
        return (
            self._current_page.rows[self._selected_row_idx],
            self._current_page.columns[self._selected_col_idx],
        )

    def _inspect_cell(self, row_idx: int, col_idx: int) -> None:
        self._selected_row_idx = row_idx
        self._selected_col_idx = col_idx
        selection = self._selected_record_and_column()
        if selection is None or self._overview is None or self._current_table is None:
            self._clear_inspector_pane()
            self._update_edit_controls()
            return

        record, column = selection
        editability = self._service.describe_editability(
            self._overview.db_kind,
            self._current_table,
            column,
            record.values,
        )
        self._selected_editability = editability

        type_label = column.col_type or "ANY"
        flags = []
        if column.is_pk:
            flags.append("PK")
        if column.is_fk:
            flags.append("FK")
        if column.not_null:
            flags.append("NOT NULL")
        flag_text = f" [{', '.join(flags)}]" if flags else ""
        self._field_title_label.setText(
            f"{self._current_table}.{column.name} ({type_label}{flag_text})"
        )
        self._field_pk_label.setText(_format_pk_summary(record.pk_values))
        self._field_policy_label.setText(editability.reason)
        self._error_label.hide()

        blob = record.blob_summaries.get(column.name)
        if blob is not None or column.is_blob:
            self._inspector_stack.setCurrentIndex(1)
            if blob is None:
                self._blob_preview_label.setPixmap(QtGui.QPixmap())
                self._blob_preview_label.setText("NULL BLOB")
                self._blob_info_label.setText("NULL")
            else:
                self._blob_info_label.setText(blob.summary_text)
                if blob.preview_bytes:
                    pixmap = QtGui.QPixmap()
                    if pixmap.loadFromData(blob.preview_bytes):
                        scaled = pixmap.scaled(
                            340,
                            240,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                        self._blob_preview_label.setText("")
                        self._blob_preview_label.setPixmap(scaled)
                    else:
                        self._blob_preview_label.setPixmap(QtGui.QPixmap())
                        self._blob_preview_label.setText("Unable to decode image BLOB")
                else:
                    self._blob_preview_label.setPixmap(QtGui.QPixmap())
                    self._blob_preview_label.setText(
                        "Binary embedding / non-image BLOB"
                    )
        else:
            self._inspector_stack.setCurrentIndex(0)
            raw_val = record.values.get(column.name)
            self._original_is_null = raw_val is None
            self._original_editor_text = _format_editor_value(column, raw_val)
            self._loading_editor = True
            self._value_editor.setPlainText(self._original_editor_text)
            self._value_editor.setPlaceholderText(
                "NULL" if self._original_is_null else ""
            )
            self._set_null_cb.setChecked(self._original_is_null)
            self._loading_editor = False

        self._update_edit_controls()

    def _on_edit_mode_toggled(self, checked: bool) -> None:
        self._edit_mode = bool(checked)
        self._edit_toggle_btn.setText("Edit Mode ON" if self._edit_mode else "Read-Only")
        self._error_label.hide()
        self._update_edit_controls()
        self._set_status(
            "Edit Mode unlocked — validated changes write directly to SQLite."
            if self._edit_mode
            else "Switched back to Read-Only mode."
        )

    def _is_editor_dirty(self) -> bool:
        if self._set_null_cb.isVisible() and self._set_null_cb.isChecked():
            return not self._original_is_null
        if self._original_is_null:
            return True
        return self._value_editor.toPlainText() != self._original_editor_text

    def _on_editor_text_changed(self) -> None:
        if self._loading_editor:
            return
        self._error_label.hide()
        self._update_apply_revert_buttons()

    def _on_null_checkbox_toggled(self, checked: bool) -> None:
        if self._loading_editor:
            return
        self._value_editor.setEnabled(not checked)
        self._error_label.hide()
        self._update_apply_revert_buttons()

    def _update_apply_revert_buttons(self) -> None:
        selection = self._selected_record_and_column()
        can_edit_cell = (
            self._edit_mode
            and not self._is_active_export_blocking()
            and selection is not None
            and self._selected_editability is not None
            and self._selected_editability.editable
            and self._inspector_stack.currentIndex() == 0
        )
        dirty = can_edit_cell and self._is_editor_dirty()
        self._apply_btn.setEnabled(dirty)
        self._revert_btn.setEnabled(dirty)

    def _update_edit_controls(self) -> None:
        export_blocking = self._is_active_export_blocking()
        has_db = self._overview is not None and self._current_db_path is not None
        is_workspace_db = has_db and self._overview is not None and (
            self._overview.db_kind == "workspace"
        )

        if self._edit_mode:
            if export_blocking:
                self._edit_banner.setText(
                    "Direct export is currently running on this workspace — "
                    "editing is temporarily paused until export finishes."
                )
            else:
                self._edit_banner.setText(
                    "Edit Mode enabled — validated edits write directly to SQLite "
                    "and sync live with the app. Primary keys, foreign keys, and BLOBs stay protected."
                )
            self._edit_banner.show()
        else:
            self._edit_banner.hide()

        self._reset_layout_btn.setVisible(is_workspace_db)
        self._clear_thumbs_btn.setVisible(is_workspace_db)
        self._reset_layout_btn.setEnabled(is_workspace_db and not export_blocking)
        self._clear_thumbs_btn.setEnabled(is_workspace_db and not export_blocking)
        self._vacuum_btn.setEnabled(has_db and not export_blocking)

        selection = self._selected_record_and_column()
        if selection is not None and self._overview is not None and self._current_table:
            record, column = selection
            can_edit_cell = (
                self._edit_mode
                and not export_blocking
                and self._selected_editability is not None
                and self._selected_editability.editable
                and self._inspector_stack.currentIndex() == 0
            )
            self._value_editor.setReadOnly(not can_edit_cell)
            show_null = can_edit_cell and not column.not_null
            self._set_null_cb.setVisible(show_null)
            self._value_editor.setEnabled(
                not (show_null and self._set_null_cb.isChecked())
            )

            deletable, del_reason = self._service.can_delete_row(
                self._overview.db_kind, self._current_table, record.values
            )
            self._delete_row_btn.setEnabled(
                self._edit_mode and not export_blocking and deletable
            )
            self._delete_row_btn.setToolTip(del_reason)
        else:
            self._value_editor.setReadOnly(True)
            self._value_editor.setEnabled(True)
            self._set_null_cb.hide()
            self._delete_row_btn.setEnabled(False)

        self._update_apply_revert_buttons()

    def _on_revert_edit(self) -> None:
        self._loading_editor = True
        self._value_editor.setPlainText(self._original_editor_text)
        self._set_null_cb.setChecked(self._original_is_null)
        self._value_editor.setEnabled(
            not (self._set_null_cb.isVisible() and self._set_null_cb.isChecked())
        )
        self._loading_editor = False
        self._error_label.hide()
        self._update_apply_revert_buttons()

    def _on_copy_value(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self._value_editor.toPlainText())
        self._set_status("Copied cell value to clipboard")

    def apply_current_edit(self) -> bool:
        """Validate and persist the current editor text to SQLite."""
        selection = self._selected_record_and_column()
        if (
            selection is None
            or self._current_db_path is None
            or self._current_table is None
            or not self._edit_mode
            or self._is_active_export_blocking()
        ):
            return False

        record, column = selection
        use_null = self._set_null_cb.isVisible() and self._set_null_cb.isChecked()
        new_raw_value: Any = None if use_null else self._value_editor.toPlainText()

        try:
            self._service.update_cell(
                self._current_db_path,
                self._current_table,
                record.pk_values,
                column.name,
                new_raw_value,
            )
        except (ValueError, sqlite3.Error, OSError) as exc:
            self._error_label.setText(str(exc))
            self._error_label.show()
            return False

        self._error_label.hide()
        saved_pk = dict(record.pk_values)
        saved_col_name = column.name
        self._emit_db_modified()
        self._load_current_database(preserve_table=self._current_table)
        self._restore_cell_selection(saved_pk, saved_col_name)
        self._set_status(f"Saved {self._current_table}.{column.name}")
        return True

    def _restore_cell_selection(
        self, target_pk: dict[str, Any], target_col_name: str
    ) -> None:
        if self._current_page is None:
            return
        col_idx = next(
            (
                idx
                for idx, col in enumerate(self._current_page.columns)
                if col.name == target_col_name
            ),
            -1,
        )
        row_idx = next(
            (
                idx
                for idx, rec in enumerate(self._current_page.rows)
                if rec.pk_values == target_pk
            ),
            -1,
        )
        if row_idx >= 0 and col_idx >= 0:
            self._table_widget.setCurrentCell(row_idx, col_idx)
            self._inspect_cell(row_idx, col_idx)

    def delete_selected_row(self, *, confirm: bool = True) -> bool:
        """Delete the currently selected row from SQLite (with confirmation)."""
        selection = self._selected_record_and_column()
        if (
            selection is None
            or self._current_db_path is None
            or self._current_table is None
            or not self._edit_mode
            or self._is_active_export_blocking()
        ):
            return False

        record, _column = selection
        pk_text = _format_pk_summary(record.pk_values)
        if confirm:
            answer = QtWidgets.QMessageBox.warning(
                self,
                "Delete Database Row",
                f"Delete row ({pk_text}) from '{self._current_table}'?\n\n"
                "Foreign key ON DELETE CASCADE rules will also remove dependent rows.",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return False

        try:
            deleted = self._service.delete_row(
                self._current_db_path,
                self._current_table,
                record.pk_values,
            )
        except (ValueError, sqlite3.Error, OSError) as exc:
            self._set_status(f"Delete failed: {exc}")
            return False

        if deleted:
            self._emit_db_modified()
            self._load_current_database(preserve_table=self._current_table)
            self._set_status(f"Deleted row ({pk_text}) from {self._current_table}")
        return deleted

    # --- Maintenance & Utility Actions ----------------------------------------

    def _on_reset_ui_layout(self, *, confirm: bool = True) -> bool:
        if self._current_db_path is None or self._is_active_export_blocking():
            return False
        if confirm:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Reset UI Layout",
                f"Reset the saved UI dock layout for '{self._current_db_path.name}'?\n\n"
                "This clears ui_layout_b64 in project_meta.settings and immediately "
                "restores the default panel layout if this workspace is open.",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return False
        try:
            changed = self._service.reset_workspace_ui_layout(self._current_db_path)
        except (sqlite3.Error, OSError, ValueError) as exc:
            self._set_status(f"Reset UI layout failed: {exc}")
            return False
        if changed:
            self.ui_layout_reset.emit(self._current_db_path)
            self._load_current_database(preserve_table=self._current_table)
            self._set_status("Reset UI dock layout to default")
        return changed

    def _on_clear_thumbnail_cache(self, *, confirm: bool = True) -> int:
        if self._current_db_path is None or self._is_active_export_blocking():
            return 0
        thumb_count = 0
        if self._overview is not None:
            for tbl in self._overview.tables:
                if tbl.name == "thumbnail_cache":
                    thumb_count = tbl.row_count
                    break
        if confirm:
            count_text = (
                f"all {thumb_count} cached thumbnail(s)"
                if thumb_count > 0
                else "the thumbnail cache"
            )
            answer = QtWidgets.QMessageBox.question(
                self,
                "Clear Thumbnail Cache",
                f"Delete {count_text} from '{self._current_db_path.name}'?\n\n"
                "Thumbnails will be regenerated automatically when needed.",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return 0
        try:
            removed = self._service.clear_thumbnail_cache(self._current_db_path)
        except (sqlite3.Error, OSError, ValueError) as exc:
            self._set_status(f"Failed to clear thumbnail cache: {exc}")
            return 0
        self._emit_db_modified()
        self._load_current_database(preserve_table=self._current_table)
        self._set_status(f"Cleared {removed} cached thumbnail(s)")
        return removed

    def _on_vacuum_db(self) -> None:
        if self._current_db_path is None or self._is_active_export_blocking():
            return
        try:
            before, after = self._service.vacuum_database(self._current_db_path)
        except sqlite3.OperationalError as exc:
            self._set_status(f"Database is busy and could not be compacted: {exc}")
            return
        except (sqlite3.Error, OSError) as exc:
            self._set_status(f"VACUUM failed: {exc}")
            return
        self._load_current_database(preserve_table=self._current_table)
        self._set_status(
            f"Compacted database: {format_byte_size(before)} → {format_byte_size(after)}"
        )

    def _on_open_folder(self) -> None:
        if self._current_db_path is None:
            return
        target_dir = self._current_db_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(target_dir)))

    def _on_export_json(self) -> None:
        if self._current_db_path is None or not self._current_db_path.is_file():
            return
        suggested = (
            self._current_db_path.parent / f"{self._current_db_path.stem}_dump.json"
        )
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Database as Readable JSON",
            str(suggested),
            "JSON File (*.json)",
        )
        if not selected:
            return
        try:
            self.export_current_to_json(Path(selected))
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._set_status(f"JSON export failed: {exc}")

    def _emit_db_modified(self) -> None:
        if self._current_db_path is None:
            return
        if _same_path(self._current_db_path, self._app_db_path):
            self.settings_db_modified.emit()
        else:
            self.workspace_db_modified.emit(self._current_db_path)

    def _set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        encoded = base64.b64encode(bytes(self.saveGeometry().data())).decode("ascii")
        self.geometry_saved.emit(encoded)
        super().closeEvent(event)
