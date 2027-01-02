"""Offscreen Qt UI tests for recordings/ defaults, Database menu, and Inspector dialog."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtWidgets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.core.models import (
    AppSettings,
    ExportProfile,
    JobRecord,
    MediaAsset,
    ProjectSettings,
)
from app.core.paths import get_recordings_dir
from app.engine.backends import BackendRuntime
from app.engine.module_registry import ModuleRegistry
from app.engine.pipeline import PipelineExecutor
from app.storage.app_repo import AppRepository
from app.storage.project_repo import ProjectRepository
from app.storage.theme_store import ThemeStore
from app.ui.shell.main_window import MainWindow
from app.ui.theme.manager import ThemeManager
from app.ui.viewport.viewport import PreviewViewport
from app.ui.widgets.database_inspector_dialog import DatabaseInspectorDialog
from app.ui.widgets.export_panel import ExportPanel

pytestmark = pytest.mark.qt


@pytest.fixture(scope="module")
def qt_app() -> QtWidgets.QApplication:
    existing = QtWidgets.QApplication.instance()
    if isinstance(existing, QtWidgets.QApplication):
        return existing
    return QtWidgets.QApplication(["pytest-visomaster"])


def test_export_panel_defaults_to_recordings_and_updates_live(
    qt_app: QtWidgets.QApplication, tmp_path: Path
) -> None:
    _ = qt_app
    panel = ExportPanel()
    initial_path = Path(panel.build_export_profile().output_path)
    assert initial_path.parent == get_recordings_dir()
    assert initial_path.name == "visomaster_export.mp4"

    # Changing default output dir re-points untouched default path live.
    custom_dir = tmp_path / "my_renders"
    panel.set_default_output_dir(custom_dir)
    updated_path = Path(panel.build_export_profile().output_path)
    assert updated_path == custom_dir / "visomaster_export.mp4"

    # Custom user-typed path in another directory is preserved.
    other_dir = tmp_path / "manual_folder"
    panel._output_path_edit.setText(str(other_dir / "final_cut.mp4"))
    panel.set_default_output_dir(tmp_path / "another_default")
    assert Path(panel.build_export_profile().output_path) == other_dir / "final_cut.mp4"


def test_viewport_quick_save_writes_png_in_recordings_dir(
    qt_app: QtWidgets.QApplication, tmp_path: Path
) -> None:
    _ = qt_app
    out_dir = tmp_path / "recordings"
    viewport = PreviewViewport(default_output_dir=out_dir)
    frame = np.full((32, 48, 3), 120, dtype=np.uint8)
    viewport.set_frames(frame, frame)

    emitted: list[str] = []
    viewport.screenshot_saved.connect(emitted.append)

    saved_path = viewport.quick_save_screenshot()
    assert saved_path is not None
    assert saved_path.parent == out_dir
    assert saved_path.suffix == ".png"
    assert saved_path.is_file()
    assert emitted == [str(saved_path)]
    with Image.open(saved_path) as img:
        assert img.size == (48, 32)


def test_database_inspector_dialog_readonly_edit_and_export(
    qt_app: QtWidgets.QApplication, tmp_path: Path
) -> None:
    _ = qt_app
    app_db = tmp_path / "settings" / "app_data.db"
    ws_dir = tmp_path / "workspaces"
    ws_db = ws_dir / "default_workspace.viso"

    app_repo = AppRepository(app_db)
    app_repo.save_app_settings(AppSettings(execution_provider="cuda", gpu_id=0))

    proj_repo = ProjectRepository(ws_db)
    proj_repo.save_settings(ProjectSettings(name="Original Name"))
    proj_repo.upsert_media_asset(
        MediaAsset(kind="image", file_path="/photos/a.png", width=100, height=100)
    )

    dialog = DatabaseInspectorDialog(
        app_db_path=app_db,
        active_workspace_path=ws_db,
        workspaces_dir=ws_dir,
    )
    settings_signals: list[bool] = []
    workspace_signals: list[Path] = []
    dialog.settings_db_modified.connect(lambda: settings_signals.append(True))
    dialog.workspace_db_modified.connect(workspace_signals.append)

    # Defaults to Read-Only, while safe Maintenance buttons remain clickable
    assert dialog.edit_mode_enabled is False
    assert dialog._apply_btn.isEnabled() is False
    assert dialog._delete_row_btn.isEnabled() is False
    assert dialog._reset_layout_btn.isEnabled() is True
    assert dialog._clear_thumbs_btn.isEnabled() is True
    assert dialog._vacuum_btn.isEnabled() is True
    assert "ui_layout_b64" in dialog._reset_layout_btn.toolTip()
    assert "thumbnail_cache" in dialog._clear_thumbs_btn.toolTip()
    assert "VACUUM" in dialog._vacuum_btn.toolTip()

    # Switch to Settings tab, select app_prefs -> app_settings -> value_json
    dialog.show_mode("settings")
    assert dialog.select_table("app_prefs") is True
    target_row = -1
    for r in range(dialog._table_widget.rowCount()):
        item = dialog._table_widget.item(r, 0)
        if item is not None and item.text() == "app_settings":
            target_row = r
            break
    assert target_row >= 0
    dialog._table_widget.setCurrentCell(target_row, 1)
    assert dialog._value_editor.isReadOnly() is True

    # Unlock Edit Mode and test invalid JSON rejection
    dialog.set_edit_mode(True)
    assert dialog._value_editor.isReadOnly() is False
    dialog._value_editor.setPlainText("{broken_json")
    assert dialog.apply_current_edit() is False
    assert dialog._error_label.isVisible() is True
    assert settings_signals == []

    # Valid edit saves cleanly and emits settings_db_modified
    valid_payload = AppSettings(execution_provider="cpu", gpu_id=3).model_dump(
        mode="json"
    )
    dialog._value_editor.setPlainText(json.dumps(valid_payload, indent=2))
    assert dialog.apply_current_edit() is True
    assert len(settings_signals) == 1
    assert app_repo.load_app_settings().execution_provider == "cpu"
    assert app_repo.load_app_settings().gpu_id == 3

    # Switch to Workspaces tab and edit media_assets.file_path
    dialog.show_mode("workspace")
    assert dialog.select_table("media_assets") is True
    # Locate file_path column
    file_path_col = -1
    for c in range(dialog._table_widget.columnCount()):
        hdr = dialog._table_widget.horizontalHeaderItem(c)
        if hdr is not None and hdr.text() == "file_path":
            file_path_col = c
            break
    assert file_path_col >= 0
    dialog._table_widget.setCurrentCell(0, file_path_col)
    dialog._value_editor.setPlainText("/photos/moved.png")
    assert dialog.apply_current_edit() is True
    assert len(workspace_signals) == 1
    assert proj_repo.list_media_assets()[0].file_path == "/photos/moved.png"

    # Workspace tab starts on project_meta (logical ordering), remembers secondary ws across tab switches
    other_ws = ws_dir / "secondary.viso"
    ProjectRepository(other_ws).save_settings(ProjectSettings(name="Secondary"))
    dialog.refresh()
    for idx in range(dialog._workspace_combo.count()):
        if dialog._workspace_combo.itemData(idx) == str(other_ws):
            dialog._workspace_combo.setCurrentIndex(idx)
            break
    assert dialog.current_db_path == other_ws
    dialog.show_mode("settings")
    dialog.show_mode("workspace")
    assert dialog.current_db_path == other_ws

    # Switch back to default_workspace.viso and verify ui_layout_reset signal
    for idx in range(dialog._workspace_combo.count()):
        if dialog._workspace_combo.itemData(idx) == str(ws_db):
            dialog._workspace_combo.setCurrentIndex(idx)
            break
    reset_signals: list[Path] = []
    dialog.ui_layout_reset.connect(reset_signals.append)
    proj_repo.save_settings(
        ProjectSettings(name="Original Name", ui_layout_b64="ZmFrZQ==")
    )
    dialog.set_edit_mode(False)
    dialog.refresh()
    assert dialog._reset_layout_btn.isEnabled() is True
    assert dialog._clear_thumbs_btn.isEnabled() is True
    assert dialog._on_reset_ui_layout(confirm=False) is True
    assert reset_signals == [ws_db]
    assert proj_repo.load_settings().ui_layout_b64 is None
    assert dialog._on_clear_thumbnail_cache(confirm=False) == 0

    # Readable JSON export
    dump_path = tmp_path / "workspace_dump.json"
    dialog.export_current_to_json(dump_path)
    data = json.loads(dump_path.read_text(encoding="utf-8"))
    assert data["_meta"]["db_kind"] == "workspace"
    assert data["tables"]["media_assets"][0]["file_path"] == "/photos/moved.png"
    dialog.close()


def test_main_window_database_menu_and_live_sync(
    qt_app: QtWidgets.QApplication, tmp_path: Path
) -> None:
    app_db = tmp_path / "settings" / "app_data.db"
    ws_db = tmp_path / "workspaces" / "default_workspace.viso"
    themes_dir = tmp_path / "themes"

    app_repo = AppRepository(app_db)
    app_settings = AppSettings(execution_provider="cpu")
    app_repo.save_app_settings(app_settings)

    theme_manager = ThemeManager(
        qt_app, app_repo, theme_store=ThemeStore(themes_dir=themes_dir)
    )
    registry = ModuleRegistry(modules_root=tmp_path / "empty_modules")
    runtime = BackendRuntime(preferred_provider="cpu")
    executor = PipelineExecutor(registry=registry, runtime=runtime)

    window = MainWindow(
        app_repo=app_repo,
        app_settings=app_settings,
        theme_manager=theme_manager,
        registry=registry,
        runtime=runtime,
        executor=executor,
        initial_project_path=ws_db,
    )
    try:
        top_menus = [action.text() for action in window.menuBar().actions()]
        assert "&Database" in top_menus

        db_action_texts = [
            action.text()
            for action in window._database_menu.actions()
            if not action.isSeparator()
        ]
        assert "Database Inspector..." in db_action_texts
        assert "Inspect Active Workspace..." in db_action_texts
        assert "Inspect Settings Database..." in db_action_texts
        assert "Open Settings Folder" in db_action_texts
        assert "Open Workspaces Folder" in db_action_texts
        assert "Open Recordings Folder" in db_action_texts

        # Non-app_settings DB edits (e.g. jobs) refresh Jobs panel without calling apply_app_settings
        apply_calls: list[AppSettings] = []
        orig_apply = window.apply_app_settings

        def _spy_apply(updated: AppSettings) -> None:
            apply_calls.append(updated)
            orig_apply(updated)

        window.apply_app_settings = _spy_apply  # type: ignore[method-assign]
        app_repo.upsert_job(
            JobRecord(
                name="Job 1",
                project_path=str(ws_db),
                export_profile=ExportProfile(output_path=str(tmp_path / "job1.mp4")),
            )
        )
        window._on_settings_db_modified_externally()
        assert apply_calls == []
        assert window.export_panel._jobs_list.count() == 1

        # Simulate external app_settings DB change via inspector -> propagates live to ExportPanel
        custom_recordings = tmp_path / "custom_recordings"
        app_repo.save_app_settings(
            app_settings.model_copy(
                update={"default_output_dir": str(custom_recordings)}
            )
        )
        window._on_settings_db_modified_externally()
        assert len(apply_calls) == 1
        assert window.export_panel.default_output_dir == custom_recordings
        assert window.viewport.default_output_dir == custom_recordings

        # Resetting UI layout restores hidden docks live and prevents closeEvent overwrite
        window.show()
        qt_app.processEvents()
        window._media_dock.hide()
        assert window._media_dock.isHidden() is True
        repo = window.controller.project_repo
        assert repo is not None
        repo.save_settings(
            repo.load_settings().model_copy(update={"ui_layout_b64": None})
        )
        window._on_workspace_ui_layout_reset(ws_db)
        assert window._media_dock.isHidden() is False
    finally:
        window.close()

    saved_after_reset = ProjectRepository(ws_db).load_settings()
    assert saved_after_reset.ui_layout_b64 is None
    assert saved_after_reset.ui_layout_state is None


def test_main_window_persists_full_layout_maximized_rails_and_panels(
    qt_app: QtWidgets.QApplication, tmp_path: Path
) -> None:
    app_db = tmp_path / "settings" / "app_data.db"
    ws_a = tmp_path / "workspaces" / "workspace_a.viso"
    ws_b = tmp_path / "workspaces" / "workspace_b.viso"
    themes_dir = tmp_path / "themes"

    app_repo = AppRepository(app_db)
    app_settings = AppSettings(execution_provider="cpu")
    app_repo.save_app_settings(app_settings)

    theme_manager = ThemeManager(
        qt_app, app_repo, theme_store=ThemeStore(themes_dir=themes_dir)
    )
    registry = ModuleRegistry(modules_root=tmp_path / "empty_modules")
    runtime = BackendRuntime(preferred_provider="cpu")
    executor = PipelineExecutor(registry=registry, runtime=runtime)

    window1 = MainWindow(
        app_repo=app_repo,
        app_settings=app_settings,
        theme_manager=theme_manager,
        registry=registry,
        runtime=runtime,
        executor=executor,
        initial_project_path=ws_a,
    )
    try:
        window1.showMaximized()
        qt_app.processEvents()

        # Customize dock rails, overlay pin, viewport, timeline, media, and persons layout
        window1._dock_reducer.reduce_dock(window1._media_dock)
        assert window1._dock_reducer.is_dock_reduced(window1._media_dock) is True
        window1.overlay_controller._slots["left"].drawer.set_pinned(True)
        window1.viewport.set_auto_fit(False)
        window1._split_action.setChecked(True)
        window1.timeline_panel.set_preview_expanded(False)
        window1.media_panel.restore_layout_state(
            card_size="Small",
            custom_width=132,
            group_by_folder=True,
            sort_mode="File Date",
            sort_descending=True,
        )
        window1.persons_panel.restore_layout_state(card_size="Large")

        # Switching to ws_b automatically saves ws_a's layout first
        window1.open_project(ws_b)
    finally:
        window1.close()

    saved_a = ProjectRepository(ws_a).load_settings()
    assert saved_a.ui_layout_state is not None
    assert saved_a.ui_layout_state.window_geometry_b64
    assert saved_a.ui_layout_state.window_maximized is True
    assert saved_a.ui_layout_state.reduced_docks == {"left": [["dock_media"]]}
    assert saved_a.ui_layout_state.viewport_auto_fit is False
    assert saved_a.ui_layout_state.viewport_split_compare is True
    assert saved_a.ui_layout_state.timeline_preview_expanded is False
    assert saved_a.ui_layout_state.media_card_custom_width == 132
    assert saved_a.ui_layout_state.media_group_by_folder is True
    assert saved_a.ui_layout_state.media_sort_mode == "File Date"
    assert saved_a.ui_layout_state.media_sort_descending is True
    assert saved_a.ui_layout_state.persons_card_size == "Large"
    assert app_repo.get_pref("overlay_pinned_edges") == ["left"]

    # Re-open ws_a in a brand-new MainWindow instance and verify everything restores!
    window2 = MainWindow(
        app_repo=app_repo,
        app_settings=app_settings,
        theme_manager=theme_manager,
        registry=registry,
        runtime=runtime,
        executor=executor,
        initial_project_path=ws_a,
    )
    try:
        assert window2._want_maximized is True
        window2.show_initial()
        qt_app.processEvents()
        assert window2.isMaximized() is True
        assert window2._dock_reducer.is_dock_reduced(window2._media_dock) is True
        assert window2.overlay_controller._slots["left"].drawer.is_pinned is True
        assert window2.viewport.auto_fit_enabled is False
        assert window2._split_action.isChecked() is True
        assert window2.timeline_panel.is_preview_expanded() is False
        media_state = window2.media_panel.export_layout_state()
        assert media_state["media_card_custom_width"] == 132
        assert media_state["media_group_by_folder"] is True
        assert media_state["media_sort_mode"] == "File Date"
        assert media_state["media_sort_descending"] is True
        assert window2.persons_panel.export_layout_state() == ("Large", None)
    finally:
        window2.close()
