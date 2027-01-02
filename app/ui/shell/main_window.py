"""Viewport-centered main window hosting docks, Settings panel, and fullscreen overlays."""

from __future__ import annotations

import base64
import sqlite3
import threading
from pathlib import Path
from typing import Literal

from PySide6 import QtCore, QtGui, QtWidgets

from app import APP_NAME, get_app_version
from app.core.console import log_info
from app.core.events import EventBus
from app.core.models import AppSettings, ThemeRecord, ThemeTokens, UiLayoutState
from app.core.paths import (
    get_settings_dir,
    get_workspaces_dir,
    resolve_default_output_dir,
)
from app.engine.backends import (
    BackendRuntime,
    clamp_gpu_id,
    get_gpu_device_name,
    grouped_launch,
    query_gpu_memory_mb,
    query_torch_vram_mb,
)
from app.engine.helpers.alignment_gpu import (
    clear_gpu_alignment_caches,
    get_gpu_alignment_cache_count,
)
from app.engine.module_registry import ModuleRegistry
from app.engine.pipeline import PipelineExecutor
from app.storage.app_repo import AppRepository
from app.storage.database import backup_sqlite_database
from app.storage.inspector import DatabaseInspectorService
from app.ui.shell.dock_chrome import DockReduceController
from app.ui.shell.floating_windows import FloatingDockWindowManager
from app.ui.shell.fullscreen_overlay import FullscreenOverlayController
from app.ui.shell.playback_controller import PlaybackController
from app.ui.shell.project_controller import ProjectController
from app.ui.theme.editor_dialog import ThemeEditorDialog
from app.ui.theme.manager import ThemeManager
from app.ui.viewport.viewport import PreviewViewport
from app.ui.widgets.database_inspector_dialog import DatabaseInspectorDialog
from app.ui.widgets.export_panel import ExportPanel
from app.ui.widgets.media_panel import MediaPanel
from app.ui.widgets.persons_panel import PersonsPanel
from app.ui.widgets.pipeline_panel import PipelinePanel
from app.ui.widgets.settings_panel import SettingsPanel
from app.ui.widgets.timeline_panel import TimelinePanel
from app.ui.widgets.vram_widget import VramBreakdownSnapshot, VramMonitorWidget


class _EngineEventBridge(QtCore.QObject):
    """Marshals Qt-free ``EventBus`` engine notifications onto the Qt main thread."""

    status_requested = QtCore.Signal(str)
    vram_changed = QtCore.Signal()

    def __init__(
        self, event_bus: EventBus, parent: QtCore.QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._event_bus = event_bus
        self._event_bus.subscribe("engine.rtx_prepare_started", self._on_rtx_started)
        self._event_bus.subscribe("engine.rtx_prepare_finished", self._on_rtx_finished)
        self._event_bus.subscribe("engine.trt_build_started", self._on_trt_started)
        self._event_bus.subscribe("engine.trt_build_finished", self._on_trt_finished)
        self._event_bus.subscribe("engine.asset_missing", self._on_asset_missing)
        self._event_bus.subscribe("engine.model_loaded", self._on_vram_event)
        self._event_bus.subscribe("engine.model_unloaded", self._on_vram_event)
        self._event_bus.subscribe("engine.vram_cleared", self._on_vram_event)

    def _on_rtx_started(self, payload: object) -> None:
        name = (
            payload.get("model_name", "model")
            if isinstance(payload, dict)
            else "model"
        )
        self.status_requested.emit(
            f"Building TensorRT-RTX engine cache for {name} (first run)..."
        )

    def _on_rtx_finished(self, payload: object) -> None:
        name = (
            payload.get("model_name", "model")
            if isinstance(payload, dict)
            else "model"
        )
        self.status_requested.emit(f"TensorRT-RTX cache ready for {name}")
        self.vram_changed.emit()

    def _on_trt_started(self, payload: object) -> None:
        name = (
            payload.get("model_name", "model")
            if isinstance(payload, dict)
            else "model"
        )
        prec = payload.get("precision", "") if isinstance(payload, dict) else ""
        self.status_requested.emit(
            f"Building TensorRT engine for {name} ({prec}) in background..."
        )

    def _on_trt_finished(self, payload: object) -> None:
        name = (
            payload.get("model_name", "model")
            if isinstance(payload, dict)
            else "model"
        )
        ok = bool(payload.get("success", False)) if isinstance(payload, dict) else False
        self.status_requested.emit(
            f"TensorRT engine ready for {name}"
            if ok
            else f"TensorRT build failed for {name}; falling back to CUDA"
        )
        self.vram_changed.emit()

    def _on_asset_missing(self, payload: object) -> None:
        rel = (
            payload.get("relative_path", "weight file")
            if isinstance(payload, dict)
            else "weight file"
        )
        self.status_requested.emit(f"Missing model asset: model_assets/{rel}")

    def _on_vram_event(self, _payload: object) -> None:
        self.vram_changed.emit()

    def detach(self) -> None:
        """Unsubscribe all handlers before window shutdown."""
        self._event_bus.unsubscribe("engine.rtx_prepare_started", self._on_rtx_started)
        self._event_bus.unsubscribe(
            "engine.rtx_prepare_finished", self._on_rtx_finished
        )
        self._event_bus.unsubscribe("engine.trt_build_started", self._on_trt_started)
        self._event_bus.unsubscribe("engine.trt_build_finished", self._on_trt_finished)
        self._event_bus.unsubscribe("engine.asset_missing", self._on_asset_missing)
        self._event_bus.unsubscribe("engine.model_loaded", self._on_vram_event)
        self._event_bus.unsubscribe("engine.model_unloaded", self._on_vram_event)
        self._event_bus.unsubscribe("engine.vram_cleared", self._on_vram_event)


class MainWindow(QtWidgets.QMainWindow):
    """Primary desktop shell keeping window/dock layout decoupled from domain logic."""

    _maintenance_finished = QtCore.Signal(str, bool, bool)

    def __init__(
        self,
        app_repo: AppRepository,
        app_settings: AppSettings,
        theme_manager: ThemeManager,
        registry: ModuleRegistry,
        runtime: BackendRuntime,
        executor: PipelineExecutor,
        initial_project_path: Path,
        event_bus: EventBus | None = None,
    ) -> None:
        super().__init__()
        grouped_launch.ignore_recordings()
        self.resize(1440, 860)

        self._app_repo = app_repo
        self._app_settings = app_settings
        self._theme_manager = theme_manager
        self._registry = registry
        self._runtime = runtime
        self._executor = executor
        self._engine_event_bridge: _EngineEventBridge | None = None
        if event_bus is not None:
            self._engine_event_bridge = _EngineEventBridge(event_bus, self)
            self._engine_event_bridge.status_requested.connect(
                self.statusBar().showMessage
            )
        self._provider_actions: dict[str, QtGui.QAction] = {}
        self._db_inspector_dialog: DatabaseInspectorDialog | None = None
        self._skip_layout_save_on_close = False
        self._want_maximized = False
        self._is_closing = False
        self._maintenance_finished.connect(self._on_maintenance_finished)

        self._build_viewport_and_docks()
        self.playback = PlaybackController(
            app_repo=app_repo,
            app_settings=app_settings,
            registry=registry,
            runtime=runtime,
            executor=executor,
            parent=self,
        )
        self.controller = ProjectController(
            app_repo=app_repo,
            executor=executor,
            playback=self.playback,
            viewport=self.viewport,
            media_panel=self.media_panel,
            persons_panel=self.persons_panel,
            pipeline_panel=self.pipeline_panel,
            timeline_panel=self.timeline_panel,
            export_panel=self.export_panel,
            parent=self,
        )
        self.controller.status_message.connect(self.statusBar().showMessage)
        self.controller.project_opened.connect(self._on_project_opened)
        self.settings_panel.settings_applied.connect(self.apply_app_settings)
        self._theme_manager.theme_changed.connect(self._on_theme_changed)
        self._theme_manager.tokens_previewed.connect(self._apply_live_theme_tokens)
        self.timeline_panel.fit_height_requested.connect(self.fit_timeline_dock_height)
        self.timeline_panel.preview_visibility_changed.connect(
            self._schedule_fit_timeline_dock
        )
        self.export_panel.export_now_requested.connect(self._sync_inspector_export_state)
        self.playback.export_finished.connect(self._sync_inspector_export_state)

        self._build_menus_and_toolbar()
        if self._engine_event_bridge is not None:
            self._engine_event_bridge.vram_changed.connect(
                self.vram_monitor.refresh_vram
            )
        self._default_ui_state = self.saveState()
        self.open_project(initial_project_path)

    def _build_viewport_and_docks(self) -> None:
        """Create central viewport, detachable docks, and fullscreen overlay controller."""
        tokens = self._theme_manager.active_theme.tokens
        self.setCorner(
            QtCore.Qt.Corner.BottomLeftCorner,
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea,
        )
        self.setCorner(
            QtCore.Qt.Corner.BottomRightCorner,
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea,
        )
        initial_output_dir = resolve_default_output_dir(
            self._app_settings.default_output_dir
        )
        self.viewport = PreviewViewport(self, default_output_dir=initial_output_dir)
        self.viewport.screenshot_saved.connect(
            lambda saved_path: self.statusBar().showMessage(
                f"Saved frame to {Path(saved_path).name}"
            )
        )
        self.setCentralWidget(self.viewport)

        self.media_panel = MediaPanel(
            theme_tokens=tokens,
            default_image_duration_sec=self._app_settings.default_image_duration_sec,
            confirm_delete_to_trash=self._app_settings.confirm_delete_to_trash,
            show_labels=self._app_settings.show_media_card_labels,
            parent=self,
        )
        self.persons_panel = PersonsPanel(theme_tokens=tokens, parent=self)
        self.pipeline_panel = PipelinePanel(
            self._registry, theme_tokens=tokens, parent=self
        )
        self.export_panel = ExportPanel(
            self,
            default_output_dir=initial_output_dir,
            theme_tokens=tokens,
        )
        self.settings_panel = SettingsPanel(
            initial_settings=self._app_settings,
            available_providers=self._runtime.list_selectable_providers(),
            available_gpus=self._runtime.list_available_gpus(),
            theme_tokens=tokens,
            parent=self,
        )
        self.timeline_panel = TimelinePanel(
            theme_tokens=tokens,
            audio_enabled=self._app_settings.audio_enabled_by_default,
            max_zoom_visible_frames=self._app_settings.timeline_max_zoom_visible_frames,
            parent=self,
        )

        self._media_dock = self._make_dock("Media", "dock_media", self.media_panel)
        self._persons_dock = self._make_dock(
            "Persons", "dock_persons", self.persons_panel
        )
        self._pipeline_dock = self._make_dock(
            "Pipeline", "dock_pipeline", self.pipeline_panel
        )
        self._export_dock = self._make_dock(
            "Export & Jobs", "dock_export", self.export_panel
        )
        self._settings_dock = self._make_dock(
            "Settings", "dock_settings", self.settings_panel
        )
        self._timeline_dock = self._make_dock(
            "Timeline", "dock_timeline", self.timeline_panel
        )

        self.addDockWidget(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self._media_dock
        )
        self.addDockWidget(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self._persons_dock
        )
        self.addDockWidget(
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self._pipeline_dock
        )
        self.addDockWidget(
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self._export_dock
        )
        self.addDockWidget(
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self._settings_dock
        )
        self.tabifyDockWidget(self._pipeline_dock, self._export_dock)
        self.tabifyDockWidget(self._export_dock, self._settings_dock)
        self._pipeline_dock.raise_()
        self.addDockWidget(
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self._timeline_dock
        )

        dock_home_edges = {
            self._media_dock: "left",
            self._persons_dock: "left",
            self._pipeline_dock: "right",
            self._export_dock: "right",
            self._settings_dock: "right",
            self._timeline_dock: "bottom",
        }
        self._dock_reducer = DockReduceController(
            main_window=self,
            dock_home_edges=dock_home_edges,
            theme_tokens=tokens,
        )
        self._floating_manager = FloatingDockWindowManager(
            main_window=self,
            docks=list(dock_home_edges.keys()),
            on_floating_changed=self._dock_reducer.set_dock_floating_state,
        )

        self.overlay_controller = FullscreenOverlayController(
            main_window=self,
            viewport_host=self.viewport,
            edge_docks={
                "left": [self._media_dock, self._persons_dock],
                "right": [self._pipeline_dock, self._export_dock, self._settings_dock],
                "bottom": [self._timeline_dock],
            },
            theme_tokens=tokens,
            app_repo=self._app_repo,
        )
        self.overlay_controller.set_dock_reducer(self._dock_reducer)
        self.viewport.fullscreen_toggle_requested.connect(
            self.overlay_controller.toggle
        )

    def _make_dock(
        self, title: str, object_name: str, widget: QtWidgets.QWidget
    ) -> QtWidgets.QDockWidget:
        dock = QtWidgets.QDockWidget(title, self)
        dock.setObjectName(object_name)
        dock.setWidget(widget)
        return dock

    def _build_menus_and_toolbar(self) -> None:
        """Build File/View/Database menus, provider shortcuts, and viewport toolbar."""
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction("New Workspace (.viso)...", self._on_new_project)
        file_menu.addAction("Open Workspace (.viso)...", self._on_open_project_dialog)
        file_menu.addAction("Save Workspace As...", self._on_save_workspace_as)
        self._workspaces_menu = file_menu.addMenu("Workspaces")
        self._workspaces_menu.aboutToShow.connect(self._populate_workspaces_menu)
        self._recent_menu = file_menu.addMenu("Recent Workspaces")
        self._recent_menu.aboutToShow.connect(self._populate_recent_menu)
        file_menu.addSeparator()
        file_menu.addAction("Save Layout", self._save_ui_layout)
        file_menu.addAction("Quit", self.close)

        view_menu = self.menuBar().addMenu("&View")
        for dock in (
            self._media_dock,
            self._persons_dock,
            self._pipeline_dock,
            self._export_dock,
            self._settings_dock,
            self._timeline_dock,
        ):
            view_menu.addAction(dock.toggleViewAction())
        view_menu.addSeparator()

        self._fullscreen_action = view_menu.addAction("Fullscreen Overlay Mode")
        self._fullscreen_action.setShortcut(QtGui.QKeySequence("F11"))
        self._fullscreen_action.setCheckable(True)
        self._fullscreen_action.triggered.connect(self.overlay_controller.toggle)
        self.overlay_controller.fullscreen_changed.connect(
            self._fullscreen_action.setChecked
        )

        QtGui.QShortcut(QtGui.QKeySequence("Escape"), self).activated.connect(
            self.overlay_controller.exit_fullscreen
        )
        QtGui.QShortcut(QtGui.QKeySequence("Space"), self).activated.connect(
            lambda: self.playback.set_playing(not self.playback.clock.is_playing)
        )

        preview_target_action = view_menu.addAction("Switch to Preview Timeline")
        preview_target_action.setShortcut(QtGui.QKeySequence("Alt+1"))
        preview_target_action.triggered.connect(
            lambda _c=False: self.playback.set_active_target("preview")
        )

        editor_target_action = view_menu.addAction("Switch to Editor Timeline")
        editor_target_action.setShortcut(QtGui.QKeySequence("Alt+2"))
        editor_target_action.triggered.connect(
            lambda _c=False: self.playback.set_active_target("editor")
        )

        self._split_action = view_menu.addAction("Before / After Split")
        self._split_action.setCheckable(True)
        self._split_action.toggled.connect(self.viewport.set_split_compare)
        self.viewport.split_toggle_requested.connect(self._split_action.setChecked)

        self._fit_view_action = view_menu.addAction("Fit View")
        self._fit_view_action.setCheckable(True)
        self._fit_view_action.setChecked(self.viewport.auto_fit_enabled)
        self._fit_view_action.setToolTip(
            "Automatically fit frame to viewport (deactivates when manually zooming)"
        )
        self._fit_view_action.toggled.connect(self.viewport.set_auto_fit)
        self.viewport.auto_fit_changed.connect(self._on_viewport_auto_fit_changed)

        provider_menu = view_menu.addMenu("Execution Provider")
        provider_group = QtGui.QActionGroup(self)
        provider_group.setExclusive(True)
        for label, key in self._runtime.list_selectable_providers():
            action = provider_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._app_settings.execution_provider == key)
            action.triggered.connect(
                lambda _checked=False, prov=key: self._on_provider_menu_selected(prov)
            )
            provider_group.addAction(action)
            self._provider_actions[key] = action

        view_menu.addAction("Theme Manager...", self._on_open_theme_editor)

        db_menu = self.menuBar().addMenu("&Database")
        self._database_menu = db_menu
        db_menu.addAction(
            "Database Inspector...",
            lambda _checked=False: self._open_database_inspector("workspace"),
        )
        db_menu.addAction(
            "Inspect Active Workspace...",
            lambda _checked=False: self._open_database_inspector("workspace"),
        )
        db_menu.addAction(
            "Inspect Settings Database...",
            lambda _checked=False: self._open_database_inspector("settings"),
        )
        db_menu.addSeparator()
        db_menu.addAction(
            "Open Settings Folder",
            lambda _checked=False: self._open_local_folder(get_settings_dir()),
        )
        db_menu.addAction(
            "Open Workspaces Folder",
            lambda _checked=False: self._open_local_folder(get_workspaces_dir()),
        )
        db_menu.addAction(
            "Open Recordings Folder",
            lambda _checked=False: self._open_local_folder(
                resolve_default_output_dir(self._app_settings.default_output_dir)
            ),
        )

        toolbar = self.addToolBar("Main")
        self._main_toolbar = toolbar
        self._vram_toolbar_action: QtGui.QAction | None = None
        self.vram_monitor = VramMonitorWidget(
            gpu_id=self._app_settings.gpu_id,
            theme_tokens=self._theme_manager.active_theme.tokens,
            snapshot_provider=self._build_vram_snapshot,
            parent=self,
        )
        self.vram_monitor.clear_vram_requested.connect(self.clear_vram)
        self.vram_monitor.unload_module_requested.connect(
            self._on_unload_single_module
        )
        self.vram_monitor.close_decoders_requested.connect(
            self._on_close_gpu_decoders
        )
        if toolbar is not None:
            toolbar.setObjectName("toolbar_main")
            toolbar.setMovable(False)
            toolbar.setFloatable(False)
            toolbar.addAction(self._split_action)
            toolbar.addAction(self._fullscreen_action)
            toolbar.addAction(self._fit_view_action)

            spacer = QtWidgets.QWidget(toolbar)
            spacer.setMinimumWidth(0)
            spacer.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Ignored,
            )
            toolbar.addWidget(spacer)
            self._vram_toolbar_action = toolbar.addWidget(self.vram_monitor)

            self.overlay_controller.set_top_toolbar(toolbar)
            self.overlay_controller.set_top_trailing_widget(
                self.vram_monitor, self._restore_vram_widget_to_toolbar
            )
        self.statusBar().showMessage("Ready")

    def _restore_vram_widget_to_toolbar(self, widget: QtWidgets.QWidget) -> None:
        if self._main_toolbar is None:
            return
        if self._vram_toolbar_action is not None:
            self._main_toolbar.removeAction(self._vram_toolbar_action)
        widget.setParent(self._main_toolbar)
        self._vram_toolbar_action = self._main_toolbar.addWidget(widget)
        widget.show()

    def _build_vram_snapshot(self) -> VramBreakdownSnapshot:
        gpu_id = self._runtime.gpu_id
        used_mb, total_mb = query_gpu_memory_mb(gpu_id)
        torch_alloc_mb, torch_res_mb = query_torch_vram_mb(gpu_id)
        return VramBreakdownSnapshot(
            gpu_id=gpu_id,
            gpu_name=get_gpu_device_name(gpu_id),
            used_mb=used_mb,
            total_mb=total_mb,
            torch_allocated_mb=torch_alloc_mb,
            torch_reserved_mb=torch_res_mb,
            loaded_models=self._executor.describe_loaded_modules(),
            gpu_decoders=self.playback.source_pool.describe_gpu_decoders(),
            alignment_cache_count=get_gpu_alignment_cache_count(),
        )

    def _on_maintenance_finished(
        self, status_msg: str, resume_playback: bool, reprocess_frame: bool
    ) -> None:
        if self._is_closing:
            return
        self.vram_monitor.refresh_popup()
        if status_msg:
            self.statusBar().showMessage(status_msg)
        if resume_playback:
            self.playback.set_playing(True)
        elif reprocess_frame:
            self.controller.reprocess_current_frame()

    def clear_vram(self) -> None:
        """Stop playback and release AI models, NVDEC decoders, and GPU caches off-thread."""
        self.playback.stop_playback(wait=False)
        self.playback.stop_webcam()
        self.statusBar().showMessage("Clearing GPU VRAM...")
        gpu_id = self._runtime.gpu_id

        def _worker() -> None:
            before_mb, total_mb = query_gpu_memory_mb(gpu_id)
            self._executor.unload_all()
            closed_decoders = self.playback.source_pool.release_gpu_decoders()
            clear_gpu_alignment_caches()
            self._runtime.clear_gpu_cache()
            after_mb, _ = query_gpu_memory_mb(gpu_id)
            freed_mb = max(0, before_mb - after_mb)
            log_info(
                "VRAM",
                f"Manual VRAM clear complete: {before_mb} -> {after_mb} / {total_mb} MiB "
                f"(freed {freed_mb} MiB, closed {closed_decoders} NVDEC decoder(s))",
            )
            msg = f"VRAM cleared ({before_mb} -> {after_mb} MiB, freed {freed_mb} MiB)"
            try:
                self._maintenance_finished.emit(msg, False, False)
            except RuntimeError:
                pass

        threading.Thread(
            target=_worker, name="VisoMasterClearVram", daemon=True
        ).start()

    def _on_unload_single_module(self, module_id: str) -> None:
        if self.playback.clock.is_playing:
            self.playback.stop_playback(wait=False)
        self.statusBar().showMessage(f"Unloading '{module_id}' from VRAM...")

        def _worker() -> None:
            unloaded = self._executor.unload_module(module_id)
            msg = f"Unloaded model '{module_id}' from VRAM" if unloaded else ""
            try:
                self._maintenance_finished.emit(msg, False, False)
            except RuntimeError:
                pass

        threading.Thread(
            target=_worker, name="VisoMasterUnloadModel", daemon=True
        ).start()

    def _on_close_gpu_decoders(self) -> None:
        if self.playback.clock.is_playing:
            self.playback.stop_playback(wait=False)
        self.statusBar().showMessage("Closing NVDEC GPU decoders...")

        def _worker() -> None:
            closed = self.playback.source_pool.release_gpu_decoders()
            self._runtime.clear_gpu_cache()
            msg = f"Closed {closed} NVDEC GPU video decoder(s)"
            try:
                self._maintenance_finished.emit(msg, False, False)
            except RuntimeError:
                pass

        threading.Thread(
            target=_worker, name="VisoMasterCloseDecoders", daemon=True
        ).start()

    def _on_viewport_auto_fit_changed(self, enabled: bool) -> None:
        self._fit_view_action.blockSignals(True)
        self._fit_view_action.setChecked(bool(enabled))
        self._fit_view_action.blockSignals(False)

    def show_initial(self) -> None:
        """Show the main window honoring its restored normal or maximized state."""
        if self._want_maximized:
            self.showMaximized()
        else:
            self.show()
        self._floating_manager.promote_existing_floating_docks()

    def open_project(self, project_path: Path) -> None:
        current_repo = self.controller.project_repo
        if current_repo is not None and not self._skip_layout_save_on_close:
            try:
                is_different = (
                    current_repo.db_path.resolve() != Path(project_path).resolve()
                )
            except OSError:
                is_different = str(current_repo.db_path) != str(project_path)
            if is_different:
                self._save_ui_layout()
        self.controller.open_project(project_path)

    def apply_app_settings(self, updated_settings: AppSettings) -> None:
        """Persist and propagate global ``AppSettings`` live across all subsystems."""
        safe_gpu_id = clamp_gpu_id(updated_settings.gpu_id)
        if safe_gpu_id != updated_settings.gpu_id:
            updated_settings = updated_settings.model_copy(
                update={"gpu_id": safe_gpu_id}
            )

        provider_or_gpu_changed = (
            updated_settings.execution_provider != self._app_settings.execution_provider
            or updated_settings.gpu_id != self._app_settings.gpu_id
            or updated_settings.ort_intra_op_threads
            != self._app_settings.ort_intra_op_threads
            or updated_settings.ort_inter_op_threads
            != self._app_settings.ort_inter_op_threads
        )
        was_playing = self.playback.clock.is_playing
        if provider_or_gpu_changed and was_playing:
            self.playback.stop_playback()

        self._app_settings = updated_settings
        self._app_repo.save_app_settings(updated_settings)
        self._runtime.apply_settings(updated_settings)
        self.playback.apply_app_settings(updated_settings)
        self.media_panel.configure_preferences(
            default_image_duration_sec=updated_settings.default_image_duration_sec,
            confirm_delete_to_trash=updated_settings.confirm_delete_to_trash,
            show_labels=updated_settings.show_media_card_labels,
        )
        self.timeline_panel.set_max_zoom_visible_frames(
            updated_settings.timeline_max_zoom_visible_frames
        )
        resolved_output_dir = resolve_default_output_dir(
            updated_settings.default_output_dir
        )
        self.export_panel.set_default_output_dir(resolved_output_dir)
        self.viewport.set_default_output_dir(resolved_output_dir)
        self.settings_panel.set_settings(updated_settings)
        self.vram_monitor.set_gpu_id(updated_settings.gpu_id)
        provider_action = self._provider_actions.get(
            updated_settings.execution_provider
        )
        if provider_action is not None:
            provider_action.setChecked(True)
        applied_msg = (
            f"Settings applied (Provider: {updated_settings.execution_provider}, "
            f"GPU: {updated_settings.gpu_id}, Decoder: {updated_settings.video_decoder_backend})"
        )
        self.statusBar().showMessage(applied_msg)
        if provider_or_gpu_changed:

            def _reload_worker() -> None:
                self._executor.unload_all()
                try:
                    self._maintenance_finished.emit(
                        applied_msg, was_playing, not was_playing
                    )
                except RuntimeError:
                    pass

            threading.Thread(
                target=_reload_worker, name="VisoMasterProviderSwitch", daemon=True
            ).start()

    def _on_provider_menu_selected(self, provider_key: str) -> None:
        updated = self._app_settings.model_copy(
            update={"execution_provider": provider_key}
        )
        self.apply_app_settings(updated)

    def _ensure_window_on_screen(self) -> None:
        """Re-center the main window on primary screen if restored off-screen."""
        screens = QtGui.QGuiApplication.screens()
        if not screens:
            return
        frame = self.frameGeometry()
        if any(screen.availableGeometry().intersects(frame) for screen in screens):
            return
        primary = QtGui.QGuiApplication.primaryScreen() or screens[0]
        avail = primary.availableGeometry()
        width = min(self.width(), max(640, avail.width() - 80))
        height = min(self.height(), max(480, avail.height() - 80))
        self.resize(width, height)
        self.move(
            avail.x() + max(0, (avail.width() - width) // 2),
            avail.y() + max(0, (avail.height() - height) // 2),
        )

    def _restore_ui_layout_state(
        self, layout_state: UiLayoutState | None, legacy_dock_b64: str | None
    ) -> None:
        """Restore window geometry, maximized state, dock layout, rails, and panel prefs."""
        if layout_state is not None and layout_state.window_geometry_b64:
            try:
                self.restoreGeometry(base64.b64decode(layout_state.window_geometry_b64))
                self._ensure_window_on_screen()
            except Exception:
                pass

        want_max = bool(
            (layout_state is not None and layout_state.window_maximized)
            or bool(self.windowState() & QtCore.Qt.WindowState.WindowMaximized)
        )
        self._want_maximized = want_max
        if self.isVisible():
            if want_max:
                self.showMaximized()
            elif self.isMaximized():
                self.showNormal()

        dock_b64 = (
            layout_state.dock_state_b64
            if layout_state is not None and layout_state.dock_state_b64
            else legacy_dock_b64
        )
        if dock_b64:
            try:
                self.restoreState(base64.b64decode(dock_b64))
            except Exception:
                pass
            self._dock_reducer.reconcile_after_restore_state()
            if layout_state is not None and layout_state.reduced_docks:
                self._dock_reducer.restore_reduced_state(layout_state.reduced_docks)
            self._floating_manager.promote_existing_floating_docks()
        else:
            self._schedule_fit_timeline_dock()

        if layout_state is not None:
            self.viewport.set_auto_fit(layout_state.viewport_auto_fit)
            self._split_action.setChecked(layout_state.viewport_split_compare)
            self.timeline_panel.set_preview_expanded(
                layout_state.timeline_preview_expanded
            )
            if layout_state.timeline_splitter_sizes:
                QtCore.QTimer.singleShot(
                    0,
                    lambda sizes=list(
                        layout_state.timeline_splitter_sizes
                    ): self.timeline_panel.restore_splitter_sizes(sizes),
                )
            self.media_panel.restore_layout_state(
                card_size=layout_state.media_card_size,
                custom_width=layout_state.media_card_custom_width,
                group_by_folder=layout_state.media_group_by_folder,
                sort_mode=layout_state.media_sort_mode,
                sort_descending=layout_state.media_sort_descending,
            )
            self.persons_panel.restore_layout_state(
                card_size=layout_state.persons_card_size,
                custom_width=layout_state.persons_card_custom_width,
            )

    def _on_project_opened(self, project_name: str, ui_layout_b64: str | None) -> None:
        self._skip_layout_save_on_close = False
        self.setWindowTitle(f"{APP_NAME} {get_app_version()} — {project_name}")
        layout_state: UiLayoutState | None = None
        if self.controller.project_repo is not None:
            loaded_settings = self.controller.project_repo.load_settings()
            layout_state = loaded_settings.ui_layout_state
            if self._db_inspector_dialog is not None:
                self._db_inspector_dialog.set_active_workspace(
                    self.controller.project_repo.db_path
                )
        self._restore_ui_layout_state(layout_state, ui_layout_b64)

    def _schedule_fit_timeline_dock(self, *_args: object) -> None:
        QtCore.QTimer.singleShot(0, self.fit_timeline_dock_height)

    def fit_timeline_dock_height(self) -> None:
        """Resize the bottom Timeline dock (or fullscreen bottom drawer) to fit its lanes."""
        if self.overlay_controller.is_active:
            self.overlay_controller.refresh_layout()
            return
        if self._timeline_dock.isFloating() or self._timeline_dock.isHidden():
            return

        avail_w = max(
            320,
            (
                self._timeline_dock.width()
                if self._timeline_dock.width() > 200
                else self.width()
            )
            - 4,
        )
        content_h = self.timeline_panel.ideal_content_height(avail_w)
        chrome_h = (
            max(24, self._timeline_dock.height() - self.timeline_panel.height())
            if self._timeline_dock.isVisible() and self.timeline_panel.height() > 0
            else 28
        )
        max_allowed = max(220, int(self.height() * 0.52))
        target_h = max(140, min(max_allowed, content_h + chrome_h))
        self.resizeDocks(
            [self._timeline_dock], [target_h], QtCore.Qt.Orientation.Vertical
        )
        QtCore.QTimer.singleShot(0, self.timeline_panel.reset_splitter_sizes)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        """Double-clicking the separator right above the Timeline dock fits its height."""
        if (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and not self.overlay_controller.is_active
            and self._timeline_dock.isVisible()
            and not self._timeline_dock.isFloating()
        ):
            pos = event.position().toPoint()
            dock_rect = self._timeline_dock.geometry()
            if (
                dock_rect.left() <= pos.x() <= dock_rect.right()
                and abs(pos.y() - dock_rect.top()) <= 8
            ):
                self.fit_timeline_dock_height()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Prevent the bottom Timeline dock from crushing the central viewport on shrink."""
        super().resizeEvent(event)
        if (
            not self.overlay_controller.is_active
            and self._timeline_dock.isVisible()
            and not self._timeline_dock.isFloating()
            and self._timeline_dock.height() > max(260, int(self.height() * 0.58))
        ):
            self._schedule_fit_timeline_dock()

    def _apply_live_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Propagate active or live-previewed theme tokens to custom-painted UI."""
        self.media_panel.apply_theme_tokens(tokens)
        self.persons_panel.apply_theme_tokens(tokens)
        self.pipeline_panel.apply_theme_tokens(tokens)
        self.settings_panel.apply_theme_tokens(tokens)
        self.export_panel.apply_theme_tokens(tokens)
        self.timeline_panel.apply_theme_tokens(tokens)
        self._dock_reducer.apply_theme_tokens(tokens)
        self.overlay_controller.apply_theme_tokens(tokens)
        self.vram_monitor.apply_theme_tokens(tokens)

    def _on_theme_changed(self, theme_record: ThemeRecord) -> None:
        self._apply_live_theme_tokens(theme_record.tokens)

    def _save_ui_layout(self) -> None:
        repo = self.controller.project_repo
        if repo is None or self.overlay_controller.is_active:
            return
        self._skip_layout_save_on_close = False
        settings = repo.load_settings()
        dock_b64 = base64.b64encode(bytes(self.saveState().data())).decode("ascii")
        geom_b64 = base64.b64encode(bytes(self.saveGeometry().data())).decode("ascii")
        is_maximized = bool(self.windowState() & QtCore.Qt.WindowState.WindowMaximized)
        media_layout = self.media_panel.export_layout_state()
        persons_size, persons_custom_w = self.persons_panel.export_layout_state()

        layout_state = UiLayoutState(
            window_geometry_b64=geom_b64,
            window_maximized=is_maximized,
            dock_state_b64=dock_b64,
            reduced_docks=self._dock_reducer.export_reduced_state(),
            viewport_auto_fit=self.viewport.auto_fit_enabled,
            viewport_split_compare=self._split_action.isChecked(),
            timeline_preview_expanded=self.timeline_panel.is_preview_expanded(),
            timeline_splitter_sizes=self.timeline_panel.export_splitter_sizes(),
            media_card_size=str(media_layout["media_card_size"]),
            media_card_custom_width=(
                int(media_layout["media_card_custom_width"])
                if isinstance(media_layout["media_card_custom_width"], int)
                else None
            ),
            media_group_by_folder=bool(media_layout["media_group_by_folder"]),
            media_sort_mode=str(media_layout["media_sort_mode"]),
            media_sort_descending=bool(media_layout["media_sort_descending"]),
            persons_card_size=persons_size,
            persons_card_custom_width=persons_custom_w,
        )
        settings.ui_layout_b64 = dock_b64
        settings.ui_layout_state = layout_state
        repo.save_settings(settings)

    def _on_new_project(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Create VisoMaster Workspace",
            str(get_workspaces_dir()),
            "VisoMaster Workspace (*.viso)",
        )
        if selected:
            path = Path(selected)
            if path.suffix.lower() != ".viso":
                path = path.with_suffix(".viso")
            self.open_project(path)

    def _on_open_project_dialog(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open VisoMaster Workspace",
            str(get_workspaces_dir()),
            "VisoMaster Workspace (*.viso)",
        )
        if selected:
            self.open_project(Path(selected))

    def _on_save_workspace_as(self) -> None:
        repo = self.controller.project_repo
        if repo is None:
            return
        self.controller.flush_pending_pipeline_save()
        self._save_ui_layout()
        suggested = str(get_workspaces_dir() / f"{repo.db_path.stem}_copy.viso")
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Workspace As",
            suggested,
            "VisoMaster Workspace (*.viso)",
        )
        if not selected:
            return
        target = Path(selected)
        if target.suffix.lower() != ".viso":
            target = target.with_suffix(".viso")
        if target.resolve() == repo.db_path.resolve():
            self.statusBar().showMessage("Workspace already saved at this path")
            return
        try:
            backup_sqlite_database(repo.db_path, target)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self.statusBar().showMessage(f"Failed to save workspace copy: {exc}")
            QtWidgets.QMessageBox.warning(
                self, "Save Workspace As Failed", str(exc)
            )
            return
        self.open_project(target)
        self.statusBar().showMessage(f"Saved workspace copy to {target.name}")

    def _populate_workspaces_menu(self) -> None:
        self._workspaces_menu.clear()
        workspace_files = DatabaseInspectorService.list_workspace_files()
        if not workspace_files:
            empty = self._workspaces_menu.addAction("No workspaces in workspaces/")
            if empty is not None:
                empty.setEnabled(False)
            return
        active_path = (
            self.controller.project_repo.db_path.resolve()
            if self.controller.project_repo is not None
            else None
        )
        for ws_path in workspace_files:
            action = self._workspaces_menu.addAction(ws_path.name)
            if action is not None:
                action.setCheckable(True)
                action.setChecked(
                    active_path is not None and ws_path.resolve() == active_path
                )
                action.triggered.connect(
                    lambda _checked=False, target=ws_path: self.open_project(target)
                )

    def _open_local_folder(self, folder_path: Path) -> None:
        folder_path.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder_path)))

    def _open_database_inspector(
        self, mode: Literal["workspace", "settings"] = "workspace"
    ) -> DatabaseInspectorDialog:
        self.controller.flush_pending_pipeline_save()
        if self._db_inspector_dialog is None:
            active_ws = (
                self.controller.project_repo.db_path
                if self.controller.project_repo is not None
                else None
            )
            saved_geo = self._app_repo.get_pref("db_inspector_geometry_b64")
            dialog = DatabaseInspectorDialog(
                app_db_path=self._app_repo.db_path,
                active_workspace_path=active_ws,
                is_export_running_fn=lambda: self.controller.is_export_in_progress,
                parent=self,
                initial_geometry_b64=str(saved_geo)
                if isinstance(saved_geo, str) and saved_geo
                else None,
            )
            dialog.settings_db_modified.connect(
                self._on_settings_db_modified_externally
            )
            dialog.workspace_db_modified.connect(
                self._on_workspace_db_modified_externally
            )
            dialog.open_workspace_requested.connect(self.open_project)
            dialog.ui_layout_reset.connect(self._on_workspace_ui_layout_reset)
            dialog.geometry_saved.connect(
                lambda b64: self._app_repo.set_pref("db_inspector_geometry_b64", b64)
            )
            self._db_inspector_dialog = dialog
        self._db_inspector_dialog.show_mode(mode)
        return self._db_inspector_dialog

    def _sync_inspector_export_state(self, *_args: object) -> None:
        if self._db_inspector_dialog is not None:
            self._db_inspector_dialog.sync_export_state()

    def reset_default_ui_layout(self) -> None:
        """Restore the default dock layout and panel layout defaults live."""
        if self.overlay_controller.is_active:
            self.overlay_controller.exit_fullscreen()
        self._want_maximized = False
        primary_docks = (
            self._media_dock,
            self._persons_dock,
            self._pipeline_dock,
            self._export_dock,
            self._settings_dock,
            self._timeline_dock,
        )
        for dock in primary_docks:
            if self._dock_reducer.is_dock_reduced(dock):
                self._dock_reducer.restore_dock(dock)
            if dock.isFloating():
                dock.setFloating(False)
        self.restoreState(self._default_ui_state)
        for dock in primary_docks:
            dock.show()
        self._pipeline_dock.raise_()
        self._dock_reducer.reconcile_after_restore_state()
        self.viewport.set_auto_fit(True)
        self._split_action.setChecked(False)
        self.timeline_panel.set_preview_expanded(True)
        self.media_panel.restore_layout_state()
        self.persons_panel.restore_layout_state()
        self._schedule_fit_timeline_dock()

    def _on_workspace_ui_layout_reset(self, reset_path: Path) -> None:
        repo = self.controller.project_repo
        if repo is None:
            return
        try:
            same = Path(reset_path).resolve() == repo.db_path.resolve()
        except OSError:
            same = str(reset_path) == str(repo.db_path)
        if same:
            self.reset_default_ui_layout()
            self._skip_layout_save_on_close = True
            self.statusBar().showMessage("Restored default UI dock layout")

    def _on_settings_db_modified_externally(self) -> None:
        reloaded_settings = self._app_repo.load_app_settings()
        if reloaded_settings != self._app_settings:
            self.apply_app_settings(reloaded_settings)
        stored_theme_id = self._app_repo.get_active_theme_id()
        if stored_theme_id != self._theme_manager.active_theme.id:
            self._theme_manager.apply_theme(stored_theme_id, persist=False)
        self.controller.refresh_jobs_panel()

    def _on_workspace_db_modified_externally(self, modified_path: Path) -> None:
        repo = self.controller.project_repo
        if repo is None:
            return
        try:
            same = Path(modified_path).resolve() == repo.db_path.resolve()
        except OSError:
            same = str(modified_path) == str(repo.db_path)
        if not same:
            return
        settings = self.controller.reload_from_active_db()
        if settings is not None:
            self.setWindowTitle(f"{APP_NAME} {get_app_version()} — {settings.name}")
        self.statusBar().showMessage("Reloaded workspace from SQLite database")

    def _populate_recent_menu(self) -> None:
        self._recent_menu.clear()
        recent_items = self._app_repo.list_recent_projects(limit=8)
        if not recent_items:
            empty = self._recent_menu.addAction("No recent workspaces")
            if empty is not None:
                empty.setEnabled(False)
            return
        for project_path, project_name in recent_items:
            if project_path.is_file():
                action = self._recent_menu.addAction(
                    f"{project_name} ({project_path.name})"
                )
                if action is not None:
                    action.triggered.connect(
                        lambda _checked=False, target=project_path: self.open_project(
                            target
                        )
                    )
            else:
                missing = self._recent_menu.addAction(
                    f"{project_name} ({project_path.name} — missing)"
                )
                if missing is not None:
                    missing.setEnabled(False)

    def _on_open_theme_editor(self) -> None:
        ThemeEditorDialog(self._theme_manager, self).exec()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._is_closing = True
        self.vram_monitor.stop_polling()
        if self._engine_event_bridge is not None:
            self._engine_event_bridge.detach()
        if self._db_inspector_dialog is not None:
            self._db_inspector_dialog.close()
        if self.overlay_controller.is_active:
            self.overlay_controller.exit_fullscreen()
        if not self._skip_layout_save_on_close:
            self._save_ui_layout()
        self.controller.shutdown()
        super().closeEvent(event)
