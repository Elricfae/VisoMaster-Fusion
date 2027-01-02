"""Viewport-centered main window hosting docks, Settings panel, and fullscreen overlays."""

from __future__ import annotations

import base64
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from app import APP_NAME, get_app_version
from app.core.models import AppSettings, ThemeRecord, ThemeTokens
from app.engine.backends import BackendRuntime
from app.engine.module_registry import ModuleRegistry
from app.engine.pipeline import PipelineExecutor
from app.storage.app_repo import AppRepository
from app.ui.shell.dock_chrome import DockReduceController
from app.ui.shell.floating_windows import FloatingDockWindowManager
from app.ui.shell.fullscreen_overlay import FullscreenOverlayController
from app.ui.shell.playback_controller import PlaybackController
from app.ui.shell.project_controller import ProjectController
from app.ui.theme.editor_dialog import ThemeEditorDialog
from app.ui.theme.manager import ThemeManager
from app.ui.viewport.viewport import PreviewViewport
from app.ui.widgets.export_panel import ExportPanel
from app.ui.widgets.media_panel import MediaPanel
from app.ui.widgets.persons_panel import PersonsPanel
from app.ui.widgets.pipeline_panel import PipelinePanel
from app.ui.widgets.settings_panel import SettingsPanel
from app.ui.widgets.timeline_panel import TimelinePanel

_PROVIDER_MENU_ITEMS: tuple[tuple[str, str], ...] = (
    ("CUDA (Default)", "cuda"),
    ("Auto (Fastest Available)", "auto"),
    ("TensorRT-RTX", "trt_rtx"),
    ("TensorRT", "tensorrt"),
    ("CoreML (macOS)", "coreml"),
    ("CPU Only", "cpu"),
)


class MainWindow(QtWidgets.QMainWindow):
    """Primary desktop shell keeping window/dock layout decoupled from domain logic."""

    def __init__(
        self,
        app_repo: AppRepository,
        app_settings: AppSettings,
        theme_manager: ThemeManager,
        registry: ModuleRegistry,
        runtime: BackendRuntime,
        executor: PipelineExecutor,
        initial_project_path: Path,
    ) -> None:
        super().__init__()
        self.resize(1440, 860)

        self._app_repo = app_repo
        self._app_settings = app_settings
        self._theme_manager = theme_manager
        self._registry = registry
        self._runtime = runtime
        self._executor = executor
        self._provider_actions: dict[str, QtGui.QAction] = {}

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

        self._build_menus_and_toolbar()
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
        self.viewport = PreviewViewport(self)
        self.setCentralWidget(self.viewport)

        self.media_panel = MediaPanel(
            theme_tokens=tokens,
            default_image_duration_sec=self._app_settings.default_image_duration_sec,
            confirm_delete_to_trash=self._app_settings.confirm_delete_to_trash,
            show_labels=self._app_settings.show_media_card_labels,
            parent=self,
        )
        self.persons_panel = PersonsPanel(theme_tokens=tokens, parent=self)
        self.pipeline_panel = PipelinePanel(self._registry, self)
        self.export_panel = ExportPanel(self)
        self.settings_panel = SettingsPanel(
            initial_settings=self._app_settings, parent=self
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
        """Build File/View menus, provider shortcuts, and viewport toolbar."""
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction("New Project (.viso)...", self._on_new_project)
        file_menu.addAction("Open Project (.viso)...", self._on_open_project_dialog)
        self._recent_menu = file_menu.addMenu("Recent Projects")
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
        for label, key in _PROVIDER_MENU_ITEMS:
            action = provider_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self._app_settings.execution_provider == key)
            action.triggered.connect(
                lambda _checked=False, prov=key: self._on_provider_menu_selected(prov)
            )
            provider_group.addAction(action)
            self._provider_actions[key] = action

        view_menu.addAction("Theme Manager...", self._on_open_theme_editor)

        toolbar = self.addToolBar("Main")
        self._main_toolbar = toolbar
        if toolbar is not None:
            toolbar.setObjectName("toolbar_main")
            toolbar.setMovable(False)
            toolbar.setFloatable(False)
            toolbar.addAction(self._split_action)
            toolbar.addAction(self._fullscreen_action)
            toolbar.addAction(self._fit_view_action)
            self.overlay_controller.set_top_toolbar(toolbar)
        self.statusBar().showMessage("Ready")

    def _on_viewport_auto_fit_changed(self, enabled: bool) -> None:
        self._fit_view_action.blockSignals(True)
        self._fit_view_action.setChecked(bool(enabled))
        self._fit_view_action.blockSignals(False)

    def open_project(self, project_path: Path) -> None:
        self.controller.open_project(project_path)

    def apply_app_settings(self, updated_settings: AppSettings) -> None:
        """Persist and propagate global ``AppSettings`` live across all subsystems."""
        self._app_settings = updated_settings
        self._app_repo.save_app_settings(updated_settings)
        self._runtime.apply_settings(updated_settings)
        self._executor.unload_all()
        self.playback.apply_app_settings(updated_settings)
        self.media_panel.configure_preferences(
            default_image_duration_sec=updated_settings.default_image_duration_sec,
            confirm_delete_to_trash=updated_settings.confirm_delete_to_trash,
            show_labels=updated_settings.show_media_card_labels,
        )
        self.timeline_panel.set_max_zoom_visible_frames(
            updated_settings.timeline_max_zoom_visible_frames
        )
        self.settings_panel.set_settings(updated_settings)
        provider_action = self._provider_actions.get(
            updated_settings.execution_provider
        )
        if provider_action is not None:
            provider_action.setChecked(True)
        self.statusBar().showMessage(
            f"Settings applied (Provider: {updated_settings.execution_provider}, "
            f"Decoder: {updated_settings.video_decoder_backend})"
        )

    def _on_provider_menu_selected(self, provider_key: str) -> None:
        updated = self._app_settings.model_copy(
            update={"execution_provider": provider_key}
        )
        self.apply_app_settings(updated)

    def _on_project_opened(self, project_name: str, ui_layout_b64: str | None) -> None:
        self.setWindowTitle(f"{APP_NAME} {get_app_version()} — {project_name}")
        if ui_layout_b64:
            self.restoreState(base64.b64decode(ui_layout_b64))
            self._dock_reducer.reconcile_after_restore_state()
            self._floating_manager.promote_existing_floating_docks()
        else:
            self._schedule_fit_timeline_dock()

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
        self.timeline_panel.apply_theme_tokens(tokens)
        self._dock_reducer.apply_theme_tokens(tokens)
        self.overlay_controller.apply_theme_tokens(tokens)

    def _on_theme_changed(self, theme_record: ThemeRecord) -> None:
        self._apply_live_theme_tokens(theme_record.tokens)

    def _save_ui_layout(self) -> None:
        repo = self.controller.project_repo
        if repo is None or self.overlay_controller.is_active:
            return
        settings = repo.load_settings()
        raw_state = bytes(self.saveState().data())
        settings.ui_layout_b64 = base64.b64encode(raw_state).decode("ascii")
        repo.save_settings(settings)

    def _on_new_project(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Create VisoMaster Project", "", "VisoMaster Project (*.viso)"
        )
        if selected:
            path = Path(selected)
            if path.suffix.lower() != ".viso":
                path = path.with_suffix(".viso")
            self.open_project(path)

    def _on_open_project_dialog(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open VisoMaster Project", "", "VisoMaster Project (*.viso)"
        )
        if selected:
            self.open_project(Path(selected))

    def _populate_recent_menu(self) -> None:
        self._recent_menu.clear()
        recent_items = self._app_repo.list_recent_projects(limit=8)
        if not recent_items:
            empty = self._recent_menu.addAction("No recent projects")
            if empty is not None:
                empty.setEnabled(False)
            return
        for project_path, project_name in recent_items:
            action = self._recent_menu.addAction(
                f"{project_name} ({project_path.name})"
            )
            action.triggered.connect(
                lambda _checked=False, target=project_path: self.open_project(target)
            )

    def _on_open_theme_editor(self) -> None:
        ThemeEditorDialog(self._theme_manager, self).exec()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self.overlay_controller.is_active:
            self.overlay_controller.exit_fullscreen()
        self._save_ui_layout()
        self.controller.shutdown()
        super().closeEvent(event)
