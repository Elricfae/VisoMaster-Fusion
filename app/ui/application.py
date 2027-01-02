"""Qt application bootstrap wiring storage, AppSettings, theming, discovery, and MainWindow."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6 import QtWidgets

from app import APP_NAME
from app.core.console import log_info, log_warn
from app.core.events import EventBus
from app.core.paths import (
    ensure_rt_engines_layout,
    get_default_workspace_path,
    get_recordings_dir,
    get_settings_dir,
    get_temp_files_dir,
    get_workspaces_dir,
)
from app.engine.backends import BackendRuntime, clamp_gpu_id
from app.engine.module_registry import ModuleRegistry
from app.engine.pipeline import PipelineExecutor
from app.storage.app_repo import AppRepository
from app.ui.shell.main_window import MainWindow
from app.ui.theme.manager import ThemeManager

logger = logging.getLogger(__name__)


def _resolve_initial_project_path(
    requested_path: Path | None, app_repo: AppRepository
) -> Path:
    """Choose the project to open: CLI argument -> latest existing recent -> default."""
    if requested_path is not None:
        return Path(requested_path)

    for recent_path, _ in app_repo.list_recent_projects(limit=5):
        if recent_path.is_file():
            return recent_path

    return get_default_workspace_path()


def run_application(
    gpu_id: int = 0,
    project_path: Path | None = None,
    qt_args: list[str] | None = None,
) -> int:
    """Initialize core services, load ``AppSettings``, show ``MainWindow``, and run Qt."""
    qt_app = QtWidgets.QApplication(qt_args or [APP_NAME])
    qt_app.setApplicationName(APP_NAME)

    # Ensure portable project-root storage and RT-Engines directories exist on startup.
    get_settings_dir()
    get_workspaces_dir()
    get_recordings_dir()
    get_temp_files_dir()
    ensure_rt_engines_layout()

    event_bus = EventBus()

    app_repo = AppRepository()
    app_settings = app_repo.load_app_settings()
    if gpu_id != 0:
        app_settings = app_settings.model_copy(update={"gpu_id": gpu_id})

    theme_manager = ThemeManager(qt_app, app_repo)
    theme_manager.apply_theme(theme_manager.active_theme.id, persist=False)

    registry = ModuleRegistry()
    registry.discover()
    if registry.warnings:
        for warning in registry.warnings:
            logger.warning(
                "Module load warning (%s): %s", warning.module_path, warning.reason
            )
            log_warn("Registry", f"{warning.module_path}: {warning.reason}")

    runtime = BackendRuntime(
        gpu_id=app_settings.gpu_id,
        preferred_provider=app_settings.execution_provider,
        intra_op_threads=app_settings.ort_intra_op_threads,
        inter_op_threads=app_settings.ort_inter_op_threads,
        event_bus=event_bus,
    )

    # Sanitize persisted GPU ordinal or unavailable provider so startup never fails.
    safe_gpu_id = clamp_gpu_id(app_settings.gpu_id)
    selectable_keys = {key for _label, key in runtime.list_selectable_providers()}
    safe_provider = (
        app_settings.execution_provider
        if app_settings.execution_provider in selectable_keys
        else "auto"
    )
    if (
        safe_gpu_id != app_settings.gpu_id
        or safe_provider != app_settings.execution_provider
    ):
        app_settings = app_settings.model_copy(
            update={"gpu_id": safe_gpu_id, "execution_provider": safe_provider}
        )
        app_repo.save_app_settings(app_settings)
        runtime.apply_settings(app_settings)

    log_info(
        "App",
        f"Starting {APP_NAME} | provider={app_settings.execution_provider} "
        f"| gpu={app_settings.gpu_id} | modules={len(registry.list_modules())}",
    )

    executor = PipelineExecutor(registry=registry, runtime=runtime)

    initial_project = _resolve_initial_project_path(project_path, app_repo)
    window = MainWindow(
        app_repo=app_repo,
        app_settings=app_settings,
        theme_manager=theme_manager,
        registry=registry,
        runtime=runtime,
        executor=executor,
        initial_project_path=initial_project,
        event_bus=event_bus,
    )
    window.show_initial()
    return int(qt_app.exec())
