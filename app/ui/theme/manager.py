"""Live theme loader, file-store bridge, and stylesheet applicator."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from app.core.models import ThemeRecord, ThemeTokens
from app.storage.app_repo import AppRepository
from app.storage.theme_store import ThemeStore
from app.ui.theme.tokens import compile_theme_qss


class ThemeManager(QtCore.QObject):
    """Manages active and shareable file-based themes in ``<app_root>/themes/``."""

    theme_changed = QtCore.Signal(object)
    tokens_previewed = QtCore.Signal(object)

    def __init__(
        self,
        qt_app: QtWidgets.QApplication,
        app_repo: AppRepository,
        theme_store: ThemeStore | None = None,
    ) -> None:
        super().__init__(qt_app)
        self._qt_app = qt_app
        self._app_repo = app_repo
        self._theme_store = theme_store if theme_store is not None else ThemeStore()
        self._theme_store.ensure_builtin_themes()
        self._theme_store.migrate_from_app_repo(app_repo)
        self._active_theme = self._load_initial_theme()

    @property
    def active_theme(self) -> ThemeRecord:
        """Return the currently applied ``ThemeRecord``."""
        return self._active_theme

    @property
    def themes_dir(self) -> Path:
        """Return the app-root ``themes/`` folder storing shareable theme JSON files."""
        return self._theme_store.themes_dir

    def _load_initial_theme(self) -> ThemeRecord:
        """Resolve the persisted active theme ID, falling back to Dark."""
        active_id = self._app_repo.get_active_theme_id()
        stored_theme = self._theme_store.get_theme(active_id)
        if stored_theme is not None:
            return stored_theme

        dark_theme = self._theme_store.get_theme("dark")
        if dark_theme is not None:
            return dark_theme

        available_themes = self._theme_store.list_themes()
        if available_themes:
            return available_themes[0]
        return ThemeRecord(id="dark", name="VisoMaster Dark", is_builtin=True)

    def list_themes(self) -> list[ThemeRecord]:
        """Return all built-in and custom/shared themes from ``themes/``."""
        return self._theme_store.list_themes()

    def reload_themes(self) -> list[ThemeRecord]:
        """Rescan ``themes/`` from disk so newly added user themes appear immediately."""
        self._theme_store.ensure_builtin_themes()
        return self._theme_store.list_themes()

    def preview_tokens(self, preview_tokens: ThemeTokens) -> None:
        """Apply ``preview_tokens`` immediately without persisting to disk."""
        self._qt_app.setStyleSheet(compile_theme_qss(preview_tokens))
        self.tokens_previewed.emit(preview_tokens)

    def apply_theme(self, theme_id: str, persist: bool = True) -> ThemeRecord:
        """Load, apply, and optionally persist the theme identified by ``theme_id``."""
        target_theme = self._theme_store.get_theme(theme_id) or self._active_theme
        self._active_theme = target_theme
        self._qt_app.setStyleSheet(compile_theme_qss(target_theme.tokens))
        if persist:
            self._app_repo.set_active_theme_id(target_theme.id)
        self.theme_changed.emit(target_theme)
        return target_theme

    def save_theme(
        self, theme_record: ThemeRecord, activate: bool = True
    ) -> ThemeRecord:
        """Persist a new or edited custom theme JSON file inside ``themes/``."""
        self._theme_store.save_theme(theme_record)
        if activate:
            return self.apply_theme(theme_record.id, persist=True)
        return theme_record

    def delete_theme(self, theme_id: str) -> bool:
        """Delete a non-built-in theme file and fall back to ``dark`` if it was active."""
        was_deleted = self._theme_store.delete_theme(theme_id)
        if was_deleted and self._active_theme.id == theme_id:
            self.apply_theme("dark", persist=True)
        return was_deleted
