"""Live theme loader, persistence bridge, and stylesheet applicator."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from app.core.models import ThemeRecord, ThemeTokens
from app.storage.app_repo import AppRepository
from app.ui.theme.tokens import compile_theme_qss


class ThemeManager(QtCore.QObject):
    """Manages active and custom themes backed by ``AppRepository``."""

    theme_changed = QtCore.Signal(object)

    def __init__(self, qt_app: QtWidgets.QApplication, app_repo: AppRepository) -> None:
        super().__init__(qt_app)
        self._qt_app = qt_app
        self._app_repo = app_repo
        self._active_theme = self._load_initial_theme()

    @property
    def active_theme(self) -> ThemeRecord:
        """Return the currently applied ``ThemeRecord``."""
        return self._active_theme

    def _load_initial_theme(self) -> ThemeRecord:
        """Resolve the persisted active theme ID, falling back to Dark."""
        active_id = self._app_repo.get_active_theme_id()
        stored_theme = self._app_repo.get_theme(active_id)
        if stored_theme is not None:
            return stored_theme

        available_themes = self._app_repo.list_themes()
        if available_themes:
            return available_themes[0]
        return ThemeRecord(id="dark", name="VisoMaster Dark", is_builtin=True)

    def list_themes(self) -> list[ThemeRecord]:
        """Return all built-in and custom themes from ``app_data.db``."""
        return self._app_repo.list_themes()

    def preview_tokens(self, preview_tokens: ThemeTokens) -> None:
        """Apply ``preview_tokens`` immediately without persisting to disk."""
        self._qt_app.setStyleSheet(compile_theme_qss(preview_tokens))

    def apply_theme(self, theme_id: str, persist: bool = True) -> ThemeRecord:
        """Load, apply, and optionally persist the theme identified by ``theme_id``."""
        target_theme = self._app_repo.get_theme(theme_id) or self._active_theme
        self._active_theme = target_theme
        self._qt_app.setStyleSheet(compile_theme_qss(target_theme.tokens))
        if persist:
            self._app_repo.set_active_theme_id(target_theme.id)
        self.theme_changed.emit(target_theme)
        return target_theme

    def save_theme(
        self, theme_record: ThemeRecord, activate: bool = True
    ) -> ThemeRecord:
        """Persist a new or edited custom theme to ``app_data.db``."""
        self._app_repo.upsert_theme(theme_record)
        if activate:
            return self.apply_theme(theme_record.id, persist=True)
        return theme_record

    def delete_theme(self, theme_id: str) -> bool:
        """Delete a non-built-in theme and fall back to ``dark`` if it was active."""
        was_deleted = self._app_repo.delete_theme(theme_id)
        if was_deleted and self._active_theme.id == theme_id:
            self.apply_theme("dark", persist=True)
        return was_deleted
