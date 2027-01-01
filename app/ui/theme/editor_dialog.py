"""Compact Theme Editor dialog for customizing VisoMaster's 12 theme tokens."""

from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from app.core.models import ThemeRecord, new_entity_id
from app.ui.theme.manager import ThemeManager

# Ordered list of editable color tokens presented as clickable swatch buttons.
_COLOR_TOKEN_FIELDS: tuple[tuple[str, str], ...] = (
    ("bg_base", "Base Background"),
    ("bg_surface", "Panel / Card Surface"),
    ("bg_elevated", "Elevated Controls"),
    ("text_primary", "Primary Text"),
    ("text_secondary", "Secondary Text"),
    ("text_muted", "Muted Text"),
    ("accent", "Accent"),
    ("danger", "Warning / Danger"),
    ("border", "Border"),
)


class ThemeEditorDialog(QtWidgets.QDialog):
    """Lets users switch built-in presets or customize colors/fonts with live preview."""

    def __init__(
        self,
        theme_manager: ThemeManager,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Theme Manager")
        self.resize(440, 480)

        self._theme_manager = theme_manager
        self._original_theme = theme_manager.active_theme
        self._working_tokens = theme_manager.active_theme.tokens.model_copy(deep=True)
        self._swatch_buttons: dict[str, QtWidgets.QPushButton] = {}

        self._build_ui()
        self._populate_preset_combo(self._original_theme.id)
        self._sync_controls_from_tokens()

    def _build_ui(self) -> None:
        """Assemble preset selector, color token grid, font selectors, and actions."""
        root_layout = QtWidgets.QVBoxLayout(self)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("Preset:"))
        self._preset_combo = QtWidgets.QComboBox()
        self._preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self._preset_combo, stretch=1)

        self._delete_button = QtWidgets.QPushButton("Delete")
        self._delete_button.clicked.connect(self._on_delete_theme)
        preset_row.addWidget(self._delete_button)
        root_layout.addLayout(preset_row)

        form_layout = QtWidgets.QFormLayout()
        for token_key, token_label in _COLOR_TOKEN_FIELDS:
            swatch_button = QtWidgets.QPushButton()
            swatch_button.setFixedWidth(110)
            swatch_button.clicked.connect(
                lambda _checked=False, key=token_key: self._pick_color(key)
            )
            self._swatch_buttons[token_key] = swatch_button
            form_layout.addRow(token_label, swatch_button)

        self._font_family_edit = QtWidgets.QLineEdit()
        self._font_family_edit.editingFinished.connect(self._on_font_edited)
        form_layout.addRow("UI Font Family", self._font_family_edit)

        self._font_size_spin = QtWidgets.QSpinBox()
        self._font_size_spin.setRange(8, 18)
        self._font_size_spin.valueChanged.connect(self._on_font_edited)
        form_layout.addRow("Base Font Size (pt)", self._font_size_spin)

        self._font_mono_edit = QtWidgets.QLineEdit()
        self._font_mono_edit.editingFinished.connect(self._on_font_edited)
        form_layout.addRow("Timecode / Mono Font", self._font_mono_edit)
        root_layout.addLayout(form_layout)

        action_row = QtWidgets.QHBoxLayout()
        save_as_button = QtWidgets.QPushButton("Save As Custom...")
        save_as_button.clicked.connect(self._on_save_as_custom)
        action_row.addWidget(save_as_button)
        action_row.addStretch(1)

        apply_button = QtWidgets.QPushButton("Apply")
        apply_button.clicked.connect(self._on_apply_and_close)
        cancel_button = QtWidgets.QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        action_row.addWidget(apply_button)
        action_row.addWidget(cancel_button)
        root_layout.addLayout(action_row)

    def _populate_preset_combo(self, selected_theme_id: str) -> None:
        """Refresh the preset combo box from ``ThemeManager``."""
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        selected_index = 0
        for idx, theme in enumerate(self._theme_manager.list_themes()):
            label = f"{theme.name} (Built-in)" if theme.is_builtin else theme.name
            self._preset_combo.addItem(label, theme.id)
            if theme.id == selected_theme_id:
                selected_index = idx
        self._preset_combo.setCurrentIndex(selected_index)
        self._preset_combo.blockSignals(False)
        self._update_delete_button_state()

    def _current_preset(self) -> ThemeRecord | None:
        """Return the ``ThemeRecord`` currently chosen in the preset dropdown."""
        theme_id = self._preset_combo.currentData()
        if not theme_id:
            return None
        for theme in self._theme_manager.list_themes():
            if theme.id == theme_id:
                return theme
        return None

    def _update_delete_button_state(self) -> None:
        """Allow deleting only user-created themes."""
        preset = self._current_preset()
        self._delete_button.setEnabled(preset is not None and not preset.is_builtin)

    def _sync_controls_from_tokens(self) -> None:
        """Reflect ``self._working_tokens`` onto color swatches and font inputs."""
        for token_key, swatch_button in self._swatch_buttons.items():
            hex_color = str(getattr(self._working_tokens, token_key))
            swatch_button.setText(hex_color)
            swatch_button.setStyleSheet(
                f"background-color: {hex_color}; color: #ffffff; border: 1px solid #888;"
            )
        self._font_family_edit.setText(self._working_tokens.font_family)
        self._font_size_spin.blockSignals(True)
        self._font_size_spin.setValue(self._working_tokens.font_size_base)
        self._font_size_spin.blockSignals(False)
        self._font_mono_edit.setText(self._working_tokens.font_mono)

    def _on_preset_selected(self) -> None:
        """Preview the newly selected preset theme live."""
        preset = self._current_preset()
        self._update_delete_button_state()
        if preset is None:
            return
        self._working_tokens = preset.tokens.model_copy(deep=True)
        self._sync_controls_from_tokens()
        self._theme_manager.preview_tokens(self._working_tokens)

    def _pick_color(self, token_key: str) -> None:
        """Open a Qt color picker for one theme token and preview live."""
        current_hex = str(getattr(self._working_tokens, token_key))
        chosen_color = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(current_hex), self, f"Pick color for {token_key}"
        )
        if not chosen_color.isValid():
            return
        setattr(self._working_tokens, token_key, chosen_color.name())
        self._sync_controls_from_tokens()
        self._theme_manager.preview_tokens(self._working_tokens)

    def _on_font_edited(self) -> None:
        """Update font tokens from form inputs and refresh live preview."""
        family = self._font_family_edit.text().strip() or "Segoe UI"
        mono = self._font_mono_edit.text().strip() or "Consolas"
        self._working_tokens.font_family = family
        self._working_tokens.font_size_base = int(self._font_size_spin.value())
        self._working_tokens.font_mono = mono
        self._theme_manager.preview_tokens(self._working_tokens)

    def _on_save_as_custom(self) -> None:
        """Prompt for a custom theme name and persist it to ``app_data.db``."""
        theme_name, accepted = QtWidgets.QInputDialog.getText(
            self, "Save Custom Theme", "Theme name:"
        )
        cleaned_name = theme_name.strip()
        if not accepted or not cleaned_name:
            return
        custom_theme = ThemeRecord(
            id=new_entity_id(),
            name=cleaned_name,
            is_builtin=False,
            tokens=self._working_tokens.model_copy(deep=True),
        )
        self._theme_manager.save_theme(custom_theme, activate=True)
        self._populate_preset_combo(custom_theme.id)

    def _on_delete_theme(self) -> None:
        """Delete the selected custom theme and refresh presets."""
        preset = self._current_preset()
        if preset is None or preset.is_builtin:
            return
        if self._theme_manager.delete_theme(preset.id):
            self._populate_preset_combo(self._theme_manager.active_theme.id)
            self._on_preset_selected()

    def _on_apply_and_close(self) -> None:
        """Persist either the selected preset or edited custom tokens, then close."""
        preset = self._current_preset()
        if preset is not None and not preset.is_builtin:
            updated = preset.model_copy(
                update={"tokens": self._working_tokens.model_copy(deep=True)}
            )
            self._theme_manager.save_theme(updated, activate=True)
        elif preset is not None and preset.tokens == self._working_tokens:
            self._theme_manager.apply_theme(preset.id, persist=True)
        else:
            custom_copy = ThemeRecord(
                id=new_entity_id(),
                name="Custom Theme",
                is_builtin=False,
                tokens=self._working_tokens.model_copy(deep=True),
            )
            self._theme_manager.save_theme(custom_copy, activate=True)
        self.accept()

    def reject(self) -> None:
        """Restore the previously active theme if the user cancels."""
        self._theme_manager.apply_theme(self._original_theme.id, persist=False)
        super().reject()
