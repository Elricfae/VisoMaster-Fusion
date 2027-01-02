"""Compact Theme Editor dialog for customizing VisoMaster's 13 theme tokens."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from app.core.models import ThemeRecord, new_entity_id
from app.ui.theme.icons import contrast_text_hex
from app.ui.theme.manager import ThemeManager
from app.ui.widgets.setting_controls import configure_compact_spinbox

# Ordered list of editable color tokens presented as clickable swatch buttons.
_COLOR_TOKEN_FIELDS: tuple[tuple[str, str], ...] = (
    ("bg_base", "Base Background"),
    ("bg_surface", "Panel / Card Surface"),
    ("bg_header", "Widget / Panel Headers"),
    ("bg_elevated", "Elevated Controls"),
    ("text_primary", "Primary Text"),
    ("text_secondary", "Secondary Text"),
    ("text_muted", "Muted Text"),
    ("accent", "Accent"),
    ("danger", "Warning / Danger"),
    ("border", "Border"),
)

_COMMON_UI_FONTS: tuple[str, ...] = (
    "Segoe UI",
    "Inter",
    "Roboto",
    "Arial",
    "Calibri",
    "Verdana",
    "Tahoma",
    "Trebuchet MS",
    "Helvetica Neue",
    "SF Pro Text",
    "Noto Sans",
    "Ubuntu",
    "DejaVu Sans",
    "Georgia",
)

_COMMON_MONO_FONTS: tuple[str, ...] = (
    "Consolas",
    "Cascadia Mono",
    "Cascadia Code",
    "JetBrains Mono",
    "Fira Code",
    "Courier New",
    "Lucida Console",
    "SF Mono",
    "Menlo",
    "Monaco",
    "DejaVu Sans Mono",
    "Ubuntu Mono",
    "Liberation Mono",
)


def _resolve_common_fonts(curated_fonts: Sequence[str]) -> list[str]:
    """Filter ``curated_fonts`` to locally installed families while keeping priority order."""
    installed = set(QtGui.QFontDatabase.families())
    matched = [font for font in curated_fonts if font in installed]
    return matched if matched else list(curated_fonts)


class ThemeEditorDialog(QtWidgets.QDialog):
    """Lets users switch presets, customize colors/fonts live, and manage ``themes/`` files."""

    def __init__(
        self,
        theme_manager: ThemeManager,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Theme Manager")
        self.resize(480, 560)

        self._theme_manager = theme_manager
        self._original_theme = theme_manager.active_theme
        self._working_tokens = theme_manager.active_theme.tokens.model_copy(deep=True)
        self._swatch_buttons: dict[str, QtWidgets.QPushButton] = {}
        self._ui_font_choices = _resolve_common_fonts(_COMMON_UI_FONTS)
        self._mono_font_choices = _resolve_common_fonts(_COMMON_MONO_FONTS)

        self._build_ui()
        self._populate_preset_combo(self._original_theme.id)
        self._sync_controls_from_tokens()

    def _build_ui(self) -> None:
        """Assemble preset selector, color token grid, font dropdowns, and actions."""
        root_layout = QtWidgets.QVBoxLayout(self)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("Preset:"))
        self._preset_combo = QtWidgets.QComboBox()
        self._preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self._preset_combo, stretch=1)

        reload_button = QtWidgets.QPushButton("Reload")
        reload_button.setToolTip(
            "Rescan themes/ folder and reload the selected theme from disk "
            "(reverts unsaved edits)"
        )
        reload_button.clicked.connect(self._on_reload_themes)
        preset_row.addWidget(reload_button)

        self._delete_button = QtWidgets.QPushButton("Delete")
        self._delete_button.clicked.connect(self._on_delete_theme)
        preset_row.addWidget(self._delete_button)
        root_layout.addLayout(preset_row)

        form_layout = QtWidgets.QFormLayout()
        for token_key, token_label in _COLOR_TOKEN_FIELDS:
            swatch_button = QtWidgets.QPushButton()
            swatch_button.setFixedWidth(120)
            swatch_button.clicked.connect(
                lambda _checked=False, key=token_key: self._pick_color(key)
            )
            self._swatch_buttons[token_key] = swatch_button
            form_layout.addRow(token_label, swatch_button)

        self._font_family_combo = QtWidgets.QComboBox()
        self._font_family_combo.currentTextChanged.connect(self._on_font_edited)
        form_layout.addRow("UI Font Family", self._font_family_combo)

        self._font_size_spin = QtWidgets.QSpinBox()
        self._font_size_spin.setRange(8, 18)
        configure_compact_spinbox(self._font_size_spin, "18", min_sample="000")
        self._font_size_spin.valueChanged.connect(self._on_font_edited)
        form_layout.addRow("Base Font Size (pt)", self._font_size_spin)

        self._font_mono_combo = QtWidgets.QComboBox()
        self._font_mono_combo.currentTextChanged.connect(self._on_font_edited)
        form_layout.addRow("Timecode / Mono Font", self._font_mono_combo)
        root_layout.addLayout(form_layout)

        action_row = QtWidgets.QHBoxLayout()
        save_as_button = QtWidgets.QPushButton("Save As Custom...")
        save_as_button.clicked.connect(self._on_save_as_custom)
        action_row.addWidget(save_as_button)

        open_folder_button = QtWidgets.QPushButton("Open Folder")
        open_folder_button.setToolTip(
            f"Open themes folder ({self._theme_manager.themes_dir})"
        )
        open_folder_button.clicked.connect(self._on_open_themes_folder)
        action_row.addWidget(open_folder_button)
        action_row.addStretch(1)

        apply_button = QtWidgets.QPushButton("Apply")
        apply_button.clicked.connect(self._on_apply_and_close)
        cancel_button = QtWidgets.QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        action_row.addWidget(apply_button)
        action_row.addWidget(cancel_button)
        root_layout.addLayout(action_row)

    def _populate_font_combo(
        self,
        combo: QtWidgets.QComboBox,
        choices: Sequence[str],
        current_value: str,
    ) -> None:
        """Fill ``combo`` with curated fonts rendered in their own typeface."""
        entries = list(choices)
        cleaned_current = current_value.strip()
        if cleaned_current and cleaned_current not in entries:
            entries.append(cleaned_current)

        combo.blockSignals(True)
        combo.clear()
        for idx, family in enumerate(entries):
            combo.addItem(family)
            combo.setItemData(
                idx, QtGui.QFont(family), QtCore.Qt.ItemDataRole.FontRole
            )
        selected_idx = combo.findText(cleaned_current)
        if selected_idx >= 0:
            combo.setCurrentIndex(selected_idx)
        elif combo.count() > 0:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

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
        """Reflect ``self._working_tokens`` onto color swatches and font selectors."""
        for token_key, swatch_button in self._swatch_buttons.items():
            hex_color = str(getattr(self._working_tokens, token_key))
            text_color = contrast_text_hex(hex_color)
            swatch_button.setText(hex_color)
            swatch_button.setStyleSheet(
                f"background-color: {hex_color}; color: {text_color}; "
                "border: 1px solid #888;"
            )
        self._populate_font_combo(
            self._font_family_combo,
            self._ui_font_choices,
            self._working_tokens.font_family,
        )
        self._font_size_spin.blockSignals(True)
        self._font_size_spin.setValue(self._working_tokens.font_size_base)
        self._font_size_spin.blockSignals(False)
        self._populate_font_combo(
            self._font_mono_combo,
            self._mono_font_choices,
            self._working_tokens.font_mono,
        )

    def _on_preset_selected(self) -> None:
        """Preview the newly selected preset theme live."""
        preset = self._current_preset()
        self._update_delete_button_state()
        if preset is None:
            return
        self._working_tokens = preset.tokens.model_copy(deep=True)
        self._sync_controls_from_tokens()
        self._theme_manager.preview_tokens(self._working_tokens)

    def _on_reload_themes(self) -> None:
        """Rescan ``themes/`` from disk and reload the selected theme's saved tokens."""
        current_id = str(
            self._preset_combo.currentData() or self._theme_manager.active_theme.id
        )
        self._theme_manager.reload_themes()
        self._populate_preset_combo(current_id)
        self._on_preset_selected()

    def _on_open_themes_folder(self) -> None:
        """Open the app-root ``themes/`` directory in the OS file manager."""
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(self._theme_manager.themes_dir))
        )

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

    def _on_font_edited(self, *_ignored: object) -> None:
        """Update font tokens from dropdowns/spinbox and refresh live preview."""
        family = self._font_family_combo.currentText().strip() or "Segoe UI"
        mono = self._font_mono_combo.currentText().strip() or "Consolas"
        self._working_tokens.font_family = family
        self._working_tokens.font_size_base = int(self._font_size_spin.value())
        self._working_tokens.font_mono = mono
        self._theme_manager.preview_tokens(self._working_tokens)

    def _on_save_as_custom(self) -> None:
        """Prompt for a custom theme name and persist it inside ``themes/``."""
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
        """Delete the selected custom theme file and refresh presets."""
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
            custom_name = (
                f"{preset.name} (Custom)" if preset is not None else "Custom Theme"
            )
            custom_copy = ThemeRecord(
                id=new_entity_id(),
                name=custom_name,
                is_builtin=False,
                tokens=self._working_tokens.model_copy(deep=True),
            )
            self._theme_manager.save_theme(custom_copy, activate=True)
        self.accept()

    def reject(self) -> None:
        """Restore the previously active theme if the user cancels."""
        self._theme_manager.apply_theme(self._original_theme.id, persist=False)
        super().reject()
