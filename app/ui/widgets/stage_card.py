"""Collapsible stage card displayed inside the dynamic Pipeline tab."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtWidgets

from app.core.models import PipelineStageConfig, ThemeTokens
from app.engine.contracts import BaseModule
from app.ui.theme.icons import make_chevron_icon
from app.ui.widgets.param_form import ParameterFormWidget, load_custom_module_widget


class PipelineStageCard(QtWidgets.QFrame):
    """Compact, collapsible card representing one configured pipeline stage."""

    def __init__(
        self,
        stage_config: PipelineStageConfig,
        module_cls: type[BaseModule] | None,
        module_dir: Path | None,
        warning_text: str | None,
        on_stage_mutated: Callable[[PipelineStageConfig], None],
        on_move_requested: Callable[[str, int], None],
        on_delete_requested: Callable[[str], None],
        on_collapsed_changed: Callable[[PipelineStageConfig], None] | None = None,
        theme_tokens: ThemeTokens | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("role", "card")

        self._stage = stage_config.model_copy(deep=True)
        self._on_stage_mutated = on_stage_mutated
        self._on_collapsed_changed = on_collapsed_changed
        self._tokens = theme_tokens or ThemeTokens()
        self._param_form: ParameterFormWidget | None = None

        card_layout = QtWidgets.QVBoxLayout(self)
        card_layout.setContentsMargins(6, 5, 6, 5)
        card_layout.setSpacing(4)

        # Compact header bar: collapse toggle, enable toggle, title, reorder, delete.
        header_row = QtWidgets.QHBoxLayout()
        header_row.setSpacing(4)

        self._collapse_btn = QtWidgets.QToolButton()
        self._collapse_btn.setProperty("role", "compact_icon_btn")
        self._collapse_btn.setFixedSize(22, 22)
        self._collapse_btn.setIconSize(QtCore.QSize(13, 13))
        self._collapse_btn.clicked.connect(self._toggle_collapsed)
        header_row.addWidget(self._collapse_btn)

        self._enable_checkbox = QtWidgets.QCheckBox()
        self._enable_checkbox.setChecked(self._stage.enabled)
        self._enable_checkbox.setToolTip("Enable or bypass this stage")
        self._enable_checkbox.toggled.connect(self._on_enabled_toggled)
        header_row.addWidget(self._enable_checkbox)

        display_title = (
            module_cls.spec.name
            if module_cls is not None
            else f"[Missing] {self._stage.module_id}"
        )
        title_label = QtWidgets.QLabel(display_title)
        title_label.setStyleSheet("font-weight: 600;")
        header_row.addWidget(title_label, stretch=1)

        up_button = QtWidgets.QToolButton()
        up_button.setProperty("role", "compact_icon_btn")
        up_button.setFixedSize(22, 22)
        up_button.setText("↑")
        up_button.setToolTip("Move stage earlier")
        up_button.clicked.connect(lambda: on_move_requested(self._stage.id, -1))
        header_row.addWidget(up_button)

        down_button = QtWidgets.QToolButton()
        down_button.setProperty("role", "compact_icon_btn")
        down_button.setFixedSize(22, 22)
        down_button.setText("↓")
        down_button.setToolTip("Move stage later")
        down_button.clicked.connect(lambda: on_move_requested(self._stage.id, 1))
        header_row.addWidget(down_button)

        remove_button = QtWidgets.QToolButton()
        remove_button.setProperty("role", "compact_icon_btn")
        remove_button.setFixedSize(22, 22)
        remove_button.setText("✕")
        remove_button.setToolTip("Remove stage from pipeline")
        remove_button.clicked.connect(lambda: on_delete_requested(self._stage.id))
        header_row.addWidget(remove_button)
        card_layout.addLayout(header_row)

        if warning_text:
            warning_label = QtWidgets.QLabel(f"⚠ {warning_text}")
            warning_label.setProperty("role", "warning")
            warning_label.setWordWrap(True)
            card_layout.addWidget(warning_label)

        # Collapsible body container hosting the auto-generated parameter form.
        self._body_container = QtWidgets.QWidget()
        body_layout = QtWidgets.QVBoxLayout(self._body_container)
        body_layout.setContentsMargins(0, 0, 0, 0)

        if module_cls is not None and (
            module_cls.params or module_cls.spec.custom_widget_entry
        ):
            resolved_params = module_cls.resolve_params(self._stage.params)
            custom_widget = load_custom_module_widget(
                module_dir=module_dir,
                custom_widget_entry=module_cls.spec.custom_widget_entry,
                values=resolved_params,
                on_change=self._on_params_changed,
            )
            self._param_form = ParameterFormWidget(
                param_specs=module_cls.params,
                initial_values=resolved_params,
                on_values_changed=self._on_params_changed,
                custom_widget=custom_widget,
                theme_tokens=self._tokens,
            )
            body_layout.addWidget(self._param_form)
        else:
            empty_note = QtWidgets.QLabel("No configurable parameters.")
            empty_note.setProperty("role", "muted")
            body_layout.addWidget(empty_note)

        card_layout.addWidget(self._body_container)
        self._apply_collapsed_state()

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Re-tint the collapse chevron and nested parameter reset buttons."""
        self._tokens = tokens
        self._apply_collapsed_state()
        if self._param_form is not None:
            self._param_form.apply_theme_tokens(tokens)

    def _apply_collapsed_state(self) -> None:
        """Show or hide the stage body and update the collapse arrow icon."""
        is_collapsed = self._stage.collapsed
        self._body_container.setVisible(not is_collapsed)
        self._collapse_btn.setIcon(
            make_chevron_icon(self._tokens, "down" if is_collapsed else "up")
        )
        self._collapse_btn.setToolTip(
            "Expand stage settings" if is_collapsed else "Collapse stage settings"
        )

    def _toggle_collapsed(self) -> None:
        """Collapse or expand this card and persist the state without re-running inference."""
        self._stage.collapsed = not self._stage.collapsed
        self._apply_collapsed_state()
        callback = (
            self._on_collapsed_changed
            if self._on_collapsed_changed is not None
            else self._on_stage_mutated
        )
        callback(self._stage.model_copy(deep=True))

    def _on_enabled_toggled(self, is_enabled: bool) -> None:
        """Toggle stage active state and notify the pipeline panel."""
        self._stage.enabled = bool(is_enabled)
        self._on_stage_mutated(self._stage.model_copy(deep=True))

    def _on_params_changed(self, updated_params: dict[str, Any]) -> None:
        """Persist parameter edits and trigger a background preview update."""
        self._stage.params = dict(updated_params)
        self._on_stage_mutated(self._stage.model_copy(deep=True))
