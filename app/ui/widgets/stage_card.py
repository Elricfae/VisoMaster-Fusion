"""Collapsible stage card displayed inside the dynamic Pipeline tab."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6 import QtWidgets

from app.core.models import PipelineStageConfig
from app.engine.contracts import BaseModule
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
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("role", "card")

        self._stage = stage_config.model_copy(deep=True)
        self._on_stage_mutated = on_stage_mutated

        card_layout = QtWidgets.QVBoxLayout(self)
        card_layout.setContentsMargins(6, 5, 6, 5)
        card_layout.setSpacing(4)

        # Compact header bar: collapse toggle, enable toggle, title, reorder, delete.
        header_row = QtWidgets.QHBoxLayout()
        header_row.setSpacing(4)

        self._collapse_btn = QtWidgets.QToolButton()
        self._collapse_btn.setFixedWidth(22)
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
        up_button.setText("↑")
        up_button.setToolTip("Move stage earlier")
        up_button.clicked.connect(lambda: on_move_requested(self._stage.id, -1))
        header_row.addWidget(up_button)

        down_button = QtWidgets.QToolButton()
        down_button.setText("↓")
        down_button.setToolTip("Move stage later")
        down_button.clicked.connect(lambda: on_move_requested(self._stage.id, 1))
        header_row.addWidget(down_button)

        remove_button = QtWidgets.QToolButton()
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
            param_form = ParameterFormWidget(
                param_specs=module_cls.params,
                initial_values=resolved_params,
                on_values_changed=self._on_params_changed,
                custom_widget=custom_widget,
            )
            body_layout.addWidget(param_form)
        else:
            empty_note = QtWidgets.QLabel("No configurable parameters.")
            empty_note.setProperty("role", "muted")
            body_layout.addWidget(empty_note)

        card_layout.addWidget(self._body_container)
        self._apply_collapsed_state()

    def _apply_collapsed_state(self) -> None:
        """Show or hide the stage body and update the chevron symbol."""
        is_collapsed = self._stage.collapsed
        self._body_container.setVisible(not is_collapsed)
        self._collapse_btn.setText("▸" if is_collapsed else "▾")

    def _toggle_collapsed(self) -> None:
        """Collapse or expand this card and persist the state."""
        self._stage.collapsed = not self._stage.collapsed
        self._apply_collapsed_state()
        self._on_stage_mutated(self._stage.model_copy(deep=True))

    def _on_enabled_toggled(self, is_enabled: bool) -> None:
        """Toggle stage active state and notify the pipeline panel."""
        self._stage.enabled = bool(is_enabled)
        self._on_stage_mutated(self._stage.model_copy(deep=True))

    def _on_params_changed(self, updated_params: dict[str, Any]) -> None:
        """Persist parameter edits and trigger a background preview update."""
        self._stage.params = dict(updated_params)
        self._on_stage_mutated(self._stage.model_copy(deep=True))
