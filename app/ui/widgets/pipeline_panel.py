"""Dynamic Pipeline tab with categorized stage dropdown and collapsible cards."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtWidgets

from app.core.models import PersonRecord, PipelineStageConfig, ThemeTokens
from app.engine.module_registry import ModuleRegistry
from app.engine.pipeline import (
    build_default_person_pipeline,
    build_default_pipeline,
    capabilities_after_stages,
    check_module_insertion,
    validate_stage_chain,
)
from app.ui.widgets.stage_card import PipelineStageCard


class PipelinePanel(QtWidgets.QWidget):
    """Configures Global Pre-Face, per-Person, and Global Post-Face dynamic pipelines."""

    pipeline_changed = QtCore.Signal(list)
    pipeline_ui_state_changed = QtCore.Signal(list)

    def __init__(
        self,
        registry: ModuleRegistry,
        theme_tokens: ThemeTokens | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._registry = registry
        self._tokens = theme_tokens or ThemeTokens()
        self._all_stages: list[PipelineStageConfig] = []
        self._persons: list[PersonRecord] = []
        self._stage_cards: list[PipelineStageCard] = []
        self._active_scope: str = "global_pre"
        self._active_person_id: str | None = None

        self._build_ui()

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Propagate live theme changes to all rendered pipeline stage cards."""
        self._tokens = tokens
        for card in self._stage_cards:
            card.apply_theme_tokens(tokens)

    def _build_ui(self) -> None:
        """Create scope selector, categorized Add Stage menu, and scrollable card list."""
        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        scope_row = QtWidgets.QHBoxLayout()
        scope_row.addWidget(QtWidgets.QLabel("Scope:"))
        self._scope_combo = QtWidgets.QComboBox()
        self._scope_combo.currentIndexChanged.connect(self._on_scope_changed)
        scope_row.addWidget(self._scope_combo, stretch=1)
        root_layout.addLayout(scope_row)

        toolbar_row = QtWidgets.QHBoxLayout()
        self._add_stage_button = QtWidgets.QToolButton()
        self._add_stage_button.setText("+ Add Stage")
        self._add_stage_button.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self._add_stage_menu = QtWidgets.QMenu(self._add_stage_button)
        self._add_stage_menu.aboutToShow.connect(self._populate_add_stage_menu)
        self._add_stage_button.setMenu(self._add_stage_menu)
        toolbar_row.addWidget(self._add_stage_button)

        default_button = QtWidgets.QPushButton("Load Default")
        default_button.setToolTip("Load the built-in quick-start pipeline preset")
        default_button.clicked.connect(self._on_load_default_pipeline)
        toolbar_row.addWidget(default_button)
        toolbar_row.addStretch(1)
        root_layout.addLayout(toolbar_row)

        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        self._cards_container = QtWidgets.QWidget()
        self._cards_layout = QtWidgets.QVBoxLayout(self._cards_container)
        self._cards_layout.setContentsMargins(2, 2, 2, 2)
        self._cards_layout.setSpacing(6)
        self._cards_layout.addStretch(1)
        scroll_area.setWidget(self._cards_container)
        root_layout.addWidget(scroll_area, stretch=1)

        self._rebuild_scope_combo()

    def set_data(
        self,
        stages: Sequence[PipelineStageConfig],
        persons: Sequence[PersonRecord],
        selected_person_id: str | None = None,
    ) -> None:
        """Load project stages and Persons, then rebuild the visible stage cards if changed."""
        new_stages = [stage.model_copy(deep=True) for stage in stages]
        new_persons = [person.model_copy(deep=True) for person in persons]
        next_scope = "person" if selected_person_id is not None else self._active_scope
        next_person_id = (
            selected_person_id
            if selected_person_id is not None
            else self._active_person_id
        )
        if (
            new_stages == self._all_stages
            and new_persons == self._persons
            and next_scope == self._active_scope
            and next_person_id == self._active_person_id
            and self._stage_cards
        ):
            return
        self._all_stages = new_stages
        self._persons = new_persons
        self._active_scope = next_scope
        self._active_person_id = next_person_id
        self._rebuild_scope_combo()
        self._rebuild_stage_cards()

    def get_all_stages(self) -> list[PipelineStageConfig]:
        """Return a deep copy of all configured stages across all scopes."""
        return [stage.model_copy(deep=True) for stage in self._all_stages]

    def _rebuild_scope_combo(self) -> None:
        """Populate scope selector with Global Pre, each Person, and Global Post."""
        self._scope_combo.blockSignals(True)
        self._scope_combo.clear()
        self._scope_combo.addItem("Global (Pre-Face)", ("global_pre", None))
        for person in self._persons:
            self._scope_combo.addItem(f"Person: {person.name}", ("person", person.id))
        self._scope_combo.addItem("Global (Post-Face)", ("global_post", None))

        selected_idx = 0
        for idx in range(self._scope_combo.count()):
            if self._scope_combo.itemData(idx) == (
                self._active_scope,
                self._active_person_id,
            ):
                selected_idx = idx
                break
        self._scope_combo.setCurrentIndex(selected_idx)
        self._active_scope, self._active_person_id = self._scope_combo.currentData()
        self._scope_combo.blockSignals(False)

    def _on_scope_changed(self) -> None:
        """Switch active scope and refresh visible cards."""
        scope_data = self._scope_combo.currentData()
        if scope_data is None:
            return
        self._active_scope, self._active_person_id = scope_data
        self._rebuild_stage_cards()

    def _stages_for_scope(
        self, scope: str, person_id: str | None
    ) -> list[PipelineStageConfig]:
        """Return ordered stages belonging to one ``(scope, person_id)`` slice."""
        return sorted(
            (
                stage
                for stage in self._all_stages
                if stage.scope == scope and stage.person_id == person_id
            ),
            key=lambda stage: stage.position,
        )

    def _initial_capabilities_for_active_scope(self) -> set[str]:
        """Compute capabilities already satisfied before the active scope begins."""
        caps = {"frame"}
        if self._active_scope == "global_pre":
            return caps
        pre_stages = self._stages_for_scope("global_pre", None)
        caps = capabilities_after_stages(pre_stages, self._registry, caps)
        if self._active_scope == "person":
            return caps
        # Global post-face inherits capabilities produced by global pre-face.
        return caps

    def _populate_add_stage_menu(self) -> None:
        """Build categorized Add Stage menu, disabling stages with unmet requirements."""
        self._add_stage_menu.clear()
        self._add_stage_menu.setToolTipsVisible(True)

        module_scope = "person" if self._active_scope == "person" else "global"
        grouped_modules = self._registry.list_by_category(scope=module_scope)
        if not grouped_modules:
            empty_action = self._add_stage_menu.addAction("No modules discovered")
            if empty_action is not None:
                empty_action.setEnabled(False)
            return

        current_stages = self._stages_for_scope(
            self._active_scope, self._active_person_id
        )
        available_caps = capabilities_after_stages(
            current_stages,
            self._registry,
            self._initial_capabilities_for_active_scope(),
        )

        for category_name, module_classes in grouped_modules.items():
            category_menu = self._add_stage_menu.addMenu(category_name)
            category_menu.setToolTipsVisible(True)
            for module_cls in module_classes:
                is_allowed, missing_caps = check_module_insertion(
                    module_cls.spec, available_caps
                )
                action = category_menu.addAction(module_cls.spec.name)
                action.setEnabled(is_allowed)
                if not is_allowed:
                    action.setToolTip(
                        f"Requires earlier stage providing: {', '.join(missing_caps)}"
                    )
                action.triggered.connect(
                    lambda _checked=False, mod_id=module_cls.spec.id: self._add_stage(
                        mod_id
                    )
                )

    def _add_stage(self, module_id: str) -> None:
        """Append a newly selected module stage to the active scope."""
        module_cls = self._registry.get_module_class(module_id)
        if module_cls is None:
            return
        current_slice = self._stages_for_scope(
            self._active_scope, self._active_person_id
        )
        new_stage = PipelineStageConfig(
            scope=self._active_scope,  # type: ignore[arg-type]
            person_id=self._active_person_id,
            module_id=module_id,
            position=len(current_slice),
            params=module_cls.get_default_params(),
        )
        self._all_stages.append(new_stage)
        self._emit_and_refresh()

    def _on_load_default_pipeline(self) -> None:
        """Load built-in global stages and seed default swapper on empty Persons."""
        person_stages = [s for s in self._all_stages if s.scope == "person"]
        persons_with_stages = {s.person_id for s in person_stages if s.person_id}
        seeded_person_stages: list[PipelineStageConfig] = []
        for person in self._persons:
            if person.id not in persons_with_stages:
                seeded_person_stages.extend(
                    build_default_person_pipeline(self._registry, person.id)
                )
        self._all_stages = [
            *build_default_pipeline(self._registry),
            *person_stages,
            *seeded_person_stages,
        ]
        self._emit_and_refresh()

    def _on_stage_mutated(self, updated_stage: PipelineStageConfig) -> None:
        """Update one stage's inference-affecting state and re-emit."""
        for idx, existing in enumerate(self._all_stages):
            if existing.id == updated_stage.id:
                self._all_stages[idx] = updated_stage
                break
        self.pipeline_changed.emit(self.get_all_stages())

    def _on_stage_collapsed(self, updated_stage: PipelineStageConfig) -> None:
        """Persist a stage card's collapsed state without triggering pipeline re-runs."""
        for idx, existing in enumerate(self._all_stages):
            if existing.id == updated_stage.id:
                self._all_stages[idx] = updated_stage
                break
        self.pipeline_ui_state_changed.emit(self.get_all_stages())

    def _on_move_stage(self, stage_id: str, delta: int) -> None:
        """Move a stage earlier (-1) or later (+1) within the active scope."""
        current_slice = self._stages_for_scope(
            self._active_scope, self._active_person_id
        )
        stage_ids = [s.id for s in current_slice]
        if stage_id not in stage_ids:
            return
        old_idx = stage_ids.index(stage_id)
        new_idx = max(0, min(len(current_slice) - 1, old_idx + delta))
        if old_idx == new_idx:
            return

        moved = current_slice.pop(old_idx)
        current_slice.insert(new_idx, moved)
        for pos, stage in enumerate(current_slice):
            stage.position = pos

        others = [
            s
            for s in self._all_stages
            if not (
                s.scope == self._active_scope and s.person_id == self._active_person_id
            )
        ]
        self._all_stages = [*others, *current_slice]
        self._emit_and_refresh()

    def _on_delete_stage(self, stage_id: str) -> None:
        """Remove a stage and re-index remaining stages in its scope."""
        self._all_stages = [s for s in self._all_stages if s.id != stage_id]
        current_slice = self._stages_for_scope(
            self._active_scope, self._active_person_id
        )
        for pos, stage in enumerate(current_slice):
            stage.position = pos
        self._emit_and_refresh()

    def _emit_and_refresh(self) -> None:
        """Rebuild visible stage cards and notify listeners of the change."""
        self._rebuild_stage_cards()
        self.pipeline_changed.emit(self.get_all_stages())

    def _rebuild_stage_cards(self) -> None:
        """Clear and reconstruct all collapsible cards for the active scope."""
        self._stage_cards.clear()
        while self._cards_layout.count() > 1:
            layout_item = self._cards_layout.takeAt(0)
            widget = layout_item.widget() if layout_item is not None else None
            if widget is not None:
                widget.deleteLater()

        current_slice = self._stages_for_scope(
            self._active_scope, self._active_person_id
        )
        issues = validate_stage_chain(
            current_slice,
            self._registry,
            self._initial_capabilities_for_active_scope(),
        )
        issues_by_stage = {issue.stage_id: issue.reason for issue in issues}

        for stage in current_slice:
            module_cls = self._registry.get_module_class(stage.module_id)
            card = PipelineStageCard(
                stage_config=stage,
                module_cls=module_cls,
                module_dir=self._registry.get_module_dir(stage.module_id),
                warning_text=issues_by_stage.get(stage.id),
                on_stage_mutated=self._on_stage_mutated,
                on_move_requested=self._on_move_stage,
                on_delete_requested=self._on_delete_stage,
                on_collapsed_changed=self._on_stage_collapsed,
                theme_tokens=self._tokens,
            )
            self._stage_cards.append(card)
            self._cards_layout.insertWidget(self._cards_layout.count() - 1, card)
