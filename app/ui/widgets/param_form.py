"""Declarative parameter-schema to PySide6 form builder.

Auto-generates compact controls from ``BaseModule.params`` and optionally mounts
a module's lazy custom Qt widget inside an error boundary.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from app.engine.contracts import (
    AssetParam,
    BoolParam,
    ChoiceParam,
    ColorParam,
    FloatParam,
    IntParam,
    ParamSpec,
    TextParam,
)

logger = logging.getLogger(__name__)


def load_custom_module_widget(
    module_dir: Path | None,
    custom_widget_entry: str | None,
    values: Mapping[str, Any],
    on_change: Callable[[dict[str, Any]], None],
) -> QtWidgets.QWidget | None:
    """Lazily load and instantiate a module's optional ``widget.py`` hook safely."""
    if module_dir is None or not custom_widget_entry or ":" not in custom_widget_entry:
        return None
    file_stem, factory_name = custom_widget_entry.split(":", 1)
    widget_file = module_dir / f"{file_stem}.py"
    if not widget_file.is_file():
        return None

    try:
        spec = importlib.util.spec_from_file_location(
            f"visomaster_widget_{module_dir.name}", widget_file
        )
        if spec is None or spec.loader is None:
            return None
        loaded_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded_mod)
        factory_fn = getattr(loaded_mod, factory_name)
        custom_widget = factory_fn(dict(values), on_change)
        if isinstance(custom_widget, QtWidgets.QWidget):
            return custom_widget
    except Exception as exc:
        logger.warning(
            "Failed to load custom widget '%s' from %s: %s",
            custom_widget_entry,
            module_dir,
            exc,
        )
    return None


class ParameterFormWidget(QtWidgets.QWidget):
    """Auto-generated form reflecting a module's declarative ``ParamSpec`` tuple."""

    def __init__(
        self,
        param_specs: Sequence[ParamSpec],
        initial_values: Mapping[str, Any],
        on_values_changed: Callable[[dict[str, Any]], None],
        custom_widget: QtWidgets.QWidget | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._param_specs = tuple(param_specs)
        self._values: dict[str, Any] = dict(initial_values)
        self._on_values_changed = on_values_changed
        self._row_widgets: dict[str, tuple[QtWidgets.QWidget, QtWidgets.QWidget]] = {}

        outer_layout = QtWidgets.QVBoxLayout(self)
        outer_layout.setContentsMargins(6, 4, 6, 6)
        outer_layout.setSpacing(4)

        form_layout = QtWidgets.QFormLayout()
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(6)
        outer_layout.addLayout(form_layout)

        for param_spec in self._param_specs:
            label_widget = QtWidgets.QLabel(param_spec.label)
            if param_spec.tooltip:
                label_widget.setToolTip(param_spec.tooltip)
            control_widget = self._create_control(param_spec)
            if param_spec.tooltip:
                control_widget.setToolTip(param_spec.tooltip)
            form_layout.addRow(label_widget, control_widget)
            self._row_widgets[param_spec.key] = (label_widget, control_widget)

        if custom_widget is not None:
            outer_layout.addWidget(custom_widget)

        self._refresh_visibility()

    def _emit_value(self, param_key: str, new_value: Any) -> None:
        """Update local parameter state, refresh ``visible_when``, and notify parent."""
        self._values[param_key] = new_value
        self._refresh_visibility()
        self._on_values_changed(dict(self._values))

    def _refresh_visibility(self) -> None:
        """Show or hide rows whose ``visible_when`` condition matches current values."""
        for param_spec in self._param_specs:
            if param_spec.visible_when is None:
                continue
            parent_key, expected_value = param_spec.visible_when
            is_visible = self._values.get(parent_key) == expected_value
            label_widget, control_widget = self._row_widgets[param_spec.key]
            label_widget.setVisible(is_visible)
            control_widget.setVisible(is_visible)

    def _create_control(self, param_spec: ParamSpec) -> QtWidgets.QWidget:
        """Build the Qt widget corresponding to a single ``ParamSpec``."""
        current_value = self._values.get(param_spec.key, param_spec.default)

        if isinstance(param_spec, BoolParam):
            checkbox = QtWidgets.QCheckBox()
            checkbox.setChecked(bool(current_value))
            checkbox.toggled.connect(
                lambda checked, key=param_spec.key: self._emit_value(key, checked)
            )
            return checkbox

        if isinstance(param_spec, IntParam):
            return self._build_int_control(param_spec, int(current_value))

        if isinstance(param_spec, FloatParam):
            return self._build_float_control(param_spec, float(current_value))

        if isinstance(param_spec, ChoiceParam):
            combo = QtWidgets.QComboBox()
            combo.addItems(list(param_spec.choices))
            if str(current_value) in param_spec.choices:
                combo.setCurrentText(str(current_value))
            combo.currentTextChanged.connect(
                lambda text, key=param_spec.key: self._emit_value(key, text)
            )
            return combo

        if isinstance(param_spec, ColorParam):
            return self._build_color_control(param_spec, str(current_value))

        if isinstance(param_spec, AssetParam):
            return self._build_asset_control(param_spec, str(current_value))

        assert isinstance(param_spec, TextParam)
        line_edit = QtWidgets.QLineEdit(str(current_value))
        line_edit.setPlaceholderText(param_spec.placeholder)
        line_edit.editingFinished.connect(
            lambda edit=line_edit, key=param_spec.key: self._emit_value(
                key, edit.text()
            )
        )
        return line_edit

    def _build_int_control(
        self, param_spec: IntParam, initial_val: int
    ) -> QtWidgets.QWidget:
        """Pair a horizontal slider with an integer spinbox."""
        container = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)

        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(param_spec.min_value, param_spec.max_value)
        slider.setSingleStep(param_spec.step)
        slider.setValue(initial_val)

        spinbox = QtWidgets.QSpinBox()
        spinbox.setRange(param_spec.min_value, param_spec.max_value)
        spinbox.setSingleStep(param_spec.step)
        spinbox.setValue(initial_val)

        def on_slider(val: int) -> None:
            spinbox.blockSignals(True)
            spinbox.setValue(val)
            spinbox.blockSignals(False)
            self._emit_value(param_spec.key, val)

        def on_spin(val: int) -> None:
            slider.blockSignals(True)
            slider.setValue(val)
            slider.blockSignals(False)
            self._emit_value(param_spec.key, val)

        slider.valueChanged.connect(on_slider)
        spinbox.valueChanged.connect(on_spin)
        row.addWidget(slider, stretch=1)
        row.addWidget(spinbox)
        return container

    def _build_float_control(
        self, param_spec: FloatParam, initial_val: float
    ) -> QtWidgets.QWidget:
        """Pair a scaled integer slider with a double spinbox for smooth dragging."""
        container = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)

        step_scale = max(1, int(round(1.0 / max(param_spec.step, 1e-4))))
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(
            int(round(param_spec.min_value * step_scale)),
            int(round(param_spec.max_value * step_scale)),
        )
        slider.setValue(int(round(initial_val * step_scale)))

        spinbox = QtWidgets.QDoubleSpinBox()
        spinbox.setDecimals(param_spec.decimals)
        spinbox.setRange(param_spec.min_value, param_spec.max_value)
        spinbox.setSingleStep(param_spec.step)
        spinbox.setValue(initial_val)

        def on_slider(int_val: int) -> None:
            float_val = round(int_val / float(step_scale), param_spec.decimals)
            spinbox.blockSignals(True)
            spinbox.setValue(float_val)
            spinbox.blockSignals(False)
            self._emit_value(param_spec.key, float_val)

        def on_spin(float_val: float) -> None:
            slider.blockSignals(True)
            slider.setValue(int(round(float_val * step_scale)))
            slider.blockSignals(False)
            self._emit_value(param_spec.key, float_val)

        slider.valueChanged.connect(on_slider)
        spinbox.valueChanged.connect(on_spin)
        row.addWidget(slider, stretch=1)
        row.addWidget(spinbox)
        return container

    def _build_color_control(
        self, param_spec: ColorParam, initial_hex: str
    ) -> QtWidgets.QWidget:
        """Build a color swatch button that opens ``QColorDialog``."""
        button = QtWidgets.QPushButton(initial_hex)
        button.setStyleSheet(f"background-color: {initial_hex}; color: #ffffff;")

        def pick_color() -> None:
            chosen = QtWidgets.QColorDialog.getColor(
                QtGui.QColor(self._values.get(param_spec.key, initial_hex)), self
            )
            if chosen.isValid():
                hex_val = chosen.name()
                button.setText(hex_val)
                button.setStyleSheet(f"background-color: {hex_val}; color: #ffffff;")
                self._emit_value(param_spec.key, hex_val)

        button.clicked.connect(pick_color)
        return button

    def _build_asset_control(
        self, param_spec: AssetParam, initial_path: str
    ) -> QtWidgets.QWidget:
        """Build a text box paired with a file-browse button."""
        container = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)

        path_edit = QtWidgets.QLineEdit(initial_path)
        browse_button = QtWidgets.QPushButton("...")
        browse_button.setFixedWidth(28)

        def browse_file() -> None:
            selected_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, f"Select {param_spec.label}"
            )
            if selected_path:
                path_edit.setText(selected_path)
                self._emit_value(param_spec.key, selected_path)

        path_edit.editingFinished.connect(
            lambda: self._emit_value(param_spec.key, path_edit.text())
        )
        browse_button.clicked.connect(browse_file)
        row.addWidget(path_edit, stretch=1)
        row.addWidget(browse_button)
        return container
