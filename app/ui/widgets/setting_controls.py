"""Shared helpers for compact buttonless spinboxes and per-setting reset buttons."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import ThemeTokens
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
from app.ui.theme.icons import make_reset_icon
from app.ui.widgets.responsive_layout import fit_spinbox_to_text


def configure_compact_spinbox(
    spinbox: QtWidgets.QAbstractSpinBox,
    sample_text: str,
    *,
    min_sample: str = "000",
    alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignCenter,
) -> None:
    """Center and compactly size ``spinbox`` (arrows are hidden via global QSS).

    Note: Do not set ``ButtonSymbols.NoButtons`` when QSS styles ``QAbstractSpinBox``,
    as Qt 6's ``QStyleSheetStyle`` collapses ``SC_SpinBoxEditField`` to 1 px wide.
    """
    spinbox.setAlignment(alignment)
    line_edit = spinbox.lineEdit()
    if line_edit is not None:
        line_edit.setTextMargins(3, 0, 3, 0)
    fit_spinbox_to_text(spinbox, sample_text, min_sample=min_sample)


def format_param_default(param_spec: ParamSpec) -> str:
    """Format a ``ParamSpec`` default value into a concise tooltip label."""
    if isinstance(param_spec, BoolParam):
        return "On" if param_spec.default else "Off"
    if isinstance(param_spec, FloatParam):
        return f"{param_spec.default:.{param_spec.decimals}f}"
    if isinstance(param_spec, IntParam):
        return str(param_spec.default)
    if isinstance(param_spec, (ChoiceParam, ColorParam)):
        return str(param_spec.default)
    if isinstance(param_spec, (TextParam, AssetParam)):
        return param_spec.default or "Empty"
    return str(param_spec.default)


class ResetDefaultButton(QtWidgets.QToolButton):
    """Compact themed revert-to-default icon button enabled only when modified."""

    def __init__(
        self,
        default_label: str,
        theme_tokens: ThemeTokens | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._default_label = default_label
        self._modified = False

        self.setProperty("role", "reset_default_btn")
        self.setFixedSize(20, 20)
        self.setIconSize(QtCore.QSize(12, 12))
        self.setAutoRaise(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.apply_theme_tokens(theme_tokens or ThemeTokens())
        self.set_modified(False)

    def set_default_label(self, default_label: str) -> None:
        """Update the default value text displayed in the tooltip."""
        self._default_label = default_label
        self._sync_tooltip()

    def set_modified(self, modified: bool) -> None:
        """Enable the button when the setting differs from its default value."""
        self._modified = bool(modified)
        self.setEnabled(self._modified)
        self._sync_tooltip()

    def _sync_tooltip(self) -> None:
        if self._modified:
            self.setToolTip(f"Reset to default ({self._default_label})")
        else:
            self.setToolTip(f"At default ({self._default_label})")

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Re-tint the reset icon whenever the active theme changes."""
        self.setIcon(make_reset_icon(tokens))


def wrap_with_reset_button(
    control_widget: QtWidgets.QWidget,
    reset_button: ResetDefaultButton,
    *,
    stretch_control: bool = True,
    extra_widgets: Sequence[QtWidgets.QWidget] = (),
    parent: QtWidgets.QWidget | None = None,
) -> QtWidgets.QWidget:
    """Place ``control_widget``, optional ``extra_widgets``, and a right-aligned reset button."""
    container = QtWidgets.QWidget(parent)
    row = QtWidgets.QHBoxLayout(container)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    if stretch_control:
        row.addWidget(control_widget, stretch=1)
    else:
        row.addWidget(control_widget)
        row.addStretch(1)
    for extra in extra_widgets:
        row.addWidget(extra)
    row.addWidget(reset_button)
    return container
