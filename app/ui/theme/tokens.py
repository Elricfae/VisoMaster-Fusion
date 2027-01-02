"""Compact QSS stylesheet compiler driven by ``ThemeTokens``."""

from __future__ import annotations

from string import Template

from app.core.models import ThemeTokens

# Single concise stylesheet template replacing legacy multi-thousand-line QSS files.
_QSS_TEMPLATE = Template(
    """
QWidget {
    background-color: $bg_base;
    color: $text_primary;
    font-family: "$font_family";
    font-size: ${font_size_base}pt;
}

QMainWindow::separator {
    background-color: $border;
    width: 3px;
    height: 3px;
}

QDockWidget::title {
    background-color: $bg_header;
    color: $text_secondary;
    padding: 5px 8px;
    border-top: 1px solid $border;
    border-bottom: 1px solid $border;
    font-weight: 600;
}

QFrame[role="dock_header"] {
    background-color: $bg_header;
    border-bottom: 1px solid $border;
}

QFrame[role="dock_header"] QLabel {
    background-color: transparent;
    color: $text_secondary;
    font-weight: 600;
}

QWidget[role="lane_header"] {
    background-color: $bg_header;
    border-radius: 3px;
    padding: 2px 4px;
}

QWidget[role="lane_header"] QLabel {
    background-color: transparent;
}

QFrame[role="card"], QFrame[role="overlay"] {
    background-color: $bg_surface;
    border: 1px solid $border;
    border-radius: 6px;
}

QFrame[role="timeline_lane"] {
    background-color: $bg_surface;
    border: 1px solid $border;
    border-radius: 5px;
}

QFrame[role="timeline_lane"][active="true"] {
    border: 1.5px solid $accent;
}

QLabel[role="lane_badge"], QWidget[role="lane_header"] QLabel[role="lane_badge"] {
    background-color: $accent;
    color: $bg_base;
    font-size: 8pt;
    font-weight: 700;
    border-radius: 3px;
    padding: 1px 5px;
}

QLabel[role="warning_badge"], QWidget[role="lane_header"] QLabel[role="warning_badge"] {
    background-color: rgba(217, 83, 79, 28);
    color: $danger;
    border: 1px solid $danger;
    font-size: 8pt;
    font-weight: 700;
    border-radius: 3px;
    padding: 1px 6px;
}

QLabel[role="viewport_badge"] {
    background-color: rgba(18, 20, 23, 205);
    color: $text_secondary;
    border: 1px solid $border;
    border-radius: 4px;
    padding: 3px 8px;
    font-weight: 600;
}

QLabel[role="viewport_badge"][preview="true"] {
    border-color: $accent;
    color: $accent;
}

QLabel[role="viewport_badge"][recording="true"] {
    border-color: $danger;
    color: $danger;
}

QWidget[role="fit_grip"] {
    background-color: transparent;
    border-top: 2px solid $border;
}

QWidget[role="fit_grip"]:hover {
    border-top: 2px solid $accent;
}

QLabel[role="muted"] {
    color: $text_muted;
}

QLabel[role="mono"] {
    font-family: "$font_mono";
    color: $text_primary;
}

QLabel[role="warning"] {
    color: $danger;
    font-weight: 600;
}

QPushButton, QToolButton {
    background-color: $bg_elevated;
    color: $text_primary;
    border: 1px solid $border;
    border-radius: 4px;
    padding: 4px 10px;
}

QPushButton:hover, QToolButton:hover {
    border-color: $accent;
}

QPushButton:pressed, QToolButton:checked {
    background-color: $accent;
    color: $bg_base;
}

QToolButton[role="header_icon"] {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 1px;
}

QToolButton[role="header_icon"]:hover {
    background-color: $bg_elevated;
    border-color: $border;
}

QToolButton[role="header_icon"]:checked {
    background-color: $accent;
    border-color: $accent;
    color: $bg_base;
}

QToolButton[role="danger_toggle"]:checked {
    background-color: $danger;
    border-color: $danger;
    color: #ffffff;
    font-weight: 600;
}

QPushButton:disabled, QToolButton:disabled {
    color: $text_muted;
    background-color: $bg_surface;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTimeEdit, QListWidget, QScrollArea {
    background-color: $bg_surface;
    color: $text_primary;
    border: 1px solid $border;
    border-radius: 4px;
    padding: 3px 6px;
}

QLineEdit[role="mono"], QSpinBox[role="mono"], QTimeEdit[role="mono"] {
    font-family: "$font_mono";
}

QListWidget::item:selected, QMenu::item:selected {
    background-color: $accent;
    color: $bg_base;
}

QMenuBar, QMenu, QToolBar, QStatusBar {
    background-color: $bg_surface;
    color: $text_primary;
    border-color: $border;
}

QMenuBar {
    border-bottom: 1px solid $border;
}

QToolBar#toolbar_main {
    background-color: $bg_surface;
    color: $text_primary;
    border: none;
    border-bottom: 1px solid $border;
    padding: 3px 8px;
    spacing: 6px;
}

QFrame[role="dock_rail"], QToolBar[role="dock_rail"] {
    background-color: $bg_header;
    border: none;
    padding: 2px;
    spacing: 4px;
}

QFrame[role="dock_rail"][edge="left"], QToolBar[role="dock_rail"][edge="left"] {
    border-right: 1px solid $border;
}

QFrame[role="dock_rail"][edge="right"], QToolBar[role="dock_rail"][edge="right"] {
    border-left: 1px solid $border;
}

QFrame[role="dock_rail"][edge="bottom"], QToolBar[role="dock_rail"][edge="bottom"] {
    border-top: 1px solid $border;
}

QFrame[role="overlay_reduced_footer"] {
    background-color: $bg_header;
    border-top: 1px solid $border;
}

QToolButton[role="dock_rail_btn"] {
    background-color: $bg_surface;
    color: $text_secondary;
    border: 1px solid $border;
    border-radius: 4px;
    padding: 4px 6px;
}

QToolButton[role="dock_rail_btn"]:hover {
    background-color: $bg_elevated;
    border-color: $accent;
    color: $text_primary;
}

QTabWidget::pane {
    border: 1px solid $border;
    border-top: none;
}

QTabBar::tab {
    background-color: $bg_header;
    color: $text_secondary;
    border: 1px solid $border;
    padding: 4px 10px;
}

QTabBar::tab:selected {
    background-color: $bg_surface;
    color: $text_primary;
    border-bottom: 2px solid $accent;
}

QTabBar::tab:hover:!selected {
    background-color: $bg_elevated;
    color: $text_primary;
}

QHeaderView::section {
    background-color: $bg_header;
    color: $text_secondary;
    border: 1px solid $border;
    padding: 4px 6px;
}

QGroupBox {
    border: 1px solid $border;
    border-radius: 5px;
    margin-top: 10px;
    padding-top: 8px;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 4px;
    color: $text_secondary;
    font-weight: 600;
}

QWidget[role="overlay_resize_handle"] {
    background-color: $border;
}

QWidget[role="overlay_resize_handle"]:hover,
QWidget[role="overlay_resize_handle"][dragging="true"] {
    background-color: $accent;
}

QMenu {
    border: 1px solid $border;
}

QMenu::item:disabled {
    color: $text_muted;
}

QSlider::groove:horizontal {
    height: 4px;
    background-color: $bg_elevated;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    width: 12px;
    margin: -4px 0;
    border-radius: 6px;
    background-color: $accent;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid $border;
    border-radius: 3px;
    background-color: $bg_elevated;
}

QCheckBox::indicator:checked {
    background-color: $accent;
    border-color: $accent;
}
"""
)


def compile_theme_qss(theme_tokens: ThemeTokens) -> str:
    """Compile a 13-token ``ThemeTokens`` model into a complete Qt stylesheet."""
    return _QSS_TEMPLATE.substitute(
        bg_base=theme_tokens.bg_base,
        bg_surface=theme_tokens.bg_surface,
        bg_header=theme_tokens.bg_header,
        bg_elevated=theme_tokens.bg_elevated,
        text_primary=theme_tokens.text_primary,
        text_secondary=theme_tokens.text_secondary,
        text_muted=theme_tokens.text_muted,
        accent=theme_tokens.accent,
        danger=theme_tokens.danger,
        border=theme_tokens.border,
        font_family=theme_tokens.font_family,
        font_size_base=theme_tokens.font_size_base,
        font_mono=theme_tokens.font_mono,
    )
