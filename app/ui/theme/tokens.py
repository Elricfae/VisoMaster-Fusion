"""Compact QSS stylesheet compiler driven by ``ThemeTokens``."""

from __future__ import annotations

from string import Template

from app.core.models import ThemeTokens
from app.ui.theme.icons import ensure_checkbox_check_icon_path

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

QFrame[role="card"] QLabel {
    background-color: transparent;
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
    outline: 0;
}

QPushButton:focus, QToolButton:focus {
    outline: 0;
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

QToolButton[role="compact_icon_btn"] {
    background-color: $bg_elevated;
    color: $text_secondary;
    border: 1px solid $border;
    border-radius: 3px;
    padding: 1px;
}

QToolButton[role="compact_icon_btn"]:hover {
    border-color: $accent;
    color: $text_primary;
}

QToolButton[role="reset_default_btn"] {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 1px;
}

QToolButton[role="reset_default_btn"]:hover:enabled {
    background-color: $bg_elevated;
    border-color: $accent;
}

QToolButton[role="reset_default_btn"]:disabled {
    background-color: transparent;
    border-color: transparent;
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

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTimeEdit, QListWidget, QScrollArea, QPlainTextEdit, QTableWidget, QTableView {
    background-color: $bg_surface;
    color: $text_primary;
    border: 1px solid $border;
    border-radius: 4px;
    padding: 3px 6px;
}

QSpinBox, QDoubleSpinBox, QTimeEdit {
    padding: 2px 5px;
}

QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QTimeEdit::up-button, QTimeEdit::down-button {
    width: 0px;
    height: 0px;
    border: none;
}

QSpinBox::up-arrow, QSpinBox::down-arrow,
QDoubleSpinBox::up-arrow, QDoubleSpinBox::down-arrow,
QTimeEdit::up-arrow, QTimeEdit::down-arrow {
    width: 0px;
    height: 0px;
    image: none;
}

QTableWidget, QTableView {
    padding: 0px;
    gridline-color: $border;
    alternate-background-color: $bg_elevated;
    outline: 0;
}

QListWidget {
    outline: 0;
}

QListWidget::item, QTableWidget::item, QTableView::item {
    outline: 0;
}

QListWidget::item:focus, QTableWidget::item:focus, QTableView::item:focus {
    outline: 0;
    border: none;
}

QListWidget[role="inspector_list"] {
    padding: 4px;
    outline: 0;
}

QListWidget[role="inspector_list"]::item {
    padding: 5px 8px;
    border-radius: 4px;
    margin-bottom: 2px;
    border: none;
    outline: 0;
}

QListWidget[role="inspector_list"]::item:hover:!selected {
    background-color: $bg_elevated;
    color: $text_primary;
}

QListWidget[role="inspector_list"]::item:selected {
    background-color: $accent;
    color: $bg_base;
    font-weight: 600;
    border: none;
    outline: 0;
}

QLineEdit[role="mono"], QSpinBox[role="mono"], QTimeEdit[role="mono"], QPlainTextEdit[role="mono"] {
    font-family: "$font_mono";
}

QListWidget::item:selected, QMenu::item:selected, QTableWidget::item:selected, QTableView::item:selected {
    background-color: $accent;
    color: $bg_base;
}

QTableCornerButton::section {
    background-color: $bg_header;
    border: 1px solid $border;
}

QSplitter::handle {
    background-color: transparent;
}

QSplitter::handle:hover {
    background-color: $accent;
}

QFrame[role="inspector_divider"] {
    background-color: $border;
    max-height: 1px;
    min-height: 1px;
    border: none;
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

QTabBar {
    qproperty-drawBase: 0;
    background-color: transparent;
    border: none;
    outline: 0;
}

QTabBar::tab {
    background-color: $bg_header;
    color: $text_secondary;
    border: 1px solid $border;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 2px;
    padding: 5px 12px;
    outline: 0;
}

QTabBar::tab:selected {
    background-color: $bg_surface;
    color: $text_primary;
    border-color: $border;
    border-bottom: 2px solid $accent;
    font-weight: 600;
    outline: 0;
}

QTabBar::tab:focus {
    outline: 0;
}

QTabBar::tab:hover:!selected {
    background-color: $bg_elevated;
    color: $text_primary;
}

QScrollBar:vertical {
    background-color: $bg_surface;
    width: 10px;
    margin: 0px;
    border: none;
}

QScrollBar::handle:vertical {
    background-color: $bg_elevated;
    min-height: 24px;
    border-radius: 4px;
    margin: 2px;
}

QScrollBar::handle:vertical:hover {
    background-color: $accent;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
}

QScrollBar:horizontal {
    background-color: $bg_surface;
    height: 10px;
    margin: 0px;
    border: none;
}

QScrollBar::handle:horizontal {
    background-color: $bg_elevated;
    min-width: 24px;
    border-radius: 4px;
    margin: 2px;
}

QScrollBar::handle:horizontal:hover {
    background-color: $accent;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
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
    width: 15px;
    height: 15px;
    border: 1px solid $border;
    border-radius: 3px;
    background-color: $bg_elevated;
}

QCheckBox::indicator:hover {
    border-color: $accent;
}

QCheckBox::indicator:checked {
    background-color: $accent;
    border-color: $accent;
    $checkbox_check_image
}

QCheckBox::indicator:disabled {
    background-color: $bg_surface;
    border-color: $border;
}

QCheckBox::indicator:checked:disabled {
    background-color: $text_muted;
    border-color: $text_muted;
    $checkbox_check_image
}

QProgressBar[role="vram_bar"] {
    background-color: $bg_elevated;
    color: $text_primary;
    border: 1px solid $border;
    border-radius: 4px;
    text-align: center;
    font-family: "$font_mono";
    font-size: 8.5pt;
    font-weight: 600;
}

QProgressBar[role="vram_bar"]:hover {
    border-color: $accent;
}

QProgressBar[role="vram_bar"]::chunk {
    background-color: $accent;
    border-radius: 3px;
}

QProgressBar[role="vram_bar"][high="true"]::chunk {
    background-color: $danger;
}

QToolButton[role="vram_clear_btn"] {
    background-color: $bg_elevated;
    color: $text_secondary;
    border: 1px solid $border;
    border-radius: 4px;
    padding: 2px 6px;
}

QToolButton[role="vram_clear_btn"]:hover {
    border-color: $danger;
    color: $text_primary;
}

QFrame[role="vram_popup"] {
    background-color: $bg_surface;
    border: 1px solid $border;
    border-radius: 6px;
}

QFrame[role="vram_popup"] QLabel {
    background-color: transparent;
}

QLabel[role="vram_badge"] {
    background-color: $bg_elevated;
    color: $text_secondary;
    border: 1px solid $border;
    border-radius: 3px;
    padding: 1px 5px;
    font-family: "$font_mono";
    font-size: 8pt;
}
"""
)


def compile_theme_qss(theme_tokens: ThemeTokens) -> str:
    """Compile a 13-token ``ThemeTokens`` model into a complete Qt stylesheet."""
    check_icon_path = ensure_checkbox_check_icon_path(theme_tokens)
    checkbox_check_image = (
        f'image: url("{check_icon_path}");' if check_icon_path else ""
    )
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
        checkbox_check_image=checkbox_check_image,
    )
