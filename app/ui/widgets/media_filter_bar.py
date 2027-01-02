"""Reusable collapsible search, type/resolution filter, and sort toolbar for Media Bin."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtWidgets

from app.ui.widgets.responsive_layout import FlowLayout, fit_spinbox_to_text
from app.ui.widgets.setting_controls import configure_compact_spinbox


@dataclass(frozen=True)
class MediaFilterState:
    """Snapshot of active Media Bin search, type/dimension filters, and sort order."""

    search_text: str = ""
    show_videos: bool = True
    show_images: bool = True
    min_width: int = 0
    min_height: int = 0
    sort_mode: str = "Name"
    sort_descending: bool = False
    group_by_folder: bool = False


class MediaFilterBar(QtWidgets.QWidget):
    """Search box with reset, sort/direction controls, and collapsible filter drawer."""

    filter_changed = QtCore.Signal()
    group_toggled = QtCore.Signal(bool)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        """Assemble search row, sort/size/group row, and collapsible filter drawer."""
        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(4)

        # Row 1: Search input + Clear button + collapsible Filters toggle.
        search_row = QtWidgets.QHBoxLayout()
        search_row.setSpacing(4)
        self._search_edit = QtWidgets.QLineEdit()
        self._search_edit.setPlaceholderText("Search media...")
        self._search_edit.textChanged.connect(self._on_search_changed)
        search_row.addWidget(self._search_edit, stretch=1)

        self._clear_search_btn = QtWidgets.QToolButton()
        self._clear_search_btn.setText("✕")
        self._clear_search_btn.setToolTip("Clear search text")
        self._clear_search_btn.setEnabled(False)
        self._clear_search_btn.clicked.connect(self._search_edit.clear)
        search_row.addWidget(self._clear_search_btn)

        self._filters_toggle = QtWidgets.QToolButton()
        self._filters_toggle.setText("Filters ▾")
        self._filters_toggle.setCheckable(True)
        self._filters_toggle.toggled.connect(self._on_drawer_toggled)
        search_row.addWidget(self._filters_toggle)
        root_layout.addLayout(search_row)

        # Row 2: Sort mode, Asc/Desc toggle, Card Size combo, Folder Group toggle.
        sort_row = QtWidgets.QHBoxLayout()
        sort_row.setSpacing(4)
        self._sort_combo = QtWidgets.QComboBox()
        self._sort_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._sort_combo.setMinimumContentsLength(6)
        self._sort_combo.addItems(
            ["Name", "File Date", "File Size", "Dimensions", "Frame Length"]
        )
        self._sort_combo.currentTextChanged.connect(self._emit_filter_changed)
        sort_row.addWidget(self._sort_combo, stretch=1)

        self._direction_btn = QtWidgets.QToolButton()
        self._direction_btn.setText("↑")
        self._direction_btn.setToolTip("Toggle ascending / descending sort order")
        self._direction_btn.setCheckable(True)
        self._direction_btn.toggled.connect(self._on_direction_toggled)
        sort_row.addWidget(self._direction_btn)

        self.size_combo = QtWidgets.QComboBox()
        self.size_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.size_combo.setMinimumContentsLength(5)
        sort_row.addWidget(self.size_combo)

        self.group_btn = QtWidgets.QToolButton()
        self.group_btn.setText("Group")
        self.group_btn.setCheckable(True)
        self.group_btn.setToolTip("Group media cards by parent folder")
        self.group_btn.toggled.connect(self.group_toggled.emit)
        sort_row.addWidget(self.group_btn)
        root_layout.addLayout(sort_row)

        # Collapsible Filter Drawer: media type toggles + minimum resolution spinboxes.
        self._drawer = QtWidgets.QFrame()
        self._drawer.setProperty("role", "card")
        drawer_layout = QtWidgets.QVBoxLayout(self._drawer)
        drawer_layout.setContentsMargins(6, 4, 6, 4)
        drawer_layout.setSpacing(4)

        types_container = QtWidgets.QWidget(self._drawer)
        types_row = FlowLayout(types_container, margin=0, h_spacing=6, v_spacing=4)
        self._videos_cb = QtWidgets.QCheckBox("Videos")
        self._videos_cb.setChecked(True)
        self._videos_cb.toggled.connect(self._emit_filter_changed)
        types_row.addWidget(self._videos_cb)

        self._images_cb = QtWidgets.QCheckBox("Images")
        self._images_cb.setChecked(True)
        self._images_cb.toggled.connect(self._emit_filter_changed)
        types_row.addWidget(self._images_cb)

        self.subfolders_cb = QtWidgets.QCheckBox("Subfolders")
        self.subfolders_cb.setChecked(True)
        self.subfolders_cb.setToolTip(
            "Recursively scan nested subfolders when importing a folder"
        )
        types_row.addWidget(self.subfolders_cb)

        reset_filters_btn = QtWidgets.QToolButton()
        reset_filters_btn.setText("Reset")
        reset_filters_btn.clicked.connect(self.reset_filters)
        types_row.addWidget(reset_filters_btn)
        drawer_layout.addWidget(types_container)

        dims_row = QtWidgets.QHBoxLayout()
        dims_row.addWidget(QtWidgets.QLabel("Min W:"))
        self._min_w_spin = QtWidgets.QSpinBox()
        self._min_w_spin.setRange(0, 7680)
        self._min_w_spin.setSingleStep(64)
        configure_compact_spinbox(self._min_w_spin, "7680", min_sample="0000")
        self._min_w_spin.valueChanged.connect(self._emit_filter_changed)
        dims_row.addWidget(self._min_w_spin)

        dims_row.addWidget(QtWidgets.QLabel("Min H:"))
        self._min_h_spin = QtWidgets.QSpinBox()
        self._min_h_spin.setRange(0, 4320)
        self._min_h_spin.setSingleStep(64)
        configure_compact_spinbox(self._min_h_spin, "4320", min_sample="0000")
        self._min_h_spin.valueChanged.connect(self._emit_filter_changed)
        dims_row.addWidget(self._min_h_spin)
        dims_row.addStretch(1)
        drawer_layout.addLayout(dims_row)

        self._drawer.hide()
        root_layout.addWidget(self._drawer)

    def refit_spinboxes(self) -> None:
        """Re-size filter dimension spinboxes after theme font changes."""
        fit_spinbox_to_text(self._min_w_spin, "7680", min_sample="0000")
        fit_spinbox_to_text(self._min_h_spin, "4320", min_sample="0000")

    def current_state(self) -> MediaFilterState:
        """Return an immutable snapshot of all active filter and sort controls."""
        return MediaFilterState(
            search_text=self._search_edit.text().strip().lower(),
            show_videos=self._videos_cb.isChecked(),
            show_images=self._images_cb.isChecked(),
            min_width=int(self._min_w_spin.value()),
            min_height=int(self._min_h_spin.value()),
            sort_mode=self._sort_combo.currentText(),
            sort_descending=self._direction_btn.isChecked(),
            group_by_folder=self.group_btn.isChecked(),
        )

    def apply_layout_state(
        self,
        *,
        sort_mode: str = "Name",
        sort_descending: bool = False,
        group_by_folder: bool = False,
    ) -> None:
        """Restore persisted sort mode, direction, and folder grouping cleanly."""
        self._sort_combo.blockSignals(True)
        idx = self._sort_combo.findText(sort_mode)
        self._sort_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._sort_combo.blockSignals(False)

        self._direction_btn.blockSignals(True)
        self._direction_btn.setChecked(bool(sort_descending))
        self._direction_btn.setText("↓" if sort_descending else "↑")
        self._direction_btn.blockSignals(False)

        self.group_btn.blockSignals(True)
        self.group_btn.setChecked(bool(group_by_folder))
        self.group_btn.blockSignals(False)
        self.group_toggled.emit(bool(group_by_folder))
        self.filter_changed.emit()

    def reset_filters(self) -> None:
        """Restore type checkboxes and minimum resolution filters to defaults."""
        for widget in (
            self._videos_cb,
            self._images_cb,
            self._min_w_spin,
            self._min_h_spin,
        ):
            widget.blockSignals(True)
        self._videos_cb.setChecked(True)
        self._images_cb.setChecked(True)
        self._min_w_spin.setValue(0)
        self._min_h_spin.setValue(0)
        for widget in (
            self._videos_cb,
            self._images_cb,
            self._min_w_spin,
            self._min_h_spin,
        ):
            widget.blockSignals(False)
        self.filter_changed.emit()

    def _emit_filter_changed(self, *_ignored: object) -> None:
        """Ignore Qt signal arguments and emit 0-arg ``filter_changed`` cleanly."""
        self.filter_changed.emit()

    def _on_search_changed(self, text: str) -> None:
        self._clear_search_btn.setEnabled(bool(text.strip()))
        self.filter_changed.emit()

    def _on_direction_toggled(self, descending: bool) -> None:
        self._direction_btn.setText("↓" if descending else "↑")
        self.filter_changed.emit()

    def _on_drawer_toggled(self, visible: bool) -> None:
        self._drawer.setVisible(visible)
        self._filters_toggle.setText("Filters ▴" if visible else "Filters ▾")
