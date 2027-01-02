"""Persons & Input Faces panel powered by ``CardManager`` in 1:1 square mode."""

from __future__ import annotations

import base64
from collections.abc import Sequence

from PySide6 import QtCore, QtWidgets

from app.core.models import DetectedFaceRecord, PersonRecord, ThemeTokens
from app.media.frame_source import IMAGE_EXTENSIONS
from app.ui.widgets.cards import CardLayoutMode, CardManager, CardSizePreset
from app.ui.widgets.responsive_layout import FlowLayout


class PersonsPanel(QtWidgets.QWidget):
    """Square 1:1 card gallery for Persons, Source Identities, and Target Face capture."""

    person_created = QtCore.Signal(object)
    person_updated = QtCore.Signal(object)
    person_deleted = QtCore.Signal(str)
    person_selected = QtCore.Signal(str)
    source_face_selected = QtCore.Signal(str, str)
    capture_frame_face_requested = QtCore.Signal(str)
    quick_scan_requested = QtCore.Signal()

    def __init__(
        self,
        theme_tokens: ThemeTokens | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._persons_by_id: dict[str, PersonRecord] = {}
        self._target_counts: dict[str, int] = {}
        self._build_ui(theme_tokens or ThemeTokens())

    def _build_ui(self, theme_tokens: ThemeTokens) -> None:
        """Create Person actions, 1:1 card size picker, and square card grid."""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self._controls_container = QtWidgets.QWidget(self)
        controls_row = FlowLayout(
            self._controls_container, margin=0, h_spacing=4, v_spacing=4
        )
        add_btn = QtWidgets.QPushButton("+ Person")
        add_btn.clicked.connect(self._on_add_person)
        controls_row.addWidget(add_btn)

        face_btn = QtWidgets.QPushButton("Set Source")
        face_btn.setToolTip(
            "Select a source face image and extract its ArcFace identity embedding"
        )
        face_btn.clicked.connect(self._on_set_reference_face)
        controls_row.addWidget(face_btn)

        capture_btn = QtWidgets.QPushButton("Capture Frame")
        capture_btn.setToolTip(
            "Lock this Person onto the detected face in the current preview frame"
        )
        capture_btn.clicked.connect(self._on_capture_frame_face)
        controls_row.addWidget(capture_btn)

        rename_btn = QtWidgets.QPushButton("Rename")
        rename_btn.clicked.connect(self._on_rename_person)
        controls_row.addWidget(rename_btn)

        delete_btn = QtWidgets.QPushButton("Delete")
        delete_btn.clicked.connect(self._on_delete_person)
        controls_row.addWidget(delete_btn)
        layout.addWidget(self._controls_container)

        size_row = QtWidgets.QHBoxLayout()
        size_row.addWidget(QtWidgets.QLabel("Face Cards (1:1):"))
        size_row.addStretch(1)
        self._size_combo = QtWidgets.QComboBox()
        size_row.addWidget(self._size_combo)
        layout.addLayout(size_row)

        self._card_list = QtWidgets.QListWidget()
        self._card_list.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        self._card_list.customContextMenuRequested.connect(self._on_context_menu)
        self._card_list.currentItemChanged.connect(self._on_selection_changed)
        layout.addWidget(self._card_list, stretch=1)

        self._scan_button = QtWidgets.QPushButton("Quick Scan Timeline Faces")
        self._scan_button.setToolTip(
            "Scan Editor timeline clips in the background and cluster detected faces into Persons"
        )
        self._scan_button.clicked.connect(self.quick_scan_requested.emit)
        layout.addWidget(self._scan_button)

        self.card_manager = CardManager(
            self._card_list,
            size_combobox=self._size_combo,
            layout_mode=CardLayoutMode.SQUARE_1_1,
            default_preset=CardSizePreset.MEDIUM,
            theme_tokens=theme_tokens,
            parent=self,
        )

    def set_scan_busy(self, is_busy: bool) -> None:
        """Disable the Quick Scan button while a background scan is active."""
        self._scan_button.setEnabled(not is_busy)
        self._scan_button.setText(
            "Scanning Timeline Faces..." if is_busy else "Quick Scan Timeline Faces"
        )

    def apply_theme_tokens(self, theme_tokens: ThemeTokens) -> None:
        """Sync square card colors live with ``ThemeManager``."""
        self.card_manager.set_theme_tokens(theme_tokens)

    def export_layout_state(self) -> tuple[str, int | None]:
        """Return ``(preset_label, custom_width_px_or_none)`` for layout persistence."""
        return self.card_manager.export_size_state()

    def restore_layout_state(
        self, card_size: str = "Medium", custom_width: int | None = None
    ) -> None:
        """Restore persisted 1:1 Persons card sizing."""
        self.card_manager.restore_size_state(card_size, custom_width)

    def set_persons(
        self,
        persons: Sequence[PersonRecord],
        detected_faces: Sequence[DetectedFaceRecord] = (),
    ) -> None:
        """Rebuild 1:1 Person cards from persisted ``PersonRecord`` entries."""
        prev_selected = self._selected_person()
        prev_selected_id = prev_selected.id if prev_selected is not None else None
        self._persons_by_id = {person.id: person for person in persons}
        self._target_counts = {}
        first_target_thumb: dict[str, bytes] = {}
        for face in detected_faces:
            if not face.person_id:
                continue
            self._target_counts[face.person_id] = (
                self._target_counts.get(face.person_id, 0) + 1
            )
            if face.person_id not in first_target_thumb and face.thumbnail_blob:
                first_target_thumb[face.person_id] = face.thumbnail_blob

        self._card_list.blockSignals(True)
        self._card_list.clear()
        restore_item: QtWidgets.QListWidgetItem | None = None

        for person in persons:
            item = QtWidgets.QListWidgetItem(person.name)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, person.id)
            has_source_emb = bool(person.source_identity.get("embedding_b64"))
            target_count = self._target_counts.get(person.id, 0)
            match_any = person.source_identity.get("match_any_face")
            match_mode = (
                "Any Face"
                if (match_any is True or (match_any is None and target_count == 0))
                else f"{target_count} target sample(s)"
            )
            source_status = "Source ID Ready" if has_source_emb else "No Source Face"
            item.setToolTip(f"{person.name}\n{source_status} | Match: {match_mode}")

            badge = "ID" if has_source_emb else ("TGT" if target_count > 0 else "NO EMB")
            thumb_b64 = person.source_identity.get("thumbnail_b64")
            if isinstance(thumb_b64, str) and thumb_b64:
                CardManager.set_item_thumbnail_bytes(
                    item, base64.b64decode(thumb_b64), badge_text=badge
                )
            elif person.id in first_target_thumb:
                CardManager.set_item_thumbnail_bytes(
                    item, first_target_thumb[person.id], badge_text=badge
                )

            self._card_list.addItem(item)
            if person.id == prev_selected_id:
                restore_item = item

        if restore_item is not None:
            self._card_list.setCurrentItem(restore_item)
        self._card_list.blockSignals(False)

    def _selected_person(self) -> PersonRecord | None:
        """Return the highlighted ``PersonRecord`` or ``None``."""
        current = self._card_list.currentItem()
        if current is None:
            return None
        person_id = str(current.data(QtCore.Qt.ItemDataRole.UserRole))
        return self._persons_by_id.get(person_id)

    def _on_add_person(self) -> None:
        suggested = f"Person {len(self._persons_by_id) + 1}"
        name_text, accepted = QtWidgets.QInputDialog.getText(
            self, "New Person", "Person label:", text=suggested
        )
        cleaned = name_text.strip()
        if accepted and cleaned:
            self.person_created.emit(PersonRecord(name=cleaned))

    def _on_set_reference_face(self) -> None:
        """Pick an image file and request off-thread ArcFace source embedding extraction."""
        person = self._selected_person()
        if person is None:
            return
        exts = " ".join(f"*{ext}" for ext in sorted(IMAGE_EXTENSIONS))
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Source Face Image", "", f"Images ({exts})"
        )
        if selected:
            self.source_face_selected.emit(person.id, selected)

    def _on_capture_frame_face(self) -> None:
        """Request target-face capture from the active preview/editor frame."""
        person = self._selected_person()
        if person is not None:
            self.capture_frame_face_requested.emit(person.id)

    def _on_rename_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        name_text, accepted = QtWidgets.QInputDialog.getText(
            self, "Rename Person", "New label:", text=person.name
        )
        cleaned = name_text.strip()
        if accepted and cleaned and cleaned != person.name:
            self.person_updated.emit(person.model_copy(update={"name": cleaned}))

    def _on_delete_person(self) -> None:
        person = self._selected_person()
        if person is not None:
            self.person_deleted.emit(person.id)

    def _on_selection_changed(
        self,
        current: QtWidgets.QListWidgetItem | None,
        _previous: QtWidgets.QListWidgetItem | None,
    ) -> None:
        if current is None:
            return
        self.person_selected.emit(str(current.data(QtCore.Qt.ItemDataRole.UserRole)))

    def _toggle_match_any_face(self, person: PersonRecord, checked: bool) -> None:
        updated_identity = dict(person.source_identity)
        updated_identity["match_any_face"] = bool(checked)
        self.person_updated.emit(
            person.model_copy(update={"source_identity": updated_identity})
        )

    def _on_context_menu(self, point: QtCore.QPoint) -> None:
        """Show right-click menu on a Person 1:1 card or empty panel space."""
        item = self._card_list.itemAt(point)
        if item is not None:
            self._card_list.setCurrentItem(item)
        person = self._selected_person() if item is not None else None
        menu = QtWidgets.QMenu(self)

        if person is not None:
            menu.addAction("Set Source Face...", self._on_set_reference_face)
            menu.addAction("Capture Face from Frame", self._on_capture_frame_face)
            menu.addAction("Rename Person...", self._on_rename_person)
            toggle_action = menu.addAction("Enabled")
            if toggle_action is not None:
                toggle_action.setCheckable(True)
                toggle_action.setChecked(person.enabled)
                toggle_action.toggled.connect(
                    lambda checked, p=person: self.person_updated.emit(
                        p.model_copy(update={"enabled": checked})
                    )
                )

            target_count = self._target_counts.get(person.id, 0)
            explicit_any = person.source_identity.get("match_any_face")
            is_match_any = (
                explicit_any is True
                or (explicit_any is None and target_count == 0)
            )
            match_any_action = menu.addAction("Match Any Face")
            if match_any_action is not None:
                match_any_action.setCheckable(True)
                match_any_action.setChecked(is_match_any)
                match_any_action.toggled.connect(
                    lambda checked, p=person: self._toggle_match_any_face(p, checked)
                )
            menu.addSeparator()
            menu.addAction("Delete Person", self._on_delete_person)
            menu.addSeparator()
        else:
            menu.addAction("+ New Person...", self._on_add_person)
            menu.addSeparator()

        self.card_manager.add_size_preset_submenu(menu)
        menu.exec(self._card_list.viewport().mapToGlobal(point))
