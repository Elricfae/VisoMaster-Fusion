"""Target Media Bin with 16:9 ``CardManager``, recursive scanner, dedup, and menus."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import MediaAsset, ThemeTokens
from app.media.frame_source import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    normalize_media_path,
)
from app.ui.widgets.cards import (
    CARD_BADGE_ROLE,
    GROUP_COUNTS_ROLE,
    GROUP_EXPANDED_ROLE,
    IS_GROUP_HEADER_ROLE,
    CardLayoutMode,
    CardManager,
    CardSizePreset,
)
from app.ui.widgets.cards.card_delegate import THUMBNAIL_BYTES_ROLE
from app.ui.widgets.media_filter_bar import MediaFilterBar
from app.ui.widgets.media_scanner import MediaFolderScanWorker
from app.ui.widgets.os_actions import reveal_in_file_explorer, trash_file_safely
from app.ui.widgets.responsive_layout import FlowLayout, fit_spinbox_to_text
from app.ui.widgets.setting_controls import configure_compact_spinbox

logger = logging.getLogger(__name__)

ASSET_MIME_TYPE = "application/x-visomaster-asset-id"


class _DraggableCardList(QtWidgets.QListWidget):
    """QListWidget initiating threshold-based media card drags onto Timeline lanes."""

    def __init__(
        self,
        theme_tokens: ThemeTokens | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = theme_tokens or ThemeTokens()
        self._drag_start_pos: QtCore.QPoint | None = None
        self._drag_item: QtWidgets.QListWidgetItem | None = None

    def set_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Update theme colors used for the floating drag-preview card."""
        self._tokens = tokens

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            item = self.itemAt(pos)
            if item is not None and not bool(item.data(IS_GROUP_HEADER_ROLE)):
                self._drag_start_pos = pos
                self._drag_item = item
            else:
                self._drag_start_pos = None
                self._drag_item = None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if (
            event.buttons() & Qt.MouseButton.LeftButton
            and self._drag_start_pos is not None
            and self._drag_item is not None
        ):
            drag_dist = (
                event.position().toPoint() - self._drag_start_pos
            ).manhattanLength()
            if drag_dist >= QtWidgets.QApplication.startDragDistance():
                item = self._drag_item
                self._drag_start_pos = None
                self._drag_item = None
                self._begin_asset_drag(item)
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._drag_start_pos = None
        self._drag_item = None
        super().mouseReleaseEvent(event)

    def _build_drag_pixmap(self, item: QtWidgets.QListWidgetItem) -> QtGui.QPixmap:
        """Render a compact themed preview card carried under the cursor while dragging."""
        card_w, card_h = 216, 44
        card_pix = QtGui.QPixmap(card_w, card_h)
        card_pix.fill(Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(card_pix)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)

        bg = QtGui.QColor(self._tokens.bg_surface)
        bg.setAlpha(235)
        painter.setBrush(bg)
        painter.setPen(QtGui.QPen(QtGui.QColor(self._tokens.accent), 2.0))
        painter.drawRoundedRect(QtCore.QRectF(1, 1, card_w - 2, card_h - 2), 5.0, 5.0)

        text_left = 8
        raw_thumb = item.data(THUMBNAIL_BYTES_ROLE)
        if isinstance(raw_thumb, (bytes, bytearray, memoryview)):
            thumb_pm = QtGui.QPixmap()
            if thumb_pm.loadFromData(bytes(raw_thumb)) and not thumb_pm.isNull():
                thumb_rect = QtCore.QRect(5, 5, 60, 34)
                scaled = thumb_pm.scaled(
                    thumb_rect.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                draw_x = thumb_rect.x() + (thumb_rect.width() - scaled.width()) // 2
                draw_y = thumb_rect.y() + (thumb_rect.height() - scaled.height()) // 2
                painter.fillRect(thumb_rect, QtGui.QColor(self._tokens.bg_base))
                painter.drawPixmap(draw_x, draw_y, scaled)
                text_left = thumb_rect.right() + 7

        title = item.text() or "Media"
        badge = str(item.data(CARD_BADGE_ROLE) or "")
        painter.setPen(QtGui.QColor(self._tokens.text_primary))
        title_font = QtGui.QFont(self._tokens.font_family, 8, QtGui.QFont.Weight.Bold)
        painter.setFont(title_font)
        elided = QtGui.QFontMetrics(title_font).elidedText(
            title, Qt.TextElideMode.ElideMiddle, max(40, card_w - text_left - 8)
        )
        painter.drawText(text_left, 18, elided)

        painter.setPen(QtGui.QColor(self._tokens.text_secondary))
        sub_font = QtGui.QFont(self._tokens.font_mono, 7)
        painter.setFont(sub_font)
        subtitle = f"{badge} · Drop on Timeline" if badge else "Drop on Timeline"
        painter.drawText(text_left, 34, subtitle)
        painter.end()
        return card_pix

    def _begin_asset_drag(self, item: QtWidgets.QListWidgetItem) -> None:
        asset_id = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not asset_id:
            return
        mime = QtCore.QMimeData()
        mime.setData(ASSET_MIME_TYPE, asset_id.encode("utf-8"))
        drag = QtGui.QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self._build_drag_pixmap(item))
        drag.setHotSpot(QtCore.QPoint(18, 22))
        drag.exec(Qt.DropAction.CopyAction)


class MediaPanel(QtWidgets.QWidget):
    """Widescreen 16:9 Media Bin with recursive subfolder import, dedup, and lazy thumbs."""

    assets_batch_imported = QtCore.Signal(list)
    asset_selected = QtCore.Signal(object)
    add_to_timeline_requested = QtCore.Signal(object, str)
    asset_deleted = QtCore.Signal(str)
    folder_assets_deleted = QtCore.Signal(list)
    clear_all_requested = QtCore.Signal()
    visible_thumbnails_needed = QtCore.Signal(list)
    webcam_toggled = QtCore.Signal(bool, int)
    status_message = QtCore.Signal(str)

    def __init__(
        self,
        theme_tokens: ThemeTokens | None = None,
        default_image_duration_sec: float = 3.0,
        confirm_delete_to_trash: bool = True,
        show_labels: bool = True,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._assets: list[MediaAsset] = []
        self._assets_by_id: dict[str, MediaAsset] = {}
        self._thumbnails_by_asset: dict[str, bytes] = {}
        self._items_by_asset: dict[str, QtWidgets.QListWidgetItem] = {}
        self._collapsed_folders: set[str] = set()
        self._default_image_duration_sec = default_image_duration_sec
        self._confirm_delete_to_trash = confirm_delete_to_trash
        self._active_scan_worker: MediaFolderScanWorker | None = None

        self._visible_thumb_timer = QtCore.QTimer(self)
        self._visible_thumb_timer.setSingleShot(True)
        self._visible_thumb_timer.setInterval(60)
        self._visible_thumb_timer.timeout.connect(self._emit_visible_thumbnails)

        self._build_ui(theme_tokens or ThemeTokens(), show_labels)

    def _build_ui(self, theme_tokens: ThemeTokens, show_labels: bool) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self._import_container = QtWidgets.QWidget(self)
        import_row = FlowLayout(
            self._import_container, margin=0, h_spacing=4, v_spacing=4
        )
        files_btn = QtWidgets.QPushButton("+ Files")
        files_btn.clicked.connect(self._on_import_files)
        import_row.addWidget(files_btn)

        folder_btn = QtWidgets.QPushButton("+ Folder")
        folder_btn.clicked.connect(self._on_import_folder)
        import_row.addWidget(folder_btn)

        self._webcam_btn = QtWidgets.QToolButton()
        self._webcam_btn.setText("Webcam")
        self._webcam_btn.setCheckable(True)
        self._webcam_btn.toggled.connect(self._on_webcam_toggled)
        import_row.addWidget(self._webcam_btn)

        self._cam_index_spin = QtWidgets.QSpinBox()
        self._cam_index_spin.setRange(0, 4)
        configure_compact_spinbox(self._cam_index_spin, "4", min_sample="00")
        self._cam_index_spin.setToolTip("Camera device index")
        import_row.addWidget(self._cam_index_spin)
        layout.addWidget(self._import_container)

        self.filter_bar = MediaFilterBar(self)
        self.filter_bar.filter_changed.connect(self._rebuild_cards)
        self.filter_bar.group_toggled.connect(self._on_group_toggled)
        layout.addWidget(self.filter_bar)

        self._scan_progress = QtWidgets.QProgressBar()
        self._scan_progress.setFixedHeight(10)
        self._scan_progress.setTextVisible(False)
        self._scan_progress.hide()
        layout.addWidget(self._scan_progress)

        self._card_list = _DraggableCardList(theme_tokens=theme_tokens)
        self._card_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._card_list.customContextMenuRequested.connect(self._on_context_menu)
        self._card_list.itemClicked.connect(self._on_item_clicked)
        self._card_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        self._card_list.verticalScrollBar().valueChanged.connect(
            self._schedule_visible_thumb_scan
        )
        layout.addWidget(self._card_list, stretch=1)

        self.card_manager = CardManager(
            self._card_list,
            size_combobox=self.filter_bar.size_combo,
            layout_mode=CardLayoutMode.WIDESCREEN_16_9,
            default_preset=CardSizePreset.MEDIUM,
            theme_tokens=theme_tokens,
            show_text=show_labels,
            parent=self,
        )
        self.card_manager.dimensions_changed.connect(self._schedule_visible_thumb_scan)

    def apply_theme_tokens(self, theme_tokens: ThemeTokens) -> None:
        self.card_manager.set_theme_tokens(theme_tokens)
        self._card_list.set_theme_tokens(theme_tokens)
        fit_spinbox_to_text(self._cam_index_spin, "4", min_sample="00")
        self.filter_bar.refit_spinboxes()

    def configure_preferences(
        self,
        *,
        default_image_duration_sec: float,
        confirm_delete_to_trash: bool,
        show_labels: bool,
    ) -> None:
        self._default_image_duration_sec = max(0.1, float(default_image_duration_sec))
        self._confirm_delete_to_trash = bool(confirm_delete_to_trash)
        self.card_manager.set_show_text(show_labels)

    def export_layout_state(self) -> dict[str, object]:
        """Snapshot card size, folder grouping, and sort order for persistence."""
        preset_label, custom_w = self.card_manager.export_size_state()
        state = self.filter_bar.current_state()
        return {
            "media_card_size": preset_label,
            "media_card_custom_width": custom_w,
            "media_group_by_folder": state.group_by_folder,
            "media_sort_mode": state.sort_mode,
            "media_sort_descending": state.sort_descending,
        }

    def restore_layout_state(
        self,
        *,
        card_size: str = "Medium",
        custom_width: int | None = None,
        group_by_folder: bool = False,
        sort_mode: str = "Name",
        sort_descending: bool = False,
    ) -> None:
        """Restore persisted Media Bin card sizing, grouping, and sort controls."""
        self.card_manager.restore_size_state(card_size, custom_width)
        self.filter_bar.apply_layout_state(
            sort_mode=sort_mode,
            sort_descending=sort_descending,
            group_by_folder=group_by_folder,
        )

    def set_assets(self, assets: Sequence[MediaAsset]) -> None:
        self._assets = list(assets)
        self._assets_by_id = {asset.id: asset for asset in self._assets}
        self._rebuild_cards()

    def update_asset_thumbnail(self, asset_id: str, jpeg_bytes: bytes) -> None:
        self._thumbnails_by_asset[asset_id] = jpeg_bytes
        item = self._items_by_asset.get(asset_id)
        if item is not None:
            CardManager.set_item_thumbnail_bytes(item, jpeg_bytes)
            self._card_list.viewport().update()

    def shutdown_scanner(self) -> None:
        """Stop any running background folder scanner cleanly on exit."""
        if self._active_scan_worker is not None:
            self._active_scan_worker.cancel()
            self._active_scan_worker.wait(1500)
            self._active_scan_worker = None

    # --- Filtering, Sorting & Folder Grouping ---------------------------------

    def _filtered_sorted_assets(self) -> list[MediaAsset]:
        state = self.filter_bar.current_state()
        filtered: list[MediaAsset] = []
        for asset in self._assets:
            if asset.kind == "video" and not state.show_videos:
                continue
            if asset.kind == "image" and not state.show_images:
                continue
            if state.min_width > 0 and asset.width < state.min_width:
                continue
            if state.min_height > 0 and asset.height < state.min_height:
                continue
            if (
                state.search_text
                and state.search_text not in Path(asset.file_path).name.lower()
            ):
                continue
            filtered.append(asset)

        if state.sort_mode == "File Date":
            filtered.sort(
                key=lambda a: float(a.metadata.get("file_mtime", 0.0)),
                reverse=state.sort_descending,
            )
        elif state.sort_mode == "File Size":
            filtered.sort(
                key=lambda a: int(a.metadata.get("file_size_bytes", 0)),
                reverse=state.sort_descending,
            )
        elif state.sort_mode == "Dimensions":
            filtered.sort(
                key=lambda a: (a.width * a.height, a.width),
                reverse=state.sort_descending,
            )
        elif state.sort_mode == "Frame Length":
            filtered.sort(key=lambda a: a.frame_count, reverse=state.sort_descending)
        else:
            filtered.sort(
                key=lambda a: Path(a.file_path).name.lower(),
                reverse=state.sort_descending,
            )
        return filtered

    def _rebuild_cards(self) -> None:
        self._card_list.clear()
        self._items_by_asset.clear()
        assets = self._filtered_sorted_assets()

        if not self.filter_bar.group_btn.isChecked():
            for asset in assets:
                self._append_asset_card(asset)
            self._schedule_visible_thumb_scan()
            return

        by_folder: dict[str, list[MediaAsset]] = {}
        for asset in assets:
            folder_key = str(Path(asset.file_path).parent)
            by_folder.setdefault(folder_key, []).append(asset)

        for folder_key in sorted(by_folder.keys(), key=str.lower):
            folder_assets = by_folder[folder_key]
            is_expanded = folder_key not in self._collapsed_folders
            header = QtWidgets.QListWidgetItem(folder_key)
            header.setData(IS_GROUP_HEADER_ROLE, True)
            header.setData(GROUP_EXPANDED_ROLE, is_expanded)
            header.setData(
                GROUP_COUNTS_ROLE,
                (len(folder_assets) if is_expanded else 0, len(folder_assets)),
            )
            header.setData(Qt.ItemDataRole.UserRole, folder_key)
            header.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self._card_list.addItem(header)
            if is_expanded:
                for asset in folder_assets:
                    self._append_asset_card(asset)

        self._schedule_visible_thumb_scan()

    def _append_asset_card(self, asset: MediaAsset) -> None:
        badge = (
            "VID"
            if asset.kind == "video"
            else ("IMG" if asset.kind == "image" else "CAM")
        )
        item = QtWidgets.QListWidgetItem(Path(asset.file_path).name)
        item.setData(Qt.ItemDataRole.UserRole, asset.id)
        item.setData(CARD_BADGE_ROLE, badge)
        item.setToolTip(
            f"{asset.file_path}\n{asset.width}x{asset.height} | {asset.frame_count}f"
        )
        cached = self._thumbnails_by_asset.get(asset.id)
        if cached:
            CardManager.set_item_thumbnail_bytes(item, cached, badge_text=badge)
        self._card_list.addItem(item)
        self._items_by_asset[asset.id] = item

    # --- Viewport-Only Lazy Thumbnail Scanning --------------------------------

    def _schedule_visible_thumb_scan(self, *_args: object) -> None:
        self._visible_thumb_timer.start()

    def _emit_visible_thumbnails(self) -> None:
        visible_rect = self._card_list.viewport().rect()
        if visible_rect.isEmpty():
            return
        needed_ids: list[str] = []
        for idx in range(self._card_list.count()):
            item = self._card_list.item(idx)
            if item is None or item.isHidden() or bool(item.data(IS_GROUP_HEADER_ROLE)):
                continue
            item_rect = self._card_list.visualItemRect(item)
            if not item_rect.isValid() or not visible_rect.intersects(item_rect):
                continue
            asset_id = str(item.data(Qt.ItemDataRole.UserRole) or "")
            if asset_id and asset_id not in self._thumbnails_by_asset:
                needed_ids.append(asset_id)
        if needed_ids:
            self.visible_thumbnails_needed.emit(needed_ids)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._schedule_visible_thumb_scan()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._schedule_visible_thumb_scan()

    # --- Background Scanning & Drag-Drop Import -------------------------------

    def start_import_paths(
        self, root_paths: list[Path], *, auto_group: bool = False
    ) -> None:
        """Scan files/folders off the UI thread, skipping already-imported paths."""
        if not root_paths:
            return
        self.shutdown_scanner()
        if auto_group:
            self.filter_bar.group_btn.setChecked(True)

        existing_paths = {normalize_media_path(a.file_path) for a in self._assets}
        worker = MediaFolderScanWorker(
            root_paths=root_paths,
            include_subfolders=self.filter_bar.subfolders_cb.isChecked(),
            existing_normalized_paths=existing_paths,
            default_image_duration_sec=self._default_image_duration_sec,
            parent=self,
        )
        worker.scan_progress.connect(self._on_scan_progress)
        worker.assets_batch_ready.connect(self.assets_batch_imported.emit)
        worker.scan_finished.connect(self._on_scan_finished)
        self._active_scan_worker = worker
        self._scan_progress.setRange(0, 0)
        self._scan_progress.show()
        worker.start()

    def _on_scan_progress(self, done: int, total: int) -> None:
        self._scan_progress.setRange(0, max(1, total))
        self._scan_progress.setValue(done)

    def _on_scan_finished(self, imported_count: int, duplicate_count: int) -> None:
        self._scan_progress.hide()
        self._active_scan_worker = None
        if imported_count == 0 and duplicate_count > 0:
            self.status_message.emit(
                f"Skipped {duplicate_count} duplicate media item(s) already in project"
            )
        elif duplicate_count > 0:
            self.status_message.emit(
                f"Imported {imported_count} new item(s) ({duplicate_count} already in project)"
            )
        elif imported_count > 0:
            self.status_message.emit(f"Imported {imported_count} media item(s)")

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        dropped_paths = [Path(url.toLocalFile()) for url in event.mimeData().urls()]
        has_dir = any(p.is_dir() for p in dropped_paths)
        if dropped_paths:
            self.start_import_paths(dropped_paths, auto_group=has_dir)
            event.acceptProposedAction()

    # --- Actions & Context Menus ----------------------------------------------

    def _on_group_toggled(self, grouped: bool) -> None:
        self.card_manager.set_grouped_mode(grouped)
        self._rebuild_cards()

    def _expand_all_folders(self) -> None:
        self._collapsed_folders.clear()
        self._rebuild_cards()

    def _collapse_all_folders(self) -> None:
        self._collapsed_folders = {str(Path(a.file_path).parent) for a in self._assets}
        self._rebuild_cards()

    def _on_import_files(self) -> None:
        exts = " ".join(
            f"*{ext}" for ext in sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS)
        )
        file_paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Import Videos or Images",
            "",
            f"Media Files ({exts});;All Files (*.*)",
        )
        if file_paths:
            self.start_import_paths([Path(p) for p in file_paths], auto_group=False)

    def _on_import_folder(self) -> None:
        folder_path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Import Media Folder"
        )
        if folder_path:
            self.start_import_paths([Path(folder_path)], auto_group=True)

    def _on_webcam_toggled(self, active: bool) -> None:
        self._webcam_btn.setText("Webcam ON" if active else "Webcam")
        self.webcam_toggled.emit(active, int(self._cam_index_spin.value()))

    def _on_item_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        if bool(item.data(IS_GROUP_HEADER_ROLE)):
            folder_key = str(item.data(Qt.ItemDataRole.UserRole))
            if folder_key in self._collapsed_folders:
                self._collapsed_folders.remove(folder_key)
            else:
                self._collapsed_folders.add(folder_key)
            self._rebuild_cards()
            return
        asset = self._assets_by_id.get(str(item.data(Qt.ItemDataRole.UserRole) or ""))
        if asset is not None:
            self.asset_selected.emit(asset)

    def _on_item_double_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        if bool(item.data(IS_GROUP_HEADER_ROLE)):
            return
        asset = self._assets_by_id.get(str(item.data(Qt.ItemDataRole.UserRole) or ""))
        if asset is not None:
            self.add_to_timeline_requested.emit(asset, "end")

    def _trash_asset_file(self, asset: MediaAsset) -> None:
        if self._confirm_delete_to_trash:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Delete to Recycle Bin",
                f"Move '{Path(asset.file_path).name}' to the recycle bin?",
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        if trash_file_safely(Path(asset.file_path)):
            self.asset_deleted.emit(asset.id)

    def _remove_folder_group(self, folder_key: str) -> None:
        matching_ids = [
            a.id for a in self._assets if str(Path(a.file_path).parent) == folder_key
        ]
        if matching_ids:
            self.folder_assets_deleted.emit(matching_ids)

    def _on_context_menu(self, point: QtCore.QPoint) -> None:
        item = self._card_list.itemAt(point)
        is_folder_header = item is not None and bool(item.data(IS_GROUP_HEADER_ROLE))
        asset = (
            self._assets_by_id.get(str(item.data(Qt.ItemDataRole.UserRole) or ""))
            if item is not None and not is_folder_header
            else None
        )
        menu = QtWidgets.QMenu(self)

        if asset is not None:
            menu.addAction(
                "Preview in Viewport", partial(self.asset_selected.emit, asset)
            )
            menu.addAction(
                "Add to Timeline (at Playhead)",
                partial(self.add_to_timeline_requested.emit, asset, "playhead"),
            )
            menu.addAction(
                "Add to Timeline (at End)",
                partial(self.add_to_timeline_requested.emit, asset, "end"),
            )
            menu.addSeparator()
            menu.addAction(
                "Open File Location",
                partial(reveal_in_file_explorer, Path(asset.file_path)),
            )
            menu.addAction(
                "Remove from Project", partial(self.asset_deleted.emit, asset.id)
            )
            menu.addAction(
                "Delete File to Recycle Bin...",
                partial(self._trash_asset_file, asset),
            )
            menu.addSeparator()
        elif is_folder_header and item is not None:
            folder_key = str(item.data(Qt.ItemDataRole.UserRole))
            menu.addAction(
                "Open Folder in Explorer",
                partial(reveal_in_file_explorer, Path(folder_key)),
            )
            menu.addAction(
                "Remove Folder from Project",
                partial(self._remove_folder_group, folder_key),
            )
            menu.addSeparator()
        else:
            menu.addAction("Import Files...", self._on_import_files)
            menu.addAction("Import Folder...", self._on_import_folder)
            menu.addSeparator()

        self.card_manager.add_size_preset_submenu(menu)
        if self.filter_bar.group_btn.isChecked():
            menu.addAction("Expand All Folders", self._expand_all_folders)
            menu.addAction("Collapse All Folders", self._collapse_all_folders)
        if self._assets:
            menu.addSeparator()
            menu.addAction("Clear All Media", self.clear_all_requested.emit)
        menu.exec(self._card_list.viewport().mapToGlobal(point))
