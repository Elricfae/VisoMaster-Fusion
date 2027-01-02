"""Resizable, pinnable overlay drawer widgets and hover reduced-panel strips."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import ThemeTokens
from app.ui.shell.dock_chrome import RotatedRailButton
from app.ui.theme.icons import make_expand_icon, make_pin_icon, make_reduce_icon
from app.ui.widgets.responsive_layout import ElidedLabel, FlowLayout

_RESIZE_HANDLE_THICKNESS_PX = 6


@dataclass
class OverlayCluster:
    """One solo widget or tabified widget group mounted inside an ``OverlayDrawer``."""

    entries: list[tuple[str, QtWidgets.QWidget]]
    tabified: bool = False
    active_index: int = 0
    initial_size: int = 180


class OverlayReducedStrip(QtWidgets.QFrame):
    """Slim hover strip shown on an edge that only has reduced panels in overlay mode."""

    restore_dock_requested = QtCore.Signal(object)

    def __init__(
        self,
        edge: str,
        theme_tokens: ThemeTokens,
        parent: QtWidgets.QWidget,
    ) -> None:
        super().__init__(parent)
        self._edge = edge
        self._tokens = theme_tokens
        self._buttons: list[RotatedRailButton] = []

        self.setProperty("role", "overlay")
        if edge in ("left", "right"):
            self._layout: QtWidgets.QBoxLayout = QtWidgets.QVBoxLayout(self)
            self._layout.setContentsMargins(2, 4, 2, 4)
            self._layout.setSpacing(4)
        else:
            self._layout = QtWidgets.QHBoxLayout(self)
            self._layout.setContentsMargins(6, 3, 6, 3)
            self._layout.setSpacing(4)
        self.hide()

    def set_reduced_docks(self, docks: Sequence[QtWidgets.QDockWidget]) -> None:
        """Rebuild clickable quick-restore chips for all reduced docks on this edge."""
        for old_btn in self._buttons:
            self._layout.removeWidget(old_btn)
            old_btn.setParent(None)
            old_btn.deleteLater()
        self._buttons.clear()

        for dock in docks:
            chip = RotatedRailButton(
                dock.windowTitle(), self._edge, self._tokens, parent=self
            )
            chip.clicked.connect(partial(self.restore_dock_requested.emit, dock))
            self._layout.addWidget(chip)
            self._buttons.append(chip)

        self.adjustSize()

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Sync chip button colors and icons with ``tokens``."""
        self._tokens = tokens
        for button in self._buttons:
            button.apply_theme_tokens(tokens)


class _OverlayResizeHandle(QtWidgets.QWidget):
    """Interactive border strip allowing live resizing of an ``OverlayDrawer``."""

    drag_started = QtCore.Signal()
    drag_delta = QtCore.Signal(int)
    drag_finished = QtCore.Signal()
    double_clicked = QtCore.Signal()

    def __init__(self, edge: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._edge = edge
        self._dragging = False
        self._drag_origin = QtCore.QPoint()

        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("role", "overlay_resize_handle")
        self.setProperty("dragging", False)

        if edge in ("left", "right"):
            self.setFixedWidth(_RESIZE_HANDLE_THICKNESS_PX)
            self.setCursor(Qt.CursorShape.SizeHorCursor)
            self.setToolTip("Drag to resize overlay panel width")
        else:
            self.setFixedHeight(_RESIZE_HANDLE_THICKNESS_PX)
            self.setCursor(Qt.CursorShape.SizeVerCursor)
            self.setToolTip("Drag to resize panel height (double-click to fit)")

    @property
    def is_dragging(self) -> bool:
        """Return ``True`` while the user is actively dragging this handle."""
        return self._dragging

    def _set_dragging_state(self, active: bool) -> None:
        self._dragging = active
        self.setProperty("dragging", active)
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.globalPosition().toPoint()
            self._set_dragging_state(True)
            self.drag_started.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging:
            current = event.globalPosition().toPoint()
            if self._edge == "left":
                delta = current.x() - self._drag_origin.x()
            elif self._edge == "right":
                delta = self._drag_origin.x() - current.x()
            else:
                delta = self._drag_origin.y() - current.y()
            self.drag_delta.emit(delta)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._set_dragging_state(False)
            self.drag_finished.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class OverlayDrawer(QtWidgets.QFrame):
    """Floating edge overlay panel with Pin, Reduce, resize border, and reduced chips."""

    pin_toggled = QtCore.Signal(str, bool)
    resize_started = QtCore.Signal(str)
    resize_delta = QtCore.Signal(str, int)
    resize_finished = QtCore.Signal(str)
    fit_reset_requested = QtCore.Signal(str)
    cluster_reduce_requested = QtCore.Signal(str, int)
    restore_dock_requested = QtCore.Signal(object)
    restore_all_reduced_requested = QtCore.Signal()

    def __init__(
        self,
        edge: str,
        title: str,
        theme_tokens: ThemeTokens,
        parent: QtWidgets.QWidget,
    ) -> None:
        super().__init__(parent)
        self._edge = edge
        self._title = title
        self._tokens = theme_tokens
        self._title_label: ElidedLabel | None = None
        self._reduce_btn: QtWidgets.QToolButton | None = None
        self._reduced_footer: QtWidgets.QFrame | None = None
        self._reduced_footer_layout: FlowLayout | None = None
        self._reduced_footer_buttons: list[QtWidgets.QToolButton] = []
        self._reduced_menu_btn: QtWidgets.QToolButton | None = None
        self._reduced_menu: QtWidgets.QMenu | None = None
        self._sub_reduce_buttons: list[QtWidgets.QToolButton] = []
        self._resize_handle: _OverlayResizeHandle | None = None
        self._hosted_widgets: list[QtWidgets.QWidget] = []
        self._mounted_tab_widgets: list[QtWidgets.QTabWidget | None] = []
        self._created_containers: list[QtWidgets.QWidget] = []
        self._action_buttons: list[QtWidgets.QToolButton] = []
        self._trailing_widget: QtWidgets.QWidget | None = None
        self._trailing_widget_layout: QtWidgets.QHBoxLayout | None = None
        self._mounted_cluster_count = 0

        self.setProperty("role", "overlay")

        self._pin_btn = QtWidgets.QToolButton(self)
        self._pin_btn.setProperty("role", "header_icon")
        self._pin_btn.setCheckable(True)
        self._pin_btn.setFixedSize(22, 22)
        self._pin_btn.setIconSize(QtCore.QSize(13, 13))
        self._pin_btn.toggled.connect(self._on_pin_toggled)

        if edge == "top":
            self._build_top_bar_ui()
        else:
            self._build_panel_drawer_ui()

        self.apply_theme_tokens(theme_tokens)
        self.hide()

    def _build_top_bar_ui(self) -> None:
        """Build compact top overlay bar with mirrored actions, Reduced menu, and Pin."""
        self.setFixedHeight(40)
        root_layout = QtWidgets.QHBoxLayout(self)
        root_layout.setContentsMargins(8, 4, 8, 4)
        root_layout.setSpacing(6)

        self._actions_layout = QtWidgets.QHBoxLayout()
        self._actions_layout.setContentsMargins(0, 0, 0, 0)
        self._actions_layout.setSpacing(6)
        root_layout.addLayout(self._actions_layout)
        root_layout.addStretch(1)

        self._trailing_widget_layout = QtWidgets.QHBoxLayout()
        self._trailing_widget_layout.setContentsMargins(0, 0, 0, 0)
        self._trailing_widget_layout.setSpacing(6)
        root_layout.addLayout(self._trailing_widget_layout)

        reduced_btn = QtWidgets.QToolButton(self)
        reduced_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        reduced_btn.setToolTip("Restore reduced panels while in overlay mode")
        reduced_menu = QtWidgets.QMenu(reduced_btn)
        reduced_btn.setMenu(reduced_menu)
        reduced_btn.hide()
        self._reduced_menu_btn = reduced_btn
        self._reduced_menu = reduced_menu
        root_layout.addWidget(reduced_btn)

        root_layout.addWidget(self._pin_btn)

    def _build_panel_drawer_ui(self) -> None:
        """Build header bar (Reduce + Pin), content host, reduced footer, and resize edge."""
        body = QtWidgets.QWidget(self)
        body_layout = QtWidgets.QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        header = QtWidgets.QFrame(body)
        header.setProperty("role", "dock_header")
        header.setFixedHeight(26)
        header_layout = QtWidgets.QHBoxLayout(header)
        header_layout.setContentsMargins(6, 2, 6, 2)
        header_layout.setSpacing(4)

        reduce_btn = QtWidgets.QToolButton(header)
        reduce_btn.setProperty("role", "header_icon")
        reduce_btn.setFixedSize(22, 22)
        reduce_btn.setIconSize(QtCore.QSize(13, 13))
        reduce_btn.setToolTip("Reduce panel")
        reduce_btn.clicked.connect(self._on_header_reduce_clicked)
        self._reduce_btn = reduce_btn

        self._title_label = ElidedLabel(
            self._title, Qt.TextElideMode.ElideRight, header
        )
        if self._edge == "right":
            # Place Pin & Reduce directly along the viewport-facing left border corner.
            header_layout.addWidget(self._pin_btn)
            header_layout.addWidget(reduce_btn)
            header_layout.addWidget(self._title_label, stretch=1)
        else:
            header_layout.addWidget(self._title_label, stretch=1)
            header_layout.addWidget(reduce_btn)
            header_layout.addWidget(self._pin_btn)
        body_layout.addWidget(header)

        self._content_host = QtWidgets.QWidget(body)
        self._content_layout = QtWidgets.QVBoxLayout(self._content_host)
        self._content_layout.setContentsMargins(4, 4, 4, 4)
        self._content_layout.setSpacing(4)
        body_layout.addWidget(self._content_host, stretch=1)

        footer = QtWidgets.QFrame(body)
        footer.setProperty("role", "overlay_reduced_footer")
        footer_layout = FlowLayout(footer, margin=4, h_spacing=4, v_spacing=4)
        footer.hide()
        self._reduced_footer = footer
        self._reduced_footer_layout = footer_layout
        body_layout.addWidget(footer)

        handle = _OverlayResizeHandle(self._edge, self)
        handle.drag_started.connect(lambda: self.resize_started.emit(self._edge))
        handle.drag_delta.connect(lambda d: self.resize_delta.emit(self._edge, d))
        handle.drag_finished.connect(lambda: self.resize_finished.emit(self._edge))
        handle.double_clicked.connect(
            lambda: self.fit_reset_requested.emit(self._edge)
        )
        self._resize_handle = handle

        outer_layout: QtWidgets.QBoxLayout = (
            QtWidgets.QHBoxLayout(self)
            if self._edge in ("left", "right")
            else QtWidgets.QVBoxLayout(self)
        )
        outer_layout.setContentsMargins(1, 1, 1, 1)
        outer_layout.setSpacing(0)

        if self._edge == "left":
            outer_layout.addWidget(body, stretch=1)
            outer_layout.addWidget(handle)
        else:
            outer_layout.addWidget(handle)
            outer_layout.addWidget(body, stretch=1)

    @property
    def edge(self) -> str:
        """Return ``'left'``, ``'right'``, ``'bottom'``, or ``'top'``."""
        return self._edge

    @property
    def is_pinned(self) -> bool:
        """Return ``True`` when the user has pinned this overlay drawer open."""
        return self._pin_btn.isChecked()

    @property
    def is_resizing(self) -> bool:
        """Return ``True`` while the user is dragging this drawer's resize border."""
        return self._resize_handle is not None and self._resize_handle.is_dragging

    @property
    def hosted_widgets(self) -> list[QtWidgets.QWidget]:
        """Return the panel widgets currently mounted inside this drawer."""
        return list(self._hosted_widgets)

    def set_title(self, title: str) -> None:
        """Update the overlay drawer header title to reflect mounted panels."""
        self._title = title
        if self._title_label is not None:
            self._title_label.setText(title)

    def set_pinned(self, pinned: bool) -> None:
        """Programmatically toggle the Pin button state."""
        self._pin_btn.setChecked(bool(pinned))

    def _on_header_reduce_clicked(self) -> None:
        cluster_idx = 0 if self._mounted_cluster_count <= 1 else -1
        self.cluster_reduce_requested.emit(self._edge, cluster_idx)

    def _on_pin_toggled(self, pinned: bool) -> None:
        self._refresh_header_icons()
        self.pin_toggled.emit(self._edge, bool(pinned))

    def _refresh_header_icons(self) -> None:
        pinned = self._pin_btn.isChecked()
        self._pin_btn.setIcon(make_pin_icon(self._tokens, pinned=pinned))
        self._pin_btn.setToolTip(
            "Unpin panel (auto-hide on mouse leave)"
            if pinned
            else "Pin panel to stay visible in overlay mode"
        )
        if self._reduce_btn is not None:
            self._reduce_btn.setIcon(make_reduce_icon(self._tokens, self._edge))
        for btn in self._sub_reduce_buttons:
            btn.setIcon(make_reduce_icon(self._tokens, self._edge))
        expand_icon = make_expand_icon(self._tokens, self._edge)
        for chip in self._reduced_footer_buttons:
            chip.setIcon(expand_icon)

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Update vector icons whenever the active or previewed theme changes."""
        self._tokens = tokens
        self._refresh_header_icons()

    def set_reduced_docks(self, docks: Sequence[QtWidgets.QDockWidget]) -> None:
        """Populate the compact footer chip bar for reduced panels sharing this edge."""
        if self._reduced_footer is None or self._reduced_footer_layout is None:
            return
        for old_btn in self._reduced_footer_buttons:
            self._reduced_footer_layout.removeWidget(old_btn)
            old_btn.setParent(None)
            old_btn.deleteLater()
        self._reduced_footer_buttons.clear()

        if not docks:
            self._reduced_footer.hide()
            return

        expand_icon = make_expand_icon(self._tokens, self._edge)
        for dock in docks:
            btn = QtWidgets.QToolButton(self._reduced_footer)
            btn.setProperty("role", "dock_rail_btn")
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            btn.setIcon(expand_icon)
            btn.setIconSize(QtCore.QSize(11, 11))
            btn.setText(dock.windowTitle())
            btn.setToolTip(f"Restore {dock.windowTitle()} in overlay mode")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(partial(self.restore_dock_requested.emit, dock))
            self._reduced_footer_layout.addWidget(btn)
            self._reduced_footer_buttons.append(btn)

        self._reduced_footer.show()

    def set_reduced_menu_docks(
        self, by_edge: dict[str, list[QtWidgets.QDockWidget]]
    ) -> None:
        """Populate the top overlay bar's ``Reduced (N)`` quick-restore menu."""
        if self._reduced_menu_btn is None or self._reduced_menu is None:
            return
        self._reduced_menu.clear()

        entries: list[tuple[str, QtWidgets.QDockWidget]] = []
        for edge in ("left", "right", "bottom"):
            for dock in by_edge.get(edge, []):
                entries.append((edge, dock))

        if not entries:
            self._reduced_menu_btn.hide()
            return

        for edge, dock in entries:
            action = self._reduced_menu.addAction(
                f"{dock.windowTitle()} ({edge.title()})"
            )
            if action is not None:
                action.triggered.connect(partial(self._emit_restore_dock, dock))
        self._reduced_menu.addSeparator()
        restore_all = self._reduced_menu.addAction("Restore All Reduced")
        if restore_all is not None:
            restore_all.triggered.connect(
                lambda _checked=False: self.restore_all_reduced_requested.emit()
            )
        self._reduced_menu_btn.setText(f"Reduced ({len(entries)}) ▾")
        self._reduced_menu_btn.show()

    def _emit_restore_dock(
        self, dock: QtWidgets.QDockWidget, _checked: bool = False
    ) -> None:
        self.restore_dock_requested.emit(dock)

    def sync_toolbar_actions(self, actions: Sequence[QtGui.QAction]) -> None:
        """Mirror ``QToolBar`` actions as linked ``QToolButton``s inside the top bar."""
        if self._edge != "top":
            return
        for old_button in self._action_buttons:
            self._actions_layout.removeWidget(old_button)
            old_button.deleteLater()
        self._action_buttons.clear()

        for action in actions:
            if (
                action.isSeparator()
                or not action.isVisible()
                or isinstance(action, QtWidgets.QWidgetAction)
            ):
                continue
            button = QtWidgets.QToolButton(self)
            button.setDefaultAction(action)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self._actions_layout.addWidget(button)
            self._action_buttons.append(button)

    def mount_trailing_widget(self, widget: QtWidgets.QWidget) -> None:
        """Mount a live widget (e.g. VRAM monitor) on the right side of the top bar."""
        if self._edge != "top" or self._trailing_widget_layout is None:
            return
        if self._trailing_widget is widget:
            widget.show()
            return
        if self._trailing_widget is not None:
            self.unmount_trailing_widget()
        self._trailing_widget = widget
        widget.setParent(self)
        self._trailing_widget_layout.addWidget(widget)
        widget.show()

    def unmount_trailing_widget(self) -> QtWidgets.QWidget | None:
        """Detach and return any trailing widget without deleting it."""
        widget = self._trailing_widget
        if widget is None:
            return None
        self._trailing_widget = None
        if self._trailing_widget_layout is not None:
            self._trailing_widget_layout.removeWidget(widget)
        widget.setParent(None)
        return widget

    def _build_cluster_widget(
        self,
        cluster: OverlayCluster,
        cluster_index: int,
        *,
        with_sub_header: bool,
    ) -> tuple[QtWidgets.QWidget, QtWidgets.QTabWidget | None]:
        """Build either a solo widget or a clean ``QTabWidget``, optionally with a sub-header."""
        tab_widget: QtWidgets.QTabWidget | None = None
        if cluster.tabified and len(cluster.entries) > 1:
            tabs = QtWidgets.QTabWidget(self._content_host)
            for title, widget in cluster.entries:
                # Never call widget.show() on QTabWidget pages: doing so overrides
                # QStackedWidget and makes inactive tabs paint on top of each other.
                tabs.addTab(widget, title)
            clamped_idx = max(0, min(cluster.active_index, tabs.count() - 1))
            tabs.setCurrentIndex(clamped_idx)
            for idx in range(tabs.count()):
                page = tabs.widget(idx)
                if page is not None:
                    page.setVisible(idx == clamped_idx)
            self._created_containers.append(tabs)
            core_widget: QtWidgets.QWidget = tabs
            tab_widget = tabs
        else:
            solo_widget = cluster.entries[0][1]
            solo_widget.show()
            core_widget = solo_widget

        if not with_sub_header:
            return core_widget, tab_widget

        wrapper = QtWidgets.QWidget(self._content_host)
        wrapper_layout = QtWidgets.QVBoxLayout(wrapper)
        wrapper_layout.setContentsMargins(0, 0, 0, 0)
        wrapper_layout.setSpacing(2)

        sub_header = QtWidgets.QFrame(wrapper)
        sub_header.setProperty("role", "dock_header")
        sub_header.setFixedHeight(22)
        sub_layout = QtWidgets.QHBoxLayout(sub_header)
        sub_layout.setContentsMargins(6, 1, 4, 1)
        sub_layout.setSpacing(4)

        cluster_title = " · ".join(title for title, _w in cluster.entries)
        sub_layout.addWidget(
            ElidedLabel(cluster_title, Qt.TextElideMode.ElideRight, sub_header),
            stretch=1,
        )

        sub_reduce_btn = QtWidgets.QToolButton(sub_header)
        sub_reduce_btn.setProperty("role", "header_icon")
        sub_reduce_btn.setFixedSize(18, 18)
        sub_reduce_btn.setIconSize(QtCore.QSize(12, 12))
        sub_reduce_btn.setIcon(make_reduce_icon(self._tokens, self._edge))
        sub_reduce_btn.setToolTip(f"Reduce {cluster_title}")
        sub_reduce_btn.clicked.connect(
            partial(self.cluster_reduce_requested.emit, self._edge, cluster_index)
        )
        sub_layout.addWidget(sub_reduce_btn)
        self._sub_reduce_buttons.append(sub_reduce_btn)

        wrapper_layout.addWidget(sub_header)
        wrapper_layout.addWidget(core_widget, stretch=1)
        self._created_containers.append(wrapper)
        return wrapper, tab_widget

    def mount_clusters(self, clusters: Sequence[OverlayCluster]) -> None:
        """Mount one or more solo/tabified clusters inside this overlay drawer."""
        if self._edge == "top":
            return
        if self._hosted_widgets or self._created_containers:
            self.unmount_widgets()

        non_empty = [c for c in clusters if c.entries]
        self._mounted_cluster_count = len(non_empty)
        if self._reduce_btn is not None:
            self._reduce_btn.setToolTip(
                "Reduce panel"
                if self._mounted_cluster_count <= 1
                else "Reduce all panels on this edge"
            )
        if not non_empty:
            return

        self._hosted_widgets = [
            widget for cluster in non_empty for _title, widget in cluster.entries
        ]
        self._mounted_tab_widgets = []

        if len(non_empty) == 1:
            cluster_widget, tab_widget = self._build_cluster_widget(
                non_empty[0], 0, with_sub_header=False
            )
            self._mounted_tab_widgets.append(tab_widget)
            self._content_layout.addWidget(cluster_widget)
        else:
            splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical, self._content_host)
            splitter.setChildrenCollapsible(False)
            for idx, cluster in enumerate(non_empty):
                cluster_widget, tab_widget = self._build_cluster_widget(
                    cluster, idx, with_sub_header=True
                )
                self._mounted_tab_widgets.append(tab_widget)
                splitter.addWidget(cluster_widget)
            splitter.setSizes([max(80, int(c.initial_size)) for c in non_empty])
            self._created_containers.append(splitter)
            self._content_layout.addWidget(splitter)

        self._content_layout.activate()
        self._content_host.updateGeometry()

    def unmount_widgets(self) -> tuple[list[QtWidgets.QWidget], list[int]]:
        """Detach all hosted widgets safely without deleting them and return active tabs."""
        active_indices = [
            tab_widget.currentIndex() if tab_widget is not None else 0
            for tab_widget in self._mounted_tab_widgets
        ]
        detached = list(self._hosted_widgets)
        tab_widgets = [tw for tw in self._mounted_tab_widgets if tw is not None]
        containers = list(self._created_containers)

        self._hosted_widgets.clear()
        self._mounted_tab_widgets.clear()
        self._created_containers.clear()
        self._sub_reduce_buttons.clear()
        self._mounted_cluster_count = 0

        for tab_widget in tab_widgets:
            while tab_widget.count() > 0:
                tab_widget.removeTab(0)

        for widget in detached:
            self._content_layout.removeWidget(widget)
            widget.setParent(None)

        for container in containers:
            self._content_layout.removeWidget(container)
            container.setParent(None)
            container.deleteLater()

        return detached, active_indices
