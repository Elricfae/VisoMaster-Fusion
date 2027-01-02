"""Custom dock title bars and panel-height collapsed quick-reopen edge rails."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import ThemeTokens
from app.ui.theme.icons import (
    make_close_icon,
    make_expand_icon,
    make_float_icon,
    make_reduce_icon,
)
from app.ui.widgets.responsive_layout import ElidedLabel


def _dock_area_to_edge(area: Qt.DockWidgetArea, fallback: str) -> str:
    """Map a Qt dock area enum to ``'left'``, ``'right'``, or ``'bottom'``."""
    if area == Qt.DockWidgetArea.LeftDockWidgetArea:
        return "left"
    if area == Qt.DockWidgetArea.RightDockWidgetArea:
        return "right"
    if area == Qt.DockWidgetArea.BottomDockWidgetArea:
        return "bottom"
    return fallback


class DockTitleBar(QtWidgets.QFrame):
    """Themed dock header bar with Reduce, Float/Dock, and Close vector controls."""

    reduce_requested = QtCore.Signal()

    def __init__(
        self,
        dock: QtWidgets.QDockWidget,
        edge: str,
        theme_tokens: ThemeTokens,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent or dock)
        self._dock = dock
        self._edge = edge
        self._tokens = theme_tokens
        self._is_floating = False
        self._fullscreen_active = False

        self.setProperty("role", "dock_header")
        self.setFixedHeight(26)

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 4, 2)
        layout.setSpacing(2)

        self._title_label = ElidedLabel(
            dock.windowTitle(), Qt.TextElideMode.ElideRight, self
        )
        layout.addWidget(self._title_label, stretch=1)

        self._reduce_btn = self._make_icon_button(
            "Reduce panel to edge bar for quick reopen"
        )
        self._reduce_btn.clicked.connect(self.reduce_requested.emit)
        layout.addWidget(self._reduce_btn)

        self._float_btn = self._make_icon_button("Float / Undock panel")
        self._float_btn.clicked.connect(self._on_toggle_float)
        layout.addWidget(self._float_btn)

        self._close_btn = self._make_icon_button(
            "Close panel (reopen from View menu)"
        )
        self._close_btn.clicked.connect(self._dock.close)
        layout.addWidget(self._close_btn)

        dock.windowTitleChanged.connect(self._on_dock_title_changed)
        self.apply_theme_tokens(theme_tokens)
        self.set_floating_mode(dock.isFloating())

    def _make_icon_button(self, tooltip: str) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton(self)
        button.setProperty("role", "header_icon")
        button.setFixedSize(20, 20)
        button.setIconSize(QtCore.QSize(13, 13))
        button.setToolTip(tooltip)
        button.setAutoRaise(True)
        return button

    def _on_dock_title_changed(self, title: str) -> None:
        self._title_label.setText(
            f"{title} — Floating" if self._is_floating else title
        )

    def _sync_float_button_state(self) -> None:
        if self._is_floating and self._fullscreen_active:
            self._float_btn.setEnabled(False)
            self._float_btn.setToolTip(
                "Exit fullscreen overlay mode to re-dock this panel"
            )
        elif self._is_floating:
            self._float_btn.setEnabled(True)
            self._float_btn.setToolTip("Re-dock panel into main window")
        else:
            self._float_btn.setEnabled(True)
            self._float_btn.setToolTip("Float / Undock panel into independent window")

    def set_floating_mode(self, floating: bool) -> None:
        """Switch header between docked chrome and compact floating-window strip."""
        self._is_floating = bool(floating)
        self._reduce_btn.setVisible(not self._is_floating)
        self._close_btn.setVisible(not self._is_floating)
        if self._is_floating:
            self._float_btn.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            )
            self._float_btn.setText("Dock")
            self._float_btn.setMinimumWidth(52)
            self._float_btn.setMaximumWidth(90)
            self._float_btn.setFixedHeight(20)
        else:
            self._float_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            self._float_btn.setText("")
            self._float_btn.setFixedSize(20, 20)
        self._on_dock_title_changed(self._dock.windowTitle())
        self._sync_float_button_state()

    def set_fullscreen_active(self, active: bool) -> None:
        """Disable re-docking floating panels while fullscreen overlay mode is active."""
        self._fullscreen_active = bool(active)
        self._sync_float_button_state()

    def _on_toggle_float(self) -> None:
        if self._is_floating and self._fullscreen_active:
            return
        self._dock.setFloating(not self._dock.isFloating())

    def set_edge(self, edge: str) -> None:
        """Update the dock edge direction so the Reduce chevron points accurately."""
        if edge != self._edge:
            self._edge = edge
            self._reduce_btn.setIcon(make_reduce_icon(self._tokens, self._edge))

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Re-tint all header control icons from ``tokens``."""
        self._tokens = tokens
        self._reduce_btn.setIcon(make_reduce_icon(tokens, self._edge))
        self._float_btn.setIcon(make_float_icon(tokens))
        self._close_btn.setIcon(make_close_icon(tokens))


class RotatedRailButton(QtWidgets.QToolButton):
    """Compact edge-rail reopen button (vertical rotated on sides, horizontal on bottom)."""

    def __init__(
        self,
        label: str,
        edge: str,
        theme_tokens: ThemeTokens,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._edge = edge
        self._tokens = theme_tokens
        self._hovered = False

        self.setText(label)
        self.setProperty("role", "dock_rail_btn")
        self.setToolTip(f"Reopen {label}")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        if self._edge == "bottom":
            self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self.setIconSize(QtCore.QSize(12, 12))
            self.setFixedHeight(24)
        else:
            self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
            self.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Fixed,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )

        self.apply_theme_tokens(theme_tokens)

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Sync rail button icon and custom vertical paint colors with ``tokens``."""
        self._tokens = tokens
        self._expand_icon = make_expand_icon(tokens, self._edge)
        if self._edge == "bottom":
            self.setIcon(self._expand_icon)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QtCore.QSize:
        if self._edge == "bottom":
            return super().sizeHint()
        metrics = self.fontMetrics()
        text_w = metrics.horizontalAdvance(self.text())
        return QtCore.QSize(26, max(76, text_w + 30))

    def minimumSizeHint(self) -> QtCore.QSize:
        return self.sizeHint()

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        if self._edge == "bottom":
            super().paintEvent(event)
            return

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(1, 1, -1, -1)
        is_active = self._hovered or self.isDown()
        bg = QtGui.QColor(
            self._tokens.bg_elevated if is_active else self._tokens.bg_surface
        )
        border = QtGui.QColor(
            self._tokens.accent if is_active else self._tokens.border
        )
        fg = QtGui.QColor(
            self._tokens.text_primary if is_active else self._tokens.text_secondary
        )

        path = QtGui.QPainterPath()
        path.addRoundedRect(QtCore.QRectF(rect), 4.0, 4.0)
        painter.fillPath(path, bg)
        painter.setPen(QtGui.QPen(border, 1.0))
        painter.drawPath(path)

        icon_rect = QtCore.QRect((self.width() - 12) // 2, 5, 12, 12)
        self._expand_icon.paint(painter, icon_rect)

        text_area = QtCore.QRect(0, 20, self.width(), max(16, self.height() - 24))
        painter.save()
        painter.setPen(fg)
        painter.setFont(self.font())
        center = text_area.center()
        painter.translate(center.x(), center.y())
        painter.rotate(-90.0 if self._edge == "left" else 90.0)
        rotated_rect = QtCore.QRect(
            -text_area.height() // 2,
            -text_area.width() // 2,
            text_area.height(),
            text_area.width(),
        )
        painter.drawText(rotated_rect, int(Qt.AlignmentFlag.AlignCenter), self.text())
        painter.restore()
        painter.end()


class DockReduceController(QtCore.QObject):
    """Manages custom dock title bars and panel-height auto-hiding collapsed rails."""

    def __init__(
        self,
        main_window: QtWidgets.QMainWindow,
        dock_home_edges: dict[QtWidgets.QDockWidget, str],
        theme_tokens: ThemeTokens,
    ) -> None:
        super().__init__(main_window)
        self._main_window = main_window
        self._home_edges = dict(dock_home_edges)
        self._dock_order = list(dock_home_edges.keys())
        self._tokens = theme_tokens

        self._title_bars: dict[QtWidgets.QDockWidget, DockTitleBar] = {}
        self._side_rail_docks: dict[str, QtWidgets.QDockWidget] = {}
        self._side_rail_layouts: dict[str, QtWidgets.QVBoxLayout] = {}
        self._rails: dict[str, QtWidgets.QWidget] = {}
        self._reduced_groups: dict[
            QtWidgets.QDockWidget, list[QtWidgets.QDockWidget]
        ] = {}
        self._reduced_edge: dict[QtWidgets.QDockWidget, str] = {}
        self._rail_actions: dict[QtWidgets.QDockWidget, QtGui.QAction] = {}
        self._rail_buttons: dict[QtWidgets.QDockWidget, RotatedRailButton] = {}
        self._updating_docks = False
        self._fullscreen_active = False

        self._build_rails()
        self._attach_title_bars()

    @property
    def left_rail_widget(self) -> QtWidgets.QDockWidget:
        """Return the outer-border panel-height left collapsed rail dock."""
        return self._side_rail_docks["left"]

    @property
    def right_rail_widget(self) -> QtWidgets.QDockWidget:
        """Return the outer-border panel-height right collapsed rail dock."""
        return self._side_rail_docks["right"]

    def _build_rails(self) -> None:
        """Create outer-border panel-height side rail docks and a bottom rail toolbar."""
        self._main_window.setDockNestingEnabled(True)
        for edge in ("left", "right"):
            rail_dock = QtWidgets.QDockWidget("", self._main_window)
            rail_dock.setObjectName(f"dock_rail_{edge}")
            rail_dock.setFeatures(
                QtWidgets.QDockWidget.DockWidgetFeature.NoDockWidgetFeatures
            )
            rail_dock.setAllowedAreas(
                Qt.DockWidgetArea.LeftDockWidgetArea
                if edge == "left"
                else Qt.DockWidgetArea.RightDockWidgetArea
            )
            empty_title = QtWidgets.QWidget(rail_dock)
            empty_title.setFixedHeight(0)
            rail_dock.setTitleBarWidget(empty_title)
            rail_dock.setFixedWidth(28)
            rail_dock.toggleViewAction().setVisible(False)

            frame = QtWidgets.QFrame(rail_dock)
            frame.setProperty("role", "dock_rail")
            frame.setProperty("edge", edge)
            layout = QtWidgets.QVBoxLayout(frame)
            layout.setContentsMargins(1, 4, 1, 4)
            layout.setSpacing(4)
            layout.setAlignment(Qt.AlignmentFlag.AlignTop)
            rail_dock.setWidget(frame)
            rail_dock.hide()

            self._side_rail_docks[edge] = rail_dock
            self._side_rail_layouts[edge] = layout
            self._rails[edge] = rail_dock

        self.anchor_side_rails()

        bottom_rail = QtWidgets.QToolBar("Collapsed Bottom Panels", self._main_window)
        bottom_rail.setObjectName("dock_rail_bottom")
        bottom_rail.setProperty("role", "dock_rail")
        bottom_rail.setProperty("edge", "bottom")
        bottom_rail.setMovable(False)
        bottom_rail.setFloatable(False)
        bottom_rail.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        bottom_rail.toggleViewAction().setVisible(False)
        self._main_window.addToolBar(Qt.ToolBarArea.BottomToolBarArea, bottom_rail)
        bottom_rail.hide()
        self._bottom_rail = bottom_rail
        self._rails["bottom"] = bottom_rail

    def _anchor_one_side_rail(
        self,
        edge: str,
        area: Qt.DockWidgetArea,
    ) -> None:
        """Anchor one side rail at the outer screen border while preserving tab groups."""
        side_docks = [
            dock
            for dock in self._dock_order
            if not dock.isFloating()
            and not dock.isHidden()
            and self._main_window.dockWidgetArea(dock) == area
        ]
        rail_dock = self._side_rail_docks[edge]
        self._main_window.removeDockWidget(rail_dock)

        # Snapshot existing tabified groups before splitDockWidget (which can split a tab).
        tab_groups: list[
            tuple[QtWidgets.QDockWidget, list[QtWidgets.QDockWidget], QtWidgets.QDockWidget]
        ] = []
        tabbed_members: set[QtWidgets.QDockWidget] = set()
        side_set = set(side_docks)
        for dock in side_docks:
            if dock in tabbed_members:
                continue
            siblings = [
                sib
                for sib in self._main_window.tabifiedDockWidgets(dock)
                if sib in side_set and sib is not dock
            ]
            if siblings:
                ordered_sibs = [d for d in side_docks if d in set(siblings)]
                group = [dock, *ordered_sibs]
                active = next(
                    (d for d in group if not d.visibleRegion().isEmpty()), dock
                )
                tab_groups.append((dock, ordered_sibs, active))
                tabbed_members.update(group)

        # Heads are the distinct vertical slots on this edge (one per solo or tab group).
        group_secondary: set[QtWidgets.QDockWidget] = {
            sib for _base, sibs, _act in tab_groups for sib in sibs
        }
        vertical_heads = [d for d in side_docks if d not in group_secondary]

        self._main_window.addDockWidget(area, rail_dock)
        if vertical_heads:
            if edge == "left":
                self._main_window.splitDockWidget(
                    rail_dock, vertical_heads[0], Qt.Orientation.Horizontal
                )
            else:
                self._main_window.splitDockWidget(
                    vertical_heads[0], rail_dock, Qt.Orientation.Horizontal
                )
            prev_head = vertical_heads[0]
            for head in vertical_heads[1:]:
                self._main_window.splitDockWidget(
                    prev_head, head, Qt.Orientation.Vertical
                )
                prev_head = head

        for base_dock, siblings, active_dock in tab_groups:
            for sib in siblings:
                self._main_window.tabifyDockWidget(base_dock, sib)
            active_dock.raise_()

        self._refresh_rail_visibility(edge)

    def anchor_side_rails(self) -> None:
        """Anchor Left/Right rails at the outermost screen borders above Timeline."""
        self._anchor_one_side_rail("left", Qt.DockWidgetArea.LeftDockWidgetArea)
        self._anchor_one_side_rail("right", Qt.DockWidgetArea.RightDockWidgetArea)

    def _attach_title_bars(self) -> None:
        """Install a themed ``DockTitleBar`` on each registered dock."""
        for dock, home_edge in self._home_edges.items():
            edge = self._resolve_dock_edge(dock, fallback=home_edge)
            title_bar = DockTitleBar(dock, edge, self._tokens, parent=dock)
            title_bar.reduce_requested.connect(partial(self.reduce_dock, dock))
            dock.setTitleBarWidget(title_bar)
            dock.dockLocationChanged.connect(
                partial(self._on_dock_location_changed, dock)
            )
            dock.visibilityChanged.connect(
                partial(self._on_dock_visibility_changed, dock)
            )
            self._title_bars[dock] = title_bar

    def _resolve_dock_edge(
        self, dock: QtWidgets.QDockWidget, *, fallback: str | None = None
    ) -> str:
        home = fallback or self._home_edges.get(dock, "left")
        if dock.isFloating():
            return home
        return _dock_area_to_edge(self._main_window.dockWidgetArea(dock), home)

    def is_dock_reduced(self, dock: QtWidgets.QDockWidget) -> bool:
        """Return ``True`` if ``dock`` currently has a collapsed quick-reopen chip."""
        return dock in self._reduced_edge

    def reduced_docks_by_edge(self) -> dict[str, list[QtWidgets.QDockWidget]]:
        """Return ordered reduced docks grouped by ``'left'``, ``'right'``, ``'bottom'``."""
        grouped: dict[str, list[QtWidgets.QDockWidget]] = {
            "left": [],
            "right": [],
            "bottom": [],
        }
        for dock in self._dock_order:
            edge = self._reduced_edge.get(dock)
            if edge in grouped:
                grouped[edge].append(dock)
        return grouped

    def _add_rail_chip(self, dock: QtWidgets.QDockWidget, edge: str) -> None:
        """Create and insert one quick-reopen chip for ``dock`` on ``edge``'s rail."""
        self._remove_chip_only(dock)
        parent_rail = self._rails[edge]
        chip_btn = RotatedRailButton(
            dock.windowTitle(), edge, self._tokens, parent=parent_rail
        )
        chip_btn.clicked.connect(partial(self.restore_dock, dock))
        if edge == "bottom":
            action = self._bottom_rail.addWidget(chip_btn)
            self._rail_actions[dock] = action
        else:
            self._side_rail_layouts[edge].addWidget(chip_btn)
        self._rail_buttons[dock] = chip_btn

    def reduce_dock(self, dock: QtWidgets.QDockWidget) -> None:
        """Hide ``dock`` (and any visible tabified siblings) and add edge-rail chip(s)."""
        if self._fullscreen_active or dock not in self._home_edges or dock.isFloating():
            return
        edge = self._resolve_dock_edge(dock)
        tabified_siblings = [
            sibling
            for sibling in self._main_window.tabifiedDockWidgets(dock)
            if sibling in self._home_edges and sibling.isVisible()
        ]
        group_set = {dock, *tabified_siblings}
        ordered_group = [d for d in self._dock_order if d in group_set]
        if not ordered_group:
            return

        self._updating_docks = True
        try:
            for member in ordered_group:
                self._reduced_groups[member] = list(ordered_group)
                self._reduced_edge[member] = edge
                member.hide()
                self._add_rail_chip(member, edge)
            self._refresh_rail_visibility(edge)
        finally:
            self._updating_docks = False

    def restore_dock(self, dock: QtWidgets.QDockWidget) -> None:
        """Reopen ``dock`` (and its reduced tab group, if any) and focus ``dock``."""
        if dock not in self._reduced_edge:
            dock.show()
            dock.raise_()
            return

        group = list(self._reduced_groups.get(dock, [dock]))
        touched_edges: set[str] = set()

        self._updating_docks = True
        try:
            for member in group:
                edge = self._reduced_edge.pop(member, None)
                if edge is not None:
                    touched_edges.add(edge)
                self._reduced_groups.pop(member, None)
                self._remove_chip_only(member)
                member.show()
            dock.raise_()
            for edge in touched_edges:
                self._refresh_rail_visibility(edge)
        finally:
            self._updating_docks = False

    def mark_docks_reduced_in_fullscreen(
        self, docks: Sequence[QtWidgets.QDockWidget], edge: str
    ) -> None:
        """Record docks reduced during fullscreen overlay mode so normal mode stays synced."""
        dock_set = {d for d in docks if d in self._home_edges}
        ordered_group = [d for d in self._dock_order if d in dock_set]
        if not ordered_group or edge not in self._rails:
            return

        self._updating_docks = True
        try:
            for member in ordered_group:
                self._reduced_groups[member] = list(ordered_group)
                self._reduced_edge[member] = edge
                member.hide()
                self._add_rail_chip(member, edge)
            self._refresh_rail_visibility(edge)
        finally:
            self._updating_docks = False

    def unmark_dock_reduced_in_fullscreen(
        self, dock: QtWidgets.QDockWidget
    ) -> tuple[str, list[QtWidgets.QDockWidget]]:
        """Clear reduced state for ``dock`` (and its group) during fullscreen restore."""
        edge = self._reduced_edge.get(dock) or self._home_edges.get(dock, "left")
        group = list(self._reduced_groups.get(dock, [dock]))
        ordered_group = [d for d in self._dock_order if d in set(group)]
        if not ordered_group:
            ordered_group = [dock]

        touched_edges: set[str] = {edge}
        self._updating_docks = True
        try:
            for member in ordered_group:
                prev_edge = self._reduced_edge.pop(member, None)
                if prev_edge is not None:
                    touched_edges.add(prev_edge)
                self._reduced_groups.pop(member, None)
                self._remove_chip_only(member)
            for touched in touched_edges:
                self._refresh_rail_visibility(touched)
        finally:
            self._updating_docks = False
        return edge, ordered_group

    def _remove_chip_only(self, dock: QtWidgets.QDockWidget) -> None:
        """Detach and dispose of ``dock``'s rail button/action if present."""
        action = self._rail_actions.pop(dock, None)
        button = self._rail_buttons.pop(dock, None)
        if action is not None:
            self._bottom_rail.removeAction(action)
            action.deleteLater()
        if button is not None:
            for layout in self._side_rail_layouts.values():
                layout.removeWidget(button)
            button.setParent(None)
            button.deleteLater()

    def _refresh_rail_visibility(self, edge: str) -> None:
        """Show ``edge``'s rail only when at least one reduced dock sits on it."""
        rail = self._rails.get(edge)
        if rail is None:
            return
        if self._fullscreen_active:
            rail.hide()
            return
        has_chips = any(e == edge for e in self._reduced_edge.values())
        rail.setVisible(has_chips)

    def _on_dock_location_changed(
        self, dock: QtWidgets.QDockWidget, area: Qt.DockWidgetArea
    ) -> None:
        title_bar = self._title_bars.get(dock)
        if title_bar is not None:
            title_bar.set_edge(
                _dock_area_to_edge(area, self._home_edges.get(dock, "left"))
            )

    def _on_dock_visibility_changed(
        self, dock: QtWidgets.QDockWidget, visible: bool
    ) -> None:
        if self._updating_docks or self._fullscreen_active or not visible:
            return
        edge = self._reduced_edge.pop(dock, None)
        if edge is None:
            return
        group = self._reduced_groups.pop(dock, [])
        for sibling in group:
            if sibling is not dock and sibling in self._reduced_groups:
                self._reduced_groups[sibling] = [
                    d for d in self._reduced_groups[sibling] if d is not dock
                ]
        self._remove_chip_only(dock)
        self._refresh_rail_visibility(edge)

    def set_dock_floating_state(
        self, dock: QtWidgets.QDockWidget, floating: bool
    ) -> None:
        """Sync ``dock``'s custom title bar chrome with its floating window state."""
        title_bar = self._title_bars.get(dock)
        if title_bar is not None:
            title_bar.set_floating_mode(floating)

    def set_fullscreen_active(self, active: bool) -> None:
        """Hide rails while fullscreen overlay mode is active and lock floating re-dock."""
        self._fullscreen_active = bool(active)
        for edge in self._rails:
            self._refresh_rail_visibility(edge)
        for title_bar in self._title_bars.values():
            title_bar.set_fullscreen_active(self._fullscreen_active)

    def export_reduced_state(self) -> dict[str, list[list[str]]]:
        """Serialize currently reduced dock groups per edge by ``objectName``."""
        exported: dict[str, list[list[str]]] = {}
        seen: set[QtWidgets.QDockWidget] = set()
        for dock in self._dock_order:
            if dock in seen or dock not in self._reduced_edge:
                continue
            edge = self._reduced_edge[dock]
            group = [
                d
                for d in self._reduced_groups.get(dock, [dock])
                if d in self._reduced_edge and self._reduced_edge[d] == edge
            ]
            seen.update(group)
            names = [d.objectName() for d in group if d.objectName()]
            if names:
                exported.setdefault(edge, []).append(names)
        return exported

    def restore_reduced_state(
        self, reduced_state: dict[str, list[list[str]]]
    ) -> None:
        """Restore previously reduced docks onto their collapsed edge rails."""
        by_name = {
            dock.objectName(): dock for dock in self._dock_order if dock.objectName()
        }
        self._updating_docks = True
        try:
            # Clear any existing chips before re-applying saved state.
            for dock in list(self._reduced_edge.keys()):
                self._reduced_edge.pop(dock, None)
                self._reduced_groups.pop(dock, None)
                self._remove_chip_only(dock)

            for edge, groups in reduced_state.items():
                if edge not in self._rails:
                    continue
                for group_names in groups:
                    docks = [
                        by_name[name]
                        for name in group_names
                        if name in by_name and not by_name[name].isFloating()
                    ]
                    if not docks:
                        continue
                    for member in docks:
                        self._reduced_groups[member] = list(docks)
                        self._reduced_edge[member] = edge
                        member.hide()
                        self._add_rail_chip(member, edge)

            for edge in self._rails:
                self._refresh_rail_visibility(edge)
        finally:
            self._updating_docks = False

    def reconcile_after_restore_state(self) -> None:
        """Re-anchor outer rails if missing and clean stale chips after ``restoreState``."""
        self._updating_docks = True
        try:
            for edge, area in (
                ("left", Qt.DockWidgetArea.LeftDockWidgetArea),
                ("right", Qt.DockWidgetArea.RightDockWidgetArea),
            ):
                rail_dock = self._side_rail_docks[edge]
                if rail_dock.isFloating() or (
                    self._main_window.dockWidgetArea(rail_dock) != area
                ):
                    self._anchor_one_side_rail(edge, area)
            for dock in list(self._reduced_edge.keys()):
                if not dock.isHidden():
                    self._reduced_edge.pop(dock, None)
                    self._reduced_groups.pop(dock, None)
                    self._remove_chip_only(dock)
            for edge in self._rails:
                self._refresh_rail_visibility(edge)
        finally:
            self._updating_docks = False

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Refresh title-bar and rail-button vector icons whenever theme changes."""
        self._tokens = tokens
        for title_bar in self._title_bars.values():
            title_bar.apply_theme_tokens(tokens)
        for button in self._rail_buttons.values():
            button.apply_theme_tokens(tokens)
