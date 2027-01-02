"""Fullscreen editor mode with generous edge-mouseover, resizable, pinnable overlays.

Reuses the exact same panel widget instances between normal ``QDockWidget``
containers and fullscreen ``OverlayDrawer``s so selections, state, and signal
connections never duplicate or fall out of sync, while supporting bidirectional
panel reduction/restoration and keeping independent floating panels untouched.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING, cast

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import ThemeTokens
from app.ui.shell.overlay_drawer import (
    OverlayCluster,
    OverlayDrawer,
    OverlayReducedStrip,
)

if TYPE_CHECKING:
    from app.storage.app_repo import AppRepository
    from app.ui.shell.dock_chrome import DockReduceController

_HIDE_DEBOUNCE_MS = 260
_POLL_INTERVAL_MS = 120
_HOVER_HYSTERESIS_PX = 8
_MIN_VIEWPORT_WIDTH_PX = 240
_OVERLAY_SIZES_PREF_KEY = "overlay_panel_sizes"
_OVERLAY_PINNED_PREF_KEY = "overlay_pinned_edges"

_EDGE_TITLES: dict[str, str] = {
    "left": "Media & Persons",
    "right": "Pipeline & Tools",
    "bottom": "Timeline",
    "top": "Viewport Tools",
}

_EDGE_SIZE_MIN_PX: dict[str, int] = {
    "left": 220,
    "right": 240,
    "bottom": 140,
}


def _dock_area_to_edge(area: Qt.DockWidgetArea, fallback: str) -> str:
    """Map a Qt dock area enum to ``'left'``, ``'right'``, or ``'bottom'``."""
    if area == Qt.DockWidgetArea.LeftDockWidgetArea:
        return "left"
    if area == Qt.DockWidgetArea.RightDockWidgetArea:
        return "right"
    if area == Qt.DockWidgetArea.BottomDockWidgetArea:
        return "bottom"
    return fallback


def _is_inside_floating_dock(widget: QtWidgets.QWidget | None) -> bool:
    """Return ``True`` if ``widget`` belongs to an independent floating ``QDockWidget``."""
    current = widget
    while current is not None:
        if isinstance(current, QtWidgets.QDockWidget) and current.isFloating():
            return True
        current = current.parentWidget()
    return False


def _format_edge_title(edge: str, docks: list[QtWidgets.QDockWidget]) -> str:
    """Build a concise drawer header title from the actually mounted dock titles."""
    titles = [dock.windowTitle() for dock in docks if dock.windowTitle()]
    if not titles:
        return _EDGE_TITLES.get(edge, edge.title())
    if len(titles) == 1:
        return titles[0]
    if len(titles) == 2:
        return f"{titles[0]} & {titles[1]}"
    return " · ".join(titles)


@dataclass
class _OverlayEdgeSlot:
    """Tracks the overlay drawer, hover reduced strip, and restore metadata for one edge."""

    edge: str
    drawer: OverlayDrawer
    reduced_strip: OverlayReducedStrip | None = None
    mounted_docks: list[QtWidgets.QDockWidget] = field(default_factory=list)
    mounted_clusters: list[list[QtWidgets.QDockWidget]] = field(default_factory=list)
    was_tabified_cluster: list[bool] = field(default_factory=list)


class FullscreenOverlayController(QtCore.QObject):
    """Toggles between standard docked editing and fullscreen mouseover overlays."""

    fullscreen_changed = QtCore.Signal(bool)

    def __init__(
        self,
        main_window: QtWidgets.QMainWindow,
        viewport_host: QtWidgets.QWidget,
        edge_docks: dict[str, list[QtWidgets.QDockWidget]],
        theme_tokens: ThemeTokens | None = None,
        app_repo: AppRepository | None = None,
    ) -> None:
        super().__init__(main_window)
        self._main_window = main_window
        self._viewport_host = viewport_host
        self._app_repo = app_repo
        self._tokens = theme_tokens or ThemeTokens()

        self._all_docks: list[QtWidgets.QDockWidget] = []
        self._home_edges: dict[QtWidgets.QDockWidget, str] = {}
        for edge_name, docks in edge_docks.items():
            for dock in docks:
                if dock not in self._home_edges:
                    self._all_docks.append(dock)
                    self._home_edges[dock] = edge_name

        self._top_toolbar: QtWidgets.QToolBar | None = None
        self._toolbar_was_visible = True
        self._top_trailing_widget: QtWidgets.QWidget | None = None
        self._restore_top_trailing_cb: Callable[[QtWidgets.QWidget], None] | None = None
        self._dock_reducer: DockReduceController | None = None

        self._is_active = False
        self._saved_window_was_maximized = False
        self._saved_host_tracking = False
        self._saved_inner_viewport_tracking = False
        self._app_filter_installed = False

        self._slots: dict[str, _OverlayEdgeSlot] = {}
        self._locked_floating_areas: dict[QtWidgets.QDockWidget, Qt.DockWidgetArea] = {}
        self._custom_sizes: dict[str, int] = self._load_saved_sizes()
        self._drag_base_sizes: dict[str, int] = {}
        self._last_inside_time: dict[str, float] = {}
        self._last_strip_inside_time: dict[str, float] = {}

        # Watch viewport resize events so drawers stay aligned to edges.
        self._viewport_host.installEventFilter(self)

        # Lightweight timer handles auto-hide debounce and multi-monitor cursor jumps.
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(_POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self._on_poll_tick)

        for edge_name in ("left", "right", "bottom", "top"):
            drawer = OverlayDrawer(
                edge=edge_name,
                title=_EDGE_TITLES.get(edge_name, edge_name.title()),
                theme_tokens=self._tokens,
                parent=self._viewport_host,
            )
            drawer.pin_toggled.connect(self._on_pin_toggled)
            drawer.resize_started.connect(self._on_resize_started)
            drawer.resize_delta.connect(self._on_resize_delta)
            drawer.resize_finished.connect(self._on_resize_finished)
            drawer.fit_reset_requested.connect(self._on_fit_reset_requested)
            drawer.cluster_reduce_requested.connect(self.reduce_docks_in_overlay)
            drawer.restore_dock_requested.connect(self.restore_dock_in_overlay)
            drawer.restore_all_reduced_requested.connect(
                self.restore_all_reduced_in_overlay
            )

            reduced_strip: OverlayReducedStrip | None = None
            if edge_name != "top":
                reduced_strip = OverlayReducedStrip(
                    edge=edge_name,
                    theme_tokens=self._tokens,
                    parent=self._viewport_host,
                )
                reduced_strip.restore_dock_requested.connect(
                    self.restore_dock_in_overlay
                )

            self._slots[edge_name] = _OverlayEdgeSlot(
                edge=edge_name,
                drawer=drawer,
                reduced_strip=reduced_strip,
            )

        for pinned_edge in self._load_saved_pinned_edges():
            slot = self._slots.get(pinned_edge)
            if slot is not None:
                slot.drawer.set_pinned(True)

    @property
    def is_active(self) -> bool:
        """Return ``True`` while fullscreen mouseover overlay mode is active."""
        return self._is_active

    def set_top_toolbar(self, toolbar: QtWidgets.QToolBar) -> None:
        """Register the main top toolbar so it is masked and mirrored in overlay mode."""
        self._top_toolbar = toolbar

    def set_top_trailing_widget(
        self,
        widget: QtWidgets.QWidget,
        restore_cb: Callable[[QtWidgets.QWidget], None],
    ) -> None:
        """Register a toolbar widget moved into the top overlay bar during fullscreen."""
        self._top_trailing_widget = widget
        self._restore_top_trailing_cb = restore_cb

    def set_dock_reducer(self, reducer: DockReduceController) -> None:
        """Register the normal-mode dock reducer so reduced docks and rails stay synced."""
        self._dock_reducer = reducer

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Update themed vector icons on every overlay drawer and reduced strip live."""
        self._tokens = tokens
        for slot in self._slots.values():
            slot.drawer.apply_theme_tokens(tokens)
            if slot.reduced_strip is not None:
                slot.reduced_strip.apply_theme_tokens(tokens)

    def refresh_layout(self) -> None:
        """Recompute overlay drawer geometries (e.g. after toggling Preview lane)."""
        if self._is_active:
            self._layout_overlays()

    def toggle(self) -> None:
        """Switch between docked mode and fullscreen overlay mode."""
        if self._is_active:
            self.exit_fullscreen()
        else:
            self.enter_fullscreen()

    def _load_saved_sizes(self) -> dict[str, int]:
        """Load persisted custom overlay sizes from ``app_prefs`` if available."""
        if self._app_repo is None:
            return {}
        raw = self._app_repo.get_pref(_OVERLAY_SIZES_PREF_KEY, {})
        if not isinstance(raw, dict):
            return {}
        sizes: dict[str, int] = {}
        for edge in ("left", "right", "bottom"):
            value = raw.get(edge)
            if isinstance(value, (int, float)) and int(value) >= _EDGE_SIZE_MIN_PX[edge]:
                sizes[edge] = int(value)
        return sizes

    def _persist_custom_sizes(self) -> None:
        """Persist current custom overlay drawer dimensions into ``app_prefs``."""
        if self._app_repo is not None:
            self._app_repo.set_pref(_OVERLAY_SIZES_PREF_KEY, dict(self._custom_sizes))

    def _load_saved_pinned_edges(self) -> list[str]:
        """Load persisted pinned overlay drawer edges from ``app_prefs``."""
        if self._app_repo is None:
            return []
        raw = self._app_repo.get_pref(_OVERLAY_PINNED_PREF_KEY, [])
        if not isinstance(raw, list):
            return []
        return [
            str(edge)
            for edge in raw
            if isinstance(edge, str) and edge in ("left", "right", "bottom", "top")
        ]

    def _persist_pinned_edges(self) -> None:
        """Persist which fullscreen overlay drawers are pinned into ``app_prefs``."""
        if self._app_repo is None:
            return
        pinned = [
            edge
            for edge in ("left", "right", "bottom", "top")
            if self._slots[edge].drawer.is_pinned
        ]
        self._app_repo.set_pref(_OVERLAY_PINNED_PREF_KEY, pinned)

    def _inner_viewport_widget(self) -> QtWidgets.QWidget | None:
        if isinstance(self._viewport_host, QtWidgets.QAbstractScrollArea):
            return self._viewport_host.viewport()
        return None

    def _resolve_dock_edge(self, dock: QtWidgets.QDockWidget) -> str:
        """Return ``dock``'s actual current docked edge (falling back to home edge)."""
        fallback = self._home_edges.get(dock, "left")
        return _dock_area_to_edge(self._main_window.dockWidgetArea(dock), fallback)

    def _reduced_by_edge(self) -> dict[str, list[QtWidgets.QDockWidget]]:
        if self._dock_reducer is None:
            return {"left": [], "right": [], "bottom": []}
        return self._dock_reducer.reduced_docks_by_edge()

    def _edge_has_reduced_content(self, edge_name: str) -> bool:
        if edge_name == "top":
            return False
        return bool(self._reduced_by_edge().get(edge_name))

    def _refresh_reduced_ui(self) -> None:
        """Sync drawer footers, slim hover strips, and the top Reduced menu."""
        by_edge = self._reduced_by_edge()
        for edge_name in ("left", "right", "bottom"):
            slot = self._slots[edge_name]
            reduced_docks = by_edge.get(edge_name, [])
            slot.drawer.set_reduced_docks(reduced_docks)
            if slot.reduced_strip is not None:
                slot.reduced_strip.set_reduced_docks(reduced_docks)
                if not reduced_docks or self._edge_has_content(edge_name):
                    slot.reduced_strip.hide()
        self._slots["top"].drawer.set_reduced_menu_docks(by_edge)

    def _seed_initial_side_widths(
        self, eligible_by_edge: dict[str, list[QtWidgets.QDockWidget]]
    ) -> None:
        """Initialize side drawer widths from visible docked widths on first use."""
        for edge in ("left", "right"):
            if edge in self._custom_sizes:
                continue
            dock_widths = [
                dock.width()
                for dock in eligible_by_edge.get(edge, [])
                if dock.width() >= 180
            ]
            if dock_widths:
                self._custom_sizes[edge] = max(240, min(520, max(dock_widths)))

    def _order_tabified_cluster(
        self, cluster: list[QtWidgets.QDockWidget]
    ) -> list[QtWidgets.QDockWidget]:
        """Order a tabified dock cluster to match its live ``QTabBar`` order if found."""
        dock_order_index = {dock: idx for idx, dock in enumerate(self._all_docks)}
        cluster_titles = {dock.windowTitle() for dock in cluster}
        for tab_bar in self._main_window.findChildren(QtWidgets.QTabBar):
            bar_titles = [tab_bar.tabText(i) for i in range(tab_bar.count())]
            if cluster_titles.issubset(set(bar_titles)):
                pos_by_title = {title: idx for idx, title in enumerate(bar_titles)}
                return sorted(
                    cluster,
                    key=lambda d: (
                        pos_by_title.get(d.windowTitle(), 999),
                        dock_order_index.get(d, 999),
                    ),
                )
        return sorted(cluster, key=lambda d: dock_order_index.get(d, 999))

    def _mount_cluster_specs(
        self,
        edge_name: str,
        cluster_specs: list[tuple[list[QtWidgets.QDockWidget], bool, int, int]],
    ) -> None:
        """Detach widgets for ``cluster_specs`` and mount them into ``edge_name``'s drawer."""
        slot = self._slots[edge_name]
        clusters: list[OverlayCluster] = []
        mounted_docks: list[QtWidgets.QDockWidget] = []
        mounted_clusters: list[list[QtWidgets.QDockWidget]] = []
        was_tabified_flags: list[bool] = []

        for dock_list, is_tabified, active_idx, initial_size in cluster_specs:
            entries: list[tuple[str, QtWidgets.QWidget]] = []
            cluster_docks: list[QtWidgets.QDockWidget] = []
            for member in dock_list:
                panel_widget = member.widget()
                if panel_widget is None:
                    continue
                member.setWidget(cast(QtWidgets.QWidget, None))
                member.hide()
                entries.append((member.windowTitle(), panel_widget))
                cluster_docks.append(member)
                mounted_docks.append(member)

            if entries:
                tab_flag = is_tabified and len(entries) > 1
                clusters.append(
                    OverlayCluster(
                        entries=entries,
                        tabified=tab_flag,
                        active_index=max(0, min(active_idx, len(entries) - 1)),
                        initial_size=max(80, initial_size),
                    )
                )
                mounted_clusters.append(cluster_docks)
                was_tabified_flags.append(tab_flag)

        slot.mounted_docks = mounted_docks
        slot.mounted_clusters = mounted_clusters
        slot.was_tabified_cluster = was_tabified_flags
        slot.drawer.set_title(_format_edge_title(edge_name, mounted_docks))
        slot.drawer.mount_clusters(clusters)

    def _unmount_edge_to_docks(
        self, edge_name: str
    ) -> list[tuple[list[QtWidgets.QDockWidget], bool, int, int]]:
        """Detach ``edge_name``'s drawer widgets back into their hidden ``QDockWidget``s."""
        slot = self._slots[edge_name]
        detached_widgets, active_indices = slot.drawer.unmount_widgets()
        for dock, panel_widget in zip(
            slot.mounted_docks, detached_widgets, strict=False
        ):
            dock.setWidget(panel_widget)
            panel_widget.show()
            dock.hide()

        preserved: list[tuple[list[QtWidgets.QDockWidget], bool, int, int]] = []
        for cluster_docks, was_tabified, active_idx in zip(
            slot.mounted_clusters,
            slot.was_tabified_cluster,
            active_indices,
            strict=False,
        ):
            preserved.append((list(cluster_docks), was_tabified, active_idx, 180))

        slot.mounted_docks.clear()
        slot.mounted_clusters.clear()
        slot.was_tabified_cluster.clear()
        return preserved

    def _build_initial_edge_specs(
        self, edge: str, edge_docks: list[QtWidgets.QDockWidget]
    ) -> list[tuple[list[QtWidgets.QDockWidget], bool, int, int]]:
        """Group eligible docked widgets on ``edge`` into ordered solo/tabified specs."""
        if not edge_docks:
            return []

        eligible_set = set(edge_docks)
        visited: set[QtWidgets.QDockWidget] = set()
        raw_groups: list[tuple[int, int, bool, int, list[QtWidgets.QDockWidget]]] = []

        for dock in edge_docks:
            if dock in visited:
                continue
            component: list[QtWidgets.QDockWidget] = []
            queue: deque[QtWidgets.QDockWidget] = deque([dock])
            visited.add(dock)
            while queue:
                current = queue.popleft()
                component.append(current)
                for sibling in self._main_window.tabifiedDockWidgets(current):
                    if sibling in eligible_set and sibling not in visited:
                        visited.add(sibling)
                        queue.append(sibling)

            is_tabified = len(component) > 1
            ordered = (
                self._order_tabified_cluster(component) if is_tabified else component
            )
            active_idx = 0
            if is_tabified:
                for idx, member in enumerate(ordered):
                    if not member.visibleRegion().isEmpty():
                        active_idx = idx
                        break

            sort_coord = (
                min(member.geometry().top() for member in ordered)
                if edge in ("left", "right")
                else min(member.geometry().left() for member in ordered)
            )
            initial_size = max(80, max(member.height() for member in ordered))
            raw_groups.append(
                (sort_coord, initial_size, is_tabified, active_idx, ordered)
            )

        raw_groups.sort(key=lambda item: item[0])
        return [
            (ordered, is_tabified, active_idx, initial_size)
            for _coord, initial_size, is_tabified, active_idx, ordered in raw_groups
        ]

    def reduce_docks_in_overlay(
        self, edge_name: str, cluster_index: int = -1
    ) -> None:
        """Reduce one cluster (or all clusters) on ``edge_name`` while in overlay mode."""
        if (
            not self._is_active
            or self._dock_reducer is None
            or edge_name not in ("left", "right", "bottom")
        ):
            return
        slot = self._slots[edge_name]
        if not slot.mounted_clusters:
            return

        preserved = self._unmount_edge_to_docks(edge_name)
        remaining: list[tuple[list[QtWidgets.QDockWidget], bool, int, int]] = []
        target_docks: list[QtWidgets.QDockWidget] = []

        if cluster_index < 0 or cluster_index >= len(preserved):
            for cluster_docks, _tab, _idx, _sz in preserved:
                target_docks.extend(cluster_docks)
        else:
            for idx, spec in enumerate(preserved):
                if idx == cluster_index:
                    target_docks.extend(spec[0])
                else:
                    remaining.append(spec)

        if target_docks:
            self._dock_reducer.mark_docks_reduced_in_fullscreen(target_docks, edge_name)

        self._mount_cluster_specs(edge_name, remaining)
        if not slot.mounted_docks:
            slot.drawer.hide()

        self._refresh_reduced_ui()
        self._layout_overlays()

    def restore_dock_in_overlay(self, dock: QtWidgets.QDockWidget) -> None:
        """Restore a reduced dock (or its reduced tabified group) directly into overlay."""
        if (
            not self._is_active
            or self._dock_reducer is None
            or not self._dock_reducer.is_dock_reduced(dock)
        ):
            return

        edge_name, restored_group = self._dock_reducer.unmark_dock_reduced_in_fullscreen(
            dock
        )
        if edge_name not in ("left", "right", "bottom"):
            return

        slot = self._slots[edge_name]
        existing_specs = self._unmount_edge_to_docks(edge_name)
        is_tabified = len(restored_group) > 1
        active_idx = restored_group.index(dock) if dock in restored_group else 0
        existing_specs.append((list(restored_group), is_tabified, active_idx, 180))

        self._mount_cluster_specs(edge_name, existing_specs)
        if slot.reduced_strip is not None:
            slot.reduced_strip.hide()
        self._refresh_reduced_ui()
        self._reveal_drawer(edge_name)

    def restore_all_reduced_in_overlay(self) -> None:
        """Restore every currently reduced panel while staying in overlay mode."""
        if not self._is_active or self._dock_reducer is None:
            return
        by_edge = self._reduced_by_edge()
        for edge in ("left", "right", "bottom"):
            for dock in list(by_edge.get(edge, [])):
                if self._dock_reducer.is_dock_reduced(dock):
                    self.restore_dock_in_overlay(dock)

    def enter_fullscreen(self) -> None:
        """Mount visible docked panels into overlays while leaving floating/reduced intact."""
        if self._is_active:
            return
        self._is_active = True
        self._saved_window_was_maximized = self._main_window.isMaximized()

        # Lock floating docks against accidental monitor-seam snapping without hiding them.
        self._locked_floating_areas.clear()
        visible_floating: list[QtWidgets.QDockWidget] = []
        for dock in self._all_docks:
            if dock.isFloating():
                self._locked_floating_areas[dock] = dock.allowedAreas()
                dock.setAllowedAreas(Qt.DockWidgetArea.NoDockWidgetArea)
                if dock.isVisible():
                    visible_floating.append(dock)

        # Collect ONLY visible, docked, non-reduced panels per their actual current edge.
        eligible_by_edge: dict[str, list[QtWidgets.QDockWidget]] = {
            "left": [],
            "right": [],
            "bottom": [],
        }
        for dock in self._all_docks:
            is_reduced = (
                self._dock_reducer is not None
                and self._dock_reducer.is_dock_reduced(dock)
            )
            if not dock.isVisible() or dock.isFloating() or is_reduced:
                continue
            edge = self._resolve_dock_edge(dock)
            if edge in eligible_by_edge:
                eligible_by_edge[edge].append(dock)

        self._seed_initial_side_widths(eligible_by_edge)

        if self._dock_reducer is not None:
            self._dock_reducer.set_fullscreen_active(True)

        for edge_name in ("left", "right", "bottom"):
            specs = self._build_initial_edge_specs(
                edge_name, eligible_by_edge[edge_name]
            )
            self._mount_cluster_specs(edge_name, specs)

        if self._top_toolbar is not None:
            self._toolbar_was_visible = self._top_toolbar.isVisible()
            self._slots["top"].drawer.sync_toolbar_actions(self._top_toolbar.actions())
            if self._top_trailing_widget is not None:
                self._slots["top"].drawer.mount_trailing_widget(
                    self._top_trailing_widget
                )
            self._top_toolbar.hide()

        self._main_window.menuBar().hide()
        self._main_window.statusBar().hide()

        self._saved_host_tracking = self._viewport_host.hasMouseTracking()
        self._viewport_host.setMouseTracking(True)
        inner_vp = self._inner_viewport_widget()
        if inner_vp is not None:
            self._saved_inner_viewport_tracking = inner_vp.hasMouseTracking()
            inner_vp.setMouseTracking(True)

        app_instance = QtWidgets.QApplication.instance()
        if app_instance is not None and not self._app_filter_installed:
            app_instance.installEventFilter(self)
            self._app_filter_installed = True

        self._main_window.showFullScreen()

        # Keep independent floating windows visible at their exact monitor positions.
        for floating_dock in visible_floating:
            if not floating_dock.isVisible():
                floating_dock.show()

        self._refresh_reduced_ui()

        now = time.monotonic()
        for edge_name, slot in self._slots.items():
            if slot.reduced_strip is not None:
                slot.reduced_strip.hide()
            if slot.drawer.is_pinned and self._edge_has_content(edge_name):
                slot.drawer.show()
                slot.drawer.raise_()
                self._last_inside_time[edge_name] = now
            else:
                slot.drawer.hide()

        self._layout_overlays()
        self._poll_timer.start()
        self.fullscreen_changed.emit(True)

    def exit_fullscreen(self) -> None:
        """Restore mounted panel widgets and top toolbar without altering floating/reduced."""
        if not self._is_active:
            return
        self._is_active = False
        self._poll_timer.stop()

        app_instance = QtWidgets.QApplication.instance()
        if app_instance is not None and self._app_filter_installed:
            app_instance.removeEventFilter(self)
            self._app_filter_installed = False

        self._viewport_host.setMouseTracking(self._saved_host_tracking)
        inner_vp = self._inner_viewport_widget()
        if inner_vp is not None:
            inner_vp.setMouseTracking(self._saved_inner_viewport_tracking)

        for edge_name in ("left", "right", "bottom"):
            slot = self._slots[edge_name]
            slot.drawer.hide()
            if slot.reduced_strip is not None:
                slot.reduced_strip.hide()
            detached_widgets, active_indices = slot.drawer.unmount_widgets()
            for dock, panel_widget in zip(
                slot.mounted_docks, detached_widgets, strict=False
            ):
                dock.setWidget(panel_widget)
                panel_widget.show()
                dock.show()
            for cluster_docks, was_tabified, active_idx in zip(
                slot.mounted_clusters,
                slot.was_tabified_cluster,
                active_indices,
                strict=False,
            ):
                if was_tabified and 0 <= active_idx < len(cluster_docks):
                    cluster_docks[active_idx].raise_()
            slot.mounted_docks.clear()
            slot.mounted_clusters.clear()
            slot.was_tabified_cluster.clear()

        for floating_dock, saved_areas in self._locked_floating_areas.items():
            floating_dock.setAllowedAreas(saved_areas)
        self._locked_floating_areas.clear()

        self._slots["top"].drawer.hide()
        detached_trailing = self._slots["top"].drawer.unmount_trailing_widget()
        if detached_trailing is not None and self._restore_top_trailing_cb is not None:
            self._restore_top_trailing_cb(detached_trailing)
        if self._top_toolbar is not None:
            self._top_toolbar.setVisible(self._toolbar_was_visible)

        self._main_window.menuBar().show()
        self._main_window.statusBar().show()

        if self._dock_reducer is not None:
            self._dock_reducer.set_fullscreen_active(False)

        if self._saved_window_was_maximized:
            self._main_window.showMaximized()
        else:
            self._main_window.showNormal()
        self.fullscreen_changed.emit(False)

    def _any_drawer_resizing(self) -> bool:
        return any(slot.drawer.is_resizing for slot in self._slots.values())

    def _edge_has_content(self, edge_name: str) -> bool:
        if edge_name == "top":
            return self._top_toolbar is not None
        return bool(self._slots[edge_name].mounted_docks)

    def _compute_trigger_zones(self, host_w: int, host_h: int) -> dict[str, int]:
        """Return generous, resolution-scaled hover trigger thicknesses per edge."""
        side_zone = max(48, min(80, int(host_w * 0.04)))
        top_zone = max(36, min(56, int(host_h * 0.045)))
        bottom_zone = max(44, min(72, int(host_h * 0.055)))
        return {
            "left": side_zone,
            "right": side_zone,
            "top": top_zone,
            "bottom": bottom_zone,
        }

    def _pinned_reservations(
        self, host_w: int, host_h: int
    ) -> tuple[int, int, int, int]:
        """Return ``(left_res, right_res, top_res, bottom_res)`` from active pinned drawers."""
        left_w, right_w, top_h, bottom_h = self._compute_drawer_dimensions(
            host_w, host_h
        )
        left_res = (
            left_w
            if (self._slots["left"].drawer.is_pinned and self._edge_has_content("left"))
            else 0
        )
        right_res = (
            right_w
            if (
                self._slots["right"].drawer.is_pinned
                and self._edge_has_content("right")
            )
            else 0
        )
        top_res = (
            top_h
            if (self._slots["top"].drawer.is_pinned and self._edge_has_content("top"))
            else 0
        )
        bottom_res = (
            bottom_h
            if (
                self._slots["bottom"].drawer.is_pinned
                and self._edge_has_content("bottom")
            )
            else 0
        )
        return left_res, right_res, top_res, bottom_res

    def trigger_edge_at_point(self, local_pos: QtCore.QPoint) -> str | None:
        """Evaluate ``local_pos`` in viewport coordinates and reveal drawer or reduced strip."""
        if not self._is_active:
            return None
        if QtWidgets.QApplication.activePopupWidget() is not None:
            return None
        if QtWidgets.QApplication.mouseButtons() != QtCore.Qt.MouseButton.NoButton:
            return None
        if self._any_drawer_resizing():
            return None

        host_rect = self._viewport_host.rect()
        host_w, host_h = host_rect.width(), host_rect.height()
        if host_w <= 0 or host_h <= 0 or not host_rect.contains(local_pos):
            return None

        now = time.monotonic()
        # Do not trigger another edge while pointer is inside an already visible drawer/strip.
        for edge_name, slot in self._slots.items():
            if slot.drawer.isVisible() and slot.drawer.geometry().contains(local_pos):
                self._last_inside_time[edge_name] = now
                return None
            if (
                slot.reduced_strip is not None
                and slot.reduced_strip.isVisible()
                and slot.reduced_strip.geometry().contains(local_pos)
            ):
                self._last_strip_inside_time[edge_name] = now
                return None

        zones = self._compute_trigger_zones(host_w, host_h)
        left_res, right_res, top_res, bottom_res = self._pinned_reservations(
            host_w, host_h
        )
        x, y = local_pos.x(), local_pos.y()

        def _is_edge_hidden_and_triggerable(edge: str) -> bool:
            slot = self._slots[edge]
            if slot.drawer.isVisible():
                return False
            if slot.reduced_strip is not None and slot.reduced_strip.isVisible():
                return False
            return self._edge_has_content(edge) or self._edge_has_reduced_content(edge)

        candidates: list[tuple[float, str]] = []
        if (
            _is_edge_hidden_and_triggerable("left")
            and 0 <= x <= zones["left"]
            and top_res <= y <= host_h - bottom_res
        ):
            candidates.append((x / float(zones["left"]), "left"))

        if (
            _is_edge_hidden_and_triggerable("right")
            and host_w - zones["right"] <= x <= host_w
            and top_res <= y <= host_h - bottom_res
        ):
            candidates.append(((host_w - x) / float(zones["right"]), "right"))

        if (
            _is_edge_hidden_and_triggerable("top")
            and 0 <= y <= zones["top"]
            and left_res <= x <= host_w - right_res
        ):
            candidates.append((y / float(zones["top"]), "top"))

        if (
            _is_edge_hidden_and_triggerable("bottom")
            and host_h - zones["bottom"] <= y <= host_h
            and left_res <= x <= host_w - right_res
        ):
            candidates.append(((host_h - y) / float(zones["bottom"]), "bottom"))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0])
        chosen_edge = candidates[0][1]
        if self._edge_has_content(chosen_edge):
            self._reveal_drawer(chosen_edge)
        else:
            self._reveal_reduced_strip(chosen_edge)
        return chosen_edge

    def _check_edge_hover(self) -> None:
        if not self._is_active:
            return
        global_pos = QtGui.QCursor.pos()
        # Do not trigger hidden drawers underneath an independent floating dock window.
        if _is_inside_floating_dock(QtWidgets.QApplication.widgetAt(global_pos)):
            return
        local_pos = self._viewport_host.mapFromGlobal(global_pos)
        self.trigger_edge_at_point(local_pos)

    def _reveal_drawer(self, edge_name: str) -> None:
        """Show one edge's overlay drawer while preserving any pinned drawers."""
        if (
            not self._is_active
            or edge_name not in self._slots
            or not self._edge_has_content(edge_name)
        ):
            return
        self._layout_overlays()
        now = time.monotonic()
        for name, slot in self._slots.items():
            if slot.reduced_strip is not None:
                slot.reduced_strip.hide()
            if name == edge_name:
                slot.drawer.show()
                slot.drawer.raise_()
                self._last_inside_time[name] = now
            elif not slot.drawer.is_pinned:
                slot.drawer.hide()

    def _reveal_reduced_strip(self, edge_name: str) -> None:
        """Show a slim hover strip for an edge that only has reduced panels."""
        if not self._is_active or edge_name not in self._slots:
            return
        target_slot = self._slots[edge_name]
        if target_slot.reduced_strip is None or not self._edge_has_reduced_content(
            edge_name
        ):
            return
        self._layout_overlays()
        now = time.monotonic()
        for name, slot in self._slots.items():
            if not slot.drawer.is_pinned:
                slot.drawer.hide()
            if slot.reduced_strip is not None:
                if name == edge_name:
                    slot.reduced_strip.show()
                    slot.reduced_strip.raise_()
                    self._last_strip_inside_time[name] = now
                else:
                    slot.reduced_strip.hide()

    def _should_keep_drawer_open(self, drawer: OverlayDrawer) -> bool:
        """Avoid hiding while pinned, resizing, hovered, dragging, or typing."""
        if drawer.is_pinned or drawer.is_resizing:
            return True
        if QtWidgets.QApplication.activePopupWidget() is not None:
            return True
        if QtWidgets.QApplication.mouseButtons() != QtCore.Qt.MouseButton.NoButton:
            return True

        global_cursor = QtGui.QCursor.pos()
        local_pos = self._viewport_host.mapFromGlobal(global_cursor)
        expanded_rect = drawer.geometry().adjusted(
            -_HOVER_HYSTERESIS_PX,
            -_HOVER_HYSTERESIS_PX,
            _HOVER_HYSTERESIS_PX,
            _HOVER_HYSTERESIS_PX,
        )
        if expanded_rect.contains(local_pos):
            return True

        focus_widget = QtWidgets.QApplication.focusWidget()
        if (
            focus_widget is not None
            and drawer.isAncestorOf(focus_widget)
            and isinstance(
                focus_widget,
                (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox),
            )
        ):
            return True

        return False

    def _should_keep_strip_open(self, strip: OverlayReducedStrip) -> bool:
        """Keep a reduced hover strip visible while cursor or popup is active on it."""
        if QtWidgets.QApplication.activePopupWidget() is not None:
            return True
        if QtWidgets.QApplication.mouseButtons() != QtCore.Qt.MouseButton.NoButton:
            return True
        local_pos = self._viewport_host.mapFromGlobal(QtGui.QCursor.pos())
        expanded = strip.geometry().adjusted(
            -_HOVER_HYSTERESIS_PX,
            -_HOVER_HYSTERESIS_PX,
            _HOVER_HYSTERESIS_PX,
            _HOVER_HYSTERESIS_PX,
        )
        return expanded.contains(local_pos)

    def _on_poll_tick(self) -> None:
        """Run periodic edge-hover check and debounced auto-hide for unpinned overlays."""
        if not self._is_active:
            return
        self._check_edge_hover()
        self._check_auto_hide()

    def _check_auto_hide(self) -> None:
        """Hide unpinned drawers and hover strips after leaving for ``_HIDE_DEBOUNCE_MS``."""
        if not self._is_active:
            return
        now = time.monotonic()
        for edge_name, slot in self._slots.items():
            if slot.drawer.isVisible() and not slot.drawer.is_pinned:
                if self._should_keep_drawer_open(slot.drawer):
                    self._last_inside_time[edge_name] = now
                else:
                    last_inside = self._last_inside_time.get(edge_name, 0.0)
                    if (now - last_inside) * 1000.0 >= _HIDE_DEBOUNCE_MS:
                        slot.drawer.hide()

            strip = slot.reduced_strip
            if strip is not None and strip.isVisible():
                if self._should_keep_strip_open(strip):
                    self._last_strip_inside_time[edge_name] = now
                else:
                    last_strip = self._last_strip_inside_time.get(edge_name, 0.0)
                    if (now - last_strip) * 1000.0 >= _HIDE_DEBOUNCE_MS:
                        strip.hide()

    def _on_pin_toggled(self, edge_name: str, pinned: bool) -> None:
        self._persist_pinned_edges()
        if not self._is_active:
            return
        self._last_inside_time[edge_name] = time.monotonic()
        if pinned and self._edge_has_content(edge_name):
            self._slots[edge_name].drawer.show()
            self._slots[edge_name].drawer.raise_()
        self._layout_overlays()

    def _on_resize_started(self, edge_name: str) -> None:
        slot = self._slots.get(edge_name)
        if slot is None:
            return
        self._drag_base_sizes[edge_name] = (
            slot.drawer.width()
            if edge_name in ("left", "right")
            else slot.drawer.height()
        )

    def _on_resize_delta(self, edge_name: str, delta_px: int) -> None:
        if not self._is_active:
            return
        base_size = self._drag_base_sizes.get(edge_name)
        if base_size is None:
            return
        host_rect = self._viewport_host.rect()
        host_w, host_h = max(1, host_rect.width()), max(1, host_rect.height())

        if edge_name in ("left", "right"):
            other_edge = "right" if edge_name == "left" else "left"
            other_drawer = self._slots[other_edge].drawer
            other_w = (
                other_drawer.width()
                if (
                    self._edge_has_content(other_edge)
                    and (other_drawer.is_pinned or other_drawer.isVisible())
                )
                else 0
            )
            max_w = min(
                int(host_w * 0.60),
                max(
                    _EDGE_SIZE_MIN_PX[edge_name],
                    host_w - other_w - _MIN_VIEWPORT_WIDTH_PX,
                ),
            )
            clamped = max(_EDGE_SIZE_MIN_PX[edge_name], min(max_w, base_size + delta_px))
        else:
            max_h = max(_EDGE_SIZE_MIN_PX["bottom"], int(host_h * 0.65))
            clamped = max(_EDGE_SIZE_MIN_PX["bottom"], min(max_h, base_size + delta_px))

        self._custom_sizes[edge_name] = clamped
        self._layout_overlays()

    def _on_resize_finished(self, _edge_name: str) -> None:
        self._persist_custom_sizes()

    def _on_fit_reset_requested(self, edge_name: str) -> None:
        if edge_name == "bottom" and "bottom" in self._custom_sizes:
            self._custom_sizes.pop("bottom", None)
            self._persist_custom_sizes()
            self._layout_overlays()

    def _compute_drawer_dimensions(
        self, host_w: int, host_h: int
    ) -> tuple[int, int, int, int]:
        """Compute clamped ``(left_w, right_w, top_h, bottom_h)`` for the current viewport."""
        top_drawer = self._slots["top"].drawer
        top_h = max(40, top_drawer.minimumHeight(), top_drawer.sizeHint().height())

        default_side_w = max(280, min(380, int(host_w * 0.24)))
        max_side_w = max(240, int(host_w * 0.60))
        left_w = max(
            _EDGE_SIZE_MIN_PX["left"],
            min(max_side_w, self._custom_sizes.get("left", default_side_w)),
        )
        right_w = max(
            _EDGE_SIZE_MIN_PX["right"],
            min(max_side_w, self._custom_sizes.get("right", default_side_w)),
        )

        # Keep a usable central viewport strip when both sides are visible/pinned.
        left_open = self._edge_has_content("left") and (
            self._slots["left"].drawer.is_pinned
            or self._slots["left"].drawer.isVisible()
        )
        right_open = self._edge_has_content("right") and (
            self._slots["right"].drawer.is_pinned
            or self._slots["right"].drawer.isVisible()
        )
        if left_open and right_open and left_w + right_w > host_w - _MIN_VIEWPORT_WIDTH_PX:
            available = max(
                _EDGE_SIZE_MIN_PX["left"] + _EDGE_SIZE_MIN_PX["right"],
                host_w - _MIN_VIEWPORT_WIDTH_PX,
            )
            scale = available / float(max(1, left_w + right_w))
            left_w = max(_EDGE_SIZE_MIN_PX["left"], int(left_w * scale))
            right_w = max(_EDGE_SIZE_MIN_PX["right"], available - left_w)

        max_bottom_h = max(240, int(host_h * 0.65))
        if "bottom" in self._custom_sizes:
            bottom_h = max(
                _EDGE_SIZE_MIN_PX["bottom"],
                min(max_bottom_h, self._custom_sizes["bottom"]),
            )
        else:
            bottom_slot = self._slots["bottom"]
            desired_h = bottom_slot.drawer.sizeHint().height()
            for hosted in bottom_slot.drawer.hosted_widgets:
                ideal_fn = getattr(hosted, "ideal_content_height", None)
                if callable(ideal_fn):
                    desired_h = int(ideal_fn(max(300, host_w - 16))) + 38
                    break
            target_h = desired_h if desired_h > 0 else int(host_h * 0.32)
            bottom_h = max(
                _EDGE_SIZE_MIN_PX["bottom"],
                min(max(260, int(host_h * 0.48)), target_h),
            )

        return left_w, right_w, top_h, bottom_h

    def _layout_overlays(self) -> None:
        """Position all overlay drawers and reduced hover strips without overlap."""
        host_rect = self._viewport_host.rect()
        host_w, host_h = host_rect.width(), host_rect.height()
        if host_w <= 0 or host_h <= 0:
            return

        left_w, right_w, top_h, bottom_h = self._compute_drawer_dimensions(
            host_w, host_h
        )
        left_slot = self._slots["left"]
        right_slot = self._slots["right"]
        top_slot = self._slots["top"]
        bottom_slot = self._slots["bottom"]

        left_res, right_res, top_res, bottom_res = self._pinned_reservations(
            host_w, host_h
        )

        side_h = max(120, host_h - top_res - bottom_res)
        left_slot.drawer.setGeometry(0, top_res, left_w, side_h)
        right_slot.drawer.setGeometry(host_w - right_w, top_res, right_w, side_h)

        if top_slot.drawer.is_pinned and self._edge_has_content("top"):
            top_slot.drawer.setGeometry(0, 0, host_w, top_h)
        else:
            unpinned_top_w = max(min(host_w, 340), host_w - left_res - right_res)
            top_x = min(left_res, max(0, host_w - unpinned_top_w))
            top_slot.drawer.setGeometry(top_x, 0, unpinned_top_w, top_h)

        if bottom_slot.drawer.is_pinned and self._edge_has_content("bottom"):
            bottom_slot.drawer.setGeometry(0, host_h - bottom_h, host_w, bottom_h)
        else:
            unpinned_bot_w = max(min(host_w, 420), host_w - left_res - right_res)
            bot_x = min(left_res, max(0, host_w - unpinned_bot_w))
            bottom_slot.drawer.setGeometry(
                bot_x, host_h - bottom_h, unpinned_bot_w, bottom_h
            )

        # Position slim hover strips for reduced-only edges.
        if left_slot.reduced_strip is not None:
            hint = left_slot.reduced_strip.sizeHint()
            sw = max(30, hint.width())
            sh = min(side_h, max(48, hint.height()))
            sy = top_res + max(0, (side_h - sh) // 2)
            left_slot.reduced_strip.setGeometry(0, sy, sw, sh)

        if right_slot.reduced_strip is not None:
            hint = right_slot.reduced_strip.sizeHint()
            sw = max(30, hint.width())
            sh = min(side_h, max(48, hint.height()))
            sy = top_res + max(0, (side_h - sh) // 2)
            right_slot.reduced_strip.setGeometry(host_w - sw, sy, sw, sh)

        if bottom_slot.reduced_strip is not None:
            hint = bottom_slot.reduced_strip.sizeHint()
            avail_w = max(120, host_w - left_res - right_res)
            sw = min(avail_w, max(90, hint.width()))
            sh = max(30, hint.height())
            sx = left_res + max(0, (avail_w - sw) // 2)
            bottom_slot.reduced_strip.setGeometry(sx, host_h - sh, sw, sh)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Keep overlay geometries synced on resize and trigger generous hover zones."""
        event_type = event.type()
        if (
            watched is self._viewport_host
            and event_type == QtCore.QEvent.Type.Resize
            and self._is_active
        ):
            self._layout_overlays()
        elif self._is_active and event_type == QtCore.QEvent.Type.MouseMove:
            self._check_edge_hover()
        return super().eventFilter(watched, event)
