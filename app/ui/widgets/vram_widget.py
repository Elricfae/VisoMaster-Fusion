"""Clickable GPU VRAM usage monitor, breakdown popup, and one-click VRAM cleaner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
import threading

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.models import ThemeTokens
from app.engine.backends.gpu_memory import query_gpu_memory_mb
from app.engine.contracts import LoadedModelStats
from app.media.frame_source import GpuDecoderStats
from app.ui.theme.icons import (
    make_clean_vram_icon,
    make_close_icon,
    make_refresh_icon,
)

_POLL_INTERVAL_MS = 1500
_HIGH_USAGE_RATIO = 0.85


@dataclass(frozen=True)
class VramBreakdownSnapshot:
    """Point-in-time GPU VRAM summary and per-component breakdown for the popup."""

    gpu_id: int
    gpu_name: str
    used_mb: int
    total_mb: int
    torch_allocated_mb: int = 0
    torch_reserved_mb: int = 0
    loaded_models: list[LoadedModelStats] = field(default_factory=list)
    gpu_decoders: list[GpuDecoderStats] = field(default_factory=list)
    alignment_cache_count: int = 0


def _format_mb_as_gb(mb: int) -> str:
    return f"{mb / 1024.0:.1f}"


def _format_mb_label(mb: int) -> str:
    if mb >= 1024:
        return f"{mb / 1024.0:.2f} GB"
    return f"{mb} MiB"


class _ClickableVramBar(QtWidgets.QProgressBar):
    """Compact progress bar that emits ``clicked`` to open the VRAM breakdown popup."""

    clicked = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_high = False
        self.setProperty("role", "vram_bar")
        self.setProperty("high", False)
        self.setRange(0, 1000)
        self.setValue(0)
        self.setTextVisible(True)
        self.setFixedSize(172, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to inspect loaded models & per-component VRAM breakdown")

    def set_high_usage(self, high: bool) -> None:
        """Toggle danger-colored fill only when the threshold state actually flips."""
        flag = bool(high)
        if flag == self._is_high:
            return
        self._is_high = flag
        self.setProperty("high", flag)
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)
        self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class VramBreakdownPopup(QtWidgets.QFrame):
    """Themed popup detailing every loaded AI model, NVDEC decoder, and PyTorch pool."""

    refresh_requested = QtCore.Signal()
    clear_all_requested = QtCore.Signal()
    unload_module_requested = QtCore.Signal(str)
    close_decoders_requested = QtCore.Signal()

    def __init__(
        self,
        theme_tokens: ThemeTokens,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint,
        )
        self._tokens = theme_tokens
        self._last_structure_key: tuple[object, ...] | None = None
        self._lbl_torch_alloc: QtWidgets.QLabel | None = None
        self._lbl_torch_cache: QtWidgets.QLabel | None = None
        self._lbl_align_caches: QtWidgets.QLabel | None = None
        self._lbl_other_vram: QtWidgets.QLabel | None = None
        self.setProperty("role", "vram_popup")
        self.setMinimumWidth(420)
        self.setMaximumHeight(560)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(8)
        self._root_layout = root

        # Header
        header_row = QtWidgets.QHBoxLayout()
        header_row.setSpacing(10)
        self._header_layout = header_row
        self._gpu_title_label = QtWidgets.QLabel("GPU VRAM Breakdown")
        font = self._gpu_title_label.font()
        font.setBold(True)
        self._gpu_title_label.setFont(font)
        header_row.addWidget(self._gpu_title_label, stretch=1)

        self._usage_summary_label = QtWidgets.QLabel("")
        self._usage_summary_label.setProperty("role", "mono")
        header_row.addWidget(self._usage_summary_label)

        self._close_btn = QtWidgets.QToolButton(self)
        self._close_btn.setProperty("role", "header_icon")
        self._close_btn.setFixedSize(22, 22)
        self._close_btn.setIconSize(QtCore.QSize(12, 12))
        self._close_btn.setToolTip("Close")
        self._close_btn.clicked.connect(self.hide)
        header_row.addWidget(self._close_btn)
        root.addLayout(header_row)

        divider_top = QtWidgets.QFrame(self)
        divider_top.setProperty("role", "inspector_divider")
        root.addWidget(divider_top)

        # Scrollable content (vertical scroll only; popup auto-sizes width to content)
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll = scroll
        self._body = QtWidgets.QWidget(scroll)
        self._body_layout = QtWidgets.QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 2, 0)
        self._body_layout.setSpacing(8)
        self._body_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(self._body)
        root.addWidget(scroll, stretch=1)

        divider_bot = QtWidgets.QFrame(self)
        divider_bot.setProperty("role", "inspector_divider")
        root.addWidget(divider_bot)

        # Footer buttons
        footer_row = QtWidgets.QHBoxLayout()
        footer_row.setSpacing(6)

        self._refresh_btn = QtWidgets.QPushButton("Refresh", self)
        self._refresh_btn.setIconSize(QtCore.QSize(13, 13))
        self._refresh_btn.clicked.connect(self.refresh_requested.emit)
        footer_row.addWidget(self._refresh_btn)

        footer_row.addStretch(1)

        self._clear_all_btn = QtWidgets.QPushButton("Clear All VRAM", self)
        self._clear_all_btn.setIconSize(QtCore.QSize(13, 13))
        self._clear_all_btn.clicked.connect(self.clear_all_requested.emit)
        footer_row.addWidget(self._clear_all_btn)
        root.addLayout(footer_row)

        self.apply_theme_tokens(theme_tokens)

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._close_btn.setIcon(make_close_icon(tokens))
        self._refresh_btn.setIcon(make_refresh_icon(tokens))
        self._clear_all_btn.setIcon(make_clean_vram_icon(tokens))

    def _clear_body(self) -> None:
        self._lbl_torch_alloc = None
        self._lbl_torch_cache = None
        self._lbl_align_caches = None
        self._lbl_other_vram = None
        while self._body_layout.count() > 0:
            item = self._body_layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _add_body_widget(self, widget: QtWidgets.QWidget) -> None:
        """Add ``widget`` to the scroll body and show it so live sizeHint stays exact."""
        self._body_layout.addWidget(widget)
        widget.show()

    def _add_section_header(
        self, title: str, trailing_widget: QtWidgets.QWidget | None = None
    ) -> None:
        container = QtWidgets.QWidget(self._body)
        row = QtWidgets.QHBoxLayout(container)
        row.setContentsMargins(0, 2, 0, 0)
        row.setSpacing(6)
        lbl = QtWidgets.QLabel(title, container)
        font = lbl.font()
        font.setBold(True)
        lbl.setFont(font)
        row.addWidget(lbl, stretch=1)
        if trailing_widget is not None:
            row.addWidget(trailing_widget)
        self._add_body_widget(container)

    @staticmethod
    def _structure_key(snap: VramBreakdownSnapshot) -> tuple[object, ...]:
        models_sig = tuple(
            (
                m.module_id,
                m.module_name,
                m.model_name,
                m.provider,
                m.precision,
                m.uses_cuda_graph,
                m.estimated_vram_mb,
                round(m.load_seconds, 2),
            )
            for m in snap.loaded_models
        )
        decoders_sig = tuple(
            (d.file_name, d.width, d.height, d.estimated_vram_mb)
            for d in snap.gpu_decoders
        )
        return (models_sig, decoders_sig)

    def _update_summary_values(
        self,
        snap: VramBreakdownSnapshot,
        models_vram_sum: int,
        decoders_vram_sum: int,
    ) -> None:
        torch_cache_mb = max(0, snap.torch_reserved_mb - snap.torch_allocated_mb)
        tracked_mb = models_vram_sum + decoders_vram_sum + snap.torch_reserved_mb
        other_mb = max(0, snap.used_mb - tracked_mb) if snap.total_mb > 0 else 0

        if self._lbl_torch_alloc is not None:
            self._lbl_torch_alloc.setText(_format_mb_label(snap.torch_allocated_mb))
        if self._lbl_torch_cache is not None:
            self._lbl_torch_cache.setText(_format_mb_label(torch_cache_mb))
        if self._lbl_align_caches is not None:
            self._lbl_align_caches.setText(f"{snap.alignment_cache_count} tensor(s)")
        if self._lbl_other_vram is not None:
            self._lbl_other_vram.setText(_format_mb_label(other_mb))

    def update_snapshot(
        self, snap: VramBreakdownSnapshot, *, force_rebuild: bool = False
    ) -> bool:
        """Populate every breakdown section from ``snap``.

        Returns ``True`` when layout geometry was rebuilt/resized.
        """
        self._gpu_title_label.setText(f"GPU {snap.gpu_id}: {snap.gpu_name}")
        if snap.total_mb > 0:
            pct = int(round((snap.used_mb / float(snap.total_mb)) * 100.0))
            self._usage_summary_label.setText(
                f"{snap.used_mb} / {snap.total_mb} MiB ({pct}%)"
            )
        else:
            self._usage_summary_label.setText("VRAM N/A")

        models_vram_sum = sum(max(0, int(s.estimated_vram_mb)) for s in snap.loaded_models)
        decoders_vram_sum = sum(max(0, int(d.estimated_vram_mb)) for d in snap.gpu_decoders)

        struct_key = self._structure_key(snap)
        if (
            not force_rebuild
            and self._last_structure_key == struct_key
            and self._lbl_torch_alloc is not None
        ):
            # In-place numeric refresh avoids tearing down hovered buttons or collapsing layout.
            self._update_summary_values(snap, models_vram_sum, decoders_vram_sum)
            return False

        self._last_structure_key = struct_key
        self._clear_body()

        # Section 1: Loaded AI Models
        self._add_section_header(f"Loaded AI Models ({len(snap.loaded_models)})")
        if not snap.loaded_models:
            empty_lbl = QtWidgets.QLabel(
                "No AI models currently loaded in memory.", self._body
            )
            empty_lbl.setProperty("role", "muted")
            self._add_body_widget(empty_lbl)
        else:
            for stat in snap.loaded_models:
                row_frame = QtWidgets.QFrame(self._body)
                row_frame.setProperty("role", "card")
                row_layout = QtWidgets.QHBoxLayout(row_frame)
                row_layout.setContentsMargins(8, 5, 6, 5)
                row_layout.setSpacing(6)

                info_col = QtWidgets.QVBoxLayout()
                info_col.setContentsMargins(0, 0, 0, 0)
                info_col.setSpacing(2)

                display_name = (
                    stat.module_name
                    if stat.model_name.lower() in stat.module_name.lower()
                    else f"{stat.module_name} ({stat.model_name})"
                )
                name_lbl = QtWidgets.QLabel(display_name, row_frame)
                info_col.addWidget(name_lbl)

                badges_row = QtWidgets.QHBoxLayout()
                badges_row.setContentsMargins(0, 0, 0, 0)
                badges_row.setSpacing(4)
                parts = [stat.provider]
                if stat.precision:
                    parts.append(stat.precision)
                if stat.uses_cuda_graph:
                    parts.append("CUDA Graph")
                badge = QtWidgets.QLabel(" · ".join(parts), row_frame)
                badge.setProperty("role", "vram_badge")
                badges_row.addWidget(badge)
                if stat.load_seconds > 0.0:
                    time_lbl = QtWidgets.QLabel(f"{stat.load_seconds:.2f}s", row_frame)
                    time_lbl.setProperty("role", "muted")
                    badges_row.addWidget(time_lbl)
                badges_row.addStretch(1)
                info_col.addLayout(badges_row)
                row_layout.addLayout(info_col, stretch=1)

                vram_text = (
                    f"~{_format_mb_label(stat.estimated_vram_mb)}"
                    if stat.estimated_vram_mb > 0
                    else "shared"
                )
                vram_lbl = QtWidgets.QLabel(vram_text, row_frame)
                vram_lbl.setProperty("role", "mono")
                row_layout.addWidget(vram_lbl)

                unload_btn = QtWidgets.QPushButton("Unload", row_frame)
                unload_btn.setFixedHeight(22)
                unload_btn.setToolTip(f"Unload {stat.module_name} from VRAM")
                unload_btn.clicked.connect(
                    partial(self.unload_module_requested.emit, stat.module_id)
                )
                row_layout.addWidget(unload_btn)
                self._add_body_widget(row_frame)

        # Section 2: NVDEC GPU Video Decoders
        close_dec_btn: QtWidgets.QPushButton | None = None
        if snap.gpu_decoders:
            close_dec_btn = QtWidgets.QPushButton("Close Decoders", self._body)
            close_dec_btn.setFixedHeight(22)
            close_dec_btn.clicked.connect(self.close_decoders_requested.emit)
        self._add_section_header(
            f"GPU Video Decoders ({len(snap.gpu_decoders)})", close_dec_btn
        )
        if not snap.gpu_decoders:
            none_dec = QtWidgets.QLabel("No active NVDEC hardware decoders.", self._body)
            none_dec.setProperty("role", "muted")
            self._add_body_widget(none_dec)
        else:
            for dec in snap.gpu_decoders:
                row_frame = QtWidgets.QFrame(self._body)
                row_frame.setProperty("role", "card")
                row_layout = QtWidgets.QHBoxLayout(row_frame)
                row_layout.setContentsMargins(8, 4, 8, 4)
                row_layout.setSpacing(6)
                lbl = QtWidgets.QLabel(
                    f"{dec.file_name} ({dec.width}x{dec.height})", row_frame
                )
                row_layout.addWidget(lbl, stretch=1)
                vram_txt = (
                    f"~{_format_mb_label(dec.estimated_vram_mb)}"
                    if dec.estimated_vram_mb > 0
                    else "active"
                )
                v_lbl = QtWidgets.QLabel(vram_txt, row_frame)
                v_lbl.setProperty("role", "mono")
                row_layout.addWidget(v_lbl)
                self._add_body_widget(row_frame)

        # Section 3: PyTorch & System Breakdown
        self._add_section_header("PyTorch & System Memory")
        summary_card = QtWidgets.QFrame(self._body)
        summary_card.setProperty("role", "card")
        form = QtWidgets.QFormLayout(summary_card)
        form.setContentsMargins(8, 6, 8, 6)
        form.setSpacing(4)

        self._lbl_torch_alloc = QtWidgets.QLabel("", summary_card)
        self._lbl_torch_cache = QtWidgets.QLabel("", summary_card)
        self._lbl_align_caches = QtWidgets.QLabel("", summary_card)
        self._lbl_other_vram = QtWidgets.QLabel("", summary_card)
        for label_text, val_lbl in (
            ("PyTorch Active Tensors:", self._lbl_torch_alloc),
            ("PyTorch Allocator Cache:", self._lbl_torch_cache),
            ("GPU Mask/Kernel Caches:", self._lbl_align_caches),
            ("Other Processes / Driver / ORT:", self._lbl_other_vram),
        ):
            val_lbl.setProperty("role", "mono")
            form.addRow(label_text, val_lbl)

        self._update_summary_values(snap, models_vram_sum, decoders_vram_sum)
        self._add_body_widget(summary_card)
        self._fit_to_content()
        return True

    def _fit_to_content(self) -> None:
        """Auto-size popup width and height to fit content with zero horizontal scroll."""
        self._body_layout.invalidate()
        self._body_layout.activate()
        self._body.updateGeometry()
        self._root_layout.invalidate()
        self._root_layout.activate()

        margins = self._root_layout.contentsMargins()
        body_margins = self._body_layout.contentsMargins()
        horiz_chrome = (
            margins.left()
            + margins.right()
            + body_margins.left()
            + body_margins.right()
            + self._scroll.frameWidth() * 2
            + 16
        )
        vert_chrome = margins.top() + margins.bottom() + 92

        header_w = (
            self._gpu_title_label.sizeHint().width()
            + self._usage_summary_label.sizeHint().width()
            + self._close_btn.width()
            + 28
        )
        body_hint = self._body_layout.sizeHint().expandedTo(self._body.sizeHint())
        needed_h = body_hint.height() + vert_chrome

        max_h = self.maximumHeight()
        max_w = 960
        screen = QtGui.QGuiApplication.primaryScreen()
        if self.parentWidget() is not None:
            anchor = self.parentWidget().mapToGlobal(QtCore.QPoint(0, 0))
            anchor_screen = QtGui.QGuiApplication.screenAt(anchor)
            if anchor_screen is not None:
                screen = anchor_screen
        if screen is not None:
            avail = screen.availableGeometry()
            max_w = min(max_w, max(420, avail.width() - 24))
            max_h = min(max_h, max(240, avail.height() - 48))

        needs_vscroll = needed_h > max_h
        vscroll_pad = 16 if needs_vscroll else 0
        needed_w = max(header_w, body_hint.width() + vscroll_pad) + horiz_chrome

        target_w = max(self.minimumWidth(), min(max_w, needed_w))
        target_h = max(200, min(max_h, needed_h))
        self.resize(target_w, target_h)


class VramMonitorWidget(QtWidgets.QWidget):
    """Upper-right toolbar widget combining a clickable VRAM bar + VRAM cleaner button."""

    clear_vram_requested = QtCore.Signal()
    unload_module_requested = QtCore.Signal(str)
    close_decoders_requested = QtCore.Signal()
    _vram_sample_ready = QtCore.Signal(int, int, int, bool)

    def __init__(
        self,
        gpu_id: int,
        theme_tokens: ThemeTokens,
        snapshot_provider: Callable[[], VramBreakdownSnapshot],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._gpu_id = int(gpu_id)
        self._tokens = theme_tokens
        self._snapshot_provider = snapshot_provider
        self._poll_in_flight = False
        self._stopped = False
        self._vram_sample_ready.connect(self._on_vram_sample_ready)

        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetFixedSize)

        self._bar = _ClickableVramBar(self)
        self._bar.clicked.connect(self._on_bar_clicked)
        layout.addWidget(self._bar)

        self._clear_btn = QtWidgets.QToolButton(self)
        self._clear_btn.setProperty("role", "vram_clear_btn")
        self._clear_btn.setFixedHeight(22)
        self._clear_btn.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self._clear_btn.setIconSize(QtCore.QSize(13, 13))
        self._clear_btn.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self._clear_btn.setText("Clear")
        self._clear_btn.setToolTip(
            "Unload all AI models, close NVDEC decoders, and clear GPU VRAM cache"
        )
        self._clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_btn.clicked.connect(self.clear_vram_requested.emit)
        layout.addWidget(self._clear_btn)

        self._popup = VramBreakdownPopup(theme_tokens, parent=self)
        self._popup.refresh_requested.connect(self.refresh_popup)
        self._popup.clear_all_requested.connect(self.clear_vram_requested.emit)
        self._popup.unload_module_requested.connect(self.unload_module_requested.emit)
        self._popup.close_decoders_requested.connect(self.close_decoders_requested.emit)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(_POLL_INTERVAL_MS)
        self._timer.timeout.connect(self._on_poll_tick)

        self.apply_theme_tokens(theme_tokens)
        self.refresh_vram()
        self._timer.start()

    def set_gpu_id(self, gpu_id: int) -> None:
        """Update the monitored GPU ordinal and refresh immediately."""
        self._gpu_id = int(gpu_id)
        self.refresh_vram()

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Sync cleaner button and popup icons with ``tokens``."""
        self._tokens = tokens
        self._clear_btn.setIcon(make_clean_vram_icon(tokens))
        self._popup.apply_theme_tokens(tokens)

    def stop_polling(self) -> None:
        """Stop the periodic VRAM timer cleanly during shutdown."""
        self._stopped = True
        self._timer.stop()
        if self._popup.isVisible():
            self._popup.hide()

    def _on_poll_tick(self) -> None:
        window = self.window()
        if not self.isVisible() or (window is not None and window.isMinimized()):
            return
        self.refresh_vram()

    def refresh_vram(self, *, update_popup: bool = True) -> None:
        """Query physical VRAM asynchronously off the UI thread so driver calls never stall Qt."""
        if self._stopped or self._poll_in_flight:
            return
        self._poll_in_flight = True
        target_gpu = self._gpu_id

        def _query_worker() -> None:
            used_mb, total_mb = query_gpu_memory_mb(target_gpu)
            try:
                self._vram_sample_ready.emit(
                    target_gpu, int(used_mb), int(total_mb), bool(update_popup)
                )
            except RuntimeError:
                pass

        threading.Thread(
            target=_query_worker, name="VisoMasterVramPoll", daemon=True
        ).start()

    def _on_vram_sample_ready(
        self, gpu_id: int, used_mb: int, total_mb: int, update_popup: bool
    ) -> None:
        """Apply an off-thread VRAM reading to the progress bar and open breakdown popup."""
        self._poll_in_flight = False
        if self._stopped or gpu_id != self._gpu_id:
            return
        if total_mb <= 0:
            self._bar.setValue(0)
            self._bar.set_high_usage(False)
            self._bar.setFormat("VRAM N/A")
        else:
            ratio = max(0.0, min(1.0, used_mb / float(total_mb)))
            self._bar.setValue(int(round(ratio * 1000.0)))
            self._bar.set_high_usage(ratio >= _HIGH_USAGE_RATIO)
            self._bar.setFormat(
                f"VRAM {_format_mb_as_gb(used_mb)} / {_format_mb_as_gb(total_mb)} GB"
            )
        if update_popup and self._popup.isVisible():
            if self._popup.update_snapshot(self._snapshot_provider()):
                self._position_popup()

    def refresh_popup(self) -> None:
        """Force-refresh both the bar and the open breakdown popup."""
        self.refresh_vram(update_popup=False)
        if self._popup.isVisible():
            self._popup.update_snapshot(self._snapshot_provider(), force_rebuild=True)
            self._position_popup()

    def _position_popup(self) -> None:
        """Anchor popup right-aligned under this widget and clamp inside the screen."""
        anchor_bottom_right = self.mapToGlobal(
            QtCore.QPoint(self.width(), self.height() + 4)
        )
        popup_w = self._popup.width()
        popup_h = self._popup.height()
        target_x = anchor_bottom_right.x() - popup_w
        target_y = anchor_bottom_right.y()

        screen = QtGui.QGuiApplication.screenAt(anchor_bottom_right)
        if screen is None:
            screen = QtGui.QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_x = max(avail.left() + 6, min(target_x, avail.right() - popup_w - 6))
            target_y = max(avail.top() + 6, min(target_y, avail.bottom() - popup_h - 6))

        self._popup.move(target_x, target_y)

    def _on_bar_clicked(self) -> None:
        if self._popup.isVisible():
            self._popup.hide()
            return

        snapshot = self._snapshot_provider()
        self._popup.update_snapshot(snapshot)
        self._position_popup()
        self._popup.show()
