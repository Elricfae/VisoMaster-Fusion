"""Editable transport bar seek controls for frame numbers and ``HH:MM:SS:FF`` timecodes."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from app.core.timecode import format_timecode, parse_flexible_timecode
from app.ui.widgets.responsive_layout import fit_line_edit_to_text, fit_spinbox_to_text

_FONT_REFIT_EVENTS = (
    QtCore.QEvent.Type.FontChange,
    QtCore.QEvent.Type.StyleChange,
    QtCore.QEvent.Type.Polish,
)


class SeekFrameSpinBox(QtWidgets.QSpinBox):
    """Monospace frame-number box that jumps on Enter/blur or arrow stepping."""

    seek_requested = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._live_frame = 0
        self._max_frame = 0
        self._focus_start_value = 0
        self._syncing = False
        self._suppress_commit_on_blur = False
        self._last_tooltip_state: tuple[bool, int] | None = None

        self.setProperty("role", "mono")
        self.setSuffix(" f")
        self.setRange(0, 0)
        self.setKeyboardTracking(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if (seek_le := self.lineEdit()) is not None:
            seek_le.setTextMargins(3, 0, 3, 0)
        self.setEnabled(False)
        self.setToolTip("No clips on active timeline")
        self.editingFinished.connect(self._on_editing_finished)
        self.fit_to_range()

    def fit_to_range(self) -> None:
        """Resize width to fit the active timeline's maximum frame without playback jitter."""
        fit_spinbox_to_text(self, f"{self._max_frame} f", min_sample="00000 f")

    def sizeHint(self) -> QtCore.QSize:
        hint = super().sizeHint()
        return QtCore.QSize(max(hint.width(), self.minimumWidth()), hint.height())

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self.fit_to_range()

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event.type() in _FONT_REFIT_EVENTS:
            self.fit_to_range()

    def sync_state(
        self,
        frame: int,
        max_frame: int,
        *,
        enabled: bool,
        force: bool = False,
    ) -> None:
        """Synchronize live playhead and bounds without clobbering active typing."""
        safe_max = max(0, int(max_frame))
        clamped = max(0, min(safe_max, int(frame)))
        self._live_frame = clamped

        if force and self.hasFocus():
            self._suppress_commit_on_blur = True
            try:
                self.clearFocus()
            finally:
                self._suppress_commit_on_blur = False

        if safe_max != self._max_frame:
            self._max_frame = safe_max
            self._syncing = True
            self.blockSignals(True)
            try:
                self.setRange(0, safe_max)
            finally:
                self.blockSignals(False)
                self._syncing = False
            self.fit_to_range()

        is_enabled = bool(enabled)
        self.setEnabled(is_enabled)
        tooltip_state = (is_enabled, safe_max)
        if tooltip_state != self._last_tooltip_state:
            self._last_tooltip_state = tooltip_state
            self.setToolTip(
                f"Current frame (0–{safe_max}) — edit and press Enter to jump"
                if is_enabled
                else "No clips on active timeline"
            )

        if force or not self.hasFocus():
            self._set_value_silently(clamped)

    def _set_value_silently(self, value: int) -> None:
        self._syncing = True
        self.blockSignals(True)
        try:
            self.setValue(max(0, min(self._max_frame, int(value))))
        finally:
            self.blockSignals(False)
            self._syncing = False

    def stepBy(self, steps: int) -> None:
        super().stepBy(steps)
        if not self._syncing:
            val = self.value()
            self._live_frame = val
            self._focus_start_value = val
            self.seek_requested.emit(val)

    def focusInEvent(self, event: QtGui.QFocusEvent) -> None:
        self._focus_start_value = self.value()
        super().focusInEvent(event)
        QtCore.QTimer.singleShot(0, self.selectAll)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self._suppress_commit_on_blur = True
            try:
                self._set_value_silently(self._live_frame)
                self.clearFocus()
            finally:
                self._suppress_commit_on_blur = False
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.interpretText()
            self._commit_if_changed()
            self._suppress_commit_on_blur = True
            try:
                self.clearFocus()
            finally:
                self._suppress_commit_on_blur = False
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_editing_finished(self) -> None:
        if not self._suppress_commit_on_blur and not self._syncing:
            self._commit_if_changed()

    def _commit_if_changed(self) -> None:
        val = self.value()
        if val == self._focus_start_value:
            self._set_value_silently(self._live_frame)
            return
        self._live_frame = val
        self._focus_start_value = val
        self.seek_requested.emit(val)


class TimecodeSeekEdit(QtWidgets.QLineEdit):
    """Editable monospace ``HH:MM:SS:FF`` timecode box supporting flexible jump inputs."""

    seek_requested = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("00:00:00:00", parent)
        self._fps = 30.0
        self._max_frame = 0
        self._live_frame = 0
        self._live_text = "00:00:00:00"
        self._max_timecode_text = "00:00:00:00"
        self._focus_start_text = "00:00:00:00"
        self._last_fitted_text_len = len("00:00:00:00")
        self._suppress_commit_on_blur = False

        self.setProperty("role", "mono")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setEnabled(False)
        self.setToolTip(
            "Timecode HH:MM:SS:FF (also accepts MM:SS:FF, MM:SS, or seconds) — "
            "edit and press Enter to jump"
        )
        self.textChanged.connect(self._on_text_changed)
        self.editingFinished.connect(self._on_editing_finished)
        self.fit_to_font()

    def _on_text_changed(self, text: str) -> None:
        """Refit box width only when user typing exceeds the already-fitted character length."""
        if len(text) > self._last_fitted_text_len:
            self.fit_to_font()

    def fit_to_font(self) -> None:
        """Resize box cleanly to fit current and max timecode in the active monospace font."""
        candidates = ("00:00:00:00", self._max_timecode_text, self.text())
        widest = max(candidates, key=len)
        self._last_fitted_text_len = len(widest)
        fit_line_edit_to_text(self, widest, min_sample="00:00:00:00")

    def sizeHint(self) -> QtCore.QSize:
        hint = super().sizeHint()
        return QtCore.QSize(max(hint.width(), self.minimumWidth()), hint.height())

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self.fit_to_font()

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event.type() in _FONT_REFIT_EVENTS:
            self.fit_to_font()

    def sync_state(
        self,
        frame: int,
        fps: float,
        max_frame: int,
        *,
        enabled: bool,
        force: bool = False,
    ) -> None:
        """Synchronize formatted timecode and active lane rate without interrupting edits."""
        self._fps = max(1.0, float(fps))
        new_max = max(0, int(max_frame))
        max_tc = format_timecode(new_max, self._fps)
        max_changed = max_tc != self._max_timecode_text
        self._max_frame = new_max
        self._max_timecode_text = max_tc
        self._live_frame = max(0, min(self._max_frame, int(frame)))
        self._live_text = format_timecode(self._live_frame, self._fps)

        if force and self.hasFocus():
            self._suppress_commit_on_blur = True
            try:
                self.clearFocus()
            finally:
                self._suppress_commit_on_blur = False

        self.setEnabled(bool(enabled))
        if max_changed:
            self.fit_to_font()
        if force or not self.hasFocus():
            self.setText(self._live_text)

    def focusInEvent(self, event: QtGui.QFocusEvent) -> None:
        self._focus_start_text = self.text()
        super().focusInEvent(event)
        QtCore.QTimer.singleShot(0, self.selectAll)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self._suppress_commit_on_blur = True
            try:
                self.setText(self._live_text)
                self.clearFocus()
            finally:
                self._suppress_commit_on_blur = False
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._commit_edit()
            self._suppress_commit_on_blur = True
            try:
                self.clearFocus()
            finally:
                self._suppress_commit_on_blur = False
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_editing_finished(self) -> None:
        if not self._suppress_commit_on_blur:
            self._commit_edit()

    def _commit_edit(self) -> None:
        raw = self.text().strip()
        if raw == self._focus_start_text:
            self.setText(self._live_text)
            return
        try:
            parsed = parse_flexible_timecode(raw, self._fps)
        except ValueError:
            self.setText(self._live_text)
            return

        target = max(0, min(self._max_frame, parsed))
        self._live_frame = target
        self._live_text = format_timecode(target, self._fps)
        self._focus_start_text = self._live_text
        self.setText(self._live_text)
        self.seek_requested.emit(target)
