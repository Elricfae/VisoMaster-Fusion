"""Reusable responsive Qt layout primitives preventing overlap on narrow panels."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt


class FlowLayout(QtWidgets.QLayout):
    """Wrapping horizontal layout that gracefully flows items onto multiple rows."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        margin: int = 0,
        h_spacing: int = 4,
        v_spacing: int = 4,
    ) -> None:
        super().__init__(parent)
        self._items: list[QtWidgets.QLayoutItem] = []
        self._h_space = max(0, int(h_spacing))
        self._v_space = max(0, int(v_spacing))
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item: QtWidgets.QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QtWidgets.QLayoutItem | None:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QtWidgets.QLayoutItem | None:
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(
            QtCore.QRect(0, 0, max(1, int(width)), 0), test_only=True
        )

    def setGeometry(self, rect: QtCore.QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QtCore.QSize:
        return self.minimumSize()

    def minimumSize(self) -> QtCore.QSize:
        size = QtCore.QSize(0, 0)
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QtCore.QSize(
            margins.left() + margins.right(), margins.top() + margins.bottom()
        )

    def _do_layout(self, rect: QtCore.QRect, *, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(
            margins.left(), margins.top(), -margins.right(), -margins.bottom()
        )
        max_right = effective.right()

        # Group visible items into wrapped rows first so each row vertically centers items.
        rows: list[list[tuple[QtWidgets.QLayoutItem, QtCore.QSize]]] = []
        current_row: list[tuple[QtWidgets.QLayoutItem, QtCore.QSize]] = []
        cursor_x = effective.x()

        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = item.sizeHint()
            next_x = cursor_x + hint.width()
            if current_row and next_x > max_right + 1:
                rows.append(current_row)
                current_row = [(item, hint)]
                cursor_x = effective.x() + hint.width() + self._h_space
            else:
                current_row.append((item, hint))
                cursor_x = next_x + self._h_space

        if current_row:
            rows.append(current_row)

        cursor_y = effective.y()
        for row_idx, row in enumerate(rows):
            row_height = max(hint.height() for _it, hint in row)
            if not test_only:
                x_pos = effective.x()
                for item, hint in row:
                    y_offset = (row_height - hint.height()) // 2
                    item.setGeometry(
                        QtCore.QRect(QtCore.QPoint(x_pos, cursor_y + y_offset), hint)
                    )
                    x_pos += hint.width() + self._h_space
            cursor_y += row_height
            if row_idx + 1 < len(rows):
                cursor_y += self._v_space

        return (cursor_y - rect.y()) + margins.bottom()


class ElidedLabel(QtWidgets.QLabel):
    """Single-line label that elides long text cleanly without inflating min width."""

    def __init__(
        self,
        text: str = "",
        elide_mode: Qt.TextElideMode = Qt.TextElideMode.ElideMiddle,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._full_text = text
        self._elide_mode = elide_mode
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        if text:
            self.setToolTip(text)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(40, super().sizeHint().height())

    def setText(self, text: str) -> None:
        self._full_text = text
        super().setText(text)
        self.setToolTip(text)
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        metrics = self.fontMetrics()
        available_w = max(0, self.contentsRect().width())
        elided = metrics.elidedText(self._full_text, self._elide_mode, available_w)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(
            self.contentsRect(),
            int(self.alignment() | Qt.AlignmentFlag.AlignVCenter),
            elided,
        )
        painter.end()


def fit_spinbox_to_text(
    spinbox: QtWidgets.QAbstractSpinBox,
    text: str,
    *,
    min_sample: str,
) -> None:
    """Size ``spinbox`` dynamically to fit ``text`` cleanly without spin-arrow chrome."""
    spinbox.ensurePolished()
    metrics = spinbox.fontMetrics()
    text_width = max(
        metrics.horizontalAdvance(text), metrics.horizontalAdvance(min_sample)
    )
    # Global QSS collapses spin buttons to 0px, so only border + text margins are needed.
    needed_width = max(40, text_width + 20)
    max_width = needed_width + 6
    if spinbox.minimumWidth() != needed_width or spinbox.maximumWidth() != max_width:
        spinbox.setMinimumWidth(needed_width)
        spinbox.setMaximumWidth(max_width)
        spinbox.updateGeometry()


def fit_line_edit_to_text(
    line_edit: QtWidgets.QLineEdit,
    text: str,
    *,
    min_sample: str,
) -> None:
    """Size ``line_edit`` dynamically to fit ``text`` in its polished font without clipping."""
    line_edit.ensurePolished()
    metrics = line_edit.fontMetrics()
    text_width = max(metrics.horizontalAdvance(text), metrics.horizontalAdvance(min_sample))
    c_margins = line_edit.contentsMargins()
    t_margins = line_edit.textMargins()
    h_margins = c_margins.left() + c_margins.right() + t_margins.left() + t_margins.right()
    # Include QSS border/padding, internal text margins, and caret breathing room.
    needed_width = max(72, text_width + h_margins + 28)
    if line_edit.minimumWidth() != needed_width or line_edit.maximumWidth() != needed_width + 12:
        line_edit.setMinimumWidth(needed_width)
        line_edit.setMaximumWidth(needed_width + 12)
        line_edit.updateGeometry()
