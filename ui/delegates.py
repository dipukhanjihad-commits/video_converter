"""Item delegates: combo editors and a real progress bar in the status column.

The first version only had a bare ``QComboBox`` editor (which stayed open, ignored
Esc and could be changed by a stray wheel scroll) and rendered progress as plain
text. Here the editors are proper dropdowns and the status column draws an actual
progress bar for running rows.
"""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPalette
from PySide6.QtWidgets import QComboBox, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from ui.table_model import PROGRESS_ROLE

# Unused import guard: keep the symbol referenced for linters that check usage.
_ = PROGRESS_ROLE

BAR_COLOR = QColor("#1e88e5")
TRACK_COLOR = QColor(0, 0, 0, 30)


class ComboDelegate(QStyledItemDelegate):
    """In-place editor that is a dropdown: pick to commit, Esc to cancel."""

    def __init__(self, options: list[str], parent=None):
        super().__init__(parent)
        self._options = list(options)

    def set_options(self, options: list[str]) -> None:
        self._options = list(options)

    def createEditor(self, parent, option, index):
        editor = QComboBox(parent)
        editor.addItems(self._options)
        editor.setFrame(False)
        # Wheel events must never silently change a value while scrolling.
        editor.setFocusPolicy(Qt.StrongFocus)
        editor.activated.connect(lambda: self._commit_and_close(editor))
        return editor

    def setEditorData(self, editor, index):
        value = index.data(Qt.EditRole) or index.data(Qt.DisplayRole)
        pos = editor.findText(str(value or ""))
        if pos >= 0:
            editor.setCurrentIndex(pos)

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText(), Qt.EditRole)

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(option.rect)

    def _commit_and_close(self, editor) -> None:
        self.commitData.emit(editor)
        self.closeEditor.emit(editor, QStyledItemDelegate.NoHint)


class ProgressDelegate(QStyledItemDelegate):
    """Status text plus a rounded progress bar while the row is encoding."""

    def __init__(self, status_column: int, parent=None):
        super().__init__(parent)
        self._status_column = status_column

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index):
        text = index.data(Qt.DisplayRole) or ""
        running = self._is_running(index.data(PROGRESS_ROLE))

        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        if running:
            opt.text = ""
        style = opt.widget.style() if opt.widget else None
        if style is not None:
            style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        if not running:
            return

        rect = option.rect.adjusted(3, 2, -3, -2)
        bar_h = 6
        bar = QRect(rect.left(), rect.top(), rect.width(), bar_h)
        value = max(0.0, min(100.0, float(index.data(PROGRESS_ROLE))))

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(TRACK_COLOR))
        painter.drawRoundedRect(bar, bar_h / 2, bar_h / 2)
        filled_w = int(round(bar.width() * value / 100.0))
        if filled_w > 0:
            painter.setBrush(QBrush(BAR_COLOR))
            painter.drawRoundedRect(
                QRect(bar.left(), bar.top(), filled_w, bar_h), bar_h / 2, bar_h / 2
            )
        painter.restore()

        text_rect = rect.adjusted(0, bar_h + 2, 0, 0)
        color = index.data(Qt.ForegroundRole)
        painter.save()
        painter.setPen(color if isinstance(color, QColor) else option.palette.color(QPalette.Text))
        elided = option.fontMetrics.elidedText(str(text), Qt.ElideRight, text_rect.width())
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, elided)
        painter.restore()

    @staticmethod
    def _is_running(pct) -> bool:
        try:
            value = float(pct)
        except (TypeError, ValueError):
            return False
        return 0.0 < value < 100.0


__all__ = ["ComboDelegate", "ProgressDelegate"]
