"""Ctrl+K command palette: fuzzy-filterable list of actions (navigate, switch pipeline, start/stop
live view, run test rollout, new Claude session, compact) so frequent actions don't require hunting
through the UI -- the one piece of the "engineering software" navigation model that's genuinely
faster as a keyboard-driven overlay than as more buttons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout, QWidget


@dataclass
class PaletteAction:
    label: str
    run: Callable[[], None]


class CommandPalette(QDialog):
    def __init__(self, actions: list[PaletteAction], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Command Palette")
        self.setModal(True)
        self.resize(520, 360)
        self._actions = actions

        layout = QVBoxLayout(self)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Type a command…")
        self.filter_edit.textChanged.connect(self._apply_filter)
        self.filter_edit.installEventFilter(self)
        layout.addWidget(self.filter_edit)

        self.list_widget = QListWidget()
        self.list_widget.itemActivated.connect(self._run_item)
        layout.addWidget(self.list_widget, stretch=1)

        self._apply_filter("")
        self.filter_edit.setFocus()

    def _apply_filter(self, text: str) -> None:
        self.list_widget.clear()
        needle = text.lower().strip()
        for action in self._actions:
            if needle in action.label.lower():
                item = QListWidgetItem(action.label)
                item.setData(Qt.ItemDataRole.UserRole, action)
                self.list_widget.addItem(item)
        if self.list_widget.count():
            self.list_widget.setCurrentRow(0)

    def _run_item(self, item: QListWidgetItem) -> None:
        action: PaletteAction = item.data(Qt.ItemDataRole.UserRole)
        self.accept()
        action.run()

    def eventFilter(self, obj, event):  # noqa: N802 -- Qt's naming convention
        # Lets the filter box keep keyboard focus while Up/Down/Enter still drive the results list.
        if obj is self.filter_edit and event.type() == event.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                self.list_widget.setFocus()
                self.list_widget.keyPressEvent(event)
                return True
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                item = self.list_widget.currentItem()
                if item is not None:
                    self._run_item(item)
                return True
        return super().eventFilter(obj, event)
