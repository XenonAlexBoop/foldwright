"""Fold along: one step at a time over the whole screen, moved on with the space bar while both hands are on the paper."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from .views import Viewer
from .widgets import Bubble, button, label, readable


class Follow(QWidget):
    moved = Signal(int)         # the number of the step being shown, from 0
    closed = Signal()

    def __init__(self, plan, index, lines=True, fingers=False, parent=None):
        super().__init__(parent, Qt.Window)
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setWindowTitle("Foldwright: fold along")
        self.plan, self.index = plan, index
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 14, 18, 14)
        column.setSpacing(10)
        self.title = label("", "h1")
        column.addWidget(self.title)
        row = QHBoxLayout()
        row.setSpacing(18)
        self.view = Viewer()
        self.view.lines, self.view.fingers = lines, fingers
        row.addWidget(self.view, 1)
        self.text = label("")
        self.text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.text.setStyleSheet("font-size: 18px;")
        holder = QWidget(objectName="page")
        QVBoxLayout(holder).addWidget(self.text)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(holder)
        area.setFixedWidth(380)
        area.setFocusPolicy(Qt.NoFocus)
        row.addWidget(area)
        column.addLayout(row, 1)
        bottom = QHBoxLayout()
        bottom.setSpacing(16)
        bottom.setContentsMargins(0, 6, 6, 0)
        for text, slot, name, key in (("Play again", self.view.replay, None, "R"), ("Pause / play", self.view.toggle, None, "P"), (None, None, None, None),
                                      ("Back", lambda: self.go(self.index - 1), None, "←"), ("Next step", lambda: self.go(self.index + 1), "go", "Space"),
                                      ("Close", self.close, None, "Esc")):
            if text is None:
                bottom.addStretch()
                continue
            b = button(text, slot, name)
            b.setFocusPolicy(Qt.NoFocus)                # the space bar always means "next"
            bottom.addWidget(b)
            Bubble(b, key)
        column.addLayout(bottom)
        for key, slot in (("Space", lambda: self.go(self.index + 1)), ("Right", lambda: self.go(self.index + 1)),
                          ("PgDown", lambda: self.go(self.index + 1)), ("Left", lambda: self.go(self.index - 1)),
                          ("PgUp", lambda: self.go(self.index - 1)), ("R", self.view.replay), ("P", self.view.toggle),
                          ("Esc", self.close)):                  # page keys: what a presenter's clicker or a pedal sends
            QShortcut(QKeySequence(key), self, activated=slot)
        self.go(index)

    def go(self, index):
        if not 0 <= index < len(self.plan.steps):
            return
        self.index = index
        s = self.plan.steps[index]
        self.title.setText(f"Step {index + 1} of {len(self.plan.steps)}  ·  {s.title}")
        self.text.setText(readable(s.text))
        self.view.show_step(self.plan, s)
        self.moved.emit(index)

    def arrived(self):
        """More of the simulation is ready."""
        self.view.arrived(True)
        self.text.setText(readable(self.plan.steps[self.index].text))

    def closeEvent(self, e):
        self.view.timer.stop()
        self.closed.emit()
        super().closeEvent(e)
