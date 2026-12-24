"""Small building blocks of the window."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QLabel, QPushButton, QToolButton, QVBoxLayout, QWidget

from . import theme


def label(text, name=None, wrap=True):
    w = QLabel(text)
    w.setWordWrap(wrap)
    if name:
        w.setObjectName(name)
    return w


def button(text, slot=None, name=None, check=False, tip=None):
    b = QPushButton(text)
    b.setCursor(Qt.PointingHandCursor)
    b.setCheckable(check)
    if name:
        b.setObjectName(name)
    if slot:
        b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
    return b


def tool(text, icon, slot=None, check=False, tip=None, under=True):
    """A button with an icon.  It remembers the icon's name, to be redrawn when the look changes."""
    b = QToolButton()
    b.setText(text)
    b.setCursor(Qt.PointingHandCursor)
    b.setCheckable(check)
    b.setIconSize(QSize(22, 22))
    b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon if under else Qt.ToolButtonTextBesideIcon)
    b.setAccessibleName(text)
    b.icon_name = icon
    b.setIcon(theme.icon(icon))
    if slot:
        b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
    return b


def card(title=None, spacing=8):
    """A rounded panel and the layout to fill it with."""
    w = QWidget(objectName="card")
    w.setAttribute(Qt.WA_StyledBackground)
    col = QVBoxLayout(w)
    col.setContentsMargins(14, 12, 14, 14)
    col.setSpacing(spacing)
    if title:
        col.addWidget(label(title, "h2"))
    return w, col


def restyle(w, name):
    """Change which style a widget takes."""
    w.setObjectName(name)
    w.style().unpolish(w)
    w.style().polish(w)
