"""Small building blocks of the window."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QEvent, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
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


class Bubble(QWidget):
    """The little key name that sits on the top right corner of a button.

    It lives beside the button, not inside it, so it can stick out over the corner; it follows the button around."""
    wanted = True               # all of them can be switched off from the menu
    every = []
    FOLLOW = (QEvent.Move, QEvent.Resize, QEvent.Show, QEvent.Hide, QEvent.ShowToParent, QEvent.HideToParent,
              QEvent.ParentChange, QEvent.EnabledChange, QEvent.ZOrderChange)

    def __init__(self, target, key, on_bar=False):
        super().__init__(target.parentWidget())
        self.target, self.key, self.on_bar = target, key, on_bar
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        font = QFont(self.font())
        font.setPixelSize(10)
        font.setBold(True)
        self.text_font = font
        self.resize(max(15, QFontMetrics(font).horizontalAdvance(key) + 9), 15)
        target.installEventFilter(self)
        Bubble.every.append(self)
        self.destroyed.connect(lambda _=None, me=self: me in Bubble.every and Bubble.every.remove(me))
        self.place()

    def place(self):
        t = self.target
        home = t.parentWidget()
        if home is None:
            return self.hide()
        if home is not self.parentWidget():
            self.setParent(home)
        if t.isHidden() or not Bubble.wanted:
            return self.hide()
        self.move(min(t.x() + t.width() - self.width() + 5, max(0, home.width() - self.width())), max(0, t.y() - 6))
        self.show()
        self.raise_()

    @classmethod
    def show_all(cls, on):
        cls.wanted = on
        for b in cls.every:
            b.place()

    def eventFilter(self, _, e):
        if e.type() in self.FOLLOW:
            self.place()
            self.update()
        return False

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        fill, edge, ink = ((QColor("#2C3450"), QColor("#56618A"), QColor("#DDE2F2")) if self.on_bar else
                           (theme.q("raised"), theme.q("strong"), theme.q("muted")))
        if not self.target.isEnabled():
            p.setOpacity(.45)
        r = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        p.setPen(QPen(edge, 1))
        p.setBrush(fill)
        p.drawRoundedRect(r, 6, 6)
        p.setPen(ink)
        p.setFont(self.text_font)
        p.drawText(r, Qt.AlignCenter, self.key)


def readable(text):
    """Step text for the screen: paragraphs apart, and each numbered thing to do on a line of its own, set in."""
    out, rows = [], []

    def close():
        if rows:
            out.append("<table cellspacing='0' cellpadding='0' style='margin-top:10px; margin-bottom:4px'>" + "".join(rows) + "</table>")
            rows.clear()

    for block in text.split("\n\n"):
        loose = []
        for line in block.split("\n"):
            number, dot, rest = line.partition(".  ")
            if dot and number.isdigit():
                if loose:
                    out.append(f"<p style='margin:0 0 6px 0'>{'<br>'.join(loose)}</p>")
                    loose = []
                rows.append(f"<tr><td style='padding:0 9px 9px 0'><b>{number}</b></td><td style='padding:0 0 9px 0'>{escape(rest)}</td></tr>")
            else:
                close()
                loose.append(escape(line))
        close()
        if loose:
            out.append(f"<p style='margin:0 0 12px 0'>{'<br>'.join(loose)}</p>")
    return "".join(out)
