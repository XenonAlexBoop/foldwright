"""Colours, style sheet and icons, in a light and a dark look."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPainterPath, QPalette, QPixmap, QPen, QPolygonF

GOLD = "#F2B632"
NAVY = "#171C2E"

LIGHT = dict(
    bg="#F3F4F7", surface="#FFFFFF", raised="#FFFFFF", border="#E1E4EB", strong="#BCC3D1", text="#171C2E", muted="#667089",
    faint="#9AA2B5", select="#1E2740", on_select="#FFFFFF", hover="#F0F2F6", stage="#FFFFFF", line="#1E2740", grid="#E8EAF0",
    error="#A32416", chip="#E6E9F0", good="#1F7A4D", mid="#9A6200", hard="#A8331F", bar="#171C2E", scroll="#C3CAD8")
DARK = dict(
    bg="#11131A", surface="#1A1D28", raised="#222634", border="#2C3142", strong="#444B62", text="#E9EBF3", muted="#9AA2B8",
    faint="#646C83", select="#3A4568", on_select="#FFFFFF", hover="#272C3C", stage="#EDEDEA", line="#DDE1EE", grid="#262B3A",
    error="#FF8D7A", chip="#353B4F", good="#5FD39A", mid="#F2C25A", hard="#FF8D7A", bar="#0B0D12", scroll="#3A4158")

C = dict(LIGHT)                                 # the colours in use now; painting code reads from here
dark = False


def q(name, alpha=None):
    c = QColor(C.get(name, name))
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def system_is_dark():
    hints = QGuiApplication.styleHints()
    scheme = getattr(hints, "colorScheme", None)
    return scheme is not None and scheme() == Qt.ColorScheme.Dark


def use(mode):
    """mode: 'light', 'dark' or 'auto' (as the computer is set)."""
    global dark
    dark = mode == "dark" or mode == "auto" and system_is_dark()
    C.clear()
    C.update(DARK if dark else LIGHT)


def palette():
    pal = QPalette()
    for role, c in ((QPalette.Window, "bg"), (QPalette.Base, "surface"), (QPalette.Button, "surface"), (QPalette.Text, "text"),
                    (QPalette.WindowText, "text"), (QPalette.ButtonText, "text"), (QPalette.Highlight, "select"),
                    (QPalette.HighlightedText, "on_select"), (QPalette.PlaceholderText, "faint"), (QPalette.AlternateBase, "raised")):
        pal.setColor(role, q(c))
    return pal


def style():
    return """
* {{ color: {text}; font-size: 14px; }}
QMainWindow, QDialog, QMessageBox, QWidget#page {{ background: {bg}; }}
QWidget#card {{ background: {surface}; border: 1px solid {border}; border-radius: 12px; }}
QWidget#bar {{ background: {bar}; }}
QWidget#bar QLabel {{ color: white; font-size: 17px; font-weight: 700; background: transparent; }}
QWidget#bar QPushButton {{ background: transparent; color: #9CA6BF; border: none; border-radius: 8px; padding: 8px 14px; font-weight: 600; }}
QWidget#bar QPushButton:hover {{ color: white; background: #262D45; }}
QWidget#bar QPushButton:checked {{ color: {navy}; background: {gold}; }}
QWidget#bar QPushButton:disabled {{ color: #4E5772; background: transparent; }}
QWidget#bar QPushButton:focus {{ text-decoration: underline; }}
QWidget#bar QPushButton[offer="true"] {{ background: {gold}; color: {navy}; }}
QWidget#bar QPushButton#brand {{ color: white; font-size: 17px; font-weight: 800; padding: 6px 8px; }}
QLabel {{ background: transparent; }}
QLabel#h0 {{ font-size: 30px; font-weight: 800; }}
QLabel#h1 {{ font-size: 21px; font-weight: 700; }}
QLabel#h2 {{ font-size: 13px; font-weight: 700; color: {muted}; }}
QLabel#soft {{ color: {muted}; }}
QLabel#small {{ color: {muted}; font-size: 12px; }}
QLabel#error {{ color: {error}; }}
QPushButton {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; padding: 7px 13px; }}
QPushButton:hover {{ border-color: {strong}; background: {hover}; }}
QPushButton:focus {{ border: 2px solid {strong}; padding: 6px 12px; }}
QPushButton:checked {{ background: {select}; color: {on_select}; border-color: {select}; }}
QPushButton:disabled {{ color: {faint}; background: transparent; }}
QPushButton#go {{ background: {gold}; border: 1px solid {gold}; color: {navy}; font-weight: 700; padding: 11px 20px; }}
QPushButton#go:hover {{ background: #F7C95C; border-color: #F7C95C; }}
QPushButton#go:focus {{ border: 2px solid {text}; padding: 10px 19px; }}
QPushButton#go:disabled {{ background: {chip}; border-color: {chip}; color: {faint}; }}
QPushButton#flat {{ background: transparent; border: none; text-align: left; padding: 6px 2px; font-weight: 700; color: {muted}; }}
QPushButton#flat:hover {{ color: {text}; }}
QPushButton#flat:checked {{ color: {text}; background: transparent; }}
QPushButton#tool {{ padding: 6px 2px; border: 1px solid transparent; background: transparent; }}
QPushButton#tool:hover {{ background: {hover}; }}
QPushButton#tool:checked {{ background: {select}; }}
QToolButton {{ background: transparent; border: none; border-radius: 8px; padding: 6px 4px; font-size: 12px; }}
QToolButton[keyed="true"] {{ padding-top: 11px; }}
QToolButton:hover {{ background: {hover}; }}
QToolButton:checked {{ background: {select}; color: {on_select}; }}
QToolButton:disabled {{ color: {faint}; }}
QToolButton:focus {{ border: 2px solid {strong}; }}
QComboBox, QDoubleSpinBox, QLineEdit {{ background: {raised}; border: 1px solid {border}; border-radius: 8px; padding: 6px 10px; min-height: 20px; }}
QComboBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{ border-color: {strong}; }}
QComboBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border: 2px solid {strong}; padding: 5px 9px; }}
QComboBox QAbstractItemView {{ background: {raised}; border: 1px solid {border}; selection-background-color: {select}; selection-color: {on_select}; outline: 0; }}
QSlider {{ background: transparent; min-height: 22px; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {chip}; }}
QSlider::sub-page:horizontal {{ background: {gold}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -7px 0; border-radius: 9px; background: white; border: 2px solid {gold}; }}
QSlider::handle:horizontal:focus {{ background: {gold}; }}
QListWidget {{ background: {surface}; border: 1px solid {border}; border-radius: 12px; padding: 6px; outline: 0; }}
QListWidget::item {{ padding: 8px 8px; border-radius: 7px; }}
QListWidget::item:hover {{ background: {hover}; }}
QListWidget::item:selected {{ background: {select}; color: {on_select}; }}
QListWidget#gallery::item {{ padding: 6px 2px; border-radius: 10px; }}
QListWidget#gallery::item:selected {{ background: {hover}; color: {text}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {scroll}; border-radius: 3px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
QMenu {{ background: {raised}; border: 1px solid {border}; padding: 6px; }}
QMenu::item {{ padding: 7px 28px 7px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: {select}; color: {on_select}; }}
QMenu::item:disabled {{ color: {faint}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 5px 8px; }}
QProgressBar {{ border: none; background: {chip}; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {gold}; border-radius: 3px; }}
QToolTip {{ background: {navy}; color: white; border: none; padding: 6px 8px; }}
""".format(gold=GOLD, navy=NAVY, **C)


def icon(name, colour=None, size=22, on=None):
    """A line icon drawn on a 24 x 24 sheet.  on: its colour when the button is pressed in."""
    ico = QIcon()
    for c, state in ((colour or C["text"], QIcon.Off), (on or colour or C["on_select"], QIcon.On)):
        pm = QPixmap(size * 3, size * 3)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(size * 3 / 24, size * 3 / 24)
        _draw(p, name, QColor(c))
        p.end()
        pm.setDevicePixelRatio(3)
        ico.addPixmap(pm, QIcon.Normal, state)
    faded = QColor(C["faint"])
    pm = QPixmap(size * 3, size * 3)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size * 3 / 24, size * 3 / 24)
    _draw(p, name, faded)
    p.end()
    pm.setDevicePixelRatio(3)
    ico.addPixmap(pm, QIcon.Disabled, QIcon.Off)
    return ico


def _draw(p, name, c):
    p.setPen(QPen(c, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)

    def line(*pts):
        p.drawPolyline(QPolygonF([QPointF(*q) for q in pts]))

    def dot(x, y, r=2.0):
        p.drawEllipse(QPointF(x, y), r, r)

    if name in ("mountain", "valley"):
        p.setPen(QPen(c, 2.2, Qt.DashDotLine if name == "mountain" else Qt.DashLine, Qt.FlatCap))
        line((3, 12), (21, 12))
        p.setPen(QPen(c, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        line((8, 8), (12, 4), (16, 8)) if name == "mountain" else line((8, 16), (12, 20), (16, 16))
    elif name == "swap":
        line((4, 9), (19, 9))
        line((15, 5), (19, 9), (15, 13))
        line((20, 16), (5, 16))
        line((9, 12), (5, 16), (9, 20))
    elif name == "frame":
        line((7, 3), (7, 17), (21, 17))
        line((3, 7), (17, 7), (17, 21))
    elif name == "pattern":
        line((4, 4), (20, 4), (20, 20), (4, 20), (4, 4))
        line((4, 4), (20, 20))
        line((20, 4), (4, 20))
        line((12, 4), (12, 20))
    elif name == "pencil":
        line((4, 20), (5, 15.5), (16, 4.5), (19.5, 8), (8.5, 19), (4, 20))
        line((14, 6.5), (17.5, 10))
    elif name == "move":
        line((12, 3), (12, 21))
        line((3, 12), (21, 12))
        for a in ((9.5, 5.5), (12, 3), (14.5, 5.5)), ((9.5, 18.5), (12, 21), (14.5, 18.5)), ((5.5, 9.5), (3, 12), (5.5, 14.5)), ((18.5, 9.5), (21, 12), (18.5, 14.5)):
            line(*a)
    elif name == "eraser":
        line((3.5, 15), (13, 5.5), (20.5, 13), (13.5, 20), (8.5, 20), (3.5, 15))
        line((8, 10.5), (15.5, 18))
        line((13.5, 20), (21, 20))
    elif name == "label":
        line((3.5, 5), (12, 4), (21, 13), (13, 21), (4, 12), (3.5, 5))
        dot(8.3, 8.6, 1.4)
    elif name == "symmetry":
        p.setPen(QPen(c, 1.6, Qt.DashLine, Qt.RoundCap))
        line((12, 3), (12, 21))
        p.setPen(QPen(c, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        line((9, 6), (3, 17), (9, 17), (9, 6))
        line((15, 6), (21, 17), (15, 17), (15, 6))
    elif name in ("undo", "redo"):
        if name == "redo":
            p.translate(24, 0)
            p.scale(-1, 1)
        path = QPainterPath(QPointF(5, 10))
        path.lineTo(15, 10)
        path.cubicTo(21.5, 10, 21.5, 19, 15, 19)
        path.lineTo(10, 19)
        p.drawPath(path)
        line((9, 6), (5, 10), (9, 14))
    elif name == "trash":
        line((4, 7), (20, 7))
        line((9, 7), (9.5, 4), (14.5, 4), (15, 7))
        line((6, 7), (7, 20), (17, 20), (18, 7))
    elif name == "menu":
        for y in (6.5, 12, 17.5):
            line((4, y), (20, y))
    elif name in ("sun", "moon"):
        if name == "sun":
            dot(12, 12, 4)
            for k in range(8):
                a = k * math.tau / 8
                line((12 + 7 * math.cos(a), 12 + 7 * math.sin(a)), (12 + 9 * math.cos(a), 12 + 9 * math.sin(a)))
        else:
            path = QPainterPath(QPointF(19.5, 14.5))
            path.cubicTo(13, 17, 7, 11, 9.5, 4.5)
            path.cubicTo(1, 7.5, 3, 20, 12, 20)
            path.cubicTo(15.5, 20, 18.5, 17.8, 19.5, 14.5)
            p.drawPath(path)
    elif name == "open":
        line((3, 6), (9, 6), (11, 8.5), (21, 8.5), (21, 19), (3, 19), (3, 6))
    elif name == "stick":
        dot(12, 5.5, 2.5)
        line((12, 8), (12, 14))
        line((6, 11), (12, 9.5), (18, 11))
        line((7.5, 21), (12, 14), (16.5, 21))
    elif name == "shape":
        path = QPainterPath(QPointF(4, 14))
        path.cubicTo(3, 5, 11, 7, 13, 5)
        path.cubicTo(19, 1, 23, 12, 18, 14)
        path.cubicTo(15, 16, 20, 21, 13, 20)
        path.cubicTo(8, 19, 5, 21, 4, 14)
        p.drawPath(path)
    elif name == "expand":
        line((9, 6), (15, 12), (9, 18))
    elif name == "collapse":
        line((6, 9), (12, 15), (18, 9))
    elif name == "play":
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(*q) for q in ((8, 5), (19, 12), (8, 19))]))
    elif name == "replay":
        p.drawArc(QRectF(5, 5, 14, 14), 120 * 16, 300 * 16)
        line((5, 4.5), (6, 9.5), (11, 9))
