"""The desktop window: draw, choose, fold."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, QStandardPaths, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPainterPath, QPalette, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget,
                               QVBoxLayout, QWidget)

from . import draw, engine, grid, parts, roles, shapes, symmetry, update
from .draw import COLOUR, GROUND, INK, LINE, SOFT, WHITE, pen
from .figure import FIGURES, SHAPES, Figure
from .subjects import SUBJECTS
from .tutorial import GridPlan, OutlinePlan

STYLE = """
* { color: #1E2740; font-size: 14px; }
QMainWindow, QWidget#page { background: #EDF0F4; }
QWidget#bar { background: #1E2740; }
QWidget#bar QLabel { color: white; font-size: 17px; font-weight: 700; }
QWidget#bar QPushButton { background: transparent; color: #AAB4C8; border: none; padding: 8px 14px; font-weight: 600; }
QWidget#bar QPushButton:checked { color: white; border-bottom: 3px solid #EFBE4B; }
QWidget#bar QPushButton:disabled { color: #5D6884; }
QWidget#bar QPushButton[offer="true"] { background: #EFBE4B; color: #1E2740; border-radius: 6px; margin-bottom: 6px; }
QWidget#bar QPushButton:focus { text-decoration: underline; }
QLabel#h1 { font-size: 21px; font-weight: 700; }
QLabel#h2 { font-size: 15px; font-weight: 700; }
QLabel#soft { color: #586178; }
QLabel#error { color: #A32416; }
QPushButton { background: white; border: 1px solid #BFC7D4; border-radius: 6px; padding: 7px 13px; }
QPushButton:hover { border-color: #1E2740; }
QPushButton:focus { border: 2px solid #1E2740; padding: 6px 12px; }
QPushButton:checked { background: #1E2740; color: white; border-color: #1E2740; }
QPushButton:disabled { color: #98A1B2; background: #F4F6F8; }
QPushButton#go { background: #EFBE4B; border: 1px solid #C99825; font-weight: 700; padding: 11px 18px; }
QPushButton#go:hover { background: #F5CB66; }
QPushButton#go:disabled { background: #EADFC4; color: #8B8470; border-color: #D9CDAE; }
QComboBox QAbstractItemView { background: white; selection-background-color: #1E2740; selection-color: white; }
QListWidget { background: white; border: 1px solid #C9D0DB; border-radius: 8px; padding: 4px; outline: 0; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #BFC7D4; border-radius: 3px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background: none; height: 0; }
QListWidget::item { padding: 7px 8px; border-radius: 5px; }
QListWidget::item:selected { background: #1E2740; color: white; }
QScrollArea { border: none; background: transparent; }
QMenu { background: white; border: 1px solid #BFC7D4; padding: 4px; }
QMenu::item { padding: 7px 18px; }
QMenu::item:selected { background: #1E2740; color: white; }
QProgressBar { border: none; background: #D8DDE6; border-radius: 3px; max-height: 6px; }
QProgressBar::chunk { background: #1E2740; border-radius: 3px; }
QToolTip { background: #1E2740; color: white; border: none; padding: 5px; }
"""

PAPERS = {"Square, 15 cm": (15, 15), "Square, 20 cm": (20, 20), "Square, 30 cm": (30, 30), "Square, 50 cm": (50, 50),
          "A4 sheet": (21, 29.7), "Custom size": None}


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


# ------------------------------------------------------------------ drawing canvas

def _to_line(P, p):
    """(distance from p to a polyline, share of the way along it)."""
    P = np.asarray(P, float)
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    s = np.clip(((np.asarray(p) - P[:-1]) * d).sum(1) / np.maximum(L ** 2, 1e-9), 0, 1)
    off = np.linalg.norm(P[:-1] + d * s[:, None] - p, axis=1)
    k = int(off.argmin())
    return float(off[k]), float((L[:k].sum() + s[k] * L[k]) / max(L.sum(), 1e-9))


def _ribbon(P, width, factor=1.0):
    """Outline of a limb with the given thickness along it."""
    P = np.asarray(P, float)
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    S = S / max(S[-1], 1e-9)
    path = QPainterPath()
    path.setFillRule(Qt.WindingFill)
    at = np.unique(np.r_[S, np.linspace(0, 1, 25)])
    C = np.c_[np.interp(at, S, P[:, 0]), np.interp(at, S, P[:, 1])]
    w = np.interp(at, *zip(*width)) * factor / 2

    def add(Q):
        """All pieces turn the same way, or they would cancel out where they overlap."""
        x, y = np.asarray(Q, float).T
        if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() < 0:
            Q = Q[::-1]
        path.addPolygon(QPolygonF([QPointF(*q) for q in [*Q, Q[0]]]))
    ring = np.c_[np.cos(np.linspace(0, math.tau, 24, endpoint=False)), np.sin(np.linspace(0, math.tau, 24, endpoint=False))]
    for a, b, x, y in zip(C, C[1:], w, w[1:]):
        d = b - a
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        add([a + n * x, b + n * y, b - n * y, a - n * x])
    for c, x in zip(C, w):
        add(list(c + ring * x))
    return path


class Canvas(QWidget):
    changed = Signal()
    told = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.mode, self.tool = "stick", "draw"
        self.figure, self.outlines = Figure(), []
        self.stroke, self.drag, self.history = [], None, []
        self.skeleton, self.hover, self.symmetry = None, None, None
        self.marks, self.parts, self.waiting = {}, None, None
        self.lines, self.pull, self.skipped = {}, None, set()
        self.limbs, self.owner, self.fatten = [], {}, None

    # -- state
    def snapshot(self):
        self.history.append((self.mode, copy.deepcopy(self.figure), copy.deepcopy(self.outlines), copy.deepcopy(self.marks), dict(self.lines)))
        del self.history[:-60]

    def undo(self):
        if self.history:
            _, self.figure, self.outlines, self.marks, self.lines = self.history.pop()
            self.waiting = None
            self._done()

    def clear(self):
        if self.empty():
            return
        self.snapshot()
        if self.mode == "stick":
            self.figure = Figure()
        else:
            self.outlines, self.marks = [], {}
        self.lines.pop(self.mode, None)
        self.waiting = None
        self._done()

    def empty(self):
        return not (self.figure.nodes if self.mode == "stick" else self.outlines)

    def _done(self):
        self.changed.emit()
        self.update()

    def pos_of(self, e):
        c, k = self._view()
        return ((e.position().x() - c.x()) / k, (e.position().y() - c.y()) / k)

    def _view(self):
        return QPointF(self.width() / 2, self.height() / 2), min(self.width(), self.height()) / 520

    def _forget(self, k):
        """Remove outline k and keep the symmetry marks of the others."""
        del self.outlines[k]
        new = lambda q: q - (q > k)
        m = self.marks
        self.marks = {"body": None if m.get("body") in (k, None) else new(m["body"]),
                      "pairs": [[new(a), new(b)] for a, b in m.get("pairs", []) if k not in (a, b)],
                      "single": [new(q) for q in m.get("single", []) if q != k],
                      "double": [new(q) for q in m.get("double", []) if q != k]}

    # -- symmetry tool
    def limb_at(self, p):
        """What a click means: an outline's index in Shape mode, a tip in Stick figure mode."""
        if self.mode == "shape":
            hits = [k for k, o in enumerate(self.outlines) if QPolygonF([QPointF(*q) for q in o]).containsPoint(QPointF(*p), Qt.OddEvenFill)]
            return min(hits, key=lambda k: shapes.area(np.array(self.outlines[k]))) if hits else None
        tips = self.figure.tips()
        if not tips or not (self.figure.bone_at(p, 20) or self.figure.node_at(p, 20)):
            return None
        return min(tips, key=lambda n: math.dist(self.figure.nodes[n][:2], p))

    def _free(self, k):
        """Drop earlier symmetry marks of limb k."""
        if self.mode == "stick":
            self.figure.twins = [t for t in self.figure.twins if k not in t]
            self.figure.alone.discard(k)
            return
        m = self.marks
        m["pairs"] = [t for t in m.get("pairs", []) if k not in t]
        for key in ("single", "double"):
            m[key] = [q for q in m.get(key, []) if q != k]
        if m.get("body") == k:
            m["body"] = None

    def mark(self, k, what, other=None):
        self.snapshot()
        self._free(k)
        if what == "pair":
            self._free(other)
            (self.figure.twins if self.mode == "stick" else self.marks["pairs"]).append([k, other])
        elif what == "axis":
            self.figure.alone.add(k) if self.mode == "stick" else self.marks["single"].append(k)
        elif what == "double":
            self.marks["double"].append(k)
        elif what == "body":
            self.marks["body"] = k
        self.waiting = None
        self._done()

    def _symmetry_click(self, p, at):
        k = self.limb_at(p)
        if self.waiting is not None:
            a, self.waiting = self.waiting, None
            if k is not None and k != a:
                self.mark(a, "pair", k)
            self.told.emit("")
            self.update()
            return
        if k is None:
            return
        menu = QMenu(self)

        menu.addAction("Pair it with another limb…", lambda: self._wait(k))
        if self.mode == "shape":
            menu.addAction("Make a mirrored copy as its twin", lambda: self.mark(k, "double"))
        menu.addAction("Keep it on the axis, without a twin", lambda: self.mark(k, "axis"))
        if self.mode == "shape":
            menu.addAction("This is the body", lambda: self.mark(k, "body"))
        menu.addSeparator()
        menu.addAction("Let the app decide", lambda: self.mark(k, "auto"))
        menu.popup(at)

    # -- labels
    def at(self, p):
        """The limb under a point: inside its thickness, or close to its line."""
        best = None
        for q, limb in enumerate(self.limbs):
            d, share = _to_line(limb["line"], p)
            half = np.interp(share, *zip(*limb["width"])) * limb["factor"] / 2
            score = d / max(half, 14)
            if score < 1.15 and (best is None or score < best[0]):
                best = (score, q)
        return best[1] if best else None

    def _bones(self, q):
        """The drawn bones of limb q and of its twin."""
        return [e for e, k in self.owner.items() if k in (q, self.limbs[q]["twin"])]

    def set_role(self, q, role):
        self.snapshot()
        for e in self._bones(q):
            self.figure.tags.pop(e, None)
            if role:
                self.figure.tags[e] = [role, 1.0]
        self._done()

    def set_size(self, q, factor):
        self.snapshot()
        factor = min(4.0, max(.25, factor))
        for e in self._bones(q):
            role = self.figure.tags.get(e, [None, 1.0])[0]
            self.figure.tags.pop(e, None)
            if role or abs(factor - 1) > .03:
                self.figure.tags[e] = [role, 1.0 if abs(factor - 1) <= .03 else round(factor, 3)]
        self._done()

    def _fatten(self, p):
        """The edge of the limb follows the pointer."""
        f = self.fatten
        if not f["moved"] and math.dist(p, f["start"]) < 7:
            return
        f["moved"] = True
        limb = self.limbs[f["k"]]
        d, share = _to_line(limb["line"], p)
        base = float(np.interp(share, *zip(*limb["width"])))
        for q in {f["k"], limb["twin"]}:
            self.limbs[q]["factor"] = min(4.0, max(.25, 2 * d / max(base, 1e-6)))

    def _label_menu(self, q, p, at):
        if q is None or self.waiting is not None:
            self._symmetry_click(p, at)
            return
        limb, menu = self.limbs[q], QMenu(self)
        title = menu.addAction("This part is…")
        title.setEnabled(False)
        group = 0
        for role, (text, g) in roles.ROLES.items():
            if g != group:
                menu.addSeparator()
                group = g
            here = limb["role"] == role
            act = menu.addAction(text + ("   (my guess)" if here and not limb["sure"] else ""), lambda role=role: self.set_role(q, role))
            act.setCheckable(True)
            act.setChecked(here)
        menu.addSeparator()
        size = menu.addMenu("Thickness")
        for text, k in (("Much thicker", 1.7), ("Thicker", 1.3), ("Thinner", 1 / 1.3), ("Much thinner", 1 / 1.7)):
            size.addAction(text, lambda k=k: self.set_size(q, limb["factor"] * k))
        size.addAction("Usual for this part", lambda: self.set_size(q, 1.0))
        more = menu.addMenu("Twin")
        tip = limb["tip"]
        if tip is not None:
            more.addAction("Pair it with another limb…", lambda: self._wait(tip))
            more.addAction("Keep it on the axis, without a twin", lambda: self.mark(tip, "axis"))
            more.addAction("Let the app decide", lambda: self.mark(tip, "auto"))
            menu.addAction("Name and colour…", lambda: self._ask(tip))
        else:
            more.setEnabled(False)
        menu.addAction("Let the app decide what it is", lambda: self.set_role(q, None))
        menu.popup(at)

    def _wait(self, k):
        self.waiting = k
        self.told.emit("Now click its twin. Click an empty spot to cancel.")
        self.update()

    # -- mouse
    def mousePressEvent(self, e):
        p = self.pos_of(e)
        if e.button() == Qt.RightButton:                # works with every tool
            if self.mode == "stick":
                self._label_menu(self.at(p), p, e.globalPosition().toPoint())
            else:
                self._symmetry_click(p, e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        if self.waiting is not None:
            self._symmetry_click(p, e.globalPosition().toPoint())
            return
        if self.tool == "label":
            k = self.at(p)
            if k is not None:
                self.fatten = dict(k=k, start=p, was=self.limbs[k]["factor"], moved=False)
            return
        if self.tool == "symmetry":
            self.pull = [p, p]                          # a drag draws the axis, a click picks a limb
            return
        if self.tool == "draw":
            self.stroke = [p]
        elif self.tool == "move" and self.mode == "stick":
            n = self.figure.node_at(p, 16)
            if n is not None:
                self.snapshot()
                self.drag = n
        elif self.tool == "erase":
            if self.mode == "stick":
                self.snapshot()
                if self.figure.erase_at(p):
                    self._done()
                else:
                    self.history.pop()
            else:
                for k in reversed(range(len(self.outlines))):
                    if QPolygonF([QPointF(*q) for q in self.outlines[k]]).containsPoint(QPointF(*p), Qt.OddEvenFill):
                        self.snapshot()
                        self._forget(k)
                        self._done()
                        break

    def mouseMoveEvent(self, e):
        p = self.pos_of(e)
        self.hover = p
        if self.stroke:
            if math.dist(p, self.stroke[-1]) > 2.5:
                self.stroke.append(p)
        elif self.fatten:
            self._fatten(p)
        elif self.pull:
            self.pull[1] = p
        elif self.drag is not None:
            self.figure.nodes[self.drag][:2] = [float(p[0]), float(p[1])]
        self.update()

    def leaveEvent(self, _):
        self.hover = None
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        if self.fatten:
            f, self.fatten = self.fatten, None
            if f["moved"]:
                self.set_size(f["k"], self.limbs[f["k"]]["factor"])
            else:
                self._label_menu(f["k"], f["start"], e.globalPosition().toPoint())
        if self.pull:
            (a, b), self.pull = self.pull, None
            if math.dist(a, b) < 25:
                self._symmetry_click(a, e.globalPosition().toPoint())
            elif not self.empty():
                self.snapshot()
                self.lines[self.mode] = [list(a), list(b)]
                self.waiting = None
                self._done()
        if self.drag is not None:
            self.drag = None
            self._done()
        s, self.stroke = self.stroke, []
        if len(s) > 2:
            self.snapshot()
            if self.mode == "stick":
                ok = self.figure.add_stroke(s)
            else:
                out = shapes.simplify(s + [s[0]], 1.5)[:-1] if len(s) > 6 else []
                ok = len(out) >= 3 and shapes.area(np.array(out)) > 400
                if ok:
                    self.outlines.append([tuple(map(float, q)) for q in out])
            if ok:
                self._done()
            else:
                self.history.pop()
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.stroke = []
        if self.mode != "stick":
            return
        self._ask(self.figure.node_at(self.pos_of(e), 20))

    def _ask(self, n):
        """Name and colour of a tip."""
        if n is None or n not in self.figure.tips():
            return
        box = QDialog(self)
        box.setWindowTitle("This limb")
        col = QVBoxLayout(box)
        col.addWidget(label("Name (for example: head, left arm)"))
        name = QLineEdit(self.figure.names.get(n, ""))
        name.setMaxLength(24)
        col.addWidget(name)
        flip = QCheckBox("Show the back colour of the paper on this tip")
        flip.setChecked(n in self.figure.flip)
        col.addWidget(flip)
        ok = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok.accepted.connect(box.accept)
        ok.rejected.connect(box.reject)
        col.addWidget(ok)
        if box.exec():
            self.snapshot()
            self.figure.names[n] = name.text().strip()
            (self.figure.flip.add if flip.isChecked() else self.figure.flip.discard)(n)
            self._done()

    # -- paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(pen(LINE, 1))
        p.setBrush(WHITE)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 10, 10)
        c, k = self._view()
        p.translate(c)
        p.scale(k, k)
        if self.empty() and not self.stroke:
            p.setPen(SOFT)
            draw.font(p, 17)
            text = ("Draw a stick figure here.\nEach stroke is a limb. Draw a circle for a head."
                    if self.mode == "stick" else "Draw the outline of any shape here,\nin one stroke that ends where it began.")
            p.drawText(QRectF(-240, -60, 480, 120), Qt.AlignCenter, text)
        if self.mode == "stick":
            self._paint_figure(p)
        else:
            body = self.parts.body if self.parts else None
            for k, o in enumerate(self.outlines):
                p.setPen(pen(INK, 4 if k == self.waiting else 2.4))
                p.setBrush(QColor(239, 190, 75, 210 if k == self.waiting else 160 if k == body else 80))
                p.drawPolygon(QPolygonF([QPointF(*q) for q in o]))
            if self.skeleton:
                N, E = self.skeleton
                p.setPen(pen(INK, 1.6))
                for a, b in E:
                    p.setPen(self._limb_pen(a, b, 1.6))
                    p.drawLine(QPointF(N[a][0], -N[a][1]), QPointF(N[b][0], -N[b][1]))
            if self.symmetry:
                for A, B in self.symmetry[0]:
                    p.setPen(pen(QColor(200, 50, 31, 170), 4))
                    p.drawLine(QPointF(*A), QPointF(*B))
                for n, mark in self.symmetry[1].items():
                    x, y = self.skeleton[0][n][:2]
                    draw._chip(p, QPointF(x, -y), mark, 1, INK, WHITE)
        if self.pull and math.dist(*self.pull) >= 25:
            p.setPen(pen(QColor(200, 50, 31, 200), 4, Qt.DashLine))
            p.drawLine(QPointF(*self.pull[0]), QPointF(*self.pull[1]))
        if len(self.stroke) > 1:
            p.setPen(pen(INK, 3))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF([QPointF(*q) for q in self.stroke]))

    def _limb_pen(self, a, b, w):
        """Limbs that will be left out are pale."""
        return pen(QColor(190, 197, 210), w) if frozenset((a, b)) in self.skipped else pen(INK, w)

    def _paint_body(self, p):
        """How thick every limb will be, in the colour of the paper."""
        hot = self.fatten["k"] if self.fatten else self.at(self.hover) if self.hover and self.tool == "label" and self.limbs else None
        both = {hot, self.limbs[hot]["twin"]} if hot is not None else set()
        front = draw.PAPER["front"]
        for q, limb in enumerate(self.limbs):
            p.setPen(Qt.NoPen)
            p.setBrush(draw.tint(front, .3 if q in both else .62))
            p.drawPath(_ribbon(limb["line"], limb["width"], limb["factor"]))

    def _paint_figure(self, p):
        f = self.figure
        if self.drag is None:
            self._paint_body(p)
        p.setBrush(Qt.NoBrush)
        if self.symmetry:                               # gold line: the axis of symmetry
            for A, B in self.symmetry[0]:
                p.setPen(pen(COLOUR, 9))
                p.drawPolyline(QPolygonF([QPointF(*A), QPointF(*B)]))
        if self.waiting in f.nodes:
            p.setPen(pen(COLOUR, 4))
            p.drawEllipse(QPointF(*f.nodes[self.waiting][:2]), 15, 15)
        for a, b in f.edges:
            A, B = np.array(f.nodes[a][:2]), np.array(f.nodes[b][:2])
            d = B - A
            L = np.linalg.norm(d) + 1e-9
            A, B = A + d / L * min(f.nodes[a][2], L), B - d / L * min(f.nodes[b][2], L)
            p.setPen(self._limb_pen(a, b, 3))
            p.drawLine(QPointF(*A), QPointF(*B))
        hot = f.node_at(self.hover, 16) if self.hover and self.tool != "draw" else None
        tips = set(f.tips())
        for n, (x, y, r) in f.nodes.items():
            if r:
                p.setPen(pen(INK, 5))
                p.setBrush(COLOUR if n == hot else WHITE)
                p.drawEllipse(QPointF(x, y), r, r)
            else:
                p.setPen(pen(INK, 2))
                p.setBrush(draw.PAPER["back" if n in f.flip else "front"] if n in tips else COLOUR if n == hot else WHITE)
                s = 7 if n == hot else 6 if n in tips else 4
                p.drawEllipse(QPointF(x, y), s, s)
        marks, put = self.symmetry[1] if self.symmetry else {}, []
        busy = [f.nodes[n][:2] for n in tips]
        edge = self.width() / 2 / self._view()[1], self.height() / 2 / self._view()[1]

        def cost(x, y, w):
            """How badly a label would sit here: on other labels, on tips, or off the picture."""
            return (sum(abs(x - a) < (w + m) / 2 + 2 and abs(y - b) < 19 for a, b, m in put) * 3
                    + sum(abs(x - a) < w / 2 + 6 and abs(y - b) < 15 for a, b in busy) * 2 + 4 * (abs(x) > edge[0] - w / 2 - 4 or abs(y) > edge[1] - 13))
        named = [limb["tip"] for limb in self.limbs if limb["tip"] in f.nodes]
        labels = [(limb["tip"], limb) for limb in self.limbs] + [(n, None) for n in tips if n not in named and f.names.get(n)]
        for n, limb in labels:                          # dark: what you said; grey: what the app guesses
            role = limb["role"] if limb else None
            word, sure = roles.SHORT.get(role, ""), bool(limb and limb["sure"])
            if n is None or n not in f.nodes:
                if not word or role in ("body", "neck") and not sure and self.tool != "label":
                    continue
                x, y = limb["line"][len(limb["line"]) // 2] if len(limb["line"]) > 2 else np.mean(limb["line"], axis=0)
                w = 13 + 6.4 * len(word)
            else:
                word = " ".join(q for q in (f.names.get(n) or word, "" if f.names.get(n) else marks.get(n, "")) if q)
                if not word:
                    continue
                x0, y0, r = f.nodes[n]
                q = f.nodes[f.neighbours(n)[0]]
                base, w = math.atan2(y0 - q[1], x0 - q[0]), 13 + 6.4 * len(word)
                spots = []
                for far in (0, 14, 30):
                    for k, turn in enumerate((0, .6, -.6, 1.2, -1.2, 1.9, -1.9)):
                        c, d = math.cos(base + turn), math.sin(base + turn)
                        spots.append((x0 + c * (r + far + 9 + w / 2 * abs(c)), y0 + d * (r + far + 17), k * .2 + far * .03))
                x, y, _ = min(spots, key=lambda t: cost(t[0], t[1], w) + t[2])
            put.append((x, y, w))
            draw._chip(p, QPointF(x, y), word, .84, INK if sure else QColor("#E3E7EE"), WHITE if sure else INK)


# ------------------------------------------------------------------ viewer used on both other pages

class Viewer(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.plan = self.step = None
        self.t, self.spin, self.grab, self.zoom, self.shift = 1.0, None, None, 1.0, QPointF(0, 0)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

    def show_step(self, plan, step, animate=True):
        kind = lambda q: draw.spin_of(plan, q) if q is not None and plan.model else None
        if kind(step) != kind(self.step) or plan is not self.plan:
            self.spin = None                            # each kind of picture has its own best angle
        if step is not self.step:
            self.zoom, self.shift = 1.0, QPointF(0, 0)
        self.plan, self.step = plan, step
        self.timer.stop()
        self.t, self.last = 1.0, draw.length(plan, step) if step is not None else 0
        if animate and self.last and not self.waiting():
            self.t, self.clock = 0.0, time.monotonic()
            self.timer.start()
        self.setCursor(Qt.OpenHandCursor if step is not None and step.kind in ("collapse", "finish") else Qt.ArrowCursor)
        self.update()

    def waiting(self):
        """Is this animation still being worked out?"""
        return self.step is not None and self.step.kind == "collapse" and not self.plan.moving

    def wheelEvent(self, e):
        """Zoom towards the pointer."""
        if self.step is None:
            return
        old = self.zoom
        self.zoom = min(8.0, max(1.0, old * 1.0015 ** e.angleDelta().y()))
        at = e.position() - QPointF(self.width() / 2, self.height() / 2)
        self._shift(at - (at - self.shift) * (self.zoom / old))
        e.accept()

    def _shift(self, to):
        """Move the zoomed picture, but never out of sight."""
        w, h = self.width() / 2 * (self.zoom - 1), self.height() / 2 * (self.zoom - 1)
        self.shift = QPointF(min(w, max(-w, to.x())), min(h, max(-h, to.y())))
        self.update()

    def reset(self):
        self.spin, self.zoom, self.shift = None, 1.0, QPointF(0, 0)
        self.update()

    def mouseDoubleClickEvent(self, _):
        self.reset()

    def replay(self):
        if self.step is not None:
            self.show_step(self.plan, self.step)

    def _tick(self):
        now = time.monotonic()
        self.t += min(.2, now - self.clock) / self.last  # the same speed on slow computers
        self.clock = now
        if self.t >= 1:
            self.t = 1.0
            self.timer.stop()
        self.update()

    def hideEvent(self, _):
        self.timer.stop()

    def mousePressEvent(self, e):
        self.grab = e.position()

    def mouseReleaseEvent(self, _):
        self.grab = None
        self.update()

    def mouseMoveEvent(self, e):
        if self.grab is not None:
            d = e.position() - self.grab
            self.grab = e.position()
            if self.step is not None and self.step.kind not in ("collapse", "finish"):
                self._shift(self.shift + d)
                return
            pose = self.step is not None and self.step.kind == "finish"
            a, b = self.spin or (draw.spin_of(self.plan, self.step) if self.step is not None else (-0.5, 0.95))
            self.spin = ([a - d.x() * .01, min(1.5, max(-1.5, b + d.y() * .01))] if pose else
                         [a + d.x() * .01, min(1.55, max(-.2, b - d.y() * .01))])
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(pen(LINE, 1))
        p.setBrush(WHITE)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 10, 10)
        if self.waiting():
            p.setPen(SOFT)
            draw.font(p, 15)
            p.drawText(QRectF(self.rect()), Qt.AlignCenter, "Folding a sheet in simulation…\nThe animation appears here as soon as it is ready.")
        elif self.step is not None:
            draw.FAST = self.timer.isActive() or self.grab is not None
            edge = QPainterPath()
            edge.addRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 9, 9)
            p.setClipPath(edge)
            mid = QPointF(self.width() / 2, self.height() / 2)
            p.translate(mid + self.shift)
            p.scale(self.zoom, self.zoom)
            p.translate(-mid)
            draw.step(p, QRectF(self.rect()).adjusted(8, 8, -8, -8), self.plan, self.step, 1.0, self.t, self.spin)
            draw.FAST = False


class Card(QPushButton):
    """One option."""

    def __init__(self, plan):
        super().__init__()
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(146)
        self.setAccessibleName(plan.title)
        self.plan = plan
        self.pic = None

    def sizeHint(self):
        return QSize(390, 146)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on = self.isChecked()
        p.setPen(pen(INK if on or self.hasFocus() else LINE, 2.5 if on else 1.2))
        p.setBrush(WHITE)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 9, 9)
        if self.pic is None:
            k = self.devicePixelRatioF()
            self.pic = QPixmap(int(112 * k), int(112 * k))
            self.pic.setDevicePixelRatio(k)
            self.pic.fill(Qt.transparent)
            q = QPainter(self.pic)
            q.setRenderHint(QPainter.Antialiasing)
            r = QRectF(0, 0, 112, 112)
            if self.plan.model:
                draw.finished(q, r, self.plan, u=.8, thumb=True, slim=self.plan.pose)
            else:
                draw.layers(q, r, self.plan, self.plan.steps[-1].data, .8, True)
            q.end()
        p.drawPixmap(QPointF(11, 11), self.pic)
        p.setPen(INK)
        draw.font(p, 16, True)
        w = self.width() - 146
        p.drawText(QRectF(134, 11, w, 22), Qt.AlignLeft | Qt.AlignVCenter, self.plan.title)
        draw.font(p, 13)
        p.drawText(QRectF(134, 36, w, 54), Qt.TextWordWrap, self.plan.why)
        draw.font(p, 12.5, True)
        p.drawText(QRectF(134, 88, w, 50), Qt.TextWordWrap | Qt.AlignBottom, "  ·  ".join(self.plan.stats))


# ------------------------------------------------------------------ background work

class Worker(QThread):
    progress = Signal(float)
    ready = Signal(object)
    moved = Signal(object)
    settled = Signal()
    failed = Signal(str)

    def __init__(self, job, parent=None, plans=None):
        """plans: options that are known already and only need their animations."""
        super().__init__(parent)
        self.job, self.plans, self.halt = job, plans, False

    def run(self):
        try:
            plans = self.plans or find_plans(self.job, self.progress.emit, self.ready.emit)
            self.settled.emit()
            for plan in plans:                          # the options can be looked at while their animations are made
                if plan.model and not self.halt:
                    plan.frames(lambda: self.halt)
                    self.moved.emit(plan)
        except engine.FigureError as e:
            self.failed.emit(str(e))
        except Exception:                               # keep the window alive and show something useful
            traceback.print_exc()
            self.failed.emit("Something went wrong while working this out. Try changing the drawing a little.")


class Improver(QThread):
    """Looks for an easier version of the same figure in the background."""
    said = Signal(str)
    ready = Signal(object)
    nothing = Signal()

    def __init__(self, job, beat=None, parent=None):
        super().__init__(parent)
        self.job, self.beat, self.halt = job, beat, False

    def run(self):
        try:
            plan = easier_plan(self.job, self.said.emit, lambda: self.halt, beat=self.beat)
        except Exception:
            traceback.print_exc()
            plan = None
        if self.halt:
            return
        self.ready.emit(plan) if plan is not None else self.nothing.emit()


GRIDS = (8, 16, 32)
SIDE = 320                      # width of the text beside the picture
SMALLEST = 0.9                  # cm: smaller grid squares are hard to fold by hand
KEEP = {8: (.07, 8), 16: (.03, 12), 32: (.015, 24)}      # tips to keep: at least this share of the figure, at most this many


def fitting_grid(paper):
    """The finest grid whose squares are still comfortable on this paper."""
    return max([G for G in GRIDS if min(paper) / G >= SMALLEST], default=8)


def grow_tree(source, wires, lost=(), symmetric=True, line=None, full=None):
    """The tree of a drawing.  full: the tree before small tips were left out, whose axis it keeps."""
    nodes, _, names, pair, single, girth = source
    if full is not None and full.symmetry and not line:
        left = {n for e in wires for n in e}
        spine = [n for n in full.symmetry.spine if n in left]
        if len(spine) > 1:
            try:
                return grow_tree(source, wires, lost, symmetric, [tuple(full.pos[n]) for n in (spine[0], spine[-1])])
            except engine.FigureError:
                pass
    tag = getattr(girth, "tag", lambda t: t)
    build = lambda join: tag(engine.build_tree(nodes, wires, names, join=join))
    t, s = symmetry.balance(build, pair, single, line) if symmetric else (build(0.0), None)
    t.dropped, t.symmetry = list(lost), s
    t.girth = girth(t)
    return symmetry.arrange(t, s) if s else t


def ladder(full, edges):
    """Ways to leave out small tips, from none to nearly all: [(tips left, smallest share, wires, tips left out)].

    Tips of about equal length go together, so twins and the fingers of a hand are never split.
    """
    out = []
    size = lambda n: full.limbs[full.adj[n][0][1]].length
    order = sorted(full.leaves, key=size)
    cut = []
    while True:
        left = list(edges)
        for n in cut:
            while True:
                mine = [e for e in left if n in e]
                if len(mine) != 1:
                    break
                left.remove(mine[0])
                n = mine[0][0] if mine[0][1] == n else mine[0][1]
                if len(full.adj.get(n, ())) > 2:        # the hand stays, only its fingers go
                    break
        ends = [q for e in left for q in e]
        count = sum(ends.count(q) == 1 for q in set(ends))
        rest = [n for n in order if n not in cut]
        if count < 3 or not rest or (out and size(cut[-1]) > .14 * full.total):
            break
        if not out or count < out[-1][0]:
            out.append((count, size(rest[0]) / full.total, left, list(cut)))
        last = size(rest[0])
        cut = cut + [n for n in rest if size(n) <= last * 1.15]
    return out


def suggested(steps, G):
    """The rung of the ladder that suits a grid."""
    share, most = KEEP[G]
    return next((r for r in steps if r[1] >= share and r[0] <= most), steps[-1])


def tree_levels(source, symmetric=True, finest=32, tips=None, line=None):
    """[(level name, trees to try in turn, grid units, asked for?)], the finest grid first.

    tips: how many limb ends to keep on it; None picks a number that suits the grid.  If that many
    don't fit, the next simpler figure is tried.
    """
    full = grow_tree(source, source[1], (), symmetric, line)
    steps = ladder(full, source[1])
    first = suggested(steps, finest) if tips is None else min(steps, key=lambda r: abs(r[0] - tips))
    wanted = [("Your settings" if tips is not None else "Best for this paper", first, finest, True)]
    if finest > 8:
        wanted.append(("Fewer folds", min(first, suggested(steps, finest // 2), key=lambda r: r[0]), finest // 2, False))
    made = {}

    def tree(rung):
        if rung[0] not in made:
            made[rung[0]] = grow_tree(source, rung[2], rung[3], symmetric, line, full)
        return made[rung[0]]
    return [(name, (lambda rung=rung: (tree(r) for r in steps[steps.index(rung):])), G // 2, asked) for name, rung, G, asked in wanted]


def read_drawing(job):
    """(nodes, edges, names, pairs of tips, tips on the axis, thickness function) of a drawing."""
    if job["mode"] == "stick":
        f = job["figure"]
        nodes, edges, names = f.tree_input()
        pair = {}
        for a, b in f.twins:
            pair[a], pair[b] = b, a
        return nodes, edges, names, pair, set(f.alone), roles.Thickness(f, job.get("stout", .5))
    up = [[(x, -y) for x, y in o] for o in job["outlines"]]
    m = job.get("marks") or {}
    f = parts.Figure(up, job["detail"], m.get("body"), m.get("pairs", ()), m.get("single", ()), m.get("double", ()))
    job["parts"] = f
    return f.nodes, f.edges, {}, f.twin_tips, f.axis_tips, f.girth


def candidates(t, M, axis, drawn=None, coarse_ok=True, seeds=None):
    """Creases for one tree on one grid with one axis: [(score, pattern, scale)], the best score first.

    The best has the least folding for a figure that is still big, thick and true to the drawing.
    """
    s = t.symmetry
    partner = [t.leaves.index(s.twin[n]) for n in t.leaves] if s else None
    drawn = np.array([e.length for e in t.limbs]) if drawn is None else drawn
    goal = grid.level_goal(t)
    on = set(s.spine) if s else set()
    body = [k for k, e in enumerate(t.limbs) if e.u in on and e.v in on] or list(range(len(t.limbs)))
    want = np.array([max(w for _, w in t.girth[k]) for k in body])
    out, problem = [], None
    for points, lengths, scale in grid.layouts(t, M, partner, axis, seeds=seeds, goal=goal):
        off = np.abs(lengths - drawn * scale * 2).sum() / lengths.sum()
        if not coarse_ok and off > .3:
            continue                                    # too coarse to look like the drawing
        deepest = max(want.max(), *(max(w for _, w in t.girth[k]) for k in range(len(t.limbs))))
        fit = min(max(1, int(np.ceil(deepest * scale * 2 - .25))), M)    # pleats as deep as the thickest limb
        for deep in sorted({fit, min(M, fit + 1), min(M, fit + 2)}):    # deeper ones mean fewer creases and some slimming later
            try:
                g = grid.GridPattern(t, points, lengths, M, axis, partner, deep)
            except engine.FigureError as e:
                problem = e
                continue
            full = want * scale * 2 if s else np.ones(1)
            got = np.array([g.widths(k).max() for k in body]) if s else np.ones(1)
            thin = 1 - float(np.minimum(got, full).sum() / full.sum())
            work = sum(mv == "?" for mv, _ in g.edges.values()) / (4 * M * M)
            out.append((work + .006 * g.folds() + grid._unlike(lengths, goal, t, M) + 1.5 * thin + .05 * (deep - fit), len(out), g, scale))
    if problem and not out:
        raise problem
    return [(q[0], q[2], q[3]) for q in sorted(out, key=lambda q: q[:2])]


def one_plan(job, t, M, axis, level, asked, flip):
    """The fold of one tree on one grid with one axis, or None if it doesn't fit."""
    problem = None
    for score, g, scale in candidates(t, M, axis, coarse_ok=M > 4 or asked):
        try:
            plan = GridPlan(g.settle(), scale, job["paper"], level, flip, job.get("one_colour", False))
            plan.score = score - (.15 if axis == usual_axis(t) else 0)
            return plan
        except engine.FigureError as e:
            problem = e
    if problem:
        raise problem
    return None


def usual_axis(t):
    """The way designers mostly lay out this kind of subject.

    Counted on published crease patterns with an axis of symmetry: four-legged animals and birds lie
    along the diagonal of the square, insects, crabs, butterflies and people along its middle.
    """
    return {"animal": "diagonal", "bird": "diagonal", "insect": "book", "person": "book"}.get(getattr(t, "kind", None)) if t.symmetry else None


def easier_plan(job, say=lambda text: None, stop=lambda: False, patience=75.0, beat=None):
    """Compare many slightly different versions of the figure and keep the one that folds best, or None.

    Limbs may grow or shrink by a few percent, which nobody sees but which often gives a much
    simpler crease pattern.  The most promising ones are folded in simulation.
    beat: a number of creases; only a version with clearly fewer is worth showing.
    """
    finest = job.get("finest") or fitting_grid(job["paper"])
    name, trees, M, _ = tree_levels(read_drawing(job), job.get("symmetric", True), finest, job.get("tips"), job.get("line"))[0]
    t = next(iter(trees()))
    drawn = np.array([e.length for e in t.limbs])
    axes = {"diagonal": ("diagonal",), "book": ("book",)}.get(job.get("axis"), ("diagonal", "book")) if t.symmetry else (None,)
    start, seen, best, tried = time.time(), set(), [], 0
    for i in range(400):
        if stop() or time.time() > start + patience:
            break
        rng, v = np.random.default_rng(i), t.copy()
        f = np.exp(rng.uniform(-.06, .06, len(drawn))) if i >= len(axes) else np.ones(len(drawn))
        for k, e in enumerate(v.limbs):                 # twins change together
            e.length = float(drawn[k] * f[min(k, roles._twin(t, k))])
        v._finish()
        try:
            got = candidates(v, M, axes[i % len(axes)], drawn, seeds=(1 + i % 7, 9 + i % 5))
        except engine.FigureError:
            continue
        for score, g, scale in got[:1]:
            tried += 1
            key = (axes[i % len(axes)], g.points.tobytes(), g.cells.tobytes())
            if key not in seen:
                seen.add(key)
                work = sum(mv == "?" for mv, _ in g.edges.values()) / (4 * M * M)
                best.append((score + work, len(seen), g, scale))     # here fewer folds count double
        best = sorted(best, key=lambda q: q[:2])[:8]
        say(f"Compared {tried} versions so far. The simplest ones will be folded in simulation next.")
    done, flip = [], job["figure"].flip if job["mode"] == "stick" else ()
    for n, (score, _, g, scale) in enumerate(best):
        if stop() or time.time() > start + 2.4 * patience and done:
            break
        say(f"Compared {tried} versions. Folding the best ones in simulation: {n + 1} of {len(best)}.")
        for k, e in enumerate(g.tree.limbs):
            e.length = float(drawn[k])
        try:
            plan = GridPlan(g.settle(), scale, job["paper"], "Easiest to fold", flip, job.get("one_colour", False))
        except engine.FigureError:
            continue
        if beat and len(plan.creases) > .95 * beat:
            continue
        back = 0.0 if job.get("one_colour") or flip else draw.back_showing(plan)
        if back > .06 and n < len(best) - 1:            # the wrong colour would show
            continue
        plan.frames(stop, patience=20.0)
        if not plan.moving:
            break
        mesh = plan.frames()[0]
        merit = len(plan.creases) / 60 + 3 * max(0, .98 - mesh.shut) + max(0, .6 - mesh.worst) + max(0, mesh.strain - .12) + 2 * back
        done.append((merit, n, plan))
        if len(done) >= 4 and min(done)[2].frames()[0].shut > .97:
            break
    if not done:
        return None
    plan = min(done, key=lambda q: q[:2])[2]
    plan.why += f" The best of {tried} versions."
    return plan


def find_plans(job, progress=None, found=None):
    """All plans for a drawing.  `found` is called with each one as soon as it is ready."""
    plans, problem = [], None

    def add(plan):
        plans.append(plan)
        if found:
            found(plan)

    flip = job["figure"].flip if job["mode"] == "stick" else ()
    outline = None
    if job["mode"] == "shape":
        up = [[(x, -y) for x, y in o] for o in job["outlines"]]
        fit = shapes.outline_fold(up)
        outline = OutlinePlan(fit, job["paper"])
        if fit["match"] > .85:
            add(outline)
    try:
        finest = job.get("finest") or fitting_grid(job["paper"])
        levels = tree_levels(read_drawing(job), job.get("symmetric", True), finest, job.get("tips"), job.get("line"))
        axes = {"diagonal": ("diagonal",), "book": ("book",)}.get(job.get("axis"), ("diagonal", "book"))
        for i, (level, trees, M, asked) in enumerate(levels):
            for k, t in enumerate(trees()):
                made = []
                s = t.symmetry
                for q, axis in enumerate(axes if s else (None,)):
                    if progress:
                        progress((i + q / len(axes)) / len(levels))
                    try:
                        plan = one_plan(job, t, M, axis, level, asked, flip)
                    except engine.FigureError as e:
                        problem = e
                        continue
                    if plan:
                        if k:
                            plan.why += " More don't fit on this grid."
                        made.append(plan)
                for plan in sorted(made, key=lambda p: p.score):
                    if plan.title == "Fewer folds" and any(len(p.creases) <= len(plan.creases) for p in plans if p.model):
                        plan.title = "Bigger squares"
                    add(plan)
                if made:
                    break
    except engine.FigureError as e:
        problem = e
    if outline is not None and outline not in plans:
        add(outline)
    if not plans:
        raise problem or engine.FigureError("I couldn't fit that figure on the grid. Try fewer limbs, or make the shortest ones longer.")
    return plans


# ------------------------------------------------------------------ window

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Foldwright")
        self.resize(1180, 780)
        self.plans, self.plan, self.worker, self.index, self.fresh = [], None, None, 0, True
        self.searching, self.retired, self.tree, self.improver, self.job = False, [], None, None, None
        root = QWidget(objectName="page")
        self.setCentralWidget(root)
        col = QVBoxLayout(root)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        bar = QWidget(objectName="bar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(20, 6, 20, 0)
        row.addWidget(label("Foldwright", wrap=False))
        row.addSpacing(26)
        self.tabs = QButtonGroup(self)
        for k, t in enumerate(("Draw", "Choose", "Fold")):
            b = button(t, lambda _=0, k=k: self.go(k), check=True)
            self.tabs.addButton(b, k)
            row.addWidget(b)
        row.addStretch()
        self.update_btn = button(f"Version {update.VERSION}", self._update_click, tip="Look for a newer version")
        row.addWidget(self.update_btn)
        col.addWidget(bar)
        self.pages = QStackedWidget()
        col.addWidget(self.pages)
        for make in (self._draw_page, self._choose_page, self._fold_page):
            self.pages.addWidget(make())
        QShortcut(QKeySequence.Undo, self, self.canvas.undo)
        for key, d in ((Qt.Key_Right, 1), (Qt.Key_Left, -1)):
            QShortcut(QKeySequence(key), self.pages.widget(2), lambda d=d: self.move(d), context=Qt.WidgetWithChildrenShortcut)
        self.go(0)
        self._refresh()
        self.canvas.setFocus()

    # -- updates
    def watch_updates(self, feed=update.FEED):
        """Ask GitHub quietly for a newer version; only say something if there is one."""
        self.updater, self.asked, self.offer = update.Updater(self, feed), False, None
        u = self.updater
        u.found.connect(self._update_found)
        u.current.connect(lambda: self._update_say("You have the newest version."))
        u.failed.connect(self._update_say)
        u.progress.connect(lambda p: self.update_btn.setText(f"Downloading… {p}%"))
        u.ready.connect(self._update_ready)
        u.check()

    def _offer(self, text, on):
        b = self.update_btn
        b.setText(text)
        b.setProperty("offer", "true" if on else "false")
        b.style().unpolish(b)
        b.style().polish(b)

    def _update_found(self, version):
        self.offer = version
        self._offer(f"Update to {version}", True)
        self.update_btn.setToolTip("Downloads the new version, installs it and opens your drawing again")
        self.update_btn.setEnabled(True)

    def _update_say(self, text):
        self.update_btn.setEnabled(True)
        self._offer(f"Update to {self.offer}" if self.offer else f"Version {update.VERSION}", bool(self.offer))
        if self.asked:                                  # stay silent unless the person asked
            QMessageBox.information(self, "Updates", text)
        self.asked = False

    def _update_click(self):
        if not hasattr(self, "updater"):
            self.watch_updates()
        self.asked = True
        if self.offer is None:
            self.update_btn.setEnabled(False)
            self.update_btn.setText("Looking…")
            self.updater.check()
        elif self.updater.start():
            self.update_btn.setEnabled(False)
            self._offer("Downloading… 0%", False)

    def _update_ready(self, path):
        try:
            self.keep_drawing()
        except OSError:
            self._update_say("I couldn't keep your drawing, so I didn't update. Save it yourself and try again.")
            return
        if self.updater.install(path):
            self.close()
        else:
            self._update_say("The installer didn't start. Nothing was changed.")

    @staticmethod
    def _kept():
        return Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)) / "drawing-before-update.json"

    def keep_drawing(self):
        p = self._kept()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.drawing_text(), "utf-8")

    def bring_back(self):
        """Open the drawing that was on screen before an update."""
        p = self._kept()
        try:
            text = p.read_text("utf-8")
            p.unlink()
            self.read_text(text)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    # -- page 1
    def _draw_page(self):
        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(20, 18, 20, 20)
        row.setSpacing(20)
        left = QVBoxLayout()
        tools = QHBoxLayout()
        self.canvas = Canvas()
        self.canvas.changed.connect(self._drawing_changed)
        self.mode_group, self.tool_group = QButtonGroup(self), QButtonGroup(self)
        for k, (t, m) in enumerate((("Stick figure", "stick"), ("Shape", "shape"))):
            b = button(t, lambda _=0, m=m: self.set_mode(m), check=True)
            self.mode_group.addButton(b, k)
            tools.addWidget(b)
        tools.addSpacing(18)
        for k, (t, m, tip) in enumerate((("Pencil", "draw", "Draw a stroke"), ("Move", "move", "Drag a joint"),
                                         ("Eraser", "erase", "Click a limb or shape to remove it"),
                                         ("Label", "label", "Say what each limb is, or drag it thicker"),
                                         ("Symmetry", "symmetry", "Drag along the body to set the axis, or click a limb to set its twin"))):
            b = button(t, lambda _=0, m=m: self.set_tool(m), check=True, tip=tip)
            self.tool_group.addButton(b, k)
            tools.addWidget(b)
        tools.addStretch()
        self.undo_btn = button("Undo", self.canvas.undo)
        self.clear_btn = button("Clear", self.canvas.clear)
        tools.addWidget(self.undo_btn)
        tools.addWidget(self.clear_btn)
        left.addLayout(tools)
        self.hint = label("", "soft")
        self.hint.hide()
        self.canvas.told.connect(self._hint)
        left.addWidget(self.hint)
        left.addWidget(self.canvas, 1)
        row.addLayout(left, 1)

        panel = QVBoxLayout()
        side = QWidget(objectName="page")
        s = QVBoxLayout(side)
        s.setContentsMargins(0, 0, 10, 0)
        s.setSpacing(8)
        s.addWidget(label("Start from an example", "h2"))
        self.examples = QComboBox()
        self.examples.activated.connect(self._example)
        s.addWidget(self.examples)
        s.addSpacing(10)
        self.kind_box = QWidget()
        d = QVBoxLayout(self.kind_box)
        d.setContentsMargins(0, 0, 0, 10)
        d.addWidget(label("What are you drawing?", "h2"))
        self.kind = QComboBox()
        self.kind.addItems(list(roles.KINDS.values()))
        self.kind.setAccessibleName("What are you drawing?")
        self.kind.activated.connect(self._kind_chosen)
        d.addWidget(self.kind)
        self.tidy_btn = button("Tidy up my drawing", self._tidy, tip="Straightens the body, makes both halves match and gives straight legs a knee")
        d.addWidget(self.tidy_btn)
        s.addWidget(self.kind_box)
        self.detail_box = QWidget()
        d = QVBoxLayout(self.detail_box)
        d.setContentsMargins(0, 0, 0, 10)
        d.addWidget(label("Small bumps", "h2"))
        self.detail = QSlider(Qt.Horizontal)
        self.detail.setRange(0, 100)
        self.detail.setValue(80)
        self.detail.setAccessibleName("How many small bumps become limbs")
        self.detail.valueChanged.connect(self._drawing_changed)
        d.addWidget(self.detail)
        ends = QHBoxLayout()
        ends.addWidget(label("Ignore", "soft"))
        ends.addStretch()
        ends.addWidget(label("Make limbs", "soft"))
        d.addLayout(ends)
        s.addWidget(self.detail_box)
        self.stout_box = QWidget()
        d = QVBoxLayout(self.stout_box)
        d.setContentsMargins(0, 0, 0, 10)
        d.addWidget(label("Body thickness", "h2"))
        self.stout = QSlider(Qt.Horizontal)
        self.stout.setRange(0, 100)
        self.stout.setValue(45)
        self.stout.setAccessibleName("Body thickness")
        self.stout.valueChanged.connect(self._drawing_changed)
        d.addWidget(self.stout)
        ends = QHBoxLayout()
        ends.addWidget(label("Slim", "soft"))
        ends.addStretch()
        ends.addWidget(label("Chunky", "soft"))
        d.addLayout(ends)
        s.addWidget(self.stout_box)
        s.addWidget(label("Your paper", "h2"))
        self.paper = QComboBox()
        self.paper.addItems(PAPERS)
        self.paper.setCurrentIndex(1)
        self.paper.currentTextChanged.connect(lambda t: (self.custom.setVisible(PAPERS[t] is None), self._drawing_changed()))
        s.addWidget(self.paper)
        self.custom = QWidget()
        c = QHBoxLayout(self.custom)
        c.setContentsMargins(0, 0, 0, 0)
        self.w_cm, self.h_cm = QDoubleSpinBox(), QDoubleSpinBox()
        for b, t in ((self.w_cm, "Width"), (self.h_cm, "Height")):
            b.setRange(5, 200)
            b.setDecimals(1)
            b.setValue(25)
            b.setSuffix(" cm")
            b.setAccessibleName(t)
            b.valueChanged.connect(self._drawing_changed)
            c.addWidget(b)
        self.custom.hide()
        s.addWidget(self.custom)
        s.addSpacing(10)
        s.addWidget(label("Complexity", "h2"))
        self.finest = QComboBox()
        self.finest.addItems(["", *(f"{G} × {G} squares, {w}" for G, w in zip(GRIDS, ("easy", "medium", "hard")))])
        self.finest.setAccessibleName("Grid")
        self.finest.currentIndexChanged.connect(self._drawing_changed)
        s.addWidget(self.finest)
        self.tips_text = label("")
        s.addWidget(self.tips_text)
        self.tips = QSlider(Qt.Horizontal)
        self.tips.setAccessibleName("How many limb ends to fold")
        self.tips.setPageStep(1)
        self.tips.valueChanged.connect(self._tips_moved)
        s.addWidget(self.tips)
        self.wanted, self.rungs = None, []
        self.cost = label("", "soft")
        s.addWidget(self.cost)
        s.addSpacing(10)
        s.addWidget(label("Symmetry", "h2"))
        self.symmetric = QCheckBox("Match left and right limbs")
        self.symmetric.setChecked(True)
        self.symmetric.setToolTip("Finds the body's axis and makes each pair of limbs equal, which halves the work.")
        self.symmetric.toggled.connect(self._drawing_changed)
        s.addWidget(self.symmetric)
        self.axis = QComboBox()
        self.axis.addItems(["Axis on the paper: compare both", "Axis on the paper: corner to corner", "Axis on the paper: edge to edge"])
        self.axis.setAccessibleName("Axis of symmetry on the paper")
        s.addWidget(self.axis)
        self.axis_btn = button("Draw the axis yourself", self._axis_click)
        s.addWidget(self.axis_btn)
        self.status = label("", "soft")
        s.addWidget(self.status)
        s.addSpacing(10)
        s.addWidget(label("Paper colour", "h2"))
        colours = QHBoxLayout()
        self.front_btn = button("Front", lambda: self.pick_colour("front"), tip="Colour of the front of your paper")
        self.back_btn = button("Back", lambda: self.pick_colour("back"), tip="Colour of the back of your paper")
        colours.addWidget(self.front_btn)
        colours.addWidget(self.back_btn)
        s.addLayout(colours)
        self.one_colour = QCheckBox("Same colour on both sides")
        self.one_colour.toggled.connect(self._colours)
        s.addWidget(self.one_colour)
        self.back_colour = QColor(draw.PAPER["back"])
        s.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setFixedWidth(306)
        area.setWidget(side)
        panel.addWidget(area, 1)
        s = panel
        files = QHBoxLayout()
        files.addWidget(button("Open drawing", self.open_drawing))
        files.addWidget(button("Save drawing", self.save_drawing))
        s.addLayout(files)
        self.busy = QProgressBar()
        self.busy.setTextVisible(False)
        self.busy.setRange(0, 100)
        self.busy.hide()
        s.addWidget(self.busy)
        self.find = button("Find ways to fold it", self.compute, "go")
        s.addWidget(self.find)
        row.addLayout(panel)
        self.mode_group.button(0).setChecked(True)
        self.tool_group.button(0).setChecked(True)
        self._colours()
        self.set_mode("stick")
        return page

    def _kind_chosen(self, k):
        self.canvas.snapshot()
        self.canvas.figure.kind = list(roles.KINDS)[k]
        self._drawing_changed()

    def _tidy(self):
        """Straighten the body, make both halves equal, and give straight legs a knee."""
        c = self.canvas
        if self.tree is None or not self.tree.symmetry:
            return
        new = roles.tidy(c.figure, self.tree)
        fig, t = new or copy.deepcopy(c.figure), self.tree
        if new:
            try:
                source = read_drawing(dict(mode="stick", figure=new, stout=self.stout.value() / 100))
                t = grow_tree(source, source[1])
            except engine.FigureError:
                t = None
        knees = roles.joints(fig, t) if t is not None else 0
        if new is None and not knees:
            self._hint("This drawing is seen from the side and its legs already have knees, so there is nothing to tidy.")
            return
        c.snapshot()
        c.figure = fig
        c.lines.pop("stick", None)
        self._drawing_changed()
        self._hint("Done." + (" Straight legs and arms now have a joint." if knees else "") + " Undo brings your drawing back.")

    def _tips_moved(self, k):
        if self.rungs and not self.tips.signalsBlocked():
            self.wanted = self.rungs[len(self.rungs) - 1 - k][0]
            self._drawing_changed()

    def _axis_click(self):
        """Pick the tool that draws the axis, or forget the drawn one."""
        c = self.canvas
        if c.mode in c.lines:
            c.snapshot()
            del c.lines[c.mode]
            self._drawing_changed()
        else:
            self.symmetric.setChecked(True)
            self.set_tool("symmetry")

    def line(self):
        """The axis drawn by hand, in the coordinates of the maths (y up)."""
        got = self.canvas.lines.get(self.canvas.mode)
        return [(x, -y) for x, y in got] if got and self.symmetric.isChecked() else None

    def _show_cost(self):
        """Say what the chosen grid means on the chosen paper."""
        side = min(self.paper_size())
        auto = fitting_grid((side,))
        self.finest.setItemText(0, f"What suits my paper ({auto} × {auto})")
        G = GRIDS[self.finest.currentIndex() - 1] if self.finest.currentIndex() else auto
        cell = side / G
        text = f"Squares of {cell:.1f} cm on a {side:g} cm sheet."
        small = cell < SMALLEST
        if small:
            text += f" That is very small. Use paper of {5 * math.ceil(G * SMALLEST / 5 - 1e-9)} cm or more, or a coarser grid."
        self.cost.setText(text)
        self.cost.setObjectName("error" if small else "soft")
        self.cost.style().unpolish(self.cost)
        self.cost.style().polish(self.cost)
        return G

    def pick_colour(self, side):
        c = QColorDialog.getColor(draw.PAPER[side], self, f"{side.capitalize()} of the paper")
        if c.isValid():
            draw.PAPER[side] = c
            if side == "back":
                self.back_colour = c
            self._colours()

    def _colours(self, *_):
        same = self.one_colour.isChecked()
        draw.PAPER["back"] = draw.PAPER["front"] if same else self.back_colour
        self.back_btn.setEnabled(not same)
        for b, side in ((self.front_btn, "front"), (self.back_btn, "back")):
            c = draw.PAPER[side]
            b.setStyleSheet(f"background: {c.name()}; color: {'#1E2740' if c.lightness() > 125 else 'white'};")
        self.canvas.update()

    def set_mode(self, m):
        self.canvas.mode = m
        self.mode_group.button(0 if m == "stick" else 1).setChecked(True)
        self.tool_group.button(1).setEnabled(m == "stick")
        self.tool_group.button(3).setEnabled(m == "stick")
        if m == "shape" and self.canvas.tool in ("move", "label"):
            self.set_tool("draw")
        self.examples.clear()
        self.examples.addItems(["Choose…", *(sorted(SUBJECTS) if m == "stick" else SHAPES)])
        self.detail_box.setVisible(m == "shape")
        self.stout_box.setVisible(m == "stick")
        self.kind_box.setVisible(m == "stick")
        self.canvas.waiting = None
        self._drawing_changed()

    def set_tool(self, t):
        self.canvas.tool = t
        self.tool_group.button(("draw", "move", "erase", "label", "symmetry").index(t)).setChecked(True)
        self.canvas.setCursor({"draw": Qt.CrossCursor, "move": Qt.OpenHandCursor, "erase": Qt.PointingHandCursor, "label": Qt.PointingHandCursor, "symmetry": Qt.PointingHandCursor}[t])
        self.canvas.waiting = None
        self._hint("")

    def _hint(self, text):
        self.hint.setText(text or {
            "symmetry": "Drag along the body to draw the axis of symmetry. Or click a limb to set its twin; limbs with the same number are a pair.",
            "label": "Click a limb to say what it is. Drag outwards from it to make it thicker, inwards to make it thinner. Its twin follows."}.get(self.canvas.tool, ""))
        self.hint.setVisible(bool(self.hint.text()))

    def _example(self, _):
        t = self.examples.currentText()
        if t in SUBJECTS or t in SHAPES:
            self.canvas.snapshot()
            if self.canvas.mode == "stick":
                self.canvas.figure = copy.deepcopy(SUBJECTS[t])
                self.stout.blockSignals(True)
                self.stout.setValue(45)
                self.stout.blockSignals(False)
            else:
                self.canvas.outlines, self.canvas.marks = copy.deepcopy(SHAPES[t] if isinstance(SHAPES[t][0], list) else [SHAPES[t]]), {}
            self.canvas.lines.pop(self.canvas.mode, None)
            self.wanted = None
            self._drawing_changed()

    def _drawing_changed(self, *_):
        if not hasattr(self, "status"):
            return
        c = self.canvas
        c.skeleton = c.symmetry = c.parts = None
        c.limbs, c.owner = [], {}
        c.skipped, self.rungs = set(), []
        G, self.tree = self._show_cost(), None
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex(list(roles.KINDS).index(c.figure.kind) if c.figure.kind in roles.KINDS else 0)
        self.kind.blockSignals(False)
        text, name = "", "soft"
        try:
            if c.empty():
                text = "Nothing drawn yet."
            else:
                job = dict(mode=c.mode, figure=c.figure, outlines=c.outlines, marks=c.marks, detail=self.detail.value() / 100, stout=self.stout.value() / 100)
                nodes, edges, names, pair, single, _ = read_drawing(job)
                if c.mode == "shape":
                    c.skeleton, c.parts = (nodes, edges), job["parts"]
                source = (nodes, edges, names, pair, single, _)
                tree = grow_tree(source, edges, (), self.symmetric.isChecked(), self.line())
                self.tree = tree
                if c.mode == "stick":
                    self._show_limbs(tree)
                self.rungs = ladder(tree, edges)
                all_ = self.rungs[0][0]
                rung = suggested(self.rungs, G) if self.wanted is None else min(self.rungs, key=lambda r: abs(r[0] - self.wanted))
                if rung[3]:
                    tree = grow_tree(source, rung[2], rung[3], self.symmetric.isChecked(), self.line(), tree)
                    c.skipped = {frozenset(e) for e in edges} - {frozenset(e) for e in rung[2]}
                sym, n = tree.symmetry, rung[0]
                self.tips.blockSignals(True)
                self.tips.setRange(0, len(self.rungs) - 1)
                self.tips.setValue(len(self.rungs) - 1 - self.rungs.index(rung))
                self.tips.blockSignals(False)
                self.tips_text.setText(f"Fold {n} of {all_} limb ends" + (", the rest are pale in your drawing" if n < all_ else "") if len(self.rungs) > 1
                                       else f"{all_} limb ends")
                text = ""
                if sym:
                    axis = [k for k in tree.leaves if sym.twin[k] == k]
                    pairs = (n - len(axis)) // 2
                    band = "red line" if c.mode == "shape" else "gold band"
                    text += (f"The {band} is the axis of symmetry. {pairs} pair{'s' * (pairs != 1)} of limbs, marked with numbers"
                             + (f", and {len(axis)} on the axis." if axis else "."))
                    self._show_symmetry(tree, sym)
                elif self.symmetric.isChecked():
                    text += "No left and right pairs found."
                text += ("\n\nTip: draw the body, each leg and each fin as separate outlines. They may overlap."
                         if c.mode == "shape" and len(c.outlines) == 1 else "")
                if c.mode == "stick":
                    kind = roles.KINDS.get(tree.kind, "")
                    text = ((f"It looks like {kind[0].lower() + kind[1:]}. " if c.figure.kind == "auto" and tree.roles else "")
                            + "Right-click a limb to say what it is. Dark labels are yours, grey ones are guesses.\n\n" + text)
        except engine.FigureError as e:
            text, name = str(e), "error"
            if c.mode == "shape":
                text, name = "This shape has no separate limbs, so it will use the outline fold.", "soft"
        self.tidy_btn.setEnabled(self.tree is not None and self.tree.symmetry is not None)
        self.tips.setVisible(len(self.rungs) > 1)
        self.tips_text.setVisible(bool(self.rungs))
        self.axis_btn.setText("Find the axis automatically" if c.mode in c.lines else "Draw the axis yourself")
        self.axis_btn.setEnabled(not c.empty())
        self.axis.setEnabled(self.symmetric.isChecked())
        self.status.setText(text)
        self.status.setObjectName(name)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        c.update()
        self._refresh()

    def _show_limbs(self, tree):
        """Tell the canvas what every limb is and how thick it will be."""
        c, f = self.canvas, self.canvas.figure
        tips = set(f.tips())
        for k, e in enumerate(tree.limbs):
            size = tree.factor.get(k, 1.0)
            c.limbs.append(dict(line=e.points * [1, -1], width=[(a, w / size) for a, w in tree.girth[k]], factor=size, role=tree.roles.get(k),
                                sure=k in tree.sure, twin=roles._twin(tree, k), tip=next((n for n in (e.u, e.v) if n in tips and len(tree.adj[n]) == 1), None)))
        c.owner = roles.owners(tree, {tuple(sorted(e)): tuple((f.nodes[n][0], -f.nodes[n][1]) for n in e) for e in f.edges})

    def _show_symmetry(self, tree, sym):
        """Give the canvas the axis limbs and matching numbers for each pair of tips."""
        lines = []
        for a, b in zip(sym.spine, sym.spine[1:]):
            P = tree.limbs[tree.limb_between(a, b)].points
            lines += [((p[0], -p[1]), (q[0], -q[1])) for p, q in zip(P, P[1:])]
        marks, k = {}, 0
        for n in tree.leaves:
            m = sym.twin[n]
            if m != n and n not in marks:
                k += 1
                marks[n] = marks[m] = str(k)
        self.canvas.symmetry = lines, marks

    def _refresh(self):
        if not hasattr(self, "easier_btn"):             # the window is still being built
            return
        working = self.searching
        self.find.setEnabled(not self.canvas.empty() and not working)
        self.find.setText("Working it out…" if working else "Find ways to fold it")
        self.undo_btn.setEnabled(bool(self.canvas.history))
        self.clear_btn.setEnabled(not self.canvas.empty())
        self.tabs.button(1).setEnabled(bool(self.plans))
        self.tabs.button(2).setEnabled(self.plan is not None)
        self.easier_btn.setEnabled(not working and any(p.model for p in self.plans))

    def paper_size(self):
        return PAPERS[self.paper.currentText()] or (self.w_cm.value(), self.h_cm.value())

    def compute(self):
        c = self.canvas
        job = dict(mode=c.mode, figure=copy.deepcopy(c.figure), outlines=copy.deepcopy(c.outlines), paper=self.paper_size(),
                   detail=self.detail.value() / 100,
                   marks=copy.deepcopy(c.marks), stout=self.stout.value() / 100, symmetric=self.symmetric.isChecked(), line=self.line(), tips=self.wanted,
                   finest=self._show_cost(), axis=(None, "diagonal", "book")[self.axis.currentIndex()], one_colour=self.one_colour.isChecked())
        self.fresh, self.job = True, job
        self._stop_easier()
        if self.worker is not None:                     # only animations of earlier options are left to make
            old = self.worker
            old.halt = True
            for signal in (old.ready, old.moved, old.settled, old.failed, old.finished):
                signal.disconnect()
            self.retired = [w for w in self.retired if w.isRunning()] + [old]
        self.busy.setValue(0)
        self.busy.show()
        self.note.show()
        self.worker = Worker(job, self)
        self.worker.progress.connect(lambda f: self.busy.setValue(int(f * 100)))
        self.worker.ready.connect(self._found)
        self.worker.failed.connect(self._failed)
        self.worker.settled.connect(self._settled)
        self.worker.moved.connect(self._moved)
        self.worker.finished.connect(self._finished)
        self.searching = True
        self.worker.start()
        self._refresh()

    def _easier(self):
        """Start looking for a version that folds more easily, or stop looking."""
        if self.improver is not None:
            self._stop_easier()
            return
        if self.worker is not None:                     # the computer's time is better spent on this
            self.worker.halt = True
        G = max(p.G for p in self.plans if p.model)
        w = self.improver = Improver(self.job, min(len(p.creases) for p in self.plans if p.model and p.G == G), self)
        w.said.connect(self.easier_note.setText)
        w.ready.connect(self._easier_found)
        w.nothing.connect(lambda: self._stop_easier("I compared dozens of versions, and none is easier than what you already have."))
        self.easier_note.setText("Comparing versions. This takes two or three minutes; you can look around meanwhile.")
        self.easier_note.show()
        self.easier_btn.setText("Stop looking")
        w.start()

    def _stop_easier(self, text=""):
        w, self.improver = self.improver, None
        if w is not None:
            w.halt = True
            for signal in (w.said, w.ready, w.nothing):
                signal.disconnect()
            self.retired = [q for q in self.retired if q.isRunning()] + [w]
        self.easier_btn.setText("Look for an easier version")
        self.easier_note.setText(text)
        self.easier_note.setVisible(bool(text))
        if w is not None and not self.searching:
            self._animate()

    def _easier_found(self, plan):
        self._stop_easier()
        self._found(plan)
        k = len(self.plans) - 1
        self.cards.button(k).setChecked(True)
        self.pick(k)
        QTimer.singleShot(50, lambda: self.card_area.verticalScrollBar().setValue(self.card_area.verticalScrollBar().maximum()))

    def _settled(self):
        """All options are there; animations may still follow."""
        self.searching = False
        self.busy.hide()
        self.note.hide()
        self._refresh()

    def _moved(self, plan):
        """An option's animation is ready: show it if it is being waited for."""
        for view, here in ((self.big, 1), (self.stage, 2)):
            if view.plan is plan and view.step is not None and view.step.kind == "collapse":
                view.show_step(plan, view.step, here == 2 and self.pages.currentIndex() == 2)
        if plan is self.plan and self.stage.step is not None and self.stage.step.kind == "collapse":
            self._step_text(self.stage.step)

    def _finished(self):
        self.worker = None
        self._settled()
        self._animate()

    def _animate(self):
        """Make the animations that are still missing, the chosen option first."""
        left = sorted((p for p in self.plans if p.model and not p.moving), key=lambda p: p is not self.plan)
        if left and self.worker is None and self.improver is None:
            self.worker = Worker(None, self, left)
            self.worker.ready.connect(self._found)
            self.worker.failed.connect(self._failed)
            self.worker.settled.connect(self._settled)
            self.worker.moved.connect(self._moved)
            self.worker.finished.connect(self._finished)
            self.worker.start()

    def _failed(self, msg):
        QMessageBox.information(self, "No fold found", msg)

    def _found(self, plan):
        """One more option is ready.  The first one opens the Choose page."""
        first = self.fresh
        if first:
            self.fresh = False
            self.plans = []
            for b in self.cards.buttons():
                self.cards.removeButton(b)
                self.card_box.removeWidget(b)
                b.hide()
                b.deleteLater()
        k = len(self.plans)
        self.plans.append(plan)
        b = Card(plan)
        self.cards.addButton(b, k)
        self.card_box.insertWidget(k, b)
        if first:
            b.setChecked(True)
            self.pick(0)
            self.go(1)

    # -- page 2
    def _choose_page(self):
        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(20, 18, 20, 20)
        row.setSpacing(20)
        left = QVBoxLayout()
        left.addWidget(label("Ways to fold it", "h1"))
        self.note = label("Still working out more detailed options. This can take a minute; you can look around meanwhile.", "soft")
        self.note.hide()
        left.addWidget(self.note)
        inner = QWidget(objectName="page")
        self.card_box = QVBoxLayout(inner)
        self.card_box.setContentsMargins(0, 0, 6, 0)
        self.card_box.setSpacing(10)
        self.card_box.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(inner)
        area.setFixedWidth(410)
        self.card_area = area
        left.addWidget(area, 1)
        self.easier_note = label("", "soft")
        self.easier_note.setFixedWidth(400)
        self.easier_note.hide()
        left.addWidget(self.easier_note)
        self.easier_btn = button("Look for an easier version", self._easier,
                                 tip="Compares dozens of slightly different versions and keeps the one that folds best. Takes two or three minutes.")
        left.addWidget(self.easier_btn)
        self.cards = QButtonGroup(self)
        self.cards.idClicked.connect(self.pick)
        row.addLayout(left)
        right = QVBoxLayout()
        bar = QHBoxLayout()
        self.view_group = QButtonGroup(self)
        for k, t in enumerate(("Finished figure", "Crease pattern", "Folded base")):
            b = button(t, lambda _=0, k=k: self.preview(k), check=True)
            self.view_group.addButton(b, k)
            bar.addWidget(b)
        bar.addStretch()
        bar.addWidget(button("Reset view", lambda: self.big.reset(), tip="Back to the angle of your drawing"))
        right.addLayout(bar)
        self.big = Viewer()
        right.addWidget(self.big, 1)
        self.caption = label("", "soft")
        end = QHBoxLayout()
        end.addWidget(self.caption, 1)
        end.addWidget(button("Start folding", lambda: self.go(2), "go"))
        right.addLayout(end)
        row.addLayout(right, 1)
        return page

    def pick(self, k):
        self.plan = self.plans[k]
        base = self.plan.model is not None
        for i in (1, 2):
            self.view_group.button(i).setVisible(base)
        self.preview(0)
        self.steps.clear()
        for i, s in enumerate(self.plan.steps):
            self.steps.addItem(QListWidgetItem(f"{i + 1}.  {s.title}"))
        self.save_template.setEnabled(base)
        self.save_fold.setEnabled(base)
        self.steps.setCurrentRow(0)
        self._refresh()

    def preview(self, k):
        self.view_group.button(k).setChecked(True)
        plan = self.plan
        if isinstance(plan, OutlinePlan):
            self.big.show_step(plan, plan.steps[-1])
            self.caption.setText("The front of the sheet when every edge is folded behind.")
            return
        s = next(s for s in reversed(plan.steps) if s.kind == ("finish", "sheet", "collapse")[k])
        self.big.show_step(plan, s, False)
        self.caption.setText(("The folded paper in the pose from your drawing. Drag to turn it.",
                              f"Every crease is a line of the {plan.G} × {plan.G} grid or a diagonal through its corners. Red is mountain, blue is valley."
                              + (" The wide grey line is the axis of symmetry." if plan.axis else ""),
                              "Straight after folding, seen from above. Then each limb is bent into place. Drag to turn it.")[k])

    # -- page 3
    def _fold_page(self):
        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(20, 18, 20, 20)
        row.setSpacing(20)
        left = QVBoxLayout()
        self.steps = QListWidget()
        self.steps.setFixedWidth(290)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.steps.setTextElideMode(Qt.ElideRight)
        self.steps.currentRowChanged.connect(self.show_step)
        left.addWidget(self.steps, 1)
        save = button("Save or print…")
        menu = QMenu(save)
        menu.addAction("Tutorial (PDF)", lambda: self.export("tutorial"))
        self.save_template = menu.addAction("Full-size template to fold on (PDF)", lambda: self.export("template"))
        self.save_fold = menu.addAction("Crease pattern for Origami Simulator (FOLD)", lambda: self.export("fold"))
        save.setMenu(menu)
        left.addWidget(save)
        row.addLayout(left)
        self.step_title = label("", "h1")
        self.stage = Viewer()
        self.step_text = label("")
        self.step_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.step_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.step_text.setContentsMargins(2, 2, 8, 2)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget(objectName="page")
        h = QVBoxLayout(holder)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.step_text)
        scroll.setWidget(holder)
        self.text_scroll = scroll
        self.nav = QWidget(objectName="page")
        nav = QHBoxLayout(self.nav)
        nav.setContentsMargins(0, 0, 0, 0)
        self.back = button("Back", lambda: self.move(-1))
        self.replay = button("Play again", lambda: self.stage.replay())
        self.next = button("Next step", lambda: self.move(1), "go")
        nav.addWidget(self.back)
        nav.addWidget(self.replay)
        nav.addStretch()
        nav.addWidget(self.next)
        self.fold_grid = QGridLayout()
        self.fold_grid.setHorizontalSpacing(20)
        row.addLayout(self.fold_grid, 1)
        self.wide = None
        self._arrange(True)
        return page

    def show_step(self, k):
        if self.plan is None or not 0 <= k < len(self.plan.steps):
            return
        self.index = k
        s = self.plan.steps[k]
        self.step_title.setText(s.title)
        self._step_text(s)
        self.text_scroll.verticalScrollBar().setValue(0)
        self.back.setEnabled(k > 0)
        self.next.setEnabled(k < len(self.plan.steps) - 1)
        self.replay.setVisible(draw.length(self.plan, s) > 0)
        self.stage.show_step(self.plan, s, self.pages.currentIndex() == 2)

    def _arrange(self, wide):
        """Fold page: text beside the picture, or under it, whichever leaves the bigger picture."""
        if wide == self.wide:
            return
        self.wide, g = wide, self.fold_grid
        for w in (self.step_title, self.stage, self.text_scroll, self.nav):
            g.removeWidget(w)
        for k in range(4):
            g.setRowStretch(k, 0)
        self.text_scroll.setFixedHeight(156) if not wide else (self.text_scroll.setMinimumHeight(80), self.text_scroll.setMaximumHeight(16777215))
        for w in (self.step_title, self.text_scroll, self.nav):
            w.setMinimumWidth(SIDE if wide else 0)
            w.setMaximumWidth(SIDE if wide else 16777215)
        if wide:
            g.addWidget(self.stage, 0, 0, 3, 1)
            for k, w in enumerate((self.step_title, self.text_scroll, self.nav)):
                g.addWidget(w, k, 1)
            g.setRowStretch(1, 1)
        else:
            for k, w in enumerate((self.step_title, self.stage, self.text_scroll, self.nav)):
                g.addWidget(w, k, 0)
            g.setRowStretch(1, 1)
        g.setColumnStretch(0, 1)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        w, h = self.width() - 40 - 290 - 20, self.height() - 100
        self._arrange(min(w - SIDE - 20, h) > min(w, h - 256))

    def _step_text(self, s):
        turn = "\n\nDrag the picture to look around it." if s.kind in ("collapse", "finish") else "\n\nScroll on the picture to zoom in, drag to move it, double-click to go back." if s.kind in ("sheet", "limb") else ""
        self.step_text.setText(s.text + turn)

    def move(self, d):
        k = self.index + d
        if 0 <= k < self.steps.count():
            self.steps.setCurrentRow(k)

    def go(self, k):
        if (k == 1 and not self.plans) or (k == 2 and self.plan is None):
            k = 0
        self.tabs.button(k).setChecked(True)
        self.pages.setCurrentIndex(k)
        if k == 2:
            self.show_step(self.index)

    # -- files
    def export(self, what):
        ext = "fold" if what == "fold" else "pdf"
        path, _ = QFileDialog.getSaveFileName(self, "Save", str(Path.home() / f"origami {what}.{ext}"), f"*.{ext}")
        if not path:
            return
        if not path.lower().endswith("." + ext):
            path += "." + ext
        try:
            if what == "tutorial":
                draw.save_tutorial(path, self.plan)
            elif what == "template":
                draw.save_template(path, self.plan)
            else:
                draw.save_fold(path, self.plan)
        except OSError as e:
            QMessageBox.warning(self, "Not saved", str(e))

    def drawing_text(self):
        c = self.canvas
        return json.dumps({"mode": c.mode, "figure": c.figure.to_json(), "outlines": c.outlines, "marks": c.marks, "lines": c.lines})

    def read_text(self, text):
        """Show a saved drawing.  Raises ValueError, KeyError or TypeError if it isn't one."""
        d = json.loads(text)
        fig = Figure.from_json(d["figure"])
        outs = [[(float(x), float(y)) for x, y in o] for o in d["outlines"]]
        mode = "shape" if d["mode"] == "shape" else "stick"
        self.canvas.snapshot()
        self.canvas.figure, self.canvas.outlines = fig, outs
        self.canvas.marks = d["marks"] if isinstance(d.get("marks"), dict) else {}
        self.canvas.lines = {m: [[float(x), float(y)] for x, y in q] for m, q in (d.get("lines") or {}).items() if m in ("stick", "shape") and len(q) == 2}
        self.wanted = None
        self.set_mode(mode)

    def save_drawing(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save drawing", str(Path.home() / "figure.json"), "*.json")
        if path:
            try:
                Path(path).write_text(self.drawing_text(), "utf-8")
            except OSError as e:
                QMessageBox.warning(self, "Not saved", str(e))

    def open_drawing(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open drawing", str(Path.home()), "*.json")
        if path:
            try:
                self.read_text(Path(path).read_text("utf-8"))
            except (OSError, ValueError, KeyError, TypeError):
                QMessageBox.warning(self, "Can't open this file", "This isn't a drawing saved from Foldwright, or it is damaged.")

    def closeEvent(self, e):
        e.accept()
        if self.worker is not None or self.improver is not None or any(w.isRunning() for w in self.retired):     # a long search must not keep the program alive
            self.hide()
            leave()


def leave(code=0):
    """End this process at once.

    On Windows an ordinary exit lets every library clean up first, and that can wait forever for
    a lock held by the search that was just cut off.  The program would stay behind, unseen.
    """
    if sys.platform == "win32":
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k.TerminateProcess(k.GetCurrentProcess(), code)
    os._exit(code)


def make_app():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Foldwright")
    app.setStyle("Fusion")
    pal = QPalette()
    for role, c in ((QPalette.Window, GROUND), (QPalette.Base, WHITE), (QPalette.Button, WHITE), (QPalette.Text, INK),
                    (QPalette.WindowText, INK), (QPalette.ButtonText, INK), (QPalette.Highlight, INK),
                    (QPalette.HighlightedText, WHITE)):
        pal.setColor(role, c)
    app.setPalette(pal)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
    app.setStyleSheet(STYLE)
    return app


def self_test(app, w, folder):
    """Used by the build: run an example end to end and save what the window shows."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w.canvas.figure = copy.deepcopy(FIGURES["Bird"])
    w._drawing_changed()
    app.processEvents()
    w.grab().save(str(folder / "draw.png"))
    for plan in find_plans(dict(mode="stick", figure=w.canvas.figure, paper=(20, 20))):
        w._found(plan)
    app.processEvents()
    w.grab().save(str(folder / "choose.png"))
    draw.save_tutorial(folder / "tutorial.pdf", w.plan)
    (folder / "ok.txt").write_text(f"{len(w.plans)} options, {len(w.plan.steps)} steps", "utf-8")


def main():
    if sys.platform == "win32":                         # lets the uninstaller see that the program is open
        import ctypes
        main.mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "FoldwrightIsRunning")
    app = make_app()
    w = Window()
    w.show()
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        self_test(app, w, sys.argv[2])
        return
    update.tidy()
    w.bring_back()
    if len(sys.argv) == 3 and sys.argv[1] == "--test-update":   # used by the build: take the offered update
        w.canvas.figure = copy.deepcopy(FIGURES["Bird"])
        w._drawing_changed()
        w.watch_updates(sys.argv[2])
        w.updater.found.connect(lambda _: QTimer.singleShot(300, w._update_click))
    else:
        QTimer.singleShot(1500, w.watch_updates)
    if "--busy" in sys.argv:                            # used by the build: be closed in the middle of a search
        w.canvas.figure = copy.deepcopy(FIGURES["T. rex"])
        w._drawing_changed()
        QTimer.singleShot(200, w.compute)
    leave(app.exec())
