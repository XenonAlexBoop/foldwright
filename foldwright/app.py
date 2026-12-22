"""The desktop window: draw, choose, fold."""
from __future__ import annotations

import copy
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPalette, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
                               QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget,
                               QVBoxLayout, QWidget)

from . import draw, engine, shapes
from .draw import COLOUR, GROUND, INK, LINE, SOFT, WHITE, pen
from .figure import FIGURES, SHAPES, Figure
from .tutorial import BasePlan, OutlinePlan

STYLE = """
* { color: #1E2740; font-size: 14px; }
QMainWindow, QWidget#page { background: #EDF0F4; }
QWidget#bar { background: #1E2740; }
QWidget#bar QLabel { color: white; font-size: 17px; font-weight: 700; }
QWidget#bar QPushButton { background: transparent; color: #AAB4C8; border: none; padding: 8px 14px; font-weight: 600; }
QWidget#bar QPushButton:checked { color: white; border-bottom: 3px solid #EFBE4B; }
QWidget#bar QPushButton:disabled { color: #5D6884; }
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

class Canvas(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.mode, self.tool = "stick", "draw"
        self.figure, self.outlines = Figure(), []
        self.stroke, self.drag, self.history = [], None, []
        self.skeleton, self.hover = None, None

    # -- state
    def snapshot(self):
        self.history.append((self.mode, copy.deepcopy(self.figure), copy.deepcopy(self.outlines)))
        del self.history[:-60]

    def undo(self):
        if self.history:
            _, self.figure, self.outlines = self.history.pop()
            self._done()

    def clear(self):
        if self.empty():
            return
        self.snapshot()
        if self.mode == "stick":
            self.figure = Figure()
        else:
            self.outlines = []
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

    # -- mouse
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        p = self.pos_of(e)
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
                        del self.outlines[k]
                        self._done()
                        break

    def mouseMoveEvent(self, e):
        p = self.pos_of(e)
        self.hover = p
        if self.stroke:
            if math.dist(p, self.stroke[-1]) > 2.5:
                self.stroke.append(p)
        elif self.drag is not None:
            self.figure.nodes[self.drag][:2] = [float(p[0]), float(p[1])]
        self.update()

    def leaveEvent(self, _):
        self.hover = None
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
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
        n = self.figure.node_at(self.pos_of(e), 20)
        if n is None or n not in self.figure.tips():
            return
        name, ok = QInputDialog.getText(self, "Name this limb", "Name (for example: head, left arm)",
                                        text=self.figure.names.get(n, ""))
        if ok:
            self.snapshot()
            self.figure.names[n] = name.strip()[:24]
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
            p.setPen(pen(INK, 2.4))
            p.setBrush(QColor(239, 190, 75, 110))
            for o in self.outlines:
                p.drawPolygon(QPolygonF([QPointF(*q) for q in o]))
            if self.skeleton:
                N, E = self.skeleton
                p.setPen(pen(INK, 3))
                for a, b in E:
                    p.drawLine(QPointF(*N[a][:2]), QPointF(*N[b][:2]))
        if len(self.stroke) > 1:
            p.setPen(pen(INK, 3))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF([QPointF(*q) for q in self.stroke]))

    def _paint_figure(self, p):
        f = self.figure
        p.setBrush(Qt.NoBrush)
        for a, b in f.edges:
            A, B = np.array(f.nodes[a][:2]), np.array(f.nodes[b][:2])
            d = B - A
            L = np.linalg.norm(d) + 1e-9
            A, B = A + d / L * min(f.nodes[a][2], L), B - d / L * min(f.nodes[b][2], L)
            p.setPen(pen(INK, 5))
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
                p.setBrush(COLOUR if n in tips or n == hot else WHITE)
                s = 7 if n == hot else 6 if n in tips else 4
                p.drawEllipse(QPointF(x, y), s, s)
        draw.font(p, 13)
        p.setPen(INK)
        for n in tips:
            if f.names.get(n):
                x, y, r = f.nodes[n]
                q = f.nodes[f.neighbours(n)[0]]
                up = y < q[1]
                p.drawText(QRectF(x - 80, y - r - 28 if up else y + r + 9, 160, 18), Qt.AlignCenter, f.names[n])


# ------------------------------------------------------------------ viewer used on both other pages

class Viewer(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.plan = self.step = None
        self.t, self.spin, self.grab = 1.0, [-0.5, 0.95], None
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)

    def show_step(self, plan, step, animate=True):
        self.plan, self.step = plan, step
        self.timer.stop()
        if step is not None and step.kind == "collapse":
            self.t = step.data["from"] if animate else step.data["to"]
            if animate:
                self.timer.start()
        else:
            self.t = 1.0
        self.setCursor(Qt.OpenHandCursor if step is not None and step.kind in ("collapse", "base") else Qt.ArrowCursor)
        self.update()

    def replay(self):
        if self.step is not None:
            self.show_step(self.plan, self.step)

    def _tick(self):
        self.t += 0.009
        if self.t >= self.step.data["to"]:
            self.t = self.step.data["to"]
            self.timer.stop()
        self.update()

    def hideEvent(self, _):
        self.timer.stop()

    def mousePressEvent(self, e):
        self.grab = e.position()

    def mouseReleaseEvent(self, _):
        self.grab = None

    def mouseMoveEvent(self, e):
        if self.grab is not None:
            d = e.position() - self.grab
            self.grab = e.position()
            self.spin = [self.spin[0] + d.x() * .01, min(1.55, max(-.2, self.spin[1] - d.y() * .01))]
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(pen(LINE, 1))
        p.setBrush(WHITE)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 10, 10)
        if self.step is not None:
            draw.step(p, QRectF(self.rect()).adjusted(14, 14, -14, -14), self.plan, self.step, 1.0, self.t, self.spin)


class Card(QPushButton):
    """One option."""

    def __init__(self, plan):
        super().__init__()
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(134)
        self.setAccessibleName(plan.title)
        self.plan = plan
        self.pic = None

    def sizeHint(self):
        return QSize(390, 134)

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
            if isinstance(self.plan, BasePlan):
                draw.pattern(q, r, self.plan, {"show": set(range(len(self.plan.cp.creases)))}, .9, True)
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
        p.drawText(QRectF(134, 92, w, 34), Qt.TextWordWrap | Qt.AlignBottom, "  ·  ".join(self.plan.stats))


# ------------------------------------------------------------------ background work

class Worker(QThread):
    progress = Signal(float)
    ready = Signal(object)
    failed = Signal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job

    def run(self):
        try:
            self.ready.emit(find_plans(self.job, self.progress.emit))
        except engine.FigureError as e:
            self.failed.emit(str(e))
        except Exception:                               # keep the window alive and show something useful
            traceback.print_exc()
            self.failed.emit("Something went wrong while working this out. Try changing the drawing a little.")


def find_plans(job, progress=None):
    """Everything between pressing the button and seeing options.  Also used by the tests."""
    paper = (1.0, job["paper"][1] / job["paper"][0])
    plans, problem = [], None
    try:
        if job["mode"] == "stick":
            nodes, edges, names = job["figure"].tree_input()
        else:
            up = [[(x, -y) for x, y in o] for o in job["outlines"]]
            nodes, edges = shapes.skeleton(up, job["detail"])
            names = {}
        tree = engine.build_tree(nodes, edges, names)
        plans = [BasePlan(cp, job["paper"], job["trim"]) for cp in engine.design(tree, paper, 14, progress)]
    except engine.FigureError as e:
        problem = e
    if job["mode"] == "shape":
        fit = shapes.outline_fold(up, paper)
        plan = OutlinePlan(fit, job["paper"], job["trim"])
        plans.insert(0 if fit["match"] > .85 else len(plans), plan)
    if not plans:
        raise problem
    return plans


# ------------------------------------------------------------------ window

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Foldwright")
        self.resize(1180, 780)
        self.plans, self.plan, self.worker, self.index = [], None, None, 0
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
                                         ("Eraser", "erase", "Click a limb or shape to remove it"))):
            b = button(t, lambda _=0, m=m: self.set_tool(m), check=True, tip=tip)
            self.tool_group.addButton(b, k)
            tools.addWidget(b)
        tools.addStretch()
        self.undo_btn = button("Undo", self.canvas.undo)
        self.clear_btn = button("Clear", self.canvas.clear)
        tools.addWidget(self.undo_btn)
        tools.addWidget(self.clear_btn)
        left.addLayout(tools)
        left.addWidget(self.canvas, 1)
        row.addLayout(left, 1)

        side = QWidget()
        side.setFixedWidth(290)
        s = QVBoxLayout(side)
        s.setContentsMargins(0, 0, 0, 0)
        s.setSpacing(8)
        s.addWidget(label("Start from an example", "h2"))
        self.examples = QComboBox()
        self.examples.activated.connect(self._example)
        s.addWidget(self.examples)
        s.addSpacing(10)
        self.detail_box = QWidget()
        d = QVBoxLayout(self.detail_box)
        d.setContentsMargins(0, 0, 0, 10)
        d.addWidget(label("Small bumps", "h2"))
        self.detail = QSlider(Qt.Horizontal)
        self.detail.setRange(0, 100)
        self.detail.setValue(50)
        self.detail.setAccessibleName("How many small bumps become limbs")
        self.detail.valueChanged.connect(self._drawing_changed)
        d.addWidget(self.detail)
        ends = QHBoxLayout()
        ends.addWidget(label("Ignore", "soft"))
        ends.addStretch()
        ends.addWidget(label("Make limbs", "soft"))
        d.addLayout(ends)
        s.addWidget(self.detail_box)
        s.addWidget(label("Your paper", "h2"))
        self.paper = QComboBox()
        self.paper.addItems(PAPERS)
        self.paper.setCurrentIndex(1)
        self.paper.currentTextChanged.connect(lambda t: self.custom.setVisible(PAPERS[t] is None))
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
            c.addWidget(b)
        self.custom.hide()
        s.addWidget(self.custom)
        self.trim = QCheckBox("I don't mind cutting off extra paper")
        self.trim.setToolTip("Otherwise the extra paper is folded behind, which is thicker but needs no scissors.")
        s.addWidget(self.trim)
        s.addSpacing(10)
        self.status = label("", "soft")
        s.addWidget(self.status)
        s.addStretch()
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
        row.addWidget(side)
        self.mode_group.button(0).setChecked(True)
        self.tool_group.button(0).setChecked(True)
        self.set_mode("stick")
        return page

    def set_mode(self, m):
        self.canvas.mode = m
        self.mode_group.button(0 if m == "stick" else 1).setChecked(True)
        self.tool_group.button(1).setEnabled(m == "stick")
        if m == "shape" and self.canvas.tool == "move":
            self.set_tool("draw")
        self.examples.clear()
        self.examples.addItems(["Choose…", *(FIGURES if m == "stick" else SHAPES)])
        self.detail_box.setVisible(m == "shape")
        self._drawing_changed()

    def set_tool(self, t):
        self.canvas.tool = t
        self.tool_group.button(("draw", "move", "erase").index(t)).setChecked(True)
        self.canvas.setCursor({"draw": Qt.CrossCursor, "move": Qt.OpenHandCursor, "erase": Qt.PointingHandCursor}[t])

    def _example(self, _):
        t = self.examples.currentText()
        if t in FIGURES or t in SHAPES:
            self.canvas.snapshot()
            if self.canvas.mode == "stick":
                self.canvas.figure = copy.deepcopy(FIGURES[t])
            else:
                self.canvas.outlines = [list(SHAPES[t])]
            self._drawing_changed()

    def _drawing_changed(self, *_):
        c = self.canvas
        c.skeleton = None
        text, name = "", "soft"
        if c.empty():
            text = "Nothing drawn yet."
        elif c.mode == "stick":
            try:
                n = len(engine.build_tree(*c.figure.tree_input()).leaves)
                text = (f"{n} limb ends. " + ("Comfortable to fold." if n <= 6 else "A challenge: many layers of paper."
                        if n <= 10 else "Very hard: use large, thin paper."))
                if any(not c.figure.names.get(k) for k in c.figure.tips()):
                    text += "\n\nTip: double-click the end of a limb to name it. The tutorial will use the names."
            except engine.FigureError as e:
                text, name = str(e), "error"
        else:
            try:
                N, E = shapes.skeleton(c.outlines, self.detail.value() / 100)
                c.skeleton = (N, E)
                n = len(engine.build_tree(N, E).leaves)
                text = f"The dark lines are the limbs I found: {n} ends."
            except engine.FigureError:
                text = "This shape has no separate limbs, so it will use the outline fold."
        self.status.setText(text)
        self.status.setObjectName(name)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        c.update()
        self._refresh()

    def _refresh(self):
        if not hasattr(self, "find"):
            return
        working = self.worker is not None
        self.find.setEnabled(not self.canvas.empty() and not working)
        self.find.setText("Working it out…" if working else "Find ways to fold it")
        self.undo_btn.setEnabled(bool(self.canvas.history))
        self.clear_btn.setEnabled(not self.canvas.empty())
        self.tabs.button(1).setEnabled(bool(self.plans))
        self.tabs.button(2).setEnabled(self.plan is not None)

    def paper_size(self):
        return PAPERS[self.paper.currentText()] or (self.w_cm.value(), self.h_cm.value())

    def compute(self):
        c = self.canvas
        job = dict(mode=c.mode, figure=copy.deepcopy(c.figure), outlines=copy.deepcopy(c.outlines), paper=self.paper_size(),
                   trim=self.trim.isChecked(), detail=self.detail.value() / 100)
        self.busy.setValue(0)
        self.busy.show()
        self.worker = Worker(job, self)
        self.worker.progress.connect(lambda f: self.busy.setValue(int(f * 100)))
        self.worker.ready.connect(self._found)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._finished)
        self.worker.start()
        self._refresh()

    def _finished(self):
        self.worker = None
        self.busy.hide()
        self._refresh()

    def _failed(self, msg):
        QMessageBox.information(self, "No fold found", msg)

    def _found(self, plans):
        self.plans = plans
        for b in self.cards.buttons():
            self.cards.removeButton(b)
            b.deleteLater()
        for k, plan in enumerate(plans):
            b = Card(plan)
            self.cards.addButton(b, k)
            self.card_box.insertWidget(k, b)
        note = any(getattr(p, "cp", None) is not None and p.cp.adjusted for p in plans)
        self.note.setVisible(note)
        self.cards.button(0).setChecked(True)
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
        self.note = label("Your shortest limbs were lengthened a little, because they were too short to fold.", "soft")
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
        left.addWidget(area, 1)
        self.cards = QButtonGroup(self)
        self.cards.idClicked.connect(self.pick)
        row.addLayout(left)
        right = QVBoxLayout()
        bar = QHBoxLayout()
        self.view_group = QButtonGroup(self)
        for k, t in enumerate(("Crease pattern", "Folded base", "Finished pose")):
            b = button(t, lambda _=0, k=k: self.preview(k), check=True)
            self.view_group.addButton(b, k)
            bar.addWidget(b)
        bar.addStretch()
        right.addLayout(bar)
        self.big = Viewer()
        right.addWidget(self.big, 1)
        self.caption = label("", "soft")
        right.addWidget(self.caption)
        end = QHBoxLayout()
        end.addStretch()
        end.addWidget(button("Start folding", lambda: self.go(2), "go"))
        right.addLayout(end)
        row.addLayout(right, 1)
        return page

    def pick(self, k):
        self.plan = self.plans[k]
        base = isinstance(self.plan, BasePlan)
        for i in (0, 1):
            self.view_group.button(i).setVisible(base)
        self.preview(2)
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
        kind = ("pattern", "base", "pose")[k]
        s = next(s for s in reversed(plan.steps) if s.kind == kind and (k or s.data.get("labels") == "none"))
        if k == 0:
            s = plan.steps[0]
        self.big.show_step(plan, s)
        self.caption.setText(("Red dash-dot lines are mountain folds, blue dashed lines are valley folds. Grey paper is not used.",
                              "The paper stands along your figure, one flap for each limb. Drag to turn it.",
                              "Roughly how it looks once the flaps are thinned and bent into place.")[k])

    # -- page 3
    def _fold_page(self):
        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(20, 18, 20, 20)
        row.setSpacing(20)
        left = QVBoxLayout()
        self.steps = QListWidget()
        self.steps.setFixedWidth(330)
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
        right = QVBoxLayout()
        self.step_title = label("", "h1")
        right.addWidget(self.step_title)
        self.stage = Viewer()
        right.addWidget(self.stage, 1)
        self.step_text = label("")
        self.step_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.step_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.step_text.setContentsMargins(2, 2, 8, 2)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(156)
        holder = QWidget(objectName="page")
        h = QVBoxLayout(holder)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.step_text)
        scroll.setWidget(holder)
        self.text_scroll = scroll
        right.addWidget(scroll)
        nav = QHBoxLayout()
        self.back = button("Back", lambda: self.move(-1))
        self.replay = button("Play again", lambda: self.stage.replay())
        self.next = button("Next step", lambda: self.move(1), "go")
        nav.addWidget(self.back)
        nav.addWidget(self.replay)
        nav.addStretch()
        nav.addWidget(self.next)
        right.addLayout(nav)
        row.addLayout(right, 1)
        return page

    def show_step(self, k):
        if self.plan is None or not 0 <= k < len(self.plan.steps):
            return
        self.index = k
        s = self.plan.steps[k]
        self.step_title.setText(s.title)
        turn = "\n\nDrag the picture to look around it." if s.kind in ("collapse", "base") else ""
        self.step_text.setText(s.text + turn)
        self.text_scroll.verticalScrollBar().setValue(0)
        self.back.setEnabled(k > 0)
        self.next.setEnabled(k < len(self.plan.steps) - 1)
        self.replay.setVisible(s.kind == "collapse")
        self.stage.show_step(self.plan, s, self.pages.currentIndex() == 2)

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

    def save_drawing(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save drawing", str(Path.home() / "figure.json"), "*.json")
        if path:
            c = self.canvas
            try:
                Path(path).write_text(json.dumps({"mode": c.mode, "figure": c.figure.to_json(), "outlines": c.outlines}), "utf-8")
            except OSError as e:
                QMessageBox.warning(self, "Not saved", str(e))

    def open_drawing(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open drawing", str(Path.home()), "*.json")
        if not path:
            return
        try:
            d = json.loads(Path(path).read_text("utf-8"))
            fig = Figure.from_json(d["figure"])
            outs = [[(float(x), float(y)) for x, y in o] for o in d["outlines"]]
            mode = "shape" if d["mode"] == "shape" else "stick"
        except (OSError, ValueError, KeyError, TypeError):
            QMessageBox.warning(self, "Can't open this file", "This isn't a drawing saved from Foldwright, or it is damaged.")
            return
        self.canvas.snapshot()
        self.canvas.figure, self.canvas.outlines = fig, outs
        self.set_mode(mode)

    def closeEvent(self, e):
        if self.worker is not None:
            self.worker.wait(15000)
        e.accept()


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
    w.canvas.figure = copy.deepcopy(FIGURES["Person"])
    w._drawing_changed()
    app.processEvents()
    w.grab().save(str(folder / "draw.png"))
    w._found(find_plans(dict(mode="stick", figure=w.canvas.figure, paper=(20, 20), trim=False)))
    app.processEvents()
    w.grab().save(str(folder / "choose.png"))
    draw.save_tutorial(folder / "tutorial.pdf", w.plan)
    (folder / "ok.txt").write_text(f"{len(w.plans)} options, {len(w.plan.steps)} steps", "utf-8")


def main():
    app = make_app()
    w = Window()
    w.show()
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        self_test(app, w, sys.argv[2])
        return
    sys.exit(app.exec())
