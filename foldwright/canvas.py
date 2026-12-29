"""The sheet you draw on."""
from __future__ import annotations

import copy
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence, QPainter, QPainterPath, QPolygonF
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLineEdit, QMenu, QVBoxLayout, QWidget

from . import draw, roles, shapes, theme
from .draw import COLOUR, pen
from .figure import Figure
from .widgets import label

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


def _mix(a, b, share):
    """share of colour a over colour b, opaque so that overlapping limbs stay even."""
    return QColor(*(int(x * share + y * (1 - share)) for x, y in zip((a.red(), a.green(), a.blue()), (b.red(), b.green(), b.blue()))))


# one colour for each pair of limbs, while the symmetry tool is in hand
PAIRS = ("#d64541", "#2e7dd1", "#1f9a55", "#9b59b6", "#e67e22", "#148f77", "#c5398c", "#7f8c29")


class Canvas(QWidget):
    changed = Signal()
    told = Signal(str)
    switched = Signal(str)               # undo went back to the other kind of drawing

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.mode, self.tool = "stick", "draw"
        self.figure, self.outlines = Figure(), []
        self.stroke, self.history, self.future, self._kept = [], [], [], []
        self.picked, self._picked_of = set(), None     # joints chosen with the Move tool
        self.box, self.carry = None, None              # the box being dragged, the joints being moved
        self.skeleton, self.hover, self.symmetry = None, None, None
        self.marks, self.parts, self.waiting = {}, None, None
        self.lines, self.pull, self.skipped = {}, None, set()
        self.limbs, self.owner, self.fatten = [], {}, None
        self.twin = None                # {tip: its twin} when left and right are being matched
        self._k = None                  # how big the drawing is shown

    # -- state
    def _state(self):
        return (self.mode, copy.deepcopy(self.figure), copy.deepcopy(self.outlines), copy.deepcopy(self.marks), copy.deepcopy(self.lines))

    def snapshot(self):
        """Call before every change, so that it can be undone."""
        self.history.append(self._state())
        del self.history[:-100]
        self._kept, self.future = self.future, []

    def unsnapshot(self):
        """Nothing changed after all."""
        self.history.pop()
        self.future = self._kept

    def _step_back(self, source, target):
        if source:
            chosen = self.chosen()
            target.append(self._state())
            mode, self.figure, self.outlines, self.marks, self.lines = source.pop()
            self.choose(chosen)
            self.waiting = None
            if mode != self.mode:
                self.switched.emit(mode)
            self._done()

    def undo(self):
        self._step_back(self.history, self.future)

    def redo(self):
        self._step_back(self.future, self.history)

    def forget(self):
        """A different drawing is opened: there is nothing to undo."""
        self.history, self.future, self.waiting = [], [], None
        self.picked = set()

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
        """Where the middle of the sheet is, and how big a unit of the drawing is.  A drawing made in a larger
        window is shown smaller, so that none of it is out of sight."""
        if self._k is None or QGuiApplication.mouseButtons() == Qt.NoButton:    # it never moves under the pencil
            w, h = self.width() / 2, self.height() / 2
            k = min(w, h) / 260
            if self.mode == "stick":
                nodes = self.figure.nodes
                points = list(nodes.values() if hasattr(nodes, "values") else nodes)
            else:
                points = [q for o in self.outlines for q in o]
            x, y = (max((abs(q[i]) for q in points), default=0) for i in (0, 1))
            if x * k > w:
                k = max(1.0, w - 60) / x
            if y * k > h:
                k = min(k, max(1.0, h - 30) / y)
            self._k = k
        return QPointF(self.width() / 2, self.height() / 2), self._k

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
            self.told.emit("")
            if k is not None and k != a:
                self.pair(a, k)
            self.update()
            return
        if k is None:
            return
        menu = QMenu(self)

        menu.addAction("Pair it with another limb…", lambda: self._wait(k))
        if self.mode == "shape":
            menu.addAction("Make a mirrored copy as its twin", lambda: self.mark(k, "double"))
        menu.addAction("Keep it in the middle, without a twin", lambda: self.mark(k, "axis"))
        if self.mode == "shape":
            menu.addAction("This is the body", lambda: self.mark(k, "body"))
        menu.addSeparator()
        menu.addAction("Let the app decide", lambda: self.mark(k, "auto"))
        menu.popup(at)

    def _pick(self, p):
        """The symmetry tool on a figure: click one limb end, then its twin.  No menu in the way."""
        k = self.limb_at(p)
        if self.waiting is not None:
            self._symmetry_click(p, None)
        elif k is None:
            self.told.emit("Click near the end of a limb, or drag along the body to set the middle.")
        else:
            self._wait(k)

    def pair(self, a, b):
        """Make two limbs twins, or say that they can't be and leave everything as it was."""
        self.mark(a, "pair", b)                         # the window measures the figure again at once
        if self.mode != "stick" or self.twin is None:
            return
        if self.twin.get(a) == b:
            self.told.emit("Paired. They now have the same colour and number.")
        else:
            _, self.figure, self.outlines, self.marks, self.lines = self.history.pop()
            self.future = self._kept
            self._done()
            self.told.emit("Those two can't be a pair: they hang from places that don't match, or split differently. Nothing changed.")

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
            more.addAction("Keep it in the middle, without a twin", lambda: self.mark(tip, "axis"))
            more.addAction("Let the app decide", lambda: self.mark(tip, "auto"))
            menu.addAction("Name and colour…", lambda: self._ask(tip))
        else:
            more.setEnabled(False)
        menu.addAction("Let the app decide what it is", lambda: self.set_role(q, None))
        menu.popup(at)

    def _wait(self, k):
        self.waiting = k
        self.told.emit("Now click its twin. Click it again, or press Esc, to cancel.")
        self.update()

    # -- choosing several joints, to move them together
    def chosen(self):
        """The chosen joints that are still there."""
        return self.picked & set(self.figure.nodes) if self._picked_of is self.figure else set()

    def choose(self, joints):
        self.picked, self._picked_of = set(joints) & set(self.figure.nodes), self.figure
        self.update()

    def _say_chosen(self):
        n = len(self.chosen())
        self.told.emit(f"{n} joints selected. Drag one of them to move them all. Esc lets go." if n > 1 else "")

    def _around(self):
        """The frame round the chosen joints: dragging inside it moves them."""
        chosen = self.chosen()
        if len(chosen) < 2:
            return None
        x, y = np.array([self.figure.nodes[n][:2] for n in chosen]).T
        return QRectF(QPointF(x.min() - 16, y.min() - 16), QPointF(x.max() + 16, y.max() + 16))

    def _take_hold(self, p, adding):
        """The Move tool was pressed at p."""
        n, chosen = self.figure.node_at(p, 16), self.chosen()
        if adding and n is not None:                    # Shift or Ctrl: in or out of the selection
            self.choose(chosen ^ {n})
            self._say_chosen()
            return
        frame = self._around()
        if n is not None:
            if n not in chosen:
                chosen = set()
                self.choose(chosen)
                self._say_chosen()
            group = chosen or {n}
        elif not adding and frame is not None and frame.contains(QPointF(*p)):
            group = chosen
        else:                                           # empty paper: a box to choose with
            self.box = dict(start=p, end=p, keep=chosen if adding else set())
            self.choose(self.box["keep"])
            return
        self.snapshot()
        self.carry = dict(start=p, at={q: tuple(self.figure.nodes[q][:2]) for q in group}, moved=False, empty=n is None,
                          line=copy.deepcopy(self.lines.get("stick")) if len(group) == len(self.figure.nodes) else None)

    def _carry_to(self, p):
        h = self.carry
        dx, dy = float(p[0] - h["start"][0]), float(p[1] - h["start"][1])
        h["moved"] = h["moved"] or math.hypot(dx, dy) > 3
        if not h["moved"]:
            return
        for n, (x, y) in h["at"].items():
            self.figure.nodes[n][:2] = [x + dx, y + dy]
        if h["line"]:                                   # the whole drawing moves, its middle line with it
            self.lines["stick"] = [[x + dx, y + dy] for x, y in h["line"]]

    def _let_go(self):
        if self.carry:
            h, self.carry = self.carry, None
            if h["moved"]:
                self._done()
            else:
                self.unsnapshot()
                if h["empty"]:                          # a click beside the joints lets them all go
                    self.choose(())
                    self._say_chosen()
        if self.box:
            b, self.box = self.box, None
            frame = QRectF(QPointF(*b["start"]), QPointF(*b["end"])).normalized()
            inside = {n for n, (x, y, _) in self.figure.nodes.items() if frame.contains(QPointF(x, y))}
            self.choose(b["keep"] | inside)
            self._say_chosen()

    def _paint_chosen(self, p):
        if self.tool != "move" or self.mode != "stick":
            return
        chosen, frame = self.chosen(), self._around()
        p.setBrush(Qt.NoBrush)
        p.setPen(pen(QColor(COLOUR), 3.5))
        for n in chosen:
            p.drawEllipse(QPointF(*self.figure.nodes[n][:2]), 11, 11)
        if frame is not None:
            p.setPen(pen(QColor(COLOUR), 1.8, Qt.DashLine))
            p.drawRoundedRect(frame, 8, 8)
        if self.box:
            wash = QColor(COLOUR)
            wash.setAlpha(45)
            p.setBrush(wash)
            p.setPen(pen(QColor(COLOUR), 1.8, Qt.DashLine))
            p.drawRect(QRectF(QPointF(*self.box["start"]), QPointF(*self.box["end"])).normalized())

    # -- mouse
    def mousePressEvent(self, e):
        p = self.pos_of(e)
        if e.button() == Qt.RightButton:                # works with every tool
            if self.mode == "stick" and self.tool != "symmetry":
                self._label_menu(self.at(p), p, e.globalPosition().toPoint())
            else:
                self._symmetry_click(p, e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        if self.waiting is not None and not (self.tool == "symmetry" and self.mode == "stick"):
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
            self._take_hold(p, bool(e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier)))
        elif self.tool == "erase":
            if self.mode == "stick":
                self.snapshot()
                if self.figure.erase_at(p):
                    self._done()
                else:
                    self.unsnapshot()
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
        elif self.carry:
            self._carry_to(p)
        elif self.box:
            self.box["end"] = p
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
                if self.mode == "stick":
                    self._pick(a)
                else:
                    self._symmetry_click(a, e.globalPosition().toPoint())
            elif not self.empty():
                self.snapshot()
                self.lines[self.mode] = [list(a), list(b)]
                self.waiting = None
                self._done()
        self._let_go()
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
                self.unsnapshot()
        self.update()

    def keyPressEvent(self, e):
        moving = self.tool == "move" and self.mode == "stick"
        if e.key() == Qt.Key_Escape and self.waiting is not None:
            self.waiting = None
            self.told.emit("")
            self.update()
        elif e.key() == Qt.Key_Escape and self.chosen():
            self.choose(())
            self.told.emit("")
        elif moving and e.matches(QKeySequence.SelectAll):
            self.choose(self.figure.nodes)
            self._say_chosen()
        else:
            super().keyPressEvent(e)

    def mouseDoubleClickEvent(self, e):
        self.stroke = []
        if self.mode != "stick" or self.tool == "symmetry":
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
        p.setPen(pen(theme.q("border"), 1))
        p.setBrush(theme.q("surface"))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 12, 12)
        p.setPen(pen(theme.q("grid"), 2.4))
        for x in range(self.width() % 28 // 2 + 14, self.width() - 8, 28):     # faint dots, to draw straight by
            for y in range(self.height() % 28 // 2 + 14, self.height() - 8, 28):
                p.drawPoint(x, y)
        c, k = self._view()
        p.translate(c)
        p.scale(k, k)
        if self.empty() and not self.stroke:
            p.setPen(theme.q("muted"))
            draw.font(p, 17)
            text = ("Draw a stick figure here.\nEach stroke is a limb. Draw a circle for a head."
                    if self.mode == "stick" else "Draw the outline of any shape here,\nin one stroke that ends where it began.")
            p.drawText(QRectF(-240, -60, 480, 120), Qt.AlignCenter, text)
        if self.mode == "stick":
            self._paint_figure(p)
        else:
            body = self.parts.body if self.parts else None
            for k, o in enumerate(self.outlines):
                p.setPen(pen(theme.q("line"), 4 if k == self.waiting else 2.4))
                p.setBrush(QColor(239, 190, 75, 210 if k == self.waiting else 160 if k == body else 80))
                p.drawPolygon(QPolygonF([QPointF(*q) for q in o]))
            if self.skeleton:
                N, E = self.skeleton
                p.setPen(pen(theme.q("line"), 1.6))
                for a, b in E:
                    p.setPen(self._limb_pen(a, b, 1.6))
                    p.drawLine(QPointF(N[a][0], -N[a][1]), QPointF(N[b][0], -N[b][1]))
            if self.symmetry:
                for A, B in self.symmetry[0]:
                    p.setPen(pen(QColor(200, 50, 31, 170), 4))
                    p.drawLine(QPointF(*A), QPointF(*B))
                for n, mark in self.symmetry[1].items():
                    x, y = self.skeleton[0][n][:2]
                    draw._chip(p, QPointF(x, -y), mark, 1, theme.q("line"), theme.q("surface"))
        if self.pull and math.dist(*self.pull) >= 25:
            p.setPen(pen(QColor(200, 50, 31, 200), 4, Qt.DashLine))
            p.drawLine(QPointF(*self.pull[0]), QPointF(*self.pull[1]))
        if len(self.stroke) > 1:
            p.setPen(pen(theme.q("line"), 3))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF([QPointF(*q) for q in self.stroke]))
        self._paint_chosen(p)
        self._paint_guide(p)

    def _numbered(self, marks, tips):
        """The numbers on the sheet, and more for the pairs among tips that will be left out."""
        out = dict(marks)
        k = max((int(q) for q in out.values()), default=0)
        for n in sorted(tips):
            m = self.twin.get(n) if self.twin else None
            if m is not None and m != n and n not in out and m not in out:
                k += 1
                out[n] = out[m] = str(k)
        return out

    def _paint_pairs(self, p, marks, tips):
        """Each pair's two ends in one colour, and a ring round the pair under the pointer."""
        f = self.figure
        for n in tips:
            if n in marks:
                p.setPen(pen(theme.q("line"), 1.5))
                p.setBrush(QColor(PAIRS[(int(marks[n]) - 1) % len(PAIRS)]))
                p.drawEllipse(QPointF(*f.nodes[n][:2]), 9, 9)
        k = self.limb_at(self.hover) if self.hover else None
        if k is None:
            return
        p.setBrush(Qt.NoBrush)
        both = {k} if self.waiting is not None or not self.twin else {k, self.twin.get(k) or k}
        for n in both - {self.waiting}:                 # while choosing, only the one under the pointer
            if n in f.nodes:
                p.setPen(pen(QColor(PAIRS[(int(marks[n]) - 1) % len(PAIRS)]) if n in marks else theme.q("line"), 3.5))
                p.drawEllipse(QPointF(*f.nodes[n][:2]), 17, 17)

    def _paint_guide(self, p):
        """How the symmetry tool works, written on the sheet while it is in hand."""
        if self.tool != "symmetry" or self.mode != "stick" or self.empty():
            return
        if self.waiting is not None:
            title, lines = "Now click the twin of the circled end.", ["Click it again, or press Esc, to cancel."]
        elif not self.symmetry:
            title, lines = "I can't find the middle of this drawing.", ["Drag along the body, from head to tail."]
        else:
            title = "Gold band = the middle.  Same colour and number = a pair."
            lines = ["Wrong middle?  Drag along the body, from head to tail.",
                     "Wrong pair?  Click one end, then its twin.",
                     "No twin?  Right-click the end to keep it in the middle."]
        p.resetTransform()
        draw.font(p, 13, True)
        wide = p.fontMetrics().horizontalAdvance(title)
        draw.font(p, 13)
        wide = max([wide, *(p.fontMetrics().horizontalAdvance(t) for t in lines)])
        box = QRectF(10, 10, wide + 24, 36 + 19 * len(lines))
        back = theme.q("surface")
        back.setAlpha(232)
        p.setPen(pen(QColor(COLOUR), 1.6))
        p.setBrush(back)
        p.drawRoundedRect(box, 10, 10)
        p.setPen(theme.q("text"))
        draw.font(p, 13, True)
        p.drawText(QRectF(22, 17, wide, 20), Qt.AlignLeft | Qt.AlignVCenter, title)
        draw.font(p, 13)
        for i, t in enumerate(lines):
            p.drawText(QRectF(22, 39 + 19 * i, wide, 19), Qt.AlignLeft | Qt.AlignVCenter, t)

    def _limb_pen(self, a, b, w):
        """Limbs that will be left out are pale."""
        return pen(theme.q("faint", 110), w) if frozenset((a, b)) in self.skipped else pen(theme.q("line"), w)

    def _paint_body(self, p):
        """How thick every limb will be, in the colour of the paper."""
        hot = self.fatten["k"] if self.fatten else self.at(self.hover) if self.hover and self.tool == "label" and self.limbs else None
        both = {hot, self.limbs[hot]["twin"]} if hot is not None else set()
        front = draw.PAPER["front"]
        for q, limb in enumerate(self.limbs):
            p.setPen(Qt.NoPen)
            p.setBrush(draw.tint(front, .3 if q in both else .62) if not theme.dark else _mix(front, theme.q("surface"), .5 if q in both else .25))
            p.drawPath(_ribbon(limb["line"], limb["width"], limb["factor"]))

    def _paint_figure(self, p):
        f = self.figure
        if self.carry is None:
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
                p.setPen(pen(theme.q("line"), 5))
                p.setBrush(COLOUR if n == hot else theme.q("surface"))
                p.drawEllipse(QPointF(x, y), r, r)
            else:
                p.setPen(pen(theme.q("line"), 2))
                p.setBrush(draw.PAPER["back" if n in f.flip else "front"] if n in tips else COLOUR if n == hot else theme.q("surface"))
                s = 7 if n == hot else 6 if n in tips else 4
                p.drawEllipse(QPointF(x, y), s, s)
        marks, put = self.symmetry[1] if self.symmetry else {}, []
        pairing = self.tool == "symmetry"
        if pairing:                                     # every pair, the left-out tips too
            marks = self._numbered(marks, tips)
            self._paint_pairs(p, marks, tips)
        busy = [f.nodes[n][:2] for n in tips]
        edge = self.width() / 2 / self._view()[1], self.height() / 2 / self._view()[1]

        def cost(x, y, w):
            """How badly a label would sit here: on other labels, on tips, or off the picture."""
            return (sum(abs(x - a) < (w + m) / 2 + 2 and abs(y - b) < 19 for a, b, m in put) * 3
                    + sum(abs(x - a) < w / 2 + 6 and abs(y - b) < 15 for a, b in busy) * 2 + 4 * (abs(x) > edge[0] - w / 2 - 4 or abs(y) > edge[1] - 13))
        named = [limb["tip"] for limb in self.limbs if limb["tip"] in f.nodes]
        labels = [(limb["tip"], limb) for limb in self.limbs] + [(n, None) for n in tips if n not in named and f.names.get(n)]
        if pairing:                                     # only who goes with whom: no names in the way
            labels = [(n, None) for n in tips]
        for n, limb in labels:                          # dark: what you said; grey: what the app guesses
            role = limb["role"] if limb else None
            word, sure = roles.SHORT.get(role, ""), bool(limb and limb["sure"])
            if pairing:
                word = marks.get(n) or ("middle" if self.twin and self.twin.get(n) == n else "")
                if not word:
                    continue
                x0, y0, r = f.nodes[n]
                q = f.nodes[f.neighbours(n)[0]]
                base, w = math.atan2(y0 - q[1], x0 - q[0]), 13 + 7 * len(word)
                c, d = math.cos(base), math.sin(base)
                x, y = x0 + c * (r + 11 + w / 2 * abs(c)), y0 + d * (r + 19)
                fill = QColor(PAIRS[(int(word) - 1) % len(PAIRS)]) if word.isdigit() else theme.q("surface")
                draw._chip(p, QPointF(x, y), word, .95, fill, QColor("white") if word.isdigit() else theme.q("text"))
                continue
            if n is None or n not in f.nodes:
                if not word or role in ("body", "neck") and not sure and self.tool != "label":
                    continue
                x, y = limb["line"][len(limb["line"]) // 2] if len(limb["line"]) > 2 else np.mean(limb["line"], axis=0)
                w = 13 + 6.4 * len(word)
            else:
                word = " ".join(q for q in (f.names.get(n) or word, "" if f.names.get(n) else marks.get(n, ""),
                                            "(middle)" if n in f.alone else "") if q)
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
            draw._chip(p, QPointF(x, y), word, .84, theme.q("line" if sure else "chip"), theme.q("surface" if sure else "text"))
