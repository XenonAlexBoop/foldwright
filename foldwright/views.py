"""The animated picture, the option cards, the start page's gallery and the background work."""
from __future__ import annotations

import time
import traceback

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QPushButton, QSizePolicy, QWidget

from . import draw, engine, store, table, theme
from .draw import SOFT, pen
from .planner import easier_plan, find_plans

class Viewer(QWidget):
    ticked = Signal()           # the animation moved on, started or stopped

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.plan = self.step = None
        self.t, self.spin, self.grab, self.zoom, self.shift = 1.0, None, None, 1.0, QPointF(0, 0)
        self.speed = 1.0
        self.lines, self.fingers = True, False          # what is shown on the moving paper
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.settle = QTimer(self)                      # runs while the wheel is turning
        self.settle.setSingleShot(True)
        self.settle.setInterval(220)
        self.settle.timeout.connect(self.update)        # then the sharp picture

    def show_step(self, plan, step, animate=True):
        kind = lambda q: draw.spin_of(plan, q) if q is not None and (plan.model or plan.animated) else None
        if kind(step) != kind(self.step) or plan is not self.plan:
            self.spin = None                            # each kind of picture has its own best angle
        if step is not self.step:
            self.zoom, self.shift = 1.0, QPointF(0, 0)
        self.plan, self.step = plan, step
        self.timer.stop()
        self.t, self.last = 1.0, draw.length(plan, step) if step is not None else 0
        self.waited = self.waiting()
        if animate and self.last and not self.waited:
            self.t, self.clock = 0.0, time.monotonic()
            self.timer.start()
        self.setCursor(Qt.OpenHandCursor if self.turns() else Qt.ArrowCursor)
        self.update()
        self.ticked.emit()

    def arrived(self, animate):
        """More of the simulation is ready: if that is what the picture was waiting for, show it."""
        if getattr(self, "waited", False) and not self.waiting():
            self.show_step(self.plan, self.step, animate)

    def playing(self):
        return self.timer.isActive()

    def toggle(self):
        """Stop the animation where it is, or go on; from the start again when it has ended."""
        if self.playing():
            self.timer.stop()
        elif self.t >= 1:
            return self.replay()
        elif self.last and not self.waiting():
            self.clock = time.monotonic()
            self.timer.start()
        self.update()
        self.ticked.emit()

    def seek(self, t):
        """Hold the animation at a moment of it."""
        if self.step is not None and self.last and not self.waiting():
            self.timer.stop()
            self.t = min(1.0, max(0.0, t))
            self.update()
            self.ticked.emit()

    def turns(self):
        """Can this picture be looked at from other sides?"""
        s = self.step
        if s is None:
            return False
        if s.kind == "collapse":
            part = s.data["part"]
            return self.plan.ready(part) and self.plan.sim.done[part]["ok"]
        return s.kind == "finish"

    def waiting(self):
        """Is this animation still being worked out?"""
        return self.step is not None and self.step.kind == "collapse" and not self.plan.ready(self.step.data["part"])

    def wheelEvent(self, e):
        """Zoom towards the pointer."""
        if self.step is None:
            return
        old = self.zoom
        self.zoom = min(8.0, max(1.0, old * 1.0015 ** e.angleDelta().y()))
        at = e.position() - QPointF(self.width() / 2, self.height() / 2)
        self.settle.start()                             # a rough picture while it turns: it keeps up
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
        self.t += self.speed * min(.2, now - self.clock) / self.last      # the same speed on slow computers
        self.clock = now
        if self.t >= 1:
            self.t = 1.0
            self.timer.stop()
        self.update()
        self.ticked.emit()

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
            if self.step is not None and not self.turns():
                self._shift(self.shift + d)
                return
            pose = self.step is not None and self.step.kind == "finish"
            a, b = self.spin or (draw.spin_of(self.plan, self.step) if self.step is not None else (-0.5, 0.95))
            self.spin = ([a - d.x() * .01, min(1.5, max(-1.5, b + d.y() * .01))] if pose else
                         [a + d.x() * .01, min(1.1, max(0.0, b - d.y() * .01))])          # a table: not from below
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(pen(theme.q("border"), 1))
        p.setBrush(theme.q("stage"))                    # diagrams are ink on paper, in the dark look too
        p.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 12, 12)
        if self.waiting():
            p.setPen(SOFT)
            draw.font(p, 15)
            p.drawText(QRectF(self.rect()), Qt.AlignCenter, "Folding a sheet in simulation…\nThe animation of this step appears here as soon as it is ready.")
        elif self.step is not None:
            draw.FAST = self.timer.isActive() or self.grab is not None or self.settle.isActive()
            edge = QPainterPath()
            edge.addRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 9, 9)
            p.setClipPath(edge)
            mid = QPointF(self.width() / 2, self.height() / 2)
            p.translate(mid + self.shift)
            p.scale(self.zoom, self.zoom)
            p.translate(-mid)
            table.LINES, table.FINGERS = self.lines, self.fingers
            draw.step(p, QRectF(self.rect()).adjusted(8, 8, -8, -8), self.plan, self.step, 1.0, self.t, self.spin)
            table.LINES, table.FINGERS = True, False    # printed pictures always show the lines
            draw.FAST = False


class Card(QPushButton):
    """One option."""
    opened = Signal()                   # double-clicked: go and fold this one

    def __init__(self, plan):
        super().__init__()
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(126)
        self.setAccessibleName(plan.title + ". " + ", ".join(plan.stats))
        if plan.model and getattr(plan, "gridded", False) and not hasattr(plan, "thumbnail"):
            self.setToolTip(grid_words(plan))
        self.setStyleSheet("background: transparent; border: none;")
        self.plan = plan
        self.pic = None

    def sizeHint(self):
        return QSize(390, 126)

    def mouseDoubleClickEvent(self, e):
        self.opened.emit()

    def _picture(self):
        k = self.devicePixelRatioF()
        pic = QPixmap(int(112 * k), int(112 * k))
        pic.setDevicePixelRatio(k)
        pic.fill(Qt.transparent)
        q = QPainter(pic)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0, 0, 112, 112)
        if hasattr(self.plan, "thumbnail"):
            self.plan.thumbnail(q, r)
        elif self.plan.model:
            draw.finished(q, r, self.plan, u=.8, thumb=True, slim=self.plan.pose)
        else:
            draw.layers(q, r, self.plan, self.plan.steps[-1].data, .8, True)
        q.end()
        return pic

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on = self.isChecked()
        edge = draw.COLOUR if on else theme.q("strong" if self.hasFocus() or self.underMouse() else "border")
        p.setPen(pen(edge, 2.5 if on else 1.2))
        p.setBrush(theme.q("surface"))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 12, 12)
        if self.pic is None:
            self.pic = self._picture()
        p.setPen(Qt.NoPen)
        p.setBrush(theme.q("stage"))
        p.drawRoundedRect(QRectF(10, 10, 116, self.height() - 20), 8, 8)
        p.drawPixmap(QPointF(12, (self.height() - 112) / 2), self.pic)
        if self.plan.model and getattr(self.plan, "gridded", False) and not hasattr(self.plan, "thumbnail"):
            grid_badge(p, QRectF(14, 14, 30, 30), self.plan.turned, self.plan.axis and self.plan.axis_name)
        x, w = 138, self.width() - 150
        p.setPen(theme.q("text"))
        draw.font(p, 16, True)
        p.drawText(QRectF(x, 9, w, 22), Qt.AlignLeft | Qt.AlignVCenter, self.plan.title)
        draw.font(p, 12.5)
        p.setPen(theme.q("muted"))
        p.drawText(QRectF(x, 33, w, 34), Qt.TextWordWrap, self.plan.why)
        *facts, hard = self.plan.stats
        fidelity = next((s for s in facts if "as drawn" in s or "match" in s), "")
        draw.font(p, 11.5)
        p.drawText(QRectF(x, 68, w, 28), Qt.TextWordWrap | Qt.AlignBottom, fidelity)
        cx = x
        draw.font(p, 11.5, True)
        for text in (hard, *(s for s in facts if s != fidelity)):
            tw = p.fontMetrics().horizontalAdvance(text) + 14
            if cx + tw > x + w:
                break
            colour = theme.q({"Easy": "good", "Medium": "mid", "Hard": "hard"}.get(text, "text"))
            fill = theme.q({"Easy": "good", "Medium": "mid", "Hard": "hard"}.get(text, "chip"), 40 if text in ("Easy", "Medium", "Hard") else None)
            p.setPen(Qt.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(QRectF(cx, 99, tw, 19), 9.5, 9.5)
            p.setPen(colour)
            p.drawText(QRectF(cx, 99, tw, 19), Qt.AlignCenter, text)
            cx += tw + 5


def grid_badge(p, r, turned, axis=None):
    """A tiny sheet showing which way the grid runs and, as a thick line, where the axis of symmetry is.
    axis: "edge to edge", "corner to corner" or nothing."""
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(theme.q("surface"))
    p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 5, 5)
    s = r.adjusted(2, 2, -2, -2)
    x, y, w = s.x(), s.y(), s.width()
    p.setPen(pen(theme.q("muted"), .9))
    if turned:
        for q in (.5, 1.0, 1.5):
            d = q * w
            a = min(d, w)
            b = d - a
            p.drawLine(QPointF(x + a, y + b), QPointF(x + b, y + a))                    # one diagonal family
            p.drawLine(QPointF(x + w - a, y + b), QPointF(x + w - b, y + a))            # and the other
    else:
        for q in (.25, .5, .75):
            p.drawLine(QPointF(x + q * w, y), QPointF(x + q * w, y + w))
            p.drawLine(QPointF(x, y + q * w), QPointF(x + w, y + q * w))
    p.setPen(pen(theme.q("text"), 1.3))
    p.setBrush(Qt.NoBrush)
    p.drawRect(s)
    if axis:
        p.setPen(pen(draw.COLOUR, 3.2))
        if axis == "edge to edge":
            p.drawLine(QPointF(x + w / 2, y), QPointF(x + w / 2, y + w))
        else:
            p.drawLine(QPointF(x, y + w), QPointF(x + w, y))
    p.restore()


def grid_words(plan):
    """What the badge of an option says, in words."""
    words = "Diagonal grid" if plan.turned else "Straight grid"
    return words + (f", symmetry {plan.axis_name}" if plan.axis else ", no symmetry")


def figure_picture(figure, size=104, scale=3):
    """A small picture of a stick figure: fat gold limbs with the drawing on top."""
    pm = QPixmap(size * scale, size * scale)
    pm.setDevicePixelRatio(scale)
    pm.fill(Qt.transparent)
    if not figure.nodes:
        return pm
    P = np.array([v[:2] for v in figure.nodes.values()], float)
    R = np.array([v[2] for v in figure.nodes.values()], float)
    lo, hi = (P - R[:, None]).min(0), (P + R[:, None]).max(0)
    k = (size - 16) / max((hi - lo).max(), 1)
    at = lambda q: QPointF(*((np.asarray(q, float) - (lo + hi) / 2) * k + size / 2))
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    for width, colour in ((9, draw.PAPER["front"]), (2.2, theme.q("line"))):
        p.setPen(pen(colour, width))
        p.setBrush(Qt.NoBrush)
        for a, b in figure.edges:
            p.drawLine(at(figure.nodes[a][:2]), at(figure.nodes[b][:2]))
        for x, y, r in figure.nodes.values():
            if r:
                p.setBrush(colour if width > 4 else theme.q("surface"))
                p.drawEllipse(at((x, y)), r * k, r * k)
                p.setBrush(Qt.NoBrush)
    p.end()
    return pm


class Gallery(QListWidget):
    """Every starting drawing, as pictures."""
    chosen = Signal(str)

    def __init__(self, subjects):
        super().__init__()
        self.subjects = subjects
        self.setObjectName("gallery")
        self.setAccessibleName("Starting drawings")
        self.setViewMode(QListWidget.IconMode)
        self.setResizeMode(QListWidget.Adjust)
        self.setMovement(QListWidget.Static)
        self.setIconSize(QSize(104, 104))
        self.setGridSize(QSize(128, 144))
        self.setUniformItemSizes(True)
        self.setCursor(Qt.PointingHandCursor)
        for name in sorted(subjects):
            item = QListWidgetItem(name)
            item.setTextAlignment(Qt.AlignHCenter)
            self.addItem(item)
        self.itemClicked.connect(lambda i: self.chosen.emit(i.text()))
        self.itemActivated.connect(lambda i: self.chosen.emit(i.text()))
        self.redraw()

    def redraw(self):
        for i in range(self.count()):
            item = self.item(i)
            pm = figure_picture(self.subjects[item.text()])
            icon = QIcon(pm)
            icon.addPixmap(pm, QIcon.Selected)          # no tinting when picked
            item.setIcon(icon)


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
        self.wanted, self.waiting = None, False         # the option being looked at; is its animation waited for?

    def run(self):
        try:
            plans = self.plans or find_plans(self.job, self.progress.emit, self.ready.emit)
            self.settled.emit()
            self._animate([p for p in plans if p.animated])
        except engine.FigureError as e:
            self.failed.emit(str(e))
        except Exception:                               # keep the window alive and show something useful
            store.log(traceback.format_exc())
            traceback.print_exc()
            self.failed.emit("Something went wrong while working this out. Try changing the drawing a little.")

    def _animate(self, left):
        """The options can be looked at while their animations are made: the one being looked at first."""
        while left and not self.halt:
            plan = self.wanted if self.wanted in left else left[0]
            # somebody waiting for another option's animation: put this one aside and make that one
            plan.frames(lambda: self.halt or self.waiting and self.wanted is not plan and self.wanted in left,
                        lambda: self.moved.emit(plan))
            if plan.moving:
                left.remove(plan)
                self.moved.emit(plan)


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
            store.log(traceback.format_exc())
            plan = None
        if self.halt:
            return
        self.ready.emit(plan) if plan is not None else self.nothing.emit()
