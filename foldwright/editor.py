"""The square on which a crease pattern is drawn, or corrected after being read from a picture."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPolygonF
from PySide6.QtWidgets import QWidget

from . import draw, reader, theme
from .draw import MOUNTAIN, VALLEY, pen
from .pattern import Pattern, exact
from .patternplan import repair

NEAR = 11           # pixels within which the pencil takes hold of a point
LARGEST = 1800      # pixels: a bigger picture is shrunk before it is read


def flatten(image):
    """A picture ready to read: see-through parts made white, and no larger than the reading needs."""
    if max(image.width(), image.height()) > LARGEST:
        image = image.scaled(LARGEST, LARGEST, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    if image.hasAlphaChannel():
        white = QImage(image.size(), QImage.Format_RGB888)
        white.fill(Qt.white)
        p = QPainter(white)
        p.drawImage(0, 0, image)
        p.end()
        return white
    return image


def picture_array(image):
    """A QImage as height x width x 3."""
    image = image.convertToFormat(QImage.Format_RGB888)
    w, h = image.width(), image.height()
    a = np.frombuffer(image.constBits(), np.uint8, h * image.bytesPerLine()).reshape(h, image.bytesPerLine())
    return a[:, :w * 3].reshape(h, w, 3).copy()


def _to_segment(p, a, b):
    """(distance, nearest point) from p to the segment ab."""
    d = b - a
    t = min(1.0, max(0.0, float((p - a) @ d / max(d @ d, 1e-18))))
    q = a + d * t
    return float(np.linalg.norm(p - q)), q


class PatternCanvas(QWidget):
    changed = Signal()
    told = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.pattern = Pattern()
        self.tool, self.grid, self.mirror = "mountain", 16, None
        self.picture, self.box, self.show_picture = None, None, True
        self.history, self.future = [], []
        self.start = self.hover = self.drag = None
        self._bad = None

    # -- state
    def _state(self):
        return self.pattern, self.box

    def snapshot(self):
        self.history.append(self._state())
        del self.history[:-200]
        self.future = []

    def _set(self, pattern):
        self.pattern = pattern
        self._bad, self.start, self.drag = None, None, None
        self.changed.emit()
        self.update()

    def change(self, pattern):
        """A change the person can undo."""
        self.snapshot()
        self._set(pattern)

    def _step_back(self, source, target):
        if source:
            target.append(self._state())
            pattern, self.box = source.pop()
            self._set(pattern)

    def undo(self):
        self._step_back(self.history, self.future)

    def redo(self):
        self._step_back(self.future, self.history)

    def forget(self):
        self.history, self.future = [], []

    def empty(self):
        return len(self.pattern) == 0

    def clear(self):
        if not self.empty() or self.picture is not None:
            self.snapshot()
            self.picture = self.box = None
            self._set(Pattern())

    def load(self, data):
        """A saved drawing."""
        self.picture = self.box = None
        self._set(Pattern.from_data(data))
        if self.pattern.grid:
            self.grid = self.pattern.grid

    @property
    def problems(self):
        if self._bad is None:
            self._bad = self.pattern.problems()
        return self._bad

    # -- from a picture
    def read(self, image, box=None):
        """image: a QImage.  Raises engine.FigureError if no crease pattern is found in it."""
        image = flatten(image)
        got = reader.read(picture_array(image), box)
        self.snapshot()
        self.picture, self.box = image, got.box
        if got.pattern.grid:
            self.grid = got.pattern.grid
        else:
            self.grid = 0
        self._set(got.pattern)
        return got

    # -- changes
    def _mirrored(self, p):
        if self.mirror == "book":
            return np.array([1 - p[0], p[1]])
        if self.mirror == "diagonal":
            return np.array([p[1], p[0]])
        return None

    def _rebuilt(self, segments):
        g = self.pattern.grid
        out = Pattern(segments, g)
        if g and any(abs(v * g - round(v * g)) > 1e-6 for p in out.points for v in p):
            out.grid = 0                                # a point off the grid: it is no longer a grid pattern
        return out

    def add_line(self, a, b, mv):
        lines = [(tuple(a), tuple(b), mv)]
        if self.mirror:
            lines.append((tuple(self._mirrored(a)), tuple(self._mirrored(b)), mv))
        was = self.pattern.grid
        if self.empty() and self.grid:
            self.pattern.grid = self.grid
        # the newest line wins where it lies on top of an old one
        new = self._rebuilt(lines + self.pattern.segments())
        self.pattern.grid = was
        if new.segments() != self.pattern.segments():
            self.change(new)

    def _with_mirror(self, k):
        """Edge k and, when mirroring, its twin."""
        P = self.pattern.points
        out = [k]
        if self.mirror:
            a, b, _ = self.pattern.edges[k]
            mid = self._mirrored((P[a] + P[b]) / 2)
            twin = self.edge_at(mid, 1e-4)
            if twin is not None and twin != k:
                out.append(twin)
        return out

    def _edit(self, which, what):
        """Remove (what=None) or repaint the edges `which`."""
        P = self.pattern.points
        lines = []
        for k, (a, b, mv) in enumerate(self.pattern.edges):
            if mv == "B":
                continue
            if k in which:
                if what is None:
                    continue
                mv = what
            lines.append((tuple(P[a]), tuple(P[b]), mv))
        self.change(self._rebuilt(lines))

    def swap_all(self):
        if not self.empty():
            self.change(self._rebuilt([(p, q, {"M": "V", "V": "M"}.get(mv, mv)) for p, q, mv in self.pattern.segments()]))

    def add_suggested(self):
        """Add the lines the marked points lack.  Returns how many."""
        fixed, added = repair(self.pattern)
        if added:
            self.change(exact(fixed))
        return added

    # -- places
    def _square(self):
        side = min(self.width(), self.height()) - 56
        return QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)

    def to_px(self, p):
        r = self._square()
        return QPointF(r.left() + p[0] * r.width(), r.bottom() - p[1] * r.height())

    def from_px(self, q):
        r = self._square()
        return np.array([(q.x() - r.left()) / r.width(), (r.bottom() - q.y()) / r.height()])

    def edge_at(self, p, reach=None):
        """The fold at a point, or None."""
        reach = reach or NEAR / self._square().width()
        best = None
        P = self.pattern.points
        for k, (a, b, mv) in enumerate(self.pattern.edges):
            if mv == "B":
                continue
            d, _ = _to_segment(p, P[a], P[b])
            if d < reach and (best is None or d < best[0]):
                best = (d, k)
        return None if best is None else best[1]

    def snap(self, p, start=None):
        """Where the pencil really is: on a point, a grid point, or a line."""
        reach = NEAR / self._square().width()
        p = np.clip(p, 0, 1)
        P = self.pattern.points
        if len(P):
            gap = np.linalg.norm(P - p, axis=1)
            if gap.min() < reach:
                return P[int(gap.argmin())].copy()
        if self.grid:
            q = np.round(p * self.grid) / self.grid
            if np.linalg.norm(q - p) < max(reach, .3 / self.grid):
                return q
        if start is not None:                           # steps of 22.5 degrees from where the line began
            d = p - start
            angle = round(math.atan2(d[1], d[0]) / (math.pi / 8)) * math.pi / 8
            u = np.array([math.cos(angle), math.sin(angle)])
            q = start + u * float(d @ u)
            best = None
            for a, b, _ in self.pattern.edges or []:    # and on to a line that is close by
                s = P[b] - P[a]
                den = u[0] * s[1] - u[1] * s[0]
                if abs(den) < 1e-9:
                    continue
                w = P[a] - start
                t, v = (w[0] * s[1] - w[1] * s[0]) / den, (w[0] * u[1] - w[1] * u[0]) / den
                if -1e-6 <= v <= 1 + 1e-6 and t > reach and abs(t - float(d @ u)) < reach * 1.4:
                    if best is None or abs(t - float(d @ u)) < best[0]:
                        best = (abs(t - float(d @ u)), start + u * t)
            return np.clip(best[1] if best else q, 0, 1)
        for a, b, _ in self.pattern.edges:
            d, q = _to_segment(p, P[a], P[b])
            if d < reach * .8:
                return q
        for k in (0, 1):                                # the edges of the paper
            for v in (0.0, 1.0):
                if abs(p[k] - v) < reach:
                    p[k] = v
        return p

    def _bad_at(self, p):
        reach = NEAR * 1.6 / self._square().width()
        near = [(float(np.linalg.norm(self.pattern.points[v] - p)), v, text) for v, _, text in self.problems]
        near = [q for q in near if q[0] < reach]
        return min(near)[1:] if near else None

    def _ghosts(self):
        """Suggested lines for the marked point under the pencil: [(from, to)]."""
        if self.hover is None or self.start is not None or self.tool not in ("mountain", "valley"):
            return []
        P = self.pattern.points
        out = []
        for v, kind, _ in self.problems:
            if kind in ("odd", "end"):
                for end, _deg in self.pattern.suggest(v)[:3]:
                    d, _q = _to_segment(self.hover, P[v], np.asarray(end))
                    if d < NEAR * 2.2 / self._square().width():
                        out.append((P[v].copy(), np.asarray(end)))
        return out

    # -- the mouse
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            self.start = None
            self.update()
            return
        p = self.from_px(e.position())
        if self.tool == "frame":
            if self.picture is not None:
                self.drag = (p, p)
        elif self.tool in ("erase", "swap"):
            k = self.edge_at(p)
            if k is not None:
                which = self._with_mirror(k)
                self._edit(set(which), None if self.tool == "erase" else {"M": "V", "V": "M"}.get(self.pattern.edges[k][2], "M"))
        else:
            mv = "M" if self.tool == "mountain" else "V"
            if self.start is None:
                ghost = next(iter(sorted(self._ghosts(), key=lambda g: _to_segment(p, *g)[0])), None)
                if ghost is not None and np.linalg.norm(p - ghost[0]) > NEAR / self._square().width() \
                        and _to_segment(p, *ghost)[0] < NEAR / self._square().width():
                    self.add_line(ghost[0], ghost[1], mv)
                    return
                self.start = self.snap(p)
                self.drag = (e.position(), None)
            else:
                self._finish(self.snap(p, self.start), mv)
        self.update()

    def _finish(self, end, mv):
        start, self.start = self.start, None
        if np.linalg.norm(end - start) * self._square().width() > 6:
            self.add_line(start, end, mv)
        self.update()

    def mouseMoveEvent(self, e):
        p = self.from_px(e.position())
        self.hover = p
        if self.tool == "frame" and self.drag is not None:
            self.drag = (self.drag[0], p)
        else:
            bad = self._bad_at(p)
            self.told.emit(bad[1] if bad else "")
        self.update()

    def mouseReleaseEvent(self, e):
        if self.tool == "frame" and self.drag is not None:
            a, b = self.drag
            self.drag = None
            self._frame(a, b)
        elif self.start is not None and self.drag is not None:
            pressed, _ = self.drag
            self.drag = None
            if (e.position() - pressed).manhattanLength() > 8:           # dragged: that is the whole line
                self._finish(self.snap(self.from_px(e.position()), self.start), "M" if self.tool == "mountain" else "V")
        self.update()

    def leaveEvent(self, _):
        self.hover = None
        self.told.emit("")
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.start is not None:
            self.start = None
            self.update()
        else:
            super().keyPressEvent(e)

    def _frame(self, a, b):
        """The person marked where the paper is in the picture: read it again."""
        if self.picture is None or np.linalg.norm(b - a) < .1 or not self.box:
            return
        x0, y0, x1, y1 = self.box
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        box = (int(x0 + lo[0] * (x1 - x0)), int(y1 - hi[1] * (y1 - y0)), int(x0 + hi[0] * (x1 - x0)), int(y1 - lo[1] * (y1 - y0)))
        from .engine import FigureError
        try:
            self.read(self.picture, box)
        except FigureError as e:
            self.told.emit(str(e))

    # -- paint
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(pen(theme.q("border"), 1))
        p.setBrush(theme.q("surface"))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 12, 12)
        r = self._square()
        if self.picture is not None and self.show_picture and self.box:
            x0, y0, x1, y1 = self.box
            kx, ky = r.width() / max(1, x1 - x0), r.height() / max(1, y1 - y0)
            where = QRectF(r.left() - x0 * kx, r.top() - y0 * ky, self.picture.width() * kx, self.picture.height() * ky)
            p.save()
            p.setClipRect(QRectF(self.rect()).adjusted(3, 3, -3, -3))
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.setOpacity(.85 if self.tool == "frame" else .28)
            p.drawImage(where, self.picture)
            p.restore()
        g = self.grid
        if g:
            p.setPen(pen(theme.q("grid"), 1.4 if g <= 16 else 1.0))
            for k in range(1, g):
                p.drawLine(self.to_px((k / g, 0)), self.to_px((k / g, 1)))
                p.drawLine(self.to_px((0, k / g)), self.to_px((1, k / g)))
        p.setPen(pen(theme.q("line"), 2.2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)
        P = self.pattern.points
        wide = 2.6 if len(self.pattern.edges) < 160 else 1.9
        colours = {"M": MOUNTAIN, "V": VALLEY, "U": theme.q("muted")}
        for a, b, mv in self.pattern.edges:
            if mv != "B":
                p.setPen(pen(colours[mv], wide))
                p.drawLine(self.to_px(P[a]), self.to_px(P[b]))
        for v, _kind, _text in self.problems:
            p.setPen(pen(QColor("#E8890C"), 2.4))
            p.setBrush(QColor(232, 137, 12, 40))
            p.drawEllipse(self.to_px(P[v]), 8, 8)
        for a, b in self._ghosts():
            p.setPen(pen(QColor("#E8890C"), 2.6, "V"))
            p.drawLine(self.to_px(a), self.to_px(b))
        if self.tool in ("erase", "swap") and self.hover is not None:
            k = self.edge_at(self.hover)
            if k is not None:
                a, b, _ = self.pattern.edges[k]
                p.setPen(pen(draw.COLOUR, 7))
                p.drawLine(self.to_px(P[a]), self.to_px(P[b]))
        if self.tool in ("mountain", "valley") and self.hover is not None:
            end = self.snap(self.hover, self.start)
            colour = MOUNTAIN if self.tool == "mountain" else VALLEY
            if self.start is not None:
                p.setPen(pen(colour, 2.6, "V"))
                p.drawLine(self.to_px(self.start), self.to_px(end))
                if self.mirror:
                    p.drawLine(self.to_px(self._mirrored(self.start)), self.to_px(self._mirrored(end)))
            p.setPen(Qt.NoPen)
            p.setBrush(colour)
            p.drawEllipse(self.to_px(end), 4.5, 4.5)
        if self.tool == "frame" and self.drag is not None:
            a, b = self.drag
            p.setPen(pen(draw.COLOUR, 2.4, "V"))
            p.setBrush(QColor(239, 190, 75, 40))
            p.drawPolygon(QPolygonF([self.to_px(q) for q in (a, (b[0], a[1]), b, (a[0], b[1]))]))
        if self.empty() and self.start is None and self.picture is None:
            box = QRectF(r.center().x() - 220, r.center().y() - 50, 440, 100)
            p.setPen(Qt.NoPen)
            p.setBrush(theme.q("surface"))
            p.drawRoundedRect(box, 10, 10)
            p.setPen(theme.q("muted"))
            draw.font(p, 16)
            p.drawText(box, Qt.AlignCenter, "Draw fold lines on the square,\nor open a screenshot of a crease pattern (Ctrl+V pastes).\n"
                       "Red folds are mountains, blue are valleys.")
