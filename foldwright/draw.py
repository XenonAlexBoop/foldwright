"""Painting of patterns, folding states and the finished pose.  Used on screen and in PDFs."""
from __future__ import annotations

import json
import math

import numpy as np
from PySide6.QtCore import QMarginsF, QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import (QImage, QColor, QFont, QPageLayout, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen,
                           QPolygonF)

INK = QColor("#1E2740")
SOFT = QColor("#7A849A")
LINE = QColor("#C9D0DB")
GROUND = QColor("#EDF0F4")
WHITE = QColor("#FFFFFF")
COLOUR = QColor("#EFBE4B")      # the app's accent
PAPER = {"front": QColor("#EFBE4B"), "back": QColor("#FBFAF6")}     # what the person folds with
MOUNTAIN = QColor("#C8321F")
VALLEY = QColor("#1F62B5")


def pen(color, w, style=None):
    p = QPen(QColor(color), w)
    p.setCapStyle(Qt.RoundCap if style is None else Qt.FlatCap)
    p.setJoinStyle(Qt.RoundJoin)
    if style == "M":
        p.setDashPattern([6, 2.2, 1.2, 2.2])
    elif style == "V":
        p.setDashPattern([4, 2.6])
    return p


def font(p, px, bold=False):
    f = QFont(p.font())
    f.setPixelSize(max(1, int(round(px))))
    f.setBold(bold)
    p.setFont(f)


def _edge(c):
    """Outline that shows on both dark and light paper."""
    return c.lighter(190) if c.lightness() < 70 else QColor(INK)


def tint(c, k=0.78):
    return QColor(*(int(v + (255 - v) * k) for v in (c.red(), c.green(), c.blue())))


class Frame:
    """Maps paper coordinates (y up) into a rectangle."""

    def __init__(self, rect, lo, hi, margin=0.0):
        r = rect.adjusted(margin, margin, -margin, -margin)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        size = np.maximum(hi - lo, 1e-9)
        self.k = max(1e-6, min(r.width() / size[0], r.height() / size[1]))
        self.c = r.center()
        self.m = (lo + hi) / 2

    def __call__(self, p):
        return QPointF(self.c.x() + (p[0] - self.m[0]) * self.k, self.c.y() - (p[1] - self.m[1]) * self.k)

    def poly(self, P):
        return QPolygonF([self(q) for q in P])


def _chip(p, at, text, u, fill=WHITE, ink=INK):
    font(p, 13 * u, True)
    w = max(20 * u, p.fontMetrics().horizontalAdvance(text) + 11 * u)
    r = QRectF(at.x() - w / 2, at.y() - 10 * u, w, 20 * u)
    p.setPen(pen(ink, 1.2 * u))
    p.setBrush(fill)
    p.drawRoundedRect(r, 10 * u, 10 * u)
    p.drawText(r, Qt.AlignCenter, text)


def _arrow(p, a, b, u, bow=.28):
    """Curved arrow showing which edge lands where."""
    d = QPointF(b.x() - a.x(), b.y() - a.y())
    c = QPointF((a.x() + b.x()) / 2 + d.y() * bow, (a.y() + b.y()) / 2 - d.x() * bow)
    path = QPainterPath(a)
    path.quadTo(c, b)
    p.setBrush(Qt.NoBrush)
    p.setPen(pen(INK, 2.6 * u))
    p.drawPath(path)
    t = math.atan2(b.y() - c.y(), b.x() - c.x())
    p.setBrush(INK)
    p.setPen(pen(INK, 1 * u))
    p.drawPolygon(QPolygonF([QPointF(b.x() + 2 * u * math.cos(t), b.y() + 2 * u * math.sin(t))] + [
        QPointF(b.x() - 13 * u * math.cos(t + q), b.y() - 13 * u * math.sin(t + q)) for q in (.42, -.42)]))


def _numbers(p, fr, G, unit, u):
    """Line numbers along the bottom and left edges."""
    every = 1 if G <= 16 else 2
    font(p, 10.5 * u)
    p.setPen(INK)
    for q in range(0, G + 1, every):
        a, b = fr((q * unit, 0)), fr((0, q * unit))
        p.drawText(QRectF(a.x() - 14 * u, a.y() + 3 * u, 28 * u, 14 * u), Qt.AlignCenter, str(q))
        p.drawText(QRectF(b.x() - 25 * u, b.y() - 7 * u, 20 * u, 14 * u), Qt.AlignRight | Qt.AlignVCenter, str(q))


def _creases(p, fr, plan, which, w):
    for k in which:
        a, b, mv, _ = plan.creases[k]
        p.setPen(pen({"M": MOUNTAIN, "V": VALLEY}[mv], w, mv))
        p.drawLine(fr(a), fr(b))


def sheet(p, rect, plan, data, u=1.0, thumb=False, limbs=None, seen=()):
    """The open sheet with its grid.  Coordinates are grid lines."""
    G, M = plan.G, plan.G // 2
    fr = SheetFrame(rect, plan, 6 * u if thumb else 28 * u)
    p.setPen(pen(INK, 1.6 * u))
    p.setBrush(tint(PAPER["front"], .86 if limbs else .8))
    p.drawPolygon(fr.poly(plan.corners))
    if limbs:
        for k, tri in enumerate(plan.g.tris):
            limb, spare = plan.region[k]
            if spare or limb not in limbs and limb not in seen:
                continue
            c = QColor(PAPER["front"]) if limb in limbs else tint(PAPER["front"], .62)
            p.setPen(pen(c, .6 * u))
            p.setBrush(c)
            p.drawPolygon(fr.poly(tri))
    n = data.get("grid", 0)
    if n > 1:
        p.setPen(pen(QColor("#A9B1BF"), .8 * u))
        for q in range(1, n):
            v = q * G / n
            for along in (0, 1):
                p.drawLine(*map(fr, plan.across(v, along)))
    if data.get("axis") and plan.axis:
        c = QColor(INK)
        c.setAlphaF(.25)
        p.setPen(pen(c, 8 * u))
        if plan.axis == "book":
            p.drawLine(fr((G / 2, 0)), fr((G / 2, G)))
        else:
            q = M / 2 if plan.turned else 0
            p.drawLine(fr((q, q)), fr((G - q, G - q)))
    for v in data.get("new", []):
        p.setPen(pen(VALLEY, 2.2 * u, "V"))
        for along in (0, 1):
            p.drawLine(*map(fr, plan.across(v, along)))
    if data.get("new"):
        new = data["new"]
        if plan.turned:                                 # each corner lands twice as far in as the crease
            v = new[0]
            for a, b in (((0, M), (2 * v, M)), ((G, M), (G - 2 * v, M)), ((M, 0), (M, 2 * v)), ((M, G), (M, G - 2 * v))):
                if len(new) == 1 and (a[0] == G or a[1] == G):
                    continue                            # once each way is enough
                _arrow(p, fr(a), fr(b), u, .3)
            if 1 < len(new) // 2:
                _arrow(p, fr((0, M)), fr((2 * new[1], M)), u, -.22)
        elif len(new) == 1:
            _arrow(p, fr((0, G * .7)), fr((G, G * .7)), u)
            _arrow(p, fr((G * .3, 0)), fr((G * .3, G)), u)
        else:
            for q, v in enumerate(new[:max(1, min(3, len(new) // 2))]):     # the left edge lands on line 2v
                h = G * (.88 - .16 * q)
                _arrow(p, fr((0, h)), fr((2 * v, h)), u)
            _arrow(p, fr((G, G * .3)), fr((G - 2 * new[0], G * .3)), u, -.28)
            _arrow(p, fr((G * .62, 0)), fr((G * .62, 2 * new[0])), u)
            _arrow(p, fr((G * .74, G)), fr((G * .74, G - 2 * new[0])), u, -.28)
    if data.get("arrow"):
        a, b = data["arrow"]
        p.setPen(pen(VALLEY, 2.6 * u, "V"))
        p.drawLine(*map(fr, data.get("crease", ((0, 0), (G, G)))))
        _arrow(p, fr(a), fr(b), u, .2)
    if data.get("old"):
        _creases(p, fr, plan, data["old"], (1.8 if G <= 16 else 1.2) * u)
    if limbs:
        inside = {v for k, tri in enumerate(plan.g.tris) if plan.region[k][0] in limbs and not plan.region[k][1] for v in tri}
        for (a, b), (mv, _) in plan.g.edges.items():
            if mv in ("M", "V") and a in inside and b in inside:
                p.setPen(pen({"M": MOUNTAIN, "V": VALLEY}[mv], (2.0 if G <= 16 else 1.3) * u))
                p.drawLine(fr(a), fr(b))
    for a, b in data.get("lines", []):
        p.setPen(pen(SOFT, 1.2 * u))
        p.drawLine(fr(a), fr(b))
    for a, b in data.get("now", []):
        p.setPen(pen(VALLEY, 3.2 * u, "V"))
        p.drawLine(fr(a), fr(b))
    if thumb:
        return
    if data.get("numbers"):
        _numbers(p, fr.flat, G, 1, u)
    dots = data.get("dots", [])
    for v in dots:
        p.setPen(Qt.NoPen)
        p.setBrush(INK)
        p.drawEllipse(fr(v), 4.5 * u, 4.5 * u)
    if len(dots) <= 12:
        put = []
        for v in dots:
            c = fr(v)
            for dx, dy in ((24, -13), (-24, -13), (24, 13), (-24, 13), (0, -20), (0, 20), (38, 0), (-38, 0)):
                at = QPointF(c.x() + dx * u, c.y() + dy * u)
                if all(abs(at.x() - o.x()) > 40 * u or abs(at.y() - o.y()) > 21 * u for o in put):
                    break
            put.append(at)
            _chip(p, at, plan.name(v), u)
    if data.get("tips") or limbs:
        for i, n in enumerate(plan.tree.leaves):
            if limbs and not any(k in limbs for _, k in plan.tree.adj[n]):
                continue
            _chip(p, fr(plan.g.points[i]), plan.letter[n], u, INK, WHITE)


class SheetFrame(Frame):
    """Takes grid coordinates and shows the sheet upright, however the grid runs on it.
    flat: the same picture for coordinates on the sheet itself, 0 to G both ways."""

    def __init__(self, rect, plan, margin=0.0):
        super().__init__(rect, (0, 0), (plan.G, plan.G), margin)
        self.flat = Frame(rect, (0, 0), (plan.G, plan.G), margin)
        self.at = plan.at

    def __call__(self, p):
        return super().__call__(self.at(p))


def _clip(a, b, corners):
    """The part of the segment from a to b that lies on the sheet, or (None, None).  corners: counter-clockwise."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi, d = 0.0, 1.0, b - a
    for p, q in zip(corners, corners[1:] + corners[:1]):
        n = np.array([p[1] - q[1], q[0] - p[0]], float)         # points into the sheet
        start, rate = (a - p) @ n, d @ n
        if abs(rate) < 1e-12:
            if start < -1e-9:
                return None, None
            continue
        t = -start / rate
        lo, hi = (max(lo, t), hi) if rate > 0 else (lo, min(hi, t))
    return (a + d * lo, a + d * hi) if hi > lo else (None, None)


def folds(plan, data):
    """The folds a sheet step asks for: [(point on the line, direction, sign of the side that is lifted)]."""
    G, out = plan.G, []
    for axis in (0, 1):
        for v in sorted(data.get("new", ()), key=lambda v: (v > G / 2, abs(v - G / 2) * -1)):
            a, d = np.zeros(2), np.zeros(2)
            a[axis], d[1 - axis] = v, 1
            low = v <= G / 2                            # lift the smaller side
            out.append((a, d, (1 if low else -1) * (1 if axis == 0 else -1), None))
    if data.get("arrow"):
        a, b = (np.array(q, float) for q in data.get("crease", ((0, 0), (G, G))))
        out.append((a, b - a, 1, None))
    for a, b in data.get("now", ()):
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        mid = d[0] * (G / 2 - a[1]) - d[1] * (G / 2 - a[0])     # which side holds the middle
        out.append((a, d, -1 if mid > 0 else 1, (a, b)))
    return out


def folding(p, rect, plan, data, t, u=1.0):
    """One edge after another is folded over, creased and opened again, as seen by the person folding."""
    G, todo = plan.G, folds(plan, data)
    x = min(max(t, 0), .99999) * len(todo)
    a, d, side, part = todo[int(x)]
    x -= int(x)
    d = d / np.linalg.norm(d)
    up = min(1, x / .42) if x < .55 else max(0, (1 - x) / .45)
    turn = math.radians(176) * up * up * (3 - 2 * up)
    n = np.array([-d[1], d[0]]) * side                  # points into the lifted part
    pitch = .5
    stretch = math.sqrt(2) if plan.turned else 1.0      # a square of a turned grid is longer on the sheet

    def eye(q):
        (x, y), z = plan.at(q), q[2] * stretch
        return np.array([x - G / 2, (y - G / 2) * math.cos(pitch) + z * math.sin(pitch), z * math.cos(pitch) - (y - G / 2) * math.sin(pitch)])

    def place(q, lifted):
        h = (np.asarray(q, float) - a) @ n
        if not lifted:
            return eye((*q, 0.0))
        return eye((*(np.asarray(q, float) - n * h + n * h * math.cos(turn)), abs(h) * math.sin(turn) + .001))
    fr = Frame(rect, (-G * .5, -G * .46), (G * .5, G * .62), 18 * u)

    def cut(P, sign):
        """The part of polygon or line P on one side of the fold."""
        out = []
        closed = len(P) > 2
        for i in range(len(P) if closed else len(P) - 1):
            q, r = np.asarray(P[i], float), np.asarray(P[(i + 1) % len(P)], float)
            hq, hr = (q - a) @ n * sign, (r - a) @ n * sign
            if hq >= -1e-9:
                out.append(q)
            if hq * hr < -1e-12:
                out.append(q + (r - q) * hq / (hq - hr))
            if not closed and hr >= -1e-9:
                out.append(r)
        return out
    old = [plan.across(v, along) for along in (0, 1) for v in np.arange(1, data["grid"]) * G / data["grid"]] if data.get("grid", 0) > 1 else []
    old += list(data.get("lines", ()))
    before = todo[:int(t * len(todo))]
    for q, e, _, seg in before:                         # creases made earlier in this step
        old.append(seg or ((q - e * 2 * G), (q + e * 2 * G)))
    light = LIGHT / np.linalg.norm(LIGHT)
    for lifted in (False, True):
        sign = 1 if lifted else -1
        P = cut(plan.corners, sign)
        if len(P) < 3:
            continue
        V = np.array([place(q, lifted) for q in P])
        m = sum(np.cross(V[i] - V[0], V[i + 1] - V[0]) for i in range(1, len(V) - 1))
        front = m[2] > 0
        m = m / (np.linalg.norm(m) + 1e-9) * (1 if front else -1)
        c = tint(PAPER["front"], .35) if front else PAPER["back"]
        k = min(1.0, .72 + .32 * max(0.0, float(m @ light)))
        c = QColor(int(c.red() * k), int(c.green() * k), int(c.blue() * k))
        p.setPen(pen(INK, 1.4 * u))
        p.setBrush(c)
        p.drawPolygon(fr.poly(V))
        p.setPen(pen(c.darker(135), 1.0 * u))
        for b, e in old:
            b, e = _clip(b, e, plan.corners)
            q = cut([b, e], sign) if b is not None else []
            if len(q) > 1:
                p.drawLine(fr(place(q[0], lifted)), fr(place(q[-1], lifted)))
    line = part or _clip(a - d * 2 * G, a + d * 2 * G, plan.corners)
    p.setPen(pen(VALLEY, 2.6 * u))
    p.drawLine(fr(place(line[0], False)), fr(place(line[1], False)))


def length(plan, s):
    """How long a step's animation lasts, in seconds; 0 if it is a still picture."""
    if s.kind == "collapse":
        i = s.data["part"]
        return (6.0 if "gather" in s.data else 8.0) if plan.ready(i) and plan.sim.done[i]["ok"] else 0.0
    if s.kind == "finish" and s.data.get("was"):
        return 1.8
    if s.kind == "sheet":
        n = len(folds(plan, s.data))
        return min(1.5 * n, max(7.0, .55 * n))
    return 0.0


def pattern_part(p, rect, plan, i, u=1.0):
    """The open sheet with the creases of part i picked out; black ones are done already."""
    mesh, parts, G = plan.sim.mesh, plan.sim.parts, plan.G
    fr = SheetFrame(rect, plan, 28 * u)
    p.setPen(pen(INK, 1.6 * u))
    p.setBrush(tint(PAPER["front"], .86))
    p.drawPolygon(fr.poly(plan.corners))
    now = parts[i]["creases"]
    old = np.any([q["creases"] for q in parts[:i]], 0) if i else np.zeros(len(now), bool)
    faint = QColor(INK)
    faint.setAlphaF(.14)
    for chosen in (~now & ~old, old, now):              # this step's creases on top
        for k in np.flatnonzero(chosen & (np.array(mesh.sign) != 0)):
            a, b = (mesh.verts[v] for v in mesh.hinges[k][:2])
            if now[k]:
                mv = "M" if mesh.sign[k] < 0 else "V"
                p.setPen(pen(MOUNTAIN if mv == "M" else VALLEY, (2.6 if G <= 16 else 1.8) * u, mv))
            else:
                p.setPen(pen(INK if old[k] else faint, (1.3 if old[k] else 1.0) * u))
            p.drawLine(fr(a), fr(b))
    if plan.gridded:
        _numbers(p, fr.flat, G, 1, u)
    for j, n in enumerate(plan.tree.leaves if plan.tree else ()):
        _chip(p, fr(plan.g.points[j]), plan.letter[n], u, INK, WHITE)


def square(p, rect, plan, u=1.0):
    w, h = plan.sheet
    s = min(w, h)
    fr = Frame(rect, (0, 0), (w, h), 30 * u)
    p.setPen(pen(INK, 1.6 * u))
    p.setBrush(tint(PAPER["front"], .8))
    p.drawPolygon(fr.poly([(0, 0), (w, 0), (w, h), (0, h)]))
    p.setBrush(QColor("#DCE1E8"))
    p.drawPolygon(fr.poly([(0, s), (s, s), (s, h), (0, h)] if h > w else [(s, 0), (w, 0), (w, s), (s, s)]))
    p.setPen(pen(VALLEY, 2.6 * u, "V"))
    p.drawLine(fr((0, 0)), fr((s, s)))
    _arrow(p, fr((s * .55, 0)), fr((0, s * .55)), u, -.2) if h > w else _arrow(p, fr((0, s * .55)), fr((s * .55, 0)), u, .2)


def layers(p, rect, plan, data, u=1.0, thumb=False):
    W, H = plan.paper
    two = data["after"] is not None and not thumb
    gap = 46 * u
    w = (rect.width() - gap) / 2 if two else rect.width()
    panels = [(QRectF(rect.x(), rect.y(), w, rect.height()), data["before"], True)]
    if two:
        panels.append((QRectF(rect.x() + w + gap, rect.y(), w, rect.height()), data["after"], False))
    for r, stack, first in panels:
        fr = Frame(r, (-.03, -.03 * H), (W * 1.03, H * 1.03), 24 * u)
        for poly, up in reversed(stack):
            p.setPen(pen(INK, 1.3 * u))
            p.setBrush(PAPER["front" if up else "back"])
            p.drawPolygon(fr.poly(poly))
        if first and data["a"] is not None:
            a, b = np.asarray(data["a"]), np.asarray(data["b"])
            d = (b - a) / np.linalg.norm(b - a)
            n = np.array([d[1], -d[0]])                 # side that folds away
            half = QPainterPath()
            half.addPolygon(fr.poly([a - d * 5, b + d * 5, b + d * 5 + n * 5, a - d * 5 + n * 5]))
            half.closeSubpath()
            for poly, _ in stack:
                q = QPainterPath()
                q.addPolygon(fr.poly(poly))
                q.closeSubpath()
                p.fillPath(q.intersected(half), QColor(30, 39, 64, 70))
            p.setPen(pen(MOUNTAIN, 3 * u, "M"))
            p.drawLine(fr(a - d * .03), fr(b + d * .03))
        if first and data["a"] is not None and not thumb:
            _numbers(p, fr, plan.G, 1 / plan.G, u)
            for q in data.get("dots", []):
                p.setPen(Qt.NoPen)
                p.setBrush(INK)
                p.drawEllipse(fr(q), 4 * u, 4 * u)
    if two:
        c = QPointF(rect.center())
        p.setPen(pen(INK, 2.4 * u))
        p.drawLine(QPointF(c.x() - 14 * u, c.y()), QPointF(c.x() + 13 * u, c.y()))
        p.drawPolyline(QPolygonF([QPointF(c.x() + 5 * u, c.y() - 7 * u), QPointF(c.x() + 14 * u, c.y()),
                                  QPointF(c.x() + 5 * u, c.y() + 7 * u)]))


FAST = False                    # draw quickly while something moves
LIGHT = np.array([-.42, .62, .66])


def _raster(P, T, lift, W, H):
    """Depth and triangle seen at every pixel.  P: corners in pixels, T: with their depth."""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    Z = np.full((H, W), -1e9)
    I = np.full((H, W), -1, np.int32)
    for k in np.flatnonzero(np.linalg.norm(n, axis=1) > 1e-9):
        (x0, y0), (x1, y1), (x2, y2) = P[k]
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(det) < 1e-6:
            continue
        i0, i1 = max(0, int(min(x0, x1, x2))), min(W, int(max(x0, x1, x2)) + 2)
        j0, j1 = max(0, int(min(y0, y1, y2))), min(H, int(max(y0, y1, y2)) + 2)
        if i0 >= i1 or j0 >= j1:
            continue
        x = np.arange(i0, i1) + .5 - x0
        y = (np.arange(j0, j1) + .5 - y0)[:, None]
        l1 = (x * (y2 - y0) - y * (x2 - x0)) / det
        l2 = (y * (x1 - x0) - x * (y1 - y0)) / det
        e = -1e-3
        z = T[k, 0, 2] + l1 * (T[k, 1, 2] - T[k, 0, 2]) + l2 * (T[k, 2, 2] - T[k, 0, 2]) + lift[k]
        win = (l1 >= e) & (l2 >= e) & (l1 + l2 <= 1 - e) & (z > Z[j0:j1, i0:i1])
        Z[j0:j1, i0:i1][win] = z[win]
        I[j0:j1, i0:i1][win] = k
    return Z, I


def _samples(Z, P, z, along, mountain, eps):
    """Pixels of creases that nothing hides.  P: ends in pixels (n x 2 x 2), z: their depths, along: distance
    along each line on the sheet at its ends, in grid squares, so that the dashes run on from piece to piece."""
    H, W = Z.shape
    count = np.linalg.norm(P[:, 1] - P[:, 0], axis=1).astype(int) * 2 + 2
    k = np.repeat(np.arange(len(P)), count)
    f = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)) / np.repeat(count - 1, count)
    xy = P[k, 0] + (P[k, 1] - P[k, 0]) * f[:, None]
    depth = z[k, 0] + (z[k, 1] - z[k, 0]) * f
    s = along[k, 0] + (along[k, 1] - along[k, 0]) * f
    # mountains dash and dot, valleys dash, as on the flat pattern
    on = np.where(mountain[k], ((s % .9) < .45) | ((s % .9 > .6) & (s % .9 < .72)), (s % .6) < .4)
    x, y = xy[:, 0].astype(int), xy[:, 1].astype(int)
    on &= (x >= 1) & (y >= 1) & (x < W - 1) & (y < H - 1)
    k, x, y, depth = k[on], x[on], y[on], depth[on]
    low = np.min([Z[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
    seen = depth >= low - eps
    return k[seen], x[seen], y[seen]


def paper(p, rect, tris, face, u=1.0, margin=42.0, white=None, dim=(), lines=True, box=None, tally=None, layer=None, creases=None):
    """Draw triangles as real paper with hidden surfaces removed.

    tris: (n, 3, 3) already turned towards the viewer, counter-clockwise on the front.
    face: facet number of each triangle; lines appear where facets meet.  white: per triangle, whether it shows the
    other colour.  dim: triangles to fade.
    box: the part of the plane to show, else all of it.  layer: for flat-folded paper, where each triangle lies
    in the stack (see GridPattern.layer), which decides what shows where layers touch.  Returns the Frame, for labels.
    """
    T = np.asarray(tris, float)
    face = np.asarray(face)
    lo, hi = box or (T[:, :, :2].min((0, 1)), T[:, :, :2].max((0, 1)))
    fr = Frame(rect, lo, hi, margin * u)
    dev = p.device().devicePixelRatioF() * max(abs(p.transform().m11()), .2)
    q = min(1.0, 620 / max(rect.width(), rect.height())) if FAST else max(1.0, min(4.0, 2 * dev, math.sqrt(4e6 / max(1.0, rect.width() * rect.height()))))
    W, H = max(2, int(rect.width() * q)), max(2, int(rect.height() * q))
    a, b = fr(np.zeros(2)), fr(np.ones(2))
    sx, sy = (b.x() - a.x()) * q, (b.y() - a.y()) * q
    P = np.stack([(a.x() - rect.x()) * q + T[:, :, 0] * sx, (a.y() - rect.y()) * q + T[:, :, 1] * sy], 2)
    # only the part of the picture that holds paper
    pad = int(6 * q * u) + 3
    x_off, y_off = (max(0, int(v) - pad) for v in P.min((0, 1)))
    W, H = max(2, min(W, int(P[:, :, 0].max()) + pad) - x_off), max(2, min(H, int(P[:, :, 1].max()) + pad) - y_off)
    P = P - np.array([x_off, y_off])
    part = QRectF(rect.x() + x_off / q, rect.y() + y_off / q, W / q, H / q)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    size = np.linalg.norm(n, axis=1)
    n = n / (size[:, None] + 1e-12)
    span = float((hi - lo).max())
    # Equal depths: always the same winner, so nothing flickers.  This must stay far below one layer of
    # a thick stack (there can be hundreds), or it would decide what shows instead of the stack.
    lift = face % 97 * span * 1e-10
    if layer is not None:                               # touching layers: the one really on top
        lift = lift + span * .012 * np.asarray(layer) * n[:, 2]
    Z, I = _raster(P, T, lift, W, H)
    if tally is not None:                               # how much of the picture shows the back of the paper
        seen = I[I >= 0]
        tally.append(float((n[seen, 2] < 0).mean()) if len(seen) else 0.0)
        return fr
    light = LIGHT / np.linalg.norm(LIGHT)
    up = np.where(n[:, 2:3] < 0, -n, n)
    glow = np.clip(up @ light, 0, 1)
    shade = .64 + .42 * glow
    col = np.zeros((len(T) + 1, 4), np.float32)
    rgb = {s: np.array([PAPER[s].red(), PAPER[s].green(), PAPER[s].blue()], np.float32) for s in ("front", "back")}
    for k in range(len(T)):
        c = rgb["front" if (n[k, 2] > 0) != (white is not None and bool(white[k])) else "back"]
        c = c * shade[k] if shade[k] <= 1 else c + (255 - c) * (shade[k] - 1)
        col[k, :3] = c * .35 + 255 * .65 if k in dim else c
        col[k, 3] = 255
    img = col[I]
    # soft shadow where one layer passes over another
    s = max(1, int(round(3.0 * q * u)))
    dark = np.zeros((H, W), np.float32)
    for dx, dy in ((-s, 0), (0, -s), (-s, -s), (s, 0), (0, s)):
        step_ = np.roll(Z, (-dy, -dx), (0, 1)) - Z
        dark += np.clip(step_ / (span * .06), 0, 1) * (np.roll(I, (-dy, -dx), (0, 1)) >= 0)
    img[:, :, :3] *= (1 - .16 * np.clip(dark, 0, 1.6) * (I >= 0))[:, :, None]
    if lines:
        F = np.where(I >= 0, np.append(face, -1)[I], -1)
        edge, rim = np.zeros((H, W), bool), np.zeros((H, W), bool)
        for ax in (0, 1):
            G = np.roll(F, 1, ax)
            Y = np.roll(Z, 1, ax)
            edge |= F != G
            rim |= (F != G) & (np.abs(Z - Y) > span * .02)
        edge[0] = edge[:, 0] = rim[0] = rim[:, 0] = False
        w = max(1, int(round(q * u * .75)))
        for m, k in ((edge, .74), (rim, .42)):
            for _ in range(w - 1 if m is edge else w):
                m = m | np.roll(m, 1, 0) | np.roll(m, 1, 1)
            hit = m & (I >= 0)
            img[hit, :3] *= k
            if m is not edge:
                out = m & (I < 0)
                img[out] = (70, 58, 40, 255)
    if creases is not None:                             # (ends n x 2 x 3, distance along n x 2, mountain n)
        E, along, mountain = creases
        ends = np.stack([(a.x() - rect.x()) * q + E[:, :, 0] * sx - x_off, (a.y() - rect.y()) * q + E[:, :, 1] * sy - y_off], 2)
        k, x, y = _samples(Z, ends, E[:, :, 2], along, mountain, .06)
        r = max(1.0, 1.5 * q * u)
        for dx in range(-int(r), int(r) + 1):
            for dy in range(-int(r), int(r) + 1):
                if dx * dx + dy * dy <= r * r + .5:
                    for mv, colour in ((True, MOUNTAIN), (False, VALLEY)):
                        m = mountain[k] == mv
                        img[np.clip(y[m] + dy, 0, H - 1), np.clip(x[m] + dx, 0, W - 1)] = (*QColor(colour).getRgb()[:3], 255)
    buf = np.ascontiguousarray(img[:, :, [2, 1, 0, 3]].clip(0, 255).astype(np.uint8))
    im = QImage(buf.data, W, H, 4 * W, QImage.Format_ARGB32).copy()
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    if q > dev:
        im = im.scaled(int(W * dev / q), int(H * dev / q), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    p.drawImage(part, im)
    return fr


def _labels(p, fr, rect, spots, u):
    """Letters at the tips: spots is [(tip on screen, direction away from the paper, text)]."""
    put = []
    for at, d, text in spots:
        base = math.atan2(d[1], d[0])
        c = fr(at)
        half = (5 + 3.7 * len(text)) * u
        first = None
        for far, turn in ((f, a) for f in (18, 31, 44, 57) for a in (0, .8, -.8, 1.5, -1.5)):
            spot = QPointF(c.x() + math.cos(base + turn) * (far + (half - 9 * u) / u * abs(math.cos(base + turn))) * u, c.y() - math.sin(base + turn) * far * u)
            first = first or spot
            inside = rect.adjusted(half, 9 * u, -half, -9 * u).contains(spot)
            if inside and all(abs(spot.x() - o.x()) > half + w + 3 * u or abs(spot.y() - o.y()) > 20 * u for o, w in put):
                break
        else:
            spot = first
        put.append((spot, half))
        _chip(p, spot, text, u, INK, WHITE)


def _moment(times, shapes, t):
    """The shape at time t, part way between two that the simulation went through."""
    k = int(np.searchsorted(times, t))
    if k <= 0 or k >= len(shapes):
        return shapes[min(max(k, 0), len(shapes) - 1)]
    f = (t - times[k - 1]) / max(1e-9, times[k] - times[k - 1])
    return shapes[k - 1] + (shapes[k] - shapes[k - 1]) * f


FINISH_SPIN, STAND_SPIN = (-0.32, 0.16), (0.4, -0.52)


def spin_of(plan, s):
    """The angle a step's picture is first seen from."""
    if s.kind == "collapse":
        return (0.0, .62)                   # not turned, seen from a little in front of straight above
    if s.kind != "finish":
        return (-0.5, 0.95)
    return STAND_SPIN if s.data.get("slim", 2.0) > 2 else FINISH_SPIN


def finished(p, rect, plan, spin=None, u=1.0, thumb=False, labels=True, done=None, mark=None, slim=2.0, was=None, t=1.0):
    """The folded paper in the pose of the drawing.  was: (done, slim) of the step before; t runs from there to here."""
    spin = spin or (STAND_SPIN if slim > 2 else FINISH_SPIN)
    T, limb, face, tips = plan.shape(done, slim)
    lo, hi = T.min((0, 1)), T.max((0, 1))
    if was:
        old = plan.shape(*was)[0]
        lo, hi = np.minimum(lo, old.min((0, 1))), np.maximum(hi, old.max((0, 1)))
        if t < 1:
            f = t * t * (3 - 2 * t)
            end = (len(plan.model.moves) if done is None else done, slim)
            T, limb, face, tips = plan.shape(*(a + (b - a) * f for a, b in zip(was, end)))
    centre = (lo + hi) / 2
    yaw, pitch = spin
    Ry = np.array([[math.cos(yaw), 0, -math.sin(yaw)], [0, 1, 0], [math.sin(yaw), 0, math.cos(yaw)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    R = Rx @ Ry
    Q = (T - centre) @ R.T
    white = {plan.tree.limb_between(n, plan.tree.adj[n][0][0]) for n in plan.tree.leaves if n in plan.flip}
    swap = np.isin(limb, list(white)) if white else None      # by triangle: one facet can run through many limbs
    dim = np.flatnonzero(~np.isin(limb, list(mark))) if mark is not None else ()
    box = None
    if was:                                             # one scale for the whole movement
        C = (np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - centre) @ R.T
        box = C[:, :2].min(0), C[:, :2].max(0)
    fr = paper(p, rect, Q, face, u, 8 if thumb else 46, swap, set(dim.tolist()) if len(dim) else (), box=box,
               layer=getattr(plan.g, "layer", None))
    if thumb or not labels:
        return
    spots = []
    for n in plan.tree.leaves:
        at = (R @ (tips[n] - centre))[:2]
        k = plan.tree.adj[n][0][1]
        spots.append((at, at - Q[limb == k][:, :, :2].mean((0, 1)), plan.tree.names.get(n) or plan.letter[n]))
    _labels(p, fr, rect, spots, u)


def back_showing(plan):
    """Share of the finished figure where the back of the paper shows, over a few views."""
    T, _, face, _ = plan.shape(None, plan.pose)
    im = QImage(260, 200, QImage.Format_RGB32)
    p, out = QPainter(im), []
    for yaw, pitch in (STAND_SPIN if plan.pose > 2 else FINISH_SPIN, (0, 0), (-.6, -.5)):
        Ry = np.array([[math.cos(yaw), 0, -math.sin(yaw)], [0, 1, 0], [math.sin(yaw), 0, math.cos(yaw)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
        paper(p, QRectF(0, 0, 260, 200), (T - T.mean((0, 1))) @ (Rx @ Ry).T, face, 1.0, 6, tally=out,
              layer=getattr(plan.g, "layer", None))
    p.end()
    return sum(out) / len(out)


def step(p, rect, plan, s, u=1.0, t=1.0, spin=None):
    """Picture of a step.  t: 0 to 1 through its animation; 1 is the picture that stays."""
    d = s.data
    if s.kind == "sheet":
        folding(p, rect, plan, d, t, u) if t < 1 else sheet(p, rect, plan, d, u)
    elif s.kind == "square":
        square(p, rect, plan, u)
    elif s.kind == "layers":
        layers(p, rect, plan, d, u)
    elif s.kind in ("cp", "flat"):
        from . import patternplan
        patternplan.step(p, rect, plan, s, u)
    elif s.kind == "collapse" and plan.part(d["part"])["ok"]:
        from . import table
        table.picture(p, rect, plan, d["part"], t, spin, u, data=d)
    elif s.kind == "collapse":
        pattern_part(p, rect, plan, d["part"], u)
    elif s.kind == "finish":
        finished(p, rect, plan, spin or spin_of(plan, s), u, done=d.get("done"), mark=d.get("mark"), slim=d.get("slim", 2.0), was=d.get("was"), t=t)


# ------------------------------------------------------------------ files

def _pdf(path, size_mm=None):
    w = QPdfWriter(str(path))
    w.setResolution(300)
    w.setPageSize(QPageSize(QPageSize.A4) if size_mm is None else QPageSize(QSizeF(*size_mm), QPageSize.Millimeter))
    w.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Millimeter)
    w.setCreator("Foldwright")
    return w


def save_tutorial(path, plan, name=""):
    """Three steps to an A4 page, headed with the model's name."""
    w = _pdf(path)
    p = QPainter()
    if not p.begin(w):
        raise OSError("The file couldn't be written. Is it open in another program?")
    try:
        p.setRenderHint(QPainter.Antialiasing)
        mm = 300 / 25.4
        u = mm * 25.4 / 120
        top, height = 26, 85
        for k, s in enumerate(plan.steps):
            row = k % 3
            if row == 0:
                if k:
                    w.newPage()
                p.setPen(INK)
                font(p, 5.2 * mm, True)
                p.drawText(QRectF(15 * mm, 10 * mm, 150 * mm, 9 * mm), Qt.AlignLeft | Qt.AlignVCenter, name or plan.title)
                font(p, 3.2 * mm)
                p.drawText(QRectF(150 * mm, 10 * mm, 45 * mm, 9 * mm), Qt.AlignRight | Qt.AlignVCenter,
                           f"Page {k // 3 + 1} of {-(-len(plan.steps) // 3)}")
            y = (top + row * (height + 3)) * mm
            if s.kind == "collapse" and plan.part(s.data["part"])["ok"]:
                from . import table                     # paper can't move: show before and after
                half = (height - 2) / 2
                for q, t in enumerate((.2, 1.0)):
                    table.picture(p, QRectF(15 * mm, y + q * (half + 2) * mm, 88 * mm, half * mm), plan, s.data["part"], t, None, u, False,
                                  s.data)
            else:
                step(p, QRectF(15 * mm, y, 88 * mm, height * mm), plan, s, u)
            p.setPen(INK)
            font(p, 4.4 * mm, True)
            box = QRectF(110 * mm, y + 5 * mm, 85 * mm, height * mm)
            r = p.boundingRect(box, Qt.TextWordWrap, f"{k + 1}. {s.title}")
            p.drawText(box, Qt.TextWordWrap, f"{k + 1}. {s.title}")
            px = 3.5 * mm
            body = QRectF(110 * mm, r.bottom() + 2 * mm, 85 * mm, y + height * mm - r.bottom() - 2 * mm)
            font(p, px)
            while p.boundingRect(body, Qt.TextWordWrap, s.text).height() > body.height() and px > 2.4 * mm:
                px *= .95
                font(p, px)
            p.drawText(body, Qt.TextWordWrap, s.text)
    finally:
        p.end()


STEP_TINTS = ("#ffe3a3", "#cdeacb", "#cfe2f7", "#f7d3da", "#e3d6f5", "#ccecec", "#f5dcc4", "#e4e8b8")


def step_areas(plan):
    """[(tutorial step, the triangles of the sheet that belong to it)] for every connected area."""
    mesh = plan.sim.mesh
    part = {}
    closing = [(n, s) for n, s in enumerate(plan.steps, 1) if s.kind == "collapse" and "gather" not in s.data]
    for _, s in closing:
        for h in np.flatnonzero(plan.sim.parts[s.data["part"]]["creases"]):
            if mesh.sign[h]:
                part[frozenset(mesh.hinges[h][:2])] = s.data["part"]
    sides = [[frozenset((t[q], t[(q + 1) % 3])) for q in range(3)] for t in (tuple(int(v) for v in t) for t in mesh.tris)]
    beside = {}
    for k, edges in enumerate(sides):
        for e in edges:
            beside.setdefault(e, []).append(k)
    owner = {}
    for k, edges in enumerate(sides):
        got = [part[e] for e in edges if e in part]
        if got:
            owner[k] = max(sorted(set(got)), key=got.count)
    left = True
    while left:                                             # the rest goes with a neighbour
        left = False
        for k, edges in enumerate(sides):
            if k not in owner:
                near = [owner[j] for e in edges for j in beside[e] if j in owner]
                if near:
                    owner[k], left = near[0], True
    number = {s.data["part"]: n for n, s in closing}
    out, seen = [], set()
    for k in sorted(owner):
        if k in seen:
            continue
        area, todo = [], [k]
        seen.add(k)
        while todo:
            a = todo.pop()
            area.append(a)
            for e in sides[a]:
                for j in beside[e]:
                    if j not in seen and owner.get(j) == owner[k]:
                        seen.add(j)
                        todo.append(j)
        out.append((number[owner[k]], area))
    return out


def _tint_steps(p, fr, plan):
    mesh = plan.sim.mesh
    first = min(n for n, _ in step_areas(plan))
    p.setPen(Qt.NoPen)
    for n, area in step_areas(plan):
        p.setBrush(QColor(STEP_TINTS[(n - first) % len(STEP_TINTS)]))
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        for k in area:
            P = [fr(mesh.verts[v]) for v in mesh.tris[k]]
            path.addPolygon(QPolygonF(P + P[:1]))
        p.drawPath(path)


def _step_numbers(p, fr, plan, mm):
    """One number in every area, in the middle of it as nearly as the lines allow."""
    mesh = plan.sim.mesh
    V = np.asarray(mesh.verts, float)
    for n, area in step_areas(plan):
        T = V[np.array([mesh.tris[k] for k in area])]
        u, v = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        size = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
        if size.sum() < 1.5:                                # a sliver: its colour says enough
            continue
        mid = T.mean(1)
        centre = (mid * size[:, None]).sum(0) / size.sum()
        big = np.flatnonzero(size > .5 * size.max())
        at = fr(mid[big[np.linalg.norm(mid[big] - centre, axis=1).argmin()]])
        radius = 3.4 * mm
        p.setPen(pen(INK, .3 * mm))
        p.setBrush(WHITE)
        p.drawEllipse(at, radius, radius)
        font(p, 3.6 * mm, True)
        p.drawText(QRectF(at.x() - radius, at.y() - radius, 2 * radius, 2 * radius), Qt.AlignCenter, str(n))


def save_template(path, plan, numbers=False):
    """Crease pattern at true size.  numbers: colour and number the areas each step of the closing folds.
    Returns the page size in mm."""
    W, H = plan.paper_cm[0] * 10, plan.paper_cm[1] * 10
    page = (210, 297) if W <= 200 and H <= 275 else (W + 20, H + 30)
    w = _pdf(path, page)
    p = QPainter()
    if not p.begin(w):
        raise OSError("The file couldn't be written. Is it open in another program?")
    try:
        p.setRenderHint(QPainter.Antialiasing)
        mm = 300 / 25.4
        x0, y0 = (page[0] - W) / 2 * mm, 8 * mm
        G = plan.G
        fr = SheetFrame(QRectF(x0, y0, W * mm, H * mm), plan)
        if numbers:
            _tint_steps(p, fr, plan)
        p.setPen(pen(LINE, .12 * mm))
        for q in range(1, G if plan.gridded else 1):
            for along in (0, 1):
                p.drawLine(*map(fr, plan.across(q, along)))
        p.setPen(pen(INK, .25 * mm))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(fr.poly(plan.corners))
        _creases(p, fr, plan, range(len(plan.creases)), .28 * mm)
        if numbers:
            _step_numbers(p, fr, plan, mm)
        p.setPen(INK)
        font(p, 3 * mm)
        p.drawText(QRectF(x0, y0 + (H + 2) * mm, W * mm, 12 * mm), Qt.TextWordWrap,
                   f"Print at 100% (not “fit to page”). The outer square must measure {plan.paper_cm[0]:g} × {plan.paper_cm[1]:g} cm. "
                   "Red dash-dot: mountain. Blue dashed: valley."
                   + (" Grey grid lines stay flat." if plan.gridded else "")
                   + (" Each colour is one step of closing the base; the number is that step in the tutorial." if numbers else ""))
    finally:
        p.end()
    return page


def save_fold(path, plan):
    """The crease pattern in the open FOLD format (opens in Origami Simulator)."""
    if hasattr(plan, "fold_data"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(plan.fold_data(), f)
        return
    g = plan.g
    V = sorted({v for tri in g.tris for v in tri})
    ix = {v: k for k, v in enumerate(V)}
    data = {"file_spec": 1.1, "file_creator": "Foldwright", "file_classes": ["singleModel"], "frame_classes": ["creasePattern"],
            "vertices_coords": [[c / g.G for c in g.at(v)] for v in V],
            "edges_vertices": [[ix[a], ix[b]] for a, b in g.edges],
            "edges_assignment": [mv for mv, _ in g.edges.values()],
            "faces_vertices": [[ix[v] for v in tri] for tri in g.tris]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
