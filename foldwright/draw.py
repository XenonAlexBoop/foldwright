"""Painting of patterns, folding states and the finished pose.  Used on screen and in PDFs."""
from __future__ import annotations

import json
import math

import numpy as np
from PySide6.QtCore import QMarginsF, QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QPageLayout, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen,
                           QPolygonF)

INK = QColor("#1E2740")
SOFT = QColor("#7A849A")
LINE = QColor("#C9D0DB")
GROUND = QColor("#EDF0F4")
WHITE = QColor("#FFFFFF")
COLOUR = QColor("#EFBE4B")      # coloured side of the paper
BACK = QColor("#FBFAF6")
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


def pattern(p, rect, plan, data, u=1.0, thumb=False):
    cp = plan.cp
    W, H = plan.paper
    fr = Frame(rect, (0, 0), (W, H), 8 * u if thumb else 34 * u)
    p.setPen(pen(LINE if not thumb else SOFT, 1.0 * u))
    p.setBrush(QColor("#DCE1E8"))
    p.drawPolygon(fr.poly([(0, 0), (W, 0), (W, H), (0, H)]))
    p.setBrush(QColor("#FFF6DD"))
    p.setPen(pen(INK, (1.0 if thumb else 1.8) * u))
    p.drawPolygon(fr.poly(cp.corners))
    show, now = data.get("show", set()), data.get("now", set())
    for k, c in enumerate(cp.creases):
        if k not in show and k not in now:
            continue
        old = bool(now) and k not in now
        col = {"M": MOUNTAIN, "V": VALLEY, "F": SOFT}[c["mv"]]
        if old:
            col = QColor(col)
            col.setAlphaF(0.35)
        w = (0.9 if thumb else 1.1 if old else 3.0 if now else 1.9) * u
        p.setPen(pen(col, w, c["mv"] if not thumb and c["mv"] != "F" else None))
        p.drawLine(fr(cp.flat[c["a"]]), fr(cp.flat[c["b"]]))
    if thumb:
        return
    for v in data.get("marks", []) + data.get("dots", []):
        p.setPen(Qt.NoPen)
        p.setBrush(INK)
        p.drawEllipse(fr(cp.flat[v]), 4 * u, 4 * u)
    mode = data.get("labels", "none")
    if mode == "all":
        active = {v for k in now for v in (cp.creases[k]["a"], cp.creases[k]["b"])}
        for v in active:
            if v not in plan.rim and v in plan.label:
                q = fr(cp.flat[v])
                p.setPen(Qt.NoPen)
                p.setBrush(INK)
                p.drawEllipse(q, 3 * u, 3 * u)
                _chip(p, _clear_spot(plan, fr, v, active, u), plan.label[v], u)
    if mode in ("all", "corners"):
        mid = cp.corners.mean(0)
        for i, v in plan.vert.items():
            d = cp.corners[i] - mid
            d = d / (np.linalg.norm(d) + 1e-9)
            q = fr(cp.corners[i])
            _chip(p, QPointF(q.x() + d[0] * 17 * u, q.y() - d[1] * 17 * u), plan.label[v], u, INK, WHITE)
            if mode == "corners" and plan.tree.name(plan.tree.leaves[i]):
                font(p, 12 * u)
                p.setPen(INK)
                p.drawText(QRectF(q.x() - d[0] * 34 * u - 60 * u, q.y() + d[1] * 34 * u - 9 * u, 120 * u, 18 * u),
                           Qt.AlignCenter, plan.tree.name(plan.tree.leaves[i]))


def _clear_spot(plan, fr, v, active, u):
    """Direction around a point that is farthest from the creases and other points near it."""
    cp, q = plan.cp, fr(plan.cp.flat[v])
    dirs = []
    for c in cp.creases:
        if v in (c["a"], c["b"]):
            w = c["b"] if c["a"] == v else c["a"]
            t = fr(cp.flat[w])
            dirs.append(math.atan2(t.y() - q.y(), t.x() - q.x()))
    others = [fr(cp.flat[w]) for w in active if w != v]
    best = None
    for k in range(16):
        a = k * math.tau / 16
        gap = min((abs((a - d + math.pi) % math.tau - math.pi) for d in dirs), default=3)
        at = QPointF(q.x() + 18 * u * math.cos(a), q.y() + 18 * u * math.sin(a))
        crowd = min((math.hypot(at.x() - o.x(), at.y() - o.y()) for o in others), default=99 * u)
        score = min(gap, 1.0) + min(crowd / (24 * u), 1.6)
        if best is None or score > best[0]:
            best = (score, at)
    return best[1]


def layers(p, rect, plan, data, u=1.0, thumb=False):
    W, H = plan.paper
    two = data["after"] is not None and not thumb
    gap = 46 * u
    w = (rect.width() - gap) / 2 if two else rect.width()
    panels = [(QRectF(rect.x(), rect.y(), w, rect.height()), data["before"], True)]
    if two:
        panels.append((QRectF(rect.x() + w + gap, rect.y(), w, rect.height()), data["after"], False))
    for r, stack, first in panels:
        fr = Frame(r, (-.03, -.03 * H), (W * 1.03, H * 1.03), 10 * u)
        for poly, up in reversed(stack):
            p.setPen(pen(INK, 1.3 * u))
            p.setBrush(COLOUR if up else BACK)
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
        if data.get("target") is not None and not data.get("done"):
            c = QColor(INK)
            c.setAlphaF(.55)
            p.setPen(pen(c, 1.1 * u))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(fr.poly(data["target"]))
    if two:
        c = QPointF(rect.center())
        p.setPen(pen(INK, 2.4 * u))
        p.drawLine(QPointF(c.x() - 14 * u, c.y()), QPointF(c.x() + 13 * u, c.y()))
        p.drawPolyline(QPolygonF([QPointF(c.x() + 5 * u, c.y() - 7 * u), QPointF(c.x() + 14 * u, c.y()),
                                  QPointF(c.x() + 5 * u, c.y() + 7 * u)]))


def solid(p, rect, plan, t, spin=(-0.5, 0.95), u=1.0, labels=True):
    """The paper part-way through the collapse; t runs 0 (flat) to 1 (base)."""
    cp, frames = plan.cp, plan.frames()
    x = min(max(t, 0), 1) * (len(frames) - 1)
    i = min(int(x), len(frames) - 2)
    P = frames[i] * (1 - (x - i)) + frames[i + 1] * (x - i)
    yaw, pitch = spin
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(pitch), math.sin(pitch)], [0, -math.sin(pitch), math.cos(pitch)]])
    # screen x right, y up, depth towards the viewer
    Q = (P - (P.max(0) + P.min(0)) / 2) @ Rz.T @ Rx.T
    lo, hi = Q[:, :2].min(0), Q[:, :2].max(0)
    grow = np.maximum(.4 - (hi - lo), 0) / 2
    fr = Frame(rect, lo - grow, hi + grow, 42 * u)
    light = np.array([-.35, .5, .8])
    light = light / np.linalg.norm(light)

    def depth(k):                                       # where layers touch, the outside is in front
        V = Q[cp.faces[k]]
        n = sum(np.cross(V[j] - V[0], V[j + 1] - V[0]) for j in range(1, len(V) - 1))
        return V[:, 2].mean() + (.02 if n[2] > 0 else 0)

    order = sorted(range(len(cp.faces)), key=depth)
    for k in order:
        f = cp.faces[k]
        V = Q[f]
        n = sum(np.cross(V[j] - V[0], V[j + 1] - V[0]) for j in range(1, len(f) - 1))
        L = np.linalg.norm(n)
        if L < 1e-10:
            continue
        n = n / L
        base = COLOUR if n[2] > 0 else BACK
        s = 0.72 + 0.28 * abs(float(n @ light))
        col = QColor(int(base.red() * s), int(base.green() * s), int(base.blue() * s))
        poly = QPolygonF([fr(q) for q in V])
        p.setPen(pen(col, .8 * u))
        p.setBrush(col)
        p.drawPolygon(poly)
        for a, b in zip(f, f[1:] + f[:1]):
            mv, role = cp.edges[min(a, b), max(a, b)]
            if role == "contour" or mv == "F":
                continue
            c = QColor({"M": MOUNTAIN, "V": VALLEY, "B": INK}[mv])
            p.setPen(pen(c, (1.6 if mv == "B" else 1.1) * u))
            p.drawLine(fr(Q[a]), fr(Q[b]))
    if labels:
        mid = np.mean([Q[v] for v in plan.vert.values()], axis=0)
        for i, v in plan.vert.items():
            d = Q[v][:2] - mid[:2]
            d = d / (np.linalg.norm(d) + 1e-9)
            q = fr(Q[v])
            _chip(p, QPointF(q.x() + d[0] * 18 * u, q.y() - d[1] * 18 * u), plan.label[v], u, INK, WHITE)


def _ribbon(P, widths):
    """Closed outline of a strip of varying half-width along a polyline."""
    P = np.asarray(P, float)
    d = np.diff(P, axis=0)
    d = d / (np.linalg.norm(d, axis=1)[:, None] + 1e-12)
    n = np.c_[-d[:, 1], d[:, 0]]
    m = np.vstack([n[:1], (n[:-1] + n[1:]), n[-1:]])
    m = m / (np.linalg.norm(m, axis=1)[:, None] + 1e-12)
    return np.vstack([P + m * widths[:, None], (P - m * widths[:, None])[::-1]])


def pose(p, rect, plan, data, u=1.0, thumb=False):
    """Approximate finished figure: every limb as a folded flap laid along the drawing."""
    t, cp = plan.tree, plan.cp
    bend = data.get("bend", True)
    halves = plan.halves
    strips = []
    for k, e in enumerate(t.limbs):
        pts = e.points if bend else np.array([t.embed[e.u], t.embed[e.v]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        L = s[-1]
        prof = cp.limb_width(k)
        tt = np.unique(np.r_[np.linspace(0, 1, 24), s / L])
        xy = np.c_[np.interp(tt * L, s, pts[:, 0]), np.interp(tt * L, s, pts[:, 1])]
        z = np.interp(tt, [a for a, _ in prof], [b for _, b in prof]) / cp.scale
        h = halves[k]
        cap = L * (.3 if h else 1)
        w = np.minimum(z / 2 ** h, cap) / 2 if data.get("narrow", True) else z / 2
        leaf = len(t.adj[e.u]) == 1 or len(t.adj[e.v]) == 1
        strips.append((leaf, _ribbon(xy, np.maximum(w, L * .012)), xy))
    allp = np.vstack([s[1] for s in strips])
    fr = Frame(rect, allp.min(0), allp.max(0), (10 if thumb else 74) * u)
    for leaf, R, xy in sorted(strips, key=lambda s: s[0]):
        p.setPen(pen(INK, (1.0 if thumb else 1.4) * u))
        p.setBrush(COLOUR if leaf else COLOUR.darker(108))
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        path.addPolygon(fr.poly(R))
        path.closeSubpath()
        p.drawPath(path)
        if not thumb:
            c = QColor(INK)
            c.setAlphaF(.3)
            p.setPen(pen(c, 1 * u))
            p.drawPolyline(fr.poly(xy))
    if thumb:
        return
    for n in t.leaves:
        e = next(x for x in t.limbs if n in (x.u, x.v))
        pts = e.points if bend else np.array([t.embed[e.u], t.embed[e.v]])
        a, b = (pts[0], pts[1]) if e.u == n else (pts[-1], pts[-2])
        d = (a - b) / (np.linalg.norm(a - b) + 1e-9)
        q = fr(a)
        _chip(p, QPointF(q.x() + d[0] * 20 * u, q.y() - d[1] * 20 * u), t.name(n) or plan.letter[n], u, INK, WHITE)


def step(p, rect, plan, s, u=1.0, t=None, spin=(-0.5, 0.95)):
    if s.kind == "pattern":
        pattern(p, rect, plan, s.data, u)
    elif s.kind == "layers":
        layers(p, rect, plan, s.data, u)
    elif s.kind == "collapse":
        solid(p, rect, plan, s.data["to"] if t is None else t, spin, u)
    elif s.kind == "base":
        solid(p, rect, plan, 1.0 if t is None else t, spin, u)
    elif s.kind == "pose":
        pose(p, rect, plan, s.data, u)


# ------------------------------------------------------------------ files

def _pdf(path, size_mm=None):
    w = QPdfWriter(str(path))
    w.setResolution(300)
    w.setPageSize(QPageSize(QPageSize.A4) if size_mm is None else QPageSize(QSizeF(*size_mm), QPageSize.Millimeter))
    w.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Millimeter)
    w.setCreator("Foldwright")
    return w


def save_tutorial(path, plan):
    """Three steps to an A4 page."""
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
                p.drawText(QRectF(15 * mm, 10 * mm, 150 * mm, 9 * mm), Qt.AlignLeft | Qt.AlignVCenter, plan.title)
                font(p, 3.2 * mm)
                p.drawText(QRectF(150 * mm, 10 * mm, 45 * mm, 9 * mm), Qt.AlignRight | Qt.AlignVCenter,
                           f"Page {k // 3 + 1} of {-(-len(plan.steps) // 3)}")
            y = (top + row * (height + 3)) * mm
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


def save_template(path, plan):
    """Crease pattern at true size.  Returns the page size in mm."""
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
        fr = Frame(QRectF(x0, y0, W * mm, H * mm), (0, 0), plan.paper)
        cp = plan.cp
        p.setPen(pen(INK, .25 * mm))
        p.drawPolygon(fr.poly([(0, 0), (plan.paper[0], 0), plan.paper, (0, plan.paper[1])]))
        p.setPen(pen(INK, .4 * mm))
        p.drawPolygon(fr.poly(cp.corners))
        for c in cp.creases:
            p.setPen(pen({"M": MOUNTAIN, "V": VALLEY, "F": SOFT}[c["mv"]], .3 * mm, c["mv"] if c["mv"] != "F" else None))
            p.drawLine(fr(cp.flat[c["a"]]), fr(cp.flat[c["b"]]))
        p.setPen(INK)
        font(p, 3 * mm)
        p.drawText(QRectF(x0, y0 + (H + 2) * mm, W * mm, 12 * mm), Qt.TextWordWrap,
                   f"Print at 100% (not “fit to page”). The outer square must measure {plan.paper_cm[0]:g} × {plan.paper_cm[1]:g} cm. "
                   "Red dash-dot: mountain. Blue dashed: valley. Grey: crease lightly.")
    finally:
        p.end()
    return page


def save_fold(path, plan):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan.cp.to_fold(), f)
