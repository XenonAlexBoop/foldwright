"""A part of the closing, shown the way a folding video shows it.

The paper lies on a table and is seen from above and a little from the front.  It is turned only
when the part being folded would be out of sight.  A small map says where on the sheet this is.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF

from . import draw
from .draw import INK, MOUNTAIN, PAPER, VALLEY, WHITE, font, pen
from .simulate import _pieces
from .tutorial import join

TILT = .62                      # how far from straight above the table is first seen, in radians
STEEPEST = 1.1
SUN = np.array([-.45, .35, .82])
LINES = True                    # the red and blue dashes on the paper
FINGERS = False                 # two fingers pinching the ridges
TURNS = .14                     # the part of the animation in which the sheet is turned for the next fold
MOVES = (.24, .9)               # and the part in which the paper moves


class _Camera:
    """Looks at the table, the sheet turned by `turn`.  view: (aim, scale) says what is in the middle of the
    picture and how large; _framing gives them."""

    def __init__(self, far, turn, tilt, centre=(0.0, 0.0), view=((0.0, 0.0), 1.0)):
        c, s = math.cos(turn), math.sin(turn)
        self.turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.ahead = np.array([0, math.sin(tilt), -math.cos(tilt)])
        self.up = np.cross([1.0, 0, 0], self.ahead)
        self.eye = -self.ahead * far
        aim, self.scale = view
        self.offset = np.array(centre, float) - np.asarray(aim) * self.scale

    def world(self, X):
        return X @ self.turn.T

    def see(self, Q):
        """Screen x, y and nearness (larger is nearer, and even across a flat triangle)."""
        d = Q - self.eye
        z = d @ self.ahead
        xy = np.stack([d[..., 0] / z, -(d @ self.up) / z], -1)
        return np.concatenate([xy * self.scale + self.offset, (100.0 / z)[..., None]], -1)


def _framing(made, shapes, H, flat, far, turn, tilt, room):
    """What to look at for a part: the given shapes of its sheet fit into `room`, unless the fold is a
    small one: then the picture comes closer, the way a folding video does."""
    cam = _Camera(far, turn, tilt)
    focus = np.unique(H[made["act"]][:, :2])
    every = np.concatenate(shapes[::6] + [shapes[-1]])
    xy = cam.see(cam.world(every))[:, :2]
    lo, hi = xy.min(0), xy.max(0)
    scale = min(room.width() / (hi[0] - lo[0]), room.height() / (hi[1] - lo[1]))
    aim = (lo + hi) / 2
    size = float(np.ptp(flat[focus, :2], 0).max() / np.ptp(flat[:, :2], 0).max())
    if size < .34:
        near = min(1.1, .36 / max(size, 1e-3))             # a little closer, but never so close the model is cut off
        xy = cam.see(cam.world(np.concatenate([made["shapes"][0][focus], made["shapes"][-1][focus]])))[:, :2]
        spot = (xy.min(0) + xy.max(0)) / 2
        scale, aim = scale * near, spot + (aim - spot) / near ** 2
    return aim, scale


def _strokes(img, Z, A, B, colour, width, alpha=1.0, along=None, mountain=None, slack=.01):
    """Lines from A to B (x, y, nearness) where nothing is in front.  along: distance on the sheet at both
    ends of every line, to dash it."""
    if not len(A):
        return
    H, W = Z.shape
    count = np.linalg.norm(B[:, :2] - A[:, :2], axis=1).astype(int) * 2 + 2
    k = np.repeat(np.arange(len(A)), count)
    f = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)) / np.repeat(count - 1, count)
    at = A[k] + (B[k] - A[k]) * f[:, None]
    x, y = at[:, 0].astype(int), at[:, 1].astype(int)
    on = (x >= 1) & (y >= 1) & (x < W - 1) & (y < H - 1)
    if along is not None:
        s = along[k, 0] + (along[k, 1] - along[k, 0]) * f
        on &= ((s % .9 < .45) | ((s % .9 > .6) & (s % .9 < .72))) if mountain else (s % .6 < .4)
    x, y, near = x[on], y[on], at[on, 2]
    low = np.min([Z[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
    seen = near >= low - slack * np.abs(near)
    x, y = x[seen], y[seen]
    hit = np.zeros((H, W), bool)
    r = width / 2
    for dx in range(-int(r), int(r) + 1):
        for dy in range(-int(r), int(r) + 1):
            if dx * dx + dy * dy <= r * r + .25:
                hit[np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)] = True
    img[hit] = img[hit] * (1 - alpha) + np.array(QColor(colour).getRgb()[:3], np.float32) * alpha


def _bend(X, H):
    a, b, c, d = (X[H[:, q]] for q in range(4))
    n1, n2 = np.cross(b - a, c - a), np.cross(a - b, d - b)
    cos = (n1 * n2).sum(1) / (np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1) + 1e-12)
    return np.arccos(np.clip(cos, -1, 1))


def _paper(p, rect, plan, made, X, cam, q):
    """The sheet as it is at this moment, with its shadow on the table."""
    mesh = plan.sim.mesh
    W, H = max(2, int(rect.width() * q)), max(2, int(rect.height() * q))
    T = np.array(mesh.tris)
    Q = cam.world(X)
    S = cam.see(Q)                              # on screen, then counted from the corner of the picture
    corner = np.array([rect.x(), rect.y()])
    S[:, :2] = (S[:, :2] - corner) * q
    # the shadow: the sheet thrown onto the table along the light, drawn small and blown up to soften it
    sun = SUN / np.linalg.norm(SUN)
    low = cam.see(Q - sun * ((Q[:, 2] + .3) / sun[2])[:, None])[:, :2] - corner
    small = QImage(max(2, int(rect.width() / 5)), max(2, int(rect.height() / 5)), QImage.Format_ARGB32_Premultiplied)
    small.fill(Qt.transparent)
    s = QPainter(small)
    s.setRenderHint(QPainter.Antialiasing)
    s.setPen(Qt.NoPen)
    s.setBrush(QColor(20, 24, 34))
    path = QPainterPath()
    path.setFillRule(Qt.WindingFill)
    for tri in low[T] * [small.width() / rect.width(), small.height() / rect.height()]:
        a, b, c = tri
        if (b[0] - a[0]) * (c[1] - a[1]) < (b[1] - a[1]) * (c[0] - a[0]):
            b, c = c, b
        path.addPolygon(QPolygonF([QPointF(*a), QPointF(*b), QPointF(*c), QPointF(*a)]))
    s.drawPath(path)
    s.end()
    small = small.scaled(max(1, small.width() // 2), max(1, small.height() // 2), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    p.setOpacity(.3)
    p.drawImage(rect, small)
    p.setOpacity(1.0)

    S3 = S[T]
    Z, I = draw._raster(S3[:, :, :2], S3, np.zeros(len(T)), W, H)
    n = np.cross(Q[T][:, 1] - Q[T][:, 0], Q[T][:, 2] - Q[T][:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    front = ((cam.eye - Q[T].mean(1)) * n).sum(1) > 0
    n = np.where(front[:, None], n, -n)
    lit = .50 + .62 * np.clip(n @ sun, 0, 1)
    col = np.zeros((len(T) + 1, 3), np.float32)
    for k in range(len(T)):
        c = np.array(PAPER["front" if front[k] else "back"].getRgb()[:3], np.float32)
        col[k] = c * lit[k] if lit[k] <= 1 else c + (255 - c) * (lit[k] - 1)
    img = col[I]

    hinges = np.array(mesh.hinges)
    sign = np.array(mesh.sign)
    act, before = made["act"], made["before"]
    if not LINES:                                                       # then these creases look like any other
        act = np.zeros_like(act)
    a, b = S[hinges[:, 0]], S[hinges[:, 1]]
    bent = _bend(X, hinges)
    w = max(1.0, q * min(rect.width(), rect.height()) / 700)
    waiting = (sign != 0) & ~act & ~before & (bent < .35)
    _strokes(img, Z, a[waiting], b[waiting], "#fff4dc", 1.4 * w, .55)
    _strokes(img, Z, a[before & (bent < .35)], b[before & (bent < .35)], "#8a6428", 1.6 * w, .75)
    folded = (bent >= .35) & ~act
    _strokes(img, Z, a[folded], b[folded], "#7a5520", 1.6 * w, .8)
    edge = {}
    for tri in T:
        for i in range(3):
            e = (min(tri[i], tri[(i + 1) % 3]), max(tri[i], tri[(i + 1) % 3]))
            edge[e] = edge.get(e, 0) + 1
    rim = np.array([e for e, c in edge.items() if c == 1])
    _strokes(img, Z, S[rim[:, 0]], S[rim[:, 1]], "#5c4522", 2.0 * w, .95)
    fa, fb = mesh.flat[hinges[:, 0]], mesh.flat[hinges[:, 1]]
    d = fb - fa
    d /= np.linalg.norm(d, axis=1)[:, None]
    d[(d[:, 0] < -1e-9) | (np.abs(d[:, 0]) <= 1e-9) & (d[:, 1] < 0)] *= -1     # dashes run on from piece to piece
    along = np.stack([(fa * d).sum(1), (fb * d).sum(1)], 1)
    for mountain, colour in ((True, MOUNTAIN), (False, VALLEY)):
        k = act & (sign != 0) & ((sign < 0) == mountain)
        _strokes(img, Z, a[k], b[k], colour, 4.2 * w, 1.0, along[k], mountain)

    out = np.zeros((H, W, 4), np.uint8)
    seen = I >= 0
    out[seen, :3] = img[seen].clip(0, 255)[:, ::-1]
    out[seen, 3] = 255
    # the lines of the rim reach a little past the paper
    spill = ~seen & (np.abs(img - col[-1]).sum(2) > 1)
    out[spill, :3] = img[spill].clip(0, 255)[:, ::-1]
    out[spill, 3] = 255
    buf = np.ascontiguousarray(out)
    im = QImage(buf.data, W, H, 4 * W, QImage.Format_ARGB32).copy()
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    p.drawImage(rect, im)


def _pinched(mesh, made, X, cam):
    """Where thumb and finger take hold: the two mountain folds furthest apart, left and right, of one tip."""
    act = made["act"] & (np.array(mesh.sign) < 0)
    if not act.any():
        act = made["act"]
    if not act.any():
        return []
    piece = _pieces(mesh, act)[0]
    ends = np.array(mesh.hinges)[piece][:, :2]
    at = cam.see(cam.world((X[ends[:, 0]] + X[ends[:, 1]]) / 2))[:, :2]
    return [at[int(at[:, 0].argmin())], at[int(at[:, 0].argmax())]]


def _fingers(p, rect, points, near):
    """Two fingertips on the paper.  near: 0 still away, 1 holding."""
    wide = min(rect.width(), rect.height()) * .07
    for point, side in zip(points, (-1, 1)):
        away = np.array([side * .62, .78])
        tip = point + away * (wide * .42 + (1 - near) * wide * 3.2)
        end = tip + away * max(rect.width(), rect.height())
        a, b = QPointF(*tip), QPointF(*end)
        p.save()
        p.setOpacity(min(1.0, near * 1.6) * .93)
        for colour, width, off in (("#00000050", 1.0, wide * .22), ("#8a5a44", 1.0, 0), ("#e8b89a", .9, 0), ("#f4cdb2", .42, -wide * .1)):
            thick = QPen(QColor(colour) if len(colour) == 7 else QColor(20, 24, 34, 60), wide * width, Qt.SolidLine, Qt.RoundCap)
            p.setPen(thick)
            shift = QPointF(off, abs(off) * (.6 if off > 0 else 0))
            p.drawLine(a + shift, b + shift)
        nail = tip + away * wide * .12
        p.translate(QPointF(*nail))
        p.rotate(math.degrees(math.atan2(away[1], away[0])))
        p.setPen(pen("#c98d79", wide * .045))
        p.setBrush(QColor("#f7dcd2"))
        p.drawEllipse(QPointF(wide * .08, 0), wide * .34, wide * .25)
        p.restore()


def _map(p, box, plan, made, turn, u, title):
    """The whole sheet, small, turned like the big picture, with the folds of this step."""
    mesh = plan.sim.mesh
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255, 240))
    p.drawRoundedRect(box, 8 * u, 8 * u)
    inner = box.adjusted(6 * u, 6 * u, -6 * u, -(27 * u if title else 6 * u))
    mid = (mesh.flat.min(0) + mesh.flat.max(0)) / 2
    c, s = math.cos(turn), math.sin(turn)
    R = np.array([[c, -s], [s, c]])
    sheet = np.array(plan.corners, float)
    corners = (sheet - mid) @ R.T
    k = min(inner.width(), inner.height()) / float(np.ptp(corners, 0).max())

    def at(v):
        q = (np.asarray(v, float) - mid) @ R.T
        return QPointF(inner.center().x() + q[0] * k, inner.center().y() - q[1] * k)
    p.setPen(pen(INK, 1.2 * u))
    p.setBrush(PAPER["front"].lighter(122))
    p.drawPolygon(QPolygonF([at(q) for q in sheet]))
    act, before = made["act"], made["before"]
    faint = QColor(INK)
    faint.setAlphaF(.16)
    for h, (i, j, *_) in enumerate(mesh.hinges):
        if mesh.sign[h] and not act[h]:
            p.setPen(pen(INK if before[h] else faint, (1.2 if before[h] else .8) * u))
            p.drawLine(at(mesh.flat[i]), at(mesh.flat[j]))
    spots = []
    for h in np.flatnonzero(act):
        i, j = mesh.hinges[h][:2]
        p.setPen(pen(MOUNTAIN if mesh.sign[h] < 0 else VALLEY, 2.0 * u))
        a, b = at(mesh.flat[i]), at(mesh.flat[j])
        p.drawLine(a, b)
        spots += [(a.x(), a.y()), (b.x(), b.y())]
    if spots:
        (x0, y0), (x1, y1) = np.min(spots, 0), np.max(spots, 0)
        p.setPen(pen(INK, 1.6 * u))
        p.setBrush(Qt.NoBrush)
        around = QRectF(x0, y0, x1 - x0, y1 - y0).adjusted(-3 * u, -3 * u, 3 * u, 3 * u)
        p.drawRoundedRect(around.intersected(inner.adjusted(-3 * u, -3 * u, 3 * u, 3 * u)), 5 * u, 5 * u)
    if title:
        p.setPen(INK)
        font(p, 11.5 * u, True)
        p.drawText(QRectF(box.x(), box.bottom() - 20 * u, box.width(), 17 * u), Qt.AlignCenter, title)


def _caption(p, rect, number, text, u):
    font(p, 15 * u, True)
    w = min(rect.width() - 20 * u, p.fontMetrics().horizontalAdvance(text) + 66 * u)
    box = QRectF(rect.center().x() - w / 2, rect.bottom() - 48 * u, w, 40 * u)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(25, 30, 48, 232))
    p.drawRoundedRect(box, 11 * u, 11 * u)
    dot = QRectF(box.x() + 9 * u, box.y() + 7 * u, 26 * u, 26 * u)
    p.setBrush(QColor("#f3b734"))
    p.drawEllipse(dot)
    p.setPen(QColor("#191e30"))
    p.drawText(dot, Qt.AlignCenter, str(number))
    p.setPen(WHITE)
    words = QRectF(box.x() + 45 * u, box.y(), box.width() - 52 * u, box.height())
    px = 15 * u
    while p.fontMetrics().horizontalAdvance(text) > words.width() and px > 9 * u:
        px *= .95
        font(p, px, True)
    p.drawText(words, Qt.AlignLeft | Qt.AlignVCenter, text)


def _span(plan, i, data):
    """What a step shows of part i: its entry, and from when to when of its movement.  The first part's
    movement begins with the gathering of the whole sheet, which the tutorial shows as steps of its own."""
    made = plan.part(i)
    times, shapes = made["times"], made["shapes"]
    lo, hi, met = 0.0, 1.0, data or {}
    if "gather" in met:
        g, k, of = made["gathered"], met["gather"], met["of"]
        lo, hi = g * k / of, g * (k + 1) / of
        every = np.array(plan.sim.mesh.sign) != 0
        made = dict(made, act=every, before=np.zeros(len(every), bool))
    elif met.get("pressed"):
        lo = made["gathered"]
    if (lo, hi) != (0.0, 1.0):
        inside = [(x, s) for x, s in zip(times, shapes) if lo < x < hi]
        times = [0.0] + [(x - lo) / (hi - lo) for x, _ in inside] + [1.0]
        shapes = [draw._moment(made["times"], made["shapes"], lo)] + [s for _, s in inside] + \
                 [draw._moment(made["times"], made["shapes"], hi)]
        made = dict(made, times=times, shapes=shapes)
    return made


def _earlier(plan, i, data):
    """The picture the step before ended on, or None."""
    met = data or {}
    if met.get("gather"):
        return _span(plan, i, dict(met, gather=met["gather"] - 1))
    if met.get("pressed"):
        return _span(plan, i, dict(gather=2, of=3))
    return _span(plan, i - 1, None) if i else None


def picture(p, rect, plan, i, t=1.0, spin=None, u=1.0, caption=True, data=None):
    """Part i at moment t (0 to 1) of its animation.  spin: (turn by hand, tilt).  data: the step's, which may
    ask for a stretch of the part only."""
    gathering = "gather" in (data or {})
    made = _span(plan, i, data)
    mesh = plan.sim.mesh
    times, shapes = made["times"], made["shapes"]
    def ease(x):
        x = min(1.0, max(0.0, x))
        return x * x * (3 - 2 * x)
    X = draw._moment(times, shapes, ease((t - MOVES[0]) / (MOVES[1] - MOVES[0])))
    yaw, tilt = spin or (0.0, TILT)
    tilt = min(STEEPEST, max(0.0, tilt))
    small = min(rect.width(), rect.height())
    u = u * min(1.25, max(.55, small / (560 * u)))
    p.save()
    clip = QPainterPath()
    clip.addRoundedRect(rect, 8, 8)
    p.setClipPath(clip, Qt.IntersectClip)
    table = QLinearGradient(rect.topLeft(), rect.bottomRight())
    table.setColorAt(0, QColor("#c4c8cd"))
    table.setColorAt(1, QColor("#a9aeb5"))
    p.fillRect(rect, table)
    side = min(220 * u, small * .3)
    # the map sits in the top left corner: give the sheet the room beside it, when there is width to spare
    spare = max(0.0, rect.width() - rect.height())
    left = rect.width() * .03 + min(spare, side * .8)
    room = rect.adjusted(left, rect.height() * .04, -rect.width() * .03, -(58 * u if caption else rect.height() * .04))
    H = np.array(mesh.hinges)
    focus = np.unique(H[made["act"]][:, :2])
    flat = plan.sim.flat
    far = 2.6 * float(np.ptp(flat[:, :2], 0).max())
    turn = made["turn"] + yaw
    aim, scale = _framing(made, shapes, H, flat, far, turn, tilt, room)
    closer = ease((t - MOVES[0]) / (MOVES[1] - MOVES[0]) * 2 - 1)          # follow the paper as it gets smaller
    if closer:
        aim1, scale1 = _framing(made, shapes[-1:], H, flat, far, turn, tilt, room)
        aim, scale = aim + (aim1 - aim) * closer, scale * (scale1 / scale) ** closer
    turning = 0.0
    before = _earlier(plan, i, data) if t < TURNS else None
    if before is not None:                              # go on from how the step before was left
        if before["ok"]:
            old = before["turn"] + yaw
            turning = (turn - old + math.pi) % (2 * math.pi) - math.pi
            aim0, scale0 = _framing(before, before["shapes"][-1:], H, flat, far, old, tilt, room)
            f = ease(t / TURNS)
            turn = old + turning * f
            aim, scale = aim0 + (aim - aim0) * f, scale0 * (scale / scale0) ** f
    cam = _Camera(far, turn, tilt, (room.center().x(), room.center().y()), (aim, scale))
    dev = p.device().devicePixelRatioF() * max(abs(p.transform().m11()), .2)
    most = max(rect.width(), rect.height())
    q = min(1.0, 700 / most) if draw.FAST else max(1.0, min(3.0, 1.6 * dev, math.sqrt(3e6 / max(1.0, rect.width() * rect.height()))))
    _paper(p, rect, plan, made, X, cam, q)
    if FINGERS and made["ok"]:
        near = ease((t - TURNS) / (MOVES[0] - TURNS)) * (1 - ease((t - MOVES[1]) / (1 - MOVES[1])))
        if near > .01:
            _fingers(p, rect, _pinched(mesh, made, X, cam), near)
    _map(p, QRectF(rect.x() + 8 * u, rect.y() + 8 * u, side, side + 21 * u), plan, made, turn, u,
         ("The whole sheet moves" if gathering else "You are folding here") if side > 130 * u else "")
    if caption:
        limb, tips = plan.sim.parts[i]["limb"], []
        if limb is not None and not gathering:      # the tips of this limb that the folds reach
            own = [n for n in plan.tree.leaves if any(k in plan.both(limb) for _, k in plan.tree.adj[n])]
            reached = {tuple(mesh.flat[v]) for v in focus}
            tips = [plan.letter[n] for n in own if tuple(plan.g.points[plan.tree.leaves.index(n)]) in reached]
        if abs(turning) > .35:
            _caption(p, rect, 1, "Turn your paper like this", u)
        elif t < MOVES[0]:
            _caption(p, rect, 1, "Find the red and blue lines on your paper" if LINES else
                     "Find these folds on your paper: see the small map", u)
        elif t < MOVES[1]:
            _caption(p, rect, 2, "Gather the whole sheet, a little at a time" if gathering else
                     "Pinch the red lines and bring them together" if LINES else
                     "Pinch the ridges and bring them together", u)
        elif gathering:
            _caption(p, rect, 3, "Go on when yours looks like this", u)
        else:
            _caption(p, rect, 3, f"That is tip {tips[0]}" if len(tips) == 1 else
                     f"Those are tips {join(tips)}" if tips else "These folds are done", u)
    p.restore()
