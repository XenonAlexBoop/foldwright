"""A crease pattern as a person draws it or a picture shows it: straight mountain and valley folds on a square.

The square runs from 0 to 1 both ways, y upwards.  Only the folds are stored; the edges of the paper are
always there.  This module keeps the lines meeting cleanly, says which points can never lie flat (and what
line would help), and works out where every piece of paper lands when all the folds are closed.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .engine import FigureError

TOL = 1e-6                  # closer than this is the same point
GRIDS_KNOWN = (4, 8, 12, 16, 24, 32, 48, 64)
LOOSE = math.radians(.08)   # angles this far from adding up still count as adding up
MV = ("M", "V", "U")        # mountain, valley, not said


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def planarize(segments, tol=TOL):
    """segments: [(p, q, tag)].  Returns (points, [(i, j, tag)]) where lines only meet at points.

    Where two segments lie on top of each other, the tag listed first in `segments` wins.
    """
    if not segments:
        return np.zeros((0, 2)), []
    P = np.array([s[0] for s in segments], float)
    Q = np.array([s[1] for s in segments], float)
    D = Q - P
    found = [P, Q]
    for k in range(len(segments) - 1):                  # where segment k crosses the ones after it
        r, s = D[k], D[k + 1:]
        den = _cross(r, s)
        w = P[k + 1:] - P[k]
        # (two lines that almost run together don't cross: rounding would put the "crossing" anywhere along them)
        ok = np.abs(den) > 1e-6 * np.linalg.norm(r) * np.linalg.norm(s, axis=1)
        if not ok.any():
            continue
        t = _cross(w[ok], s[ok]) / den[ok]
        u = _cross(w[ok], r) / den[ok]
        slack_t = tol / max(np.linalg.norm(r), tol)
        slack_u = tol / np.maximum(np.linalg.norm(s[ok], axis=1), tol)
        hit = (t > -slack_t) & (t < 1 + slack_t) & (u > -slack_u) & (u < 1 + slack_u)
        if hit.any():
            found.append(P[k] + t[hit][:, None] * r)
    every = np.concatenate(found)
    # points closer than tol are one.  Exact repeats go first: there can be hundreds of them at one spot.
    _, first = np.unique(np.round(every / tol * 4).astype(np.int64), axis=0, return_index=True)
    every = every[np.sort(first)]                       # ends of segments come first, so they are kept exactly
    pairs = cKDTree(every).query_pairs(tol * 1.5, output_type="ndarray")
    link = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(every),) * 2)
    _, group = connected_components(link, directed=False)
    _, first = np.unique(group, return_index=True)
    points = every[np.sort(first)]
    edges = {}
    for k, (_, _, tag) in enumerate(segments):
        L2 = float(D[k] @ D[k])
        if L2 <= tol * tol:
            continue
        t = (points - P[k]) @ D[k] / L2
        off = np.abs(_cross(points - P[k], D[k])) / math.sqrt(L2)
        on = np.flatnonzero((off <= tol * 1.5) & (t > -tol) & (t < 1 + tol))
        on = on[np.argsort(t[on])]
        for a, b in zip(on, on[1:]):
            e = (int(min(a, b)), int(max(a, b)))
            if e[0] != e[1]:
                edges.setdefault(e, tag)
    used = sorted({v for e in edges for v in e})
    new = {v: i for i, v in enumerate(used)}
    return points[used], [(new[a], new[b], tag) for (a, b), tag in edges.items()]


def trace(points, edges):
    """The areas a planar drawing cuts the plane into, each as a counter-clockwise loop of point numbers."""
    near = defaultdict(list)
    for a, b, *_ in edges:
        near[a].append(b)
        near[b].append(a)
    order = {}
    for v, ns in near.items():
        ns.sort(key=lambda w: math.atan2(points[w][1] - points[v][1], points[w][0] - points[v][0]))
        order[v] = {w: i for i, w in enumerate(ns)}
    done, loops = set(), []
    for v0 in near:
        for w0 in near[v0]:
            if (v0, w0) in done:
                continue
            loop, v, w = [], v0, w0
            while (v, w) not in done:
                done.add((v, w))
                loop.append(v)
                ns = near[w]
                v, w = w, ns[order[w][v] - 1]           # the next line clockwise from where we came
            x, y = np.asarray(points)[loop].T
            if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() > 1e-12:
                loops.append(loop)
    return loops


class Pattern:
    def __init__(self, segments=(), grid=0, tol=TOL):
        """segments: [((x, y), (x, y), "M" | "V" | "U")].  grid: squares along a side if the points sit on one."""
        self.grid = int(grid)
        border = [((0, 0), (1, 0), "B"), ((1, 0), (1, 1), "B"), ((1, 1), (0, 1), "B"), ((0, 1), (0, 0), "B")]
        inside = []
        for p, q, mv in segments:
            got = _clip(p, q)
            if got:
                inside.append((*got, mv if mv in MV else "U"))
        points, edges = planarize(border + inside, tol)
        self.points, self.edges = _tidy(points, edges)

    # -- reading it back
    def segments(self):
        """The folds, without the edges of the paper."""
        P = self.points
        return [((float(P[a][0]), float(P[a][1])), (float(P[b][0]), float(P[b][1])), mv) for a, b, mv in self.edges if mv != "B"]

    def creases(self):
        return [(a, b, mv) for a, b, mv in self.edges if mv != "B"]

    def __len__(self):
        return len(self.creases())

    def data(self):
        return {"grid": self.grid, "lines": [[round(p[0], 9), round(p[1], 9), round(q[0], 9), round(q[1], 9), mv] for p, q, mv in self.segments()]}

    @classmethod
    def from_data(cls, d):
        return cls([((x0, y0), (x1, y1), mv) for x0, y0, x1, y1, mv in d.get("lines", [])], d.get("grid", 0))

    # -- what can't lie flat
    def at_points(self):
        """{point inside the paper: [(direction, fold, other end)] in order round it}."""
        out = defaultdict(list)
        P = self.points
        for a, b, mv in self.edges:
            if mv != "B":
                for v, w in ((a, b), (b, a)):
                    out[v].append((math.atan2(P[w][1] - P[v][1], P[w][0] - P[v][0]) % math.tau, mv, w))
        return {v: sorted(ds) for v, ds in out.items() if _inner(P[v])}

    def problems(self):
        """[(point, short name, what to tell the person)] for every point that can't lie flat."""
        out = []
        for v, ds in self.at_points().items():
            n = len(ds)
            angles = [a for a, _, _ in ds]
            if n == 1:
                out.append((v, "end", "A line stops in the middle of the paper. Take it on to another line or to the edge."))
                continue
            if n % 2:
                out.append((v, "odd", f"{n} lines meet here. It takes an even number, so one is missing or one too many."))
                continue
            gaps = np.diff(angles + [angles[0] + math.tau])
            if abs(float(gaps[0::2].sum()) - math.pi) > LOOSE:
                out.append((v, "angles", "The angles don't fit: every other angle round this point must add up to 180°."))
                continue
            m, val, unsaid = (sum(q == k for _, q, _ in ds) for k in MV)
            if abs(m - val) - unsaid > 2 or (not unsaid and abs(m - val) != 2):
                out.append((v, "count", f"{m} mountain and {val} valley folds meet here. They have to differ by exactly two."))
                continue
            small = int(np.argmin(gaps))                  # a corner sharper than both its neighbours
            a, b = ds[small][1], ds[(small + 1) % n][1]
            if n > 2 and gaps[small] < gaps[small - 1] - 1e-3 and gaps[small] < gaps[(small + 1) % n] - 1e-3 and a == b != "U":
                out.append((v, "sharp", "The two lines round the sharpest corner here must be one mountain and one valley."))
        return out

    def suggest(self, v):
        """Lines from point v that would let it lie flat: [(end point, degrees from the right)], best first."""
        ds = self.at_points().get(v)
        if not ds or not len(ds) % 2:
            return []
        angles = [a for a, _, _ in ds]
        gaps = np.diff(angles + [angles[0] + math.tau])
        out = []
        for i, s in enumerate(gaps):
            rest = sum((-1) ** j * g for j, g in enumerate(gaps[:i])) + sum((-1) ** (j + 1) * g for j, g in enumerate(gaps) if j > i)
            x = (s - (-1) ** i * rest) / 2
            if not 1e-3 < x < s - 1e-3:
                continue
            a = (angles[i] + x) % math.tau
            end = self._ray(v, a)
            if end is not None:
                off = abs(math.degrees(a) / 22.5 - round(math.degrees(a) / 22.5))
                out.append((off > .02, float(np.linalg.norm(end - self.points[v])), (float(end[0]), float(end[1])), math.degrees(a)))
        return [(end, deg) for _, _, end, deg in sorted(out)]

    def _ray(self, v, a):
        """Where a line leaving point v at angle a first meets another line or the edge."""
        P = self.points
        o, d = P[v], np.array([math.cos(a), math.sin(a)])
        best = None
        for i, j, _ in self.edges:
            if v in (i, j):
                continue
            p, s = P[i], P[j] - P[i]
            den = _cross(d, s)
            if abs(den) < 1e-12:
                continue
            t, u = _cross(p - o, s) / den, _cross(p - o, d) / den
            if t > 1e-4 and -1e-6 <= u <= 1 + 1e-6 and (best is None or t < best):
                best = t
        return None if best is None else o + d * best

    # -- closing every fold
    def fold(self):
        """Where each piece of the sheet lands when all folds are closed."""
        return Folded(self)


class Folded:
    def __init__(self, pattern):
        P, edges = pattern.points, pattern.edges
        self.pattern, self.points = pattern, P
        self.faces = trace(P, edges)
        if not self.faces:
            raise FigureError("There is nothing to fold yet.")
        kind = {(min(a, b), max(a, b)): mv for a, b, mv in edges}
        side = defaultdict(list)
        for k, loop in enumerate(self.faces):
            for a, b in zip(loop, loop[1:] + loop[:1]):
                side[min(a, b), max(a, b)].append(k)
        self.creases = [(fs[0], fs[1], e, kind[e]) for e, fs in side.items() if len(fs) == 2 and kind[e] != "B"]
        beside = defaultdict(list)
        for f, g, e, _ in self.creases:
            beside[f].append((g, e))
            beside[g].append((f, e))
        area = [abs(_area(P[loop])) for loop in self.faces]
        first = int(np.argmax(area))
        A = [None] * len(self.faces)                        # face k lands at x -> M x + t
        A[first] = (np.eye(2), np.zeros(2))
        todo = [first]
        for f in todo:
            M, t = A[f]
            for g, (a, b) in beside[f]:
                if A[g] is None:
                    d = (P[b] - P[a]) / np.linalg.norm(P[b] - P[a])
                    R = 2 * np.outer(d, d) - np.eye(2)
                    A[g] = (M @ R, M @ (P[a] - R @ P[a]) + t)
                    todo.append(g)
        if any(q is None for q in A):
            raise FigureError("Some lines aren't joined to the rest of the pattern.")
        self.where = A
        self.flipped = np.array([np.linalg.det(M) < 0 for M, _ in A])
        self.polys = [P[loop] @ A[k][0].T + A[k][1] for k, loop in enumerate(self.faces)]
        # how badly the folds disagree about where a point goes
        seen, off = {}, np.zeros(len(P))
        for k, loop in enumerate(self.faces):
            for v, q in zip(loop, self.polys[k]):
                if v in seen:
                    off[v] = max(off[v], float(np.linalg.norm(q - seen[v])))
                else:
                    seen[v] = q
        self.off = off
        self.error = float(off.max())

    def size(self):
        every = np.concatenate(self.polys)
        return every.max(0) - every.min(0)


def _area(P):
    x, y = P.T
    return float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2)


def _inner(p, tol=1e-5):
    return tol < p[0] < 1 - tol and tol < p[1] < 1 - tol


def _clip(p, q):
    """The part of the segment on the square, or None."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    lo, hi, d = 0.0, 1.0, q - p
    for k in (0, 1):
        if abs(d[k]) < 1e-12:
            if not -TOL <= p[k] <= 1 + TOL:
                return None
            continue
        x, y = sorted(((0 - p[k]) / d[k], (1 - p[k]) / d[k]))
        lo, hi = max(lo, x), min(hi, y)
    if hi - lo <= 1e-9:
        return None
    a, b = np.clip(p + d * lo, 0, 1), np.clip(p + d * hi, 0, 1)
    if any(abs(a[k] - b[k]) < TOL and min(abs(a[k]), abs(a[k] - 1)) < TOL for k in (0, 1)):
        return None                                     # along the edge of the paper: not a fold
    return tuple(a), tuple(b)


def _tidy(points, edges):
    """Join the two halves of a straight line that nothing else touches."""
    edges = {(min(a, b), max(a, b)): tag for a, b, tag in edges}
    near = defaultdict(set)
    for a, b in edges:
        near[a].add(b)
        near[b].add(a)
    corner = lambda p: min(p[0], 1 - p[0]) < TOL and min(p[1], 1 - p[1]) < TOL
    for v in list(near):
        if len(near[v]) != 2 or corner(points[v]):
            continue
        a, b = near[v]
        ta, tb = edges[min(a, v), max(a, v)], edges[min(b, v), max(b, v)]
        u, w = points[a] - points[v], points[b] - points[v]
        if ta != tb or abs(_cross(u, w)) > 1e-7 * np.linalg.norm(u) * np.linalg.norm(w) or u @ w > 0 or b in near[a]:
            continue
        del edges[min(a, v), max(a, v)], edges[min(b, v), max(b, v)]
        edges[min(a, b), max(a, b)] = ta
        near[a].discard(v)
        near[b].discard(v)
        near[a].add(b)
        near[b].add(a)
        del near[v]
    used = sorted({v for e in edges for v in e})
    new = {v: i for i, v in enumerate(used)}
    return np.asarray(points)[used], [(new[a], new[b], tag) for (a, b), tag in edges.items()]


# ------------------------------------------------------------------ making a rough pattern exact

def on_grid(points, slack=.16, share=.985):
    """The coarsest grid that (all but) all points sit on, or 0."""
    P = np.asarray(points, float)
    for g in GRIDS_KNOWN:
        off = np.abs(P * g - np.round(P * g)).max(1)
        if (off <= slack).mean() >= share and off.max() <= .34:
            return g
    return 0


def exact(pattern, slack=None):
    """A copy whose angles really add up: points are moved a little, onto a grid or onto steps of 22.5 degrees.

    slack: how far a point may be from where it is meant to be, as a share of the side.
    """
    slack = slack or .006
    g = pattern.grid or (0 if _eighths(pattern) else on_grid(pattern.points))
    if not g:
        return _solve_angles(pattern, slack)
    snapped = Pattern([(tuple(np.round(np.array(p) * g) / g), tuple(np.round(np.array(q) * g) / g), mv)
                       for p, q, mv in pattern.segments()], g)
    if not _trouble(snapped):
        return snapped
    # A fine grid lies close to any point, so a pattern that has none (22.5 degree folding) can seem to be on
    # one.  Making the angles add up shows which it is.
    angled = _solve_angles(pattern, slack)
    off = np.abs(pattern.points * g - np.round(pattern.points * g)).max()
    if _trouble(snapped) < _trouble(angled) or (_trouble(snapped) == _trouble(angled) and off <= .12):
        return snapped
    return angled


def _eighths(pattern):
    """Is this 22.5 degree folding?  Then its points lie on no grid, however close one may seem."""
    E = np.array([(a, b) for a, b, mv in pattern.edges if mv != "B"])
    if not len(E):
        return False
    D = pattern.points[E[:, 1]] - pattern.points[E[:, 0]]
    turn = np.degrees(np.arctan2(D[:, 1], D[:, 0])) % 45
    length = np.linalg.norm(D, axis=1)
    return float(length[np.abs(turn - 22.5) < 1.2].sum()) > .06 * float(length.sum())


def _trouble(pattern):
    return sum(kind in ("end", "odd", "angles") for _, kind, _ in pattern.problems())


def _solve_angles(pattern, slack):
    P0 = pattern.points.copy()
    n = len(P0)
    free = np.ones((n, 2), bool)
    free &= ~((np.abs(P0) < 1e-5) | (np.abs(P0 - 1) < 1e-5))        # the edge stays the edge
    at = pattern.at_points()
    E = np.array([(a, b) for a, b, mv in pattern.edges if mv != "B"])
    if not len(E):
        return pattern
    D = P0[E[:, 1]] - P0[E[:, 0]]
    theta = np.arctan2(D[:, 1], D[:, 0])
    step = math.pi / 8
    aim = np.round(theta / step) * step
    straight = np.abs(theta - aim) < np.minimum(math.radians(2.2), slack * 1.6 / np.maximum(np.linalg.norm(D, axis=1), 1e-9))
    rings = [(v, [w for _, _, w in ds]) for v, ds in at.items() if len(ds) % 2 == 0 and len(ds) > 2]
    col = np.cumsum(free.ravel()).reshape(n, 2) - 1
    size = int(free.sum())

    def system(P):
        rows, res = [], []

        def angle(a, b):
            d = P[b] - P[a]
            return math.atan2(d[1], d[0]), np.array([-d[1], d[0]]) / max(d @ d, 1e-12)

        def add(weight, value, terms):
            row = np.zeros(size)
            for v, g_ in terms:
                for k in (0, 1):
                    if free[v, k]:
                        row[col[v, k]] += g_[k] * weight
            rows.append(row)
            res.append(value * weight)
        for k in np.flatnonzero(straight):                      # lines that are meant to be at a 22.5 step
            a, b = E[k]
            th, g_ = angle(a, b)
            add(4.0, (th - aim[k] + math.pi) % math.tau - math.pi, [(b, g_), (a, -g_)])
        for v, ring in rings:                                   # every other angle makes 180
            th = [angle(v, w) for w in ring]
            gaps = [(th[(i + 1) % len(ring)][0] - th[i][0]) % math.tau for i in range(len(ring))]
            terms = []
            for i in range(0, len(ring), 2):
                for j, s in (((i + 1) % len(ring), 1), (i, -1)):
                    g_ = th[j][1] * s
                    terms += [(ring[j], g_), (v, -g_)]
            add(10.0, sum(gaps[0::2]) - math.pi, terms)
        for v in range(n):                                      # and nothing wanders off
            for k in (0, 1):
                if free[v, k]:
                    add(.6, (P[v, k] - P0[v, k]) / .01 * .01, [(v, np.eye(2)[k])])
        return np.array(rows), np.array(res)

    P, damp = P0.copy(), 1e-3
    J, r = system(P)
    for _ in range(40):
        dx = np.linalg.solve(J.T @ J + damp * np.eye(size), -J.T @ r)
        Q = P.copy()
        Q[free] += dx
        J2, r2 = system(Q)
        if r2 @ r2 < r @ r:
            P, J, r, damp = Q, J2, r2, damp * .3
            if np.abs(dx).max() < 1e-12:
                break
        else:
            damp *= 8
            if damp > 1e8:
                break
    if np.abs(P - P0).max() > slack * 4:
        return pattern
    out = Pattern([(tuple(P[a]), tuple(P[b]), mv) for a, b, mv in pattern.creases()], pattern.grid)
    return out if _trouble(out) <= _trouble(pattern) else pattern
