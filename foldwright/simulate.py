"""Folds the crease pattern in 3-D as solid paper, for the animation.

The grid triangles are merged into the real facets.  Every crease is a hinge that is slowly
driven shut.  Edges resist stretching, facets resist bending, and layers push each other away
before they touch.  A step in which paper would pass through paper is never taken, so every
picture is something a sheet can really do.  Several ways of folding are tried (all creases
together, short ones first, middle first...) and the one that closes best is kept.
"""
from __future__ import annotations

import math
import threading
import time
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import splu

from . import stages


def _cross2(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


class Mesh:
    """Facets of a GridPattern as polygons and triangles over the corners that matter."""

    def __init__(self, g, whole=True):
        """whole: join the grid triangles into real facets; otherwise keep them all."""
        up = list(range(len(g.tris)))

        def find(a):
            while up[a] != a:
                up[a] = up[up[a]]
                a = up[a]
            return a
        for e, ks in g.users.items():
            if whole and len(ks) == 2 and g.edges[e][0] == "F":
                up[find(ks[0])] = find(ks[1])
        wall = defaultdict(list)                        # boundary edges of each facet, counter-clockwise
        at = defaultdict(list)
        for k, tri in enumerate(g.tris):
            for a, b in zip(tri, tri[1:] + tri[:1]):
                e = (min(a, b), max(a, b))
                ks = g.users[e]
                if len(ks) == 1 or find(ks[0]) != find(ks[1]):
                    wall[find(k)].append((a, b))
        for (a, b), ks in g.users.items():
            if len(ks) == 1 or find(ks[0]) != find(ks[1]):
                d = (b[0] - a[0], b[1] - a[1])
                at[a].append(d)
                at[b].append((-d[0], -d[1]))
        keep = {v for v, ds in at.items() if len(ds) != 2 or ds[0] != (-ds[1][0], -ds[1][1])}
        self.polys, self.owner = [], []
        for f, es in wall.items():
            loops, nxt = [], defaultdict(list)
            for a, b in es:
                nxt[a].append(b)
            while nxt:
                a0 = next(iter(nxt))
                loop, a, came = [], a0, None
                while True:
                    outs = nxt[a]
                    if came is None or len(outs) == 1:
                        b = outs.pop()
                    else:                               # touching itself at a corner: take the sharpest left turn
                        back = math.atan2(came[1] - a[1], came[0] - a[0])
                        b = min(outs, key=lambda q: (back - math.atan2(q[1] - a[1], q[0] - a[0])) % (2 * math.pi) or 9)
                        outs.remove(b)
                    if not outs:
                        del nxt[a]
                    loop.append(a)
                    came, a = a, b
                    if a == a0:
                        break
                loops.append([v for v in loop if v in keep])
            if len(loops) != 1 or len(loops[0]) < 3:
                raise ValueError("facet with a hole")
            self.polys.append(loops[0])
            self.owner.append(f)
        self.verts = sorted({v for p in self.polys for v in p})
        ix = {v: k for k, v in enumerate(self.verts)}
        self.index = ix
        self.flat = np.array(self.verts, float)
        self.polys = [[ix[v] for v in p] for p in self.polys]
        self.tris, self.face = [], []
        for k, p in enumerate(self.polys):
            for t in self._triangles(p):
                self.tris.append(t)
                self.face.append(k)
        # hinges: (a, b, opposite in first triangle, opposite in second, crease direction)
        side = {}
        for k, t in enumerate(self.tris):
            for q in range(3):
                side[t[q], t[(q + 1) % 3]] = (k, t[(q + 2) % 3])
        self.hinges, self.sign = [], []
        for (a, b), (k, c) in side.items():
            if a < b and (b, a) in side:
                _, d = side[b, a]
                self.hinges.append((a, b, c, d))
                self.sign.append(self._direction(g, a, b))
        self.bars = sorted({(min(a, b), max(a, b)) for a, b in side})
        self.outline = [(a, b) for (a, b) in side if (b, a) not in side]

    def _direction(self, g, a, b):
        """+1 valley, -1 mountain, 0 for a line inside a facet."""
        p, q = self.verts[a], self.verts[b]
        n = max(abs(q[0] - p[0]), abs(q[1] - p[1]))
        if (q[0] - p[0]) % n or (q[1] - p[1]) % n:
            return 0
        s = ((q[0] - p[0]) // n, (q[1] - p[1]) // n)
        r = (p[0] + s[0], p[1] + s[1])
        return {"V": 1, "M": -1}.get(g.edges.get((min(p, r), max(p, r)), ("F",))[0], 0)

    def _triangles(self, p):
        """Triangulate a facet, avoiding slivers (dynamic programming over its corners)."""
        n, P = len(p), [self.verts[v] for v in p]
        if n == 3:
            return [tuple(p)]

        def clear(i, j):
            """Is the line from corner i to corner j inside the polygon?"""
            if (j - i) % n == 1 or (i - j) % n == 1:
                return True
            a, b = P[i], P[j]
            for k in range(n):
                c, d = P[k], P[(k + 1) % n]
                if k in (i, j) or (k + 1) % n in (i, j):
                    continue
                if _cross2(a, b, c) * _cross2(a, b, d) < 0 and _cross2(c, d, a) * _cross2(c, d, b) < 0:
                    return False
            for k in range(n):
                if k not in (i, j) and _cross2(a, b, P[k]) == 0 and \
                        min(a[0], b[0]) <= P[k][0] <= max(a[0], b[0]) and min(a[1], b[1]) <= P[k][1] <= max(a[1], b[1]):
                    return False
            m, inside = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), False
            for k in range(n):
                c, d = P[k], P[(k + 1) % n]
                if (c[1] > m[1]) != (d[1] > m[1]) and m[0] < (d[0] - c[0]) * (m[1] - c[1]) / (d[1] - c[1]) + c[0]:
                    inside = not inside
            return inside
        ok = [[i == j or clear(i, j) for j in range(n)] for i in range(n)]

        def shape(i, j, k):
            area = _cross2(P[i], P[j], P[k])
            if area <= 0:
                return None
            L = max(math.dist(P[i], P[j]), math.dist(P[j], P[k]), math.dist(P[k], P[i]))
            return area / L ** 2
        best = [[(9.0, None)] * n for _ in range(n)]
        for gap in range(2, n):
            for i in range(n - gap):
                j = i + gap
                top = (-1.0, None)
                if ok[i][j]:
                    for k in range(i + 1, j):
                        q = shape(i, k, j)
                        if q is not None and ok[i][k] and ok[k][j]:
                            v = min(q, best[i][k][0], best[k][j][0])
                            if v > top[0]:
                                top = (v, k)
                best[i][j] = top
        out, stack = [], [(0, n - 1)]
        while stack:
            i, j = stack.pop()
            if j - i < 2:
                continue
            k = best[i][j][1]
            if k is None:
                raise ValueError("facet can't be triangulated")
            out.append((p[i], p[k], p[j]))
            stack += [(i, k), (k, j)]
        return out


def _angles(X, H):
    """Signed fold angle of each hinge (positive: valley) and its derivatives."""
    a, b, c, d = (X[H[:, q]] for q in range(4))
    e = b - a
    L = np.linalg.norm(e, axis=1)
    u = e / L[:, None]
    n1 = np.cross(b - a, c - a)
    n2 = np.cross(a - b, d - b)
    A1, A2 = np.linalg.norm(n1, axis=1), np.linalg.norm(n2, axis=1)
    n1, n2 = n1 / A1[:, None], n2 / A2[:, None]
    th = -np.arctan2((np.cross(n1, n2) * u).sum(1), (n1 * n2).sum(1))
    h1, h2 = A1 / L, A2 / L
    w1 = ((c - a) * u).sum(1) / L
    w2 = ((d - a) * u).sum(1) / L
    gc, gd = n1 / h1[:, None], n2 / h2[:, None]
    ga = -(1 - w1)[:, None] * gc - (1 - w2)[:, None] * gd
    gb = -w1[:, None] * gc - w2[:, None] * gd
    return th, (ga, gb, gc, gd)


def _on_triangle(p, a, b, c):
    """Weights of the point of each triangle closest to p."""
    dot = lambda x, y: (x * y).sum(1)
    safe = lambda x: np.where(np.abs(x) < 1e-14, 1, x)
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    W = np.stack([va, vb, vc], 1) / safe(va + vb + vc)[:, None]
    z, o = np.zeros(len(p)), np.ones(len(p))

    def put(m, w):
        W[m] = np.stack(w, 1)[m]
    t = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), [z, 1 - t, t])
    t = d2 / safe(d2 - d6)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), [1 - t, z, t])
    t = d1 / safe(d1 - d3)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), [1 - t, t, z])
    put((d6 >= 0) & (d5 <= d6), [z, z, o])
    put((d3 >= 0) & (d4 <= d3), [z, o, z])
    put((d1 <= 0) & (d2 <= 0), [o, z, z])
    return W


def _between_edges(a, b, c, d):
    """How far along ab and cd the closest points lie."""
    dot = lambda x, y: (x * y).sum(1)
    u, v, w = b - a, d - c, a - c
    A, B, C, D, E = dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w)
    den = A * C - B * B
    s = np.where(den > 1e-9 * A * C, np.clip((B * E - C * D) / np.maximum(den, 1e-14), 0, 1), .5)
    t = (B * s + E) / C
    u = np.clip(t, 0, 1)
    return np.where(t != u, np.clip((B * u - D) / A, 0, 1), s), u


class _Contact:
    """Keeps layers apart.

    Most of a simulation's time is spent here, so who can meet whom is worked out as whole tables
    (every corner against every triangle, every edge against every edge) instead of pair by pair.
    """

    def __init__(self, mesh):
        T, E, N = np.array(mesh.tris), np.array(mesh.bars), len(mesh.verts)
        self.T, self.E = T, E
        shared = lambda A, B: (A[:, None, :, None] == B[None, :, None, :]).any((2, 3))    # have a vertex in common?
        self.ct = ~shared(np.arange(N)[:, None], T)
        self.ee = np.triu(~shared(E, E), 1)
        self.te = ~shared(T, E)
        t, e = self.te.nonzero()
        self.pierce = np.c_[E[e], T[t]]                 # every edge that could ever pass through a triangle

    def near(self, X, r):
        """Remember only the pairs that could meet before the next call."""
        def box(Q):                                     # corners of the boxes, one row per axis
            P = X[Q].transpose(1, 2, 0)
            lo, hi = P[0], P[0]
            for q in P[1:]:
                lo, hi = np.minimum(lo, q), np.maximum(hi, q)
            return lo, hi

        def meets(a, b, possible):
            m = possible
            for k in range(3):
                m = m & (a[0][k][:, None] - r < b[1][k][None, :]) & (b[0][k][None, :] - r < a[1][k][:, None])
            return np.divmod(np.flatnonzero(m), m.shape[1])

        T, E = self.T, self.E
        point, tri, edge = (X.T, X.T), box(T), box(E)
        v, t = meets(point, tri, self.ct)
        self.c = np.column_stack([v, T.take(t, 0)])
        i, j = meets(edge, edge, self.ee)
        self.e = np.column_stack([E.take(i, 0), E.take(j, 0)])
        t, e = meets(tri, edge, self.te)
        ends = E.take(e, 0)
        self.p = np.column_stack([ends, T.take(t, 0)])
        self.at = t, ends[:, 0] * len(T) + t, ends[:, 1] * len(T) + t
        self.t = np.unique(t)

    def pairs(self, X):
        """(corners, weights, direction, distance) of all pairs closer than GAP."""
        # Nothing is closer to a triangle than to its plane, nor two edges than the planes they span.
        # That rules out most pairs at a fraction of the price of finding their closest points.
        def cross(u, v):
            return np.column_stack([u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                                    u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]])

        def maybe(Q, to, n):
            d = (to * n).sum(1)
            return Q.take(np.flatnonzero(d * d <= GAP * GAP * (n * n).sum(1)), 0)

        p, a, b, c = (X.take(self.c[:, k], 0) for k in range(4))
        C = maybe(self.c, p - a, cross(b - a, c - a))
        a, b, c, d = (X.take(self.e[:, k], 0) for k in range(4))
        E = maybe(self.e, a - c, cross(b - a, d - c))
        P, R = X.take(C, 0), X.take(E, 0)
        w1 = np.c_[np.ones(len(P)), -_on_triangle(P[:, 0], P[:, 1], P[:, 2], P[:, 3])]
        s, t = _between_edges(R[:, 0], R[:, 1], R[:, 2], R[:, 3])
        q, w = np.r_[C, E], np.r_[w1, np.c_[1 - s, s, t - 1, -t]]
        d = (X[q] * w[:, :, None]).sum(1)
        L = np.linalg.norm(d, axis=1)
        k = L < GAP
        return q[k], w[k], d[k] / np.maximum(L[k], 1e-9)[:, None], np.maximum(L[k], 1e-6)

    def crossing(self, X, Q=None):
        """Does an edge pass through a triangle?  Q: the pairs to check, if not the remembered ones."""
        if Q is None:
            # first which side of each triangle's plane every vertex is on, as one table
            p0, p1, p2 = (X.take(self.T[:, k], 0) for k in range(3))
            u, w = p1 - p0, p2 - p0
            n = np.column_stack([u[:, 1] * w[:, 2] - u[:, 2] * w[:, 1], u[:, 2] * w[:, 0] - u[:, 0] * w[:, 2],
                                 u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]])
            side = (X @ n.T - (p0 * n).sum(1)).ravel()
            t, ia, ib = self.at
            m = np.flatnonzero(side.take(ia) * side.take(ib) < 0)
            if not len(m):
                return False
            Q, n, da, db = self.p.take(m, 0), n.take(t.take(m), 0), side.take(ia.take(m)), side.take(ib.take(m))
            a, b, p, q, r = (X.take(Q[:, k], 0) for k in range(5))
        else:
            a, b, p, q, r = X[Q].transpose(1, 0, 2)
            n = np.cross(q - p, r - p)
            da, db = ((a - p) * n).sum(1), ((b - p) * n).sum(1)
            m = da * db < 0
            if not m.any():
                return False
            a, b, p, q, r, n, da, db = (x[m] for x in (a, b, p, q, r, n, da, db))
        x = a + (b - a) * (da / (da - db))[:, None]
        tri = [p, q, r]
        for k in range(3):                              # the edge must go through inside all three sides
            d, y = tri[(k + 1) % 3] - tri[k], x - tri[k]
            keep = np.flatnonzero((d[:, 1] * y[:, 2] - d[:, 2] * y[:, 1]) * n[:, 0] + (d[:, 2] * y[:, 0] - d[:, 0] * y[:, 2]) * n[:, 1]
                                  + (d[:, 0] * y[:, 1] - d[:, 1] * y[:, 0]) * n[:, 2] > 0)
            if not len(keep):
                return False
            x, n = x.take(keep, 0), n.take(keep, 0)
            tri = [z.take(keep, 0) for z in tri]
        return True


GAP, PUSH, REACH = .12, .02, .25        # layers stay this far apart (in squares), how hard, longest move
BAR = 60.0                              # stiffness of edges
STEPS, PRESS, RELAX = 60, 20, 6
WAYS = [dict(lead=.6, by="short"), dict(), dict(stiff=.3), dict(lead=.6, by="rim"), dict(lead=1.5, stiff=.3), dict(pull=.05, lead=.6),
        dict(stiff=.1), dict(lead=1.5, by="rim", stiff=.3), dict(lead=.6, by="long")]


def _close(mesh, contact, end, stiff=1.0, pull=0.0, lead=0.0, by="mid", halt=lambda: False, part=None):
    """One attempt: (shapes, how far the creases closed: mean and worst, largest stretch).

    part: (shape, fold angles, angles to reach, how much each crease insists, steps) to carry on from a
    half folded sheet and close only some creases; the result then ends with the new shape and angles.
    """
    N = len(mesh.verts)
    flat = np.c_[mesh.flat - mesh.flat.mean(0), np.zeros(N)]
    B, H, s = np.array(mesh.bars), np.array(mesh.hinges), np.array(mesh.sign, float)
    L0 = np.linalg.norm(flat[B[:, 0]] - flat[B[:, 1]], axis=1)
    long = np.linalg.norm(flat[H[:, 0]] - flat[H[:, 1]], axis=1)
    out_ = np.abs((flat[H[:, 0]] + flat[H[:, 1]])[:, :2] / 2).max(1) / np.abs(flat).max()
    late = {"mid": out_, "rim": 1 - out_, "long": 1 - long / long.max(), "short": long / long.max()}[by]
    kb, kh = np.sqrt(BAR / L0), np.sqrt(np.where(s != 0, .6, stiff) * long)
    nb, nh = len(B), len(H)
    dof = lambda Q: (3 * Q[:, :, None] + np.arange(3)).reshape(len(Q), 3 * Q.shape[1])
    rows = np.r_[np.repeat(np.arange(nb), 6), np.repeat(np.arange(nh), 12) + nb]
    cols = np.r_[dof(B).ravel(), dof(H).ravel()]
    X = flat.copy()
    steps, press, relax = STEPS, PRESS, RELAX
    if part is not None:
        X, from_, aim, insist, steps, press = part
        relax, pull = 0, 0.0
        kh = np.sqrt(insist * long)
    z = end[:, 2]
    seen = np.zeros(nh)
    if part is None:
        X[:, 2] = .05 * (z - z.mean()) / max(1, np.ptp(z)) + np.random.default_rng(0).normal(0, 1e-3, N)
    else:
        seen = from_.copy()
    eye, shapes = identity(3 * N, format="csc"), [flat if part is None else X]

    def state(X, want, goal, kh):
        d = X[B[:, 1]] - X[B[:, 0]]
        L = np.linalg.norm(d, axis=1)
        th, grad = _angles(X, H)
        th = seen + (th - seen + np.pi) % (2 * np.pi) - np.pi       # never jump from +180 to -180
        r = np.r_[kb * (L - L0), kh * (th - want)]
        q, w, n, D = contact.pairs(X)
        y = D / GAP
        e = .5 * (r @ r) + PUSH * (-(y - 1) ** 2 * np.log(y)).sum() + .5 * pull * ((X - goal) ** 2).sum()
        return e, r, d / L[:, None], th, grad, (q, w, n, y)

    firm = kh
    for step in range(1, steps + press + relax + 1):
        if halt():
            break
        t = min(1, step / steps)
        if part is None:
            want = s * np.pi * np.clip(t * (1 + lead) - lead * late, 0, 1)
            goal = flat * (1 - t) + end * t
        else:
            want, goal = from_ * (1 - t) + aim * t, X
        kh = firm * 1.12 ** (max(0, step - steps) if step <= steps + press else 0)
        contact.near(X, GAP + 2 * REACH)
        X0, now = X, state(X, want, goal, kh)
        for _ in range(12):
            e, r, u, th, grad, (q, w, n, y) = now
            J = coo_matrix((np.r_[(kb[:, None] * np.c_[-u, u]).ravel(), (kh[:, None] * np.c_[grad[0], grad[1], grad[2], grad[3]]).ravel()],
                            (rows, cols)), shape=(nb + nh, 3 * N)).tocsc()
            b1 = (-2 * (y - 1) * np.log(y) - (y - 1) ** 2 / y) * PUSH / GAP
            b2 = np.maximum(-2 * np.log(y) - 4 * (y - 1) / y + (y - 1) ** 2 / y ** 2, 0) * PUSH / GAP ** 2
            C, at = (w[:, :, None] * n[:, None, :]).reshape(len(q), 12), dof(q).ravel()
            D = coo_matrix(((C * np.sqrt(b2)[:, None]).ravel(), (np.repeat(np.arange(len(q)), 12), at)), shape=(len(q), 3 * N)).tocsc()
            G = J.T @ r + np.bincount(at, (C * b1[:, None]).ravel(), 3 * N) + pull * (X - goal).ravel()
            dx = splu((J.T @ J + D.T @ D + (.02 + pull) * eye).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0,
                      options=dict(SymmetricMode=True)).solve(-G).reshape(N, 3)
            a, ok = min(1, REACH / max(np.linalg.norm(dx, axis=1).max(), 1e-9)), False
            for _ in range(12):
                Y = X + a * dx
                if np.abs(Y - X0).max() < 2 * REACH and not contact.crossing(Y):
                    new = state(Y, want, goal, kh)
                    if new[0] < e:
                        ok = True
                        break
                a *= .5
            if ok:
                X, now, seen = Y, new, new[3]
                if np.abs(X - shapes[-1]).max() > REACH:
                    shapes.append(X)
            far = np.abs(X - X0).max()
            if far > (REACH if ok else REACH / 2):
                contact.near(X, GAP + 2 * REACH)
                X0, now = X, state(X, want, goal, kh)
            elif not ok:
                break
            if ok and e - now[0] < 1e-4 * max(e, 1e-3):
                break
        shapes.append(X)
    done = step == steps + press + relax
    shut = (s * seen)[s != 0] / np.pi
    strain = float(np.abs(np.linalg.norm(X[B[:, 1]] - X[B[:, 0]], axis=1) / L0 - 1).max())
    if part is not None:
        return shapes, strain, done, X, seen
    return shapes, float(shut.mean()), float(shut.min()), strain, done


def base_shape(g, mesh):
    """Corners of the mesh in the folded base: limbs spread out, pleats standing up."""
    out = []
    for v in mesh.verts:
        k, p, q, d = g.spot(*v)
        t = d / (int(g.cells[k]))
        out.append([*(g.node_xy[p] * (1 - t) + g.node_xy[q] * t), float(g.z[v])])
    return np.array(out)


# ways of closing one part: (steps, press, how much closing creases insist, and the others)
TRIES = [(40, 6, .6, .02), (40, 0, .6, .02), (60, 6, 1.5, .02), (40, 6, .6, .004), (30, 6, 1.0, .08), (40, 2, 3.0, .01)]


_ONE = threading.Lock()         # the window and the background thread may both ask for the next part


class Parts:
    """The closing of a sheet part by part.  Each part carries on from where the one before stopped."""

    def __init__(self, g):
        try:
            self.mesh = Mesh(g)
        except ValueError:                              # a facet with a hole in it
            self.mesh = Mesh(g, False)
        mesh = self.mesh
        self.parts = stages.split(g, mesh)
        self.contact, self.end = None, base_shape(g, mesh)
        self.end -= self.end.mean(0)
        N = len(mesh.verts)
        self.flat = np.c_[mesh.flat - mesh.flat.mean(0), np.zeros(N)]
        rise = self.end[:, 2] - self.end[:, 2].mean()
        self.X = self.flat.copy()
        self.X[:, 2] = .05 * rise / max(1, np.ptp(self.end[:, 2])) + np.random.default_rng(0).normal(0, 1e-3, N)
        self.seen = np.zeros(len(mesh.hinges))
        self.on = np.zeros(len(mesh.hinges), bool)
        self.done = []                                  # per part made: dict(shapes, shut, strain, ok)

    def make(self, stop=lambda: False, patience=18.0):
        """Simulate the next part.  False if it was interrupted, and is still to be made."""
        with _ONE:
            return len(self.done) == len(self.parts) or self._make(stop, patience)

    def _make(self, stop, patience):
        mesh, i = self.mesh, len(self.done)
        if self.contact is None:
            self.contact = _Contact(mesh)
        sign = np.array(mesh.sign, float)
        new = self.parts[i]["creases"]
        on = self.on | new
        last = i == len(self.parts) - 1
        aim = np.where(on, sign * np.pi, 0.0)
        start, best = time.time(), None
        # once a sheet has refused one part, trying hard for the later ones only keeps people waiting
        for tried, (steps, press, hold, give) in enumerate(TRIES[:1 if any(not d["ok"] for d in self.done) else None]):
            # creases still to come give way; those inside a facet keep it flat
            insist = np.where(sign == 0, 1.0, np.where(on, hold * (2.5 if last else 1), give))
            limit = min(start + patience, time.time() + (patience if best is None else patience / 3))
            got = _close(mesh, self.contact, self.end, halt=lambda: stop() or time.time() > limit,
                         part=(self.X, self.seen, aim, insist, steps * 3 // 2 if last else steps, press * 3 if last else press))
            if stop():
                return False
            closed = (sign * got[4])[new].mean() / np.pi
            score = closed - 2 * max(0, got[1] - .2)
            if last:
                score += 2 * (sign * got[4])[sign != 0].mean() / np.pi
            if best is None or got[2] and score > best[0]:
                best = (score, got)
            # good is good enough; fairly good is, too, once a few ways have been tried.  The last part
            # is judged by the whole sheet, which it leaves as the base.
            judged, high = ((sign * got[4])[sign != 0].mean() / np.pi, .95) if last else (closed, .85)
            if got[2] and got[1] < .3 and (judged > high or judged > high - .07 and tried >= 2) or time.time() - start > patience:
                break
        shapes, strain, done, X, seen = best[1]
        shut = float((sign * seen)[new].mean() / np.pi)
        ok = shut > .65 and strain < .45
        shapes = [self.flat] + shapes[1:] if i == 0 else shapes
        for k in range(1, len(shapes)):                 # keep the view steady
            shapes[k] = _turn(shapes[k], shapes[k - 1])
        if ok:                                          # a part that failed is not carried into the next
            self.X, self.seen, self.on = shapes[-1], seen, on
        times, shapes = _even(shapes, 90)
        self.done.append(dict(shapes=shapes, times=times, shut=shut, strain=strain, ok=ok,
                              total=float((sign * self.seen)[sign != 0].mean() / np.pi)))
        return True


def fold(g, patience=40.0, stop=lambda: False):
    """(mesh, times from 0 to 1, shapes from the flat sheet to the closed base).  mesh.shut: how far it closed, 0 to 1."""
    start = time.time()
    try:
        mesh = Mesh(g)
    except ValueError:                                  # a facet with a hole in it
        mesh = Mesh(g, False)
    flat, end = mesh.flat - mesh.flat.mean(0), base_shape(g, mesh)
    end -= end.mean(0)
    U, _, Vt = np.linalg.svd(end[:, :2].T @ flat)
    end[:, :2] = end[:, :2] @ (U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt)
    contact, best = _Contact(mesh), None
    for way in WAYS:
        limit = start + patience * (1 if best else 4)
        got = _close(mesh, contact, end, halt=lambda: time.time() > limit or stop(), **way)
        score = got[1] + .3 * got[2] - .7 * max(0, got[3] - .1)
        if got[4] and (best is None or score > best[0]):
            best = (score, got)
        # Stop at a clean fold, and don't keep somebody waiting for a slightly better one than a good one.
        spent = time.time() - start
        if best:
            shut, worst, strain = best[1][1:4]
            if shut > .95 and worst > .7 and strain < .2 or shut > .93 and spent > 6 or shut > .9 and spent > 15:
                break
        if spent > patience or stop():
            break
    if best is None:
        best = (0, got)
    shapes, mesh.shut, mesh.worst, mesh.strain, _ = best[1]
    for k in range(1, len(shapes)):                     # keep the view steady
        shapes[k] = _turn(shapes[k], shapes[k - 1])
    times, shapes = _even(shapes)
    return mesh, times, shapes


def _even(shapes, count=180):
    """The same motion at an even pace.  Only shapes that were checked are used, never a blend of two."""
    at = np.cumsum([0.0] + [float(np.linalg.norm(b - a, axis=1).mean()) + .002 for a, b in zip(shapes, shapes[1:])])
    keep = sorted({int(np.abs(at - x).argmin()) for x in np.linspace(0, at[-1], count)})
    return [at[k] / at[-1] for k in keep], [shapes[k] for k in keep]


def _turn(X, P):
    """X moved and turned to lie as close to P as it can."""
    Y = X - X.mean(0)
    U, _, Vt = np.linalg.svd(Y.T @ (P - P.mean(0)))
    return Y @ (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt)
