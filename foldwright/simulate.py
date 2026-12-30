"""Folds the crease pattern in 3-D as solid paper, for the animation.

The grid triangles are merged into the real facets.  Every crease is a hinge that is slowly
driven shut.  Edges resist stretching, facets resist bending, and layers push each other away
before they touch.  A step in which paper would pass through paper is never taken, so every
picture is something a sheet can really do.  The whole closing is one movement: the sheet is
gathered, then pressed shut a few creases at a time (see stages).
"""
from __future__ import annotations

import math
import threading
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import splu

from . import background, stages


LONG = 4                        # squares of crease between joints: real paper can curve along a long fold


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
            loop = loops[0]
            if LONG:                                    # a long crease of real paper can curve: give it joints
                loop = []
                for a, b in zip(loops[0], loops[0][1:] + loops[0][:1]):
                    lo, hi = min(a, b), max(a, b)
                    n = max(abs(hi[0] - lo[0]), abs(hi[1] - lo[1]))
                    mid = []
                    if not (hi[0] - lo[0]) % n and not (hi[1] - lo[1]) % n:
                        m = -(-n // LONG)
                        mid = [(lo[0] + (hi[0] - lo[0]) // n * round(j * n / m), lo[1] + (hi[1] - lo[1]) // n * round(j * n / m))
                               for j in range(1, m)]
                    loop += [a] + (mid if a == lo else mid[::-1])
            self.polys.append(loop)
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
            if area <= 1e-7:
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
GATHER = .65                            # how far shut everything is before the first part is pressed
PULL, FREE = 6.0, .001                  # how hard creases, and lines that are not folds, hold their angle
GATHERING, PRESSING = 16, 6             # aims while gathering, and while pressing one part
SUB, PRESS = 16, 30                     # solver steps per aim, and steps of the last press
BROKEN = .8                             # stretch beyond this means the simulation has come apart
BEHIND = 1.9                            # the sheet is turned only for folds further round than this (radians)
RECIPE = GATHER, PULL, FREE, GATHERING, PRESSING, SUB, PRESS, LONG

def _close(mesh, contact, X, from_, aim, insist, steps, press, halt=lambda: False):
    """Carry on from the shape X, whose fold angles are from_, towards the angles aim.

    insist: how hard each crease pulls towards its angle.  Returns (shapes passed through, largest stretch,
    whether it ran to the end, the new shape, its angles).
    """
    N = len(mesh.verts)
    flat = np.c_[mesh.flat - mesh.flat.mean(0), np.zeros(N)]
    B, H = np.array(mesh.bars), np.array(mesh.hinges)
    L0 = np.linalg.norm(flat[B[:, 0]] - flat[B[:, 1]], axis=1)
    long = np.linalg.norm(flat[H[:, 0]] - flat[H[:, 1]], axis=1)
    kb, firm = np.sqrt(BAR / L0), np.sqrt(insist * long)
    nb, nh = len(B), len(H)
    dof = lambda Q: (3 * Q[:, :, None] + np.arange(3)).reshape(len(Q), 3 * Q.shape[1])
    rows = np.r_[np.repeat(np.arange(nb), 6), np.repeat(np.arange(nh), 12) + nb]
    cols = np.r_[dof(B).ravel(), dof(H).ravel()]
    ne = nb + nh
    seen, eye, shapes = from_.copy(), identity(3 * N, format="csc"), [X]

    def state(X, want, kh):
        d = X[B[:, 1]] - X[B[:, 0]]
        L = np.linalg.norm(d, axis=1)
        th, grad = _angles(X, H)
        th = seen + (th - seen + np.pi) % (2 * np.pi) - np.pi       # never jump from +180 to -180
        r = np.r_[kb * (L - L0), kh * (th - want)]
        q, w, n, D = contact.pairs(X)
        y = D / GAP
        e = .5 * (r @ r) + PUSH * (-(y - 1) ** 2 * np.log(y)).sum()
        return e, r, d / L[:, None], th, grad, (q, w, n, y)

    step = 0
    for step in range(1, steps + press + 1):
        if halt():
            break
        t = min(1, step / steps)
        want = from_ * (1 - t) + aim * t
        kh = firm * 1.12 ** max(0, step - steps)        # then stiffen the creases, to press it flat
        contact.near(X, GAP + 2 * REACH)
        X0, now = X, state(X, want, kh)
        for _ in range(12):
            e, r, u, th, grad, (q, w, n, y) = now
            data = [(kb[:, None] * np.c_[-u, u]).ravel(), (kh[:, None] * np.c_[grad[0], grad[1], grad[2], grad[3]]).ravel()]
            J = coo_matrix((np.concatenate(data), (rows, cols)), shape=(ne, 3 * N)).tocsc()
            b1 = (-2 * (y - 1) * np.log(y) - (y - 1) ** 2 / y) * PUSH / GAP
            b2 = np.maximum(-2 * np.log(y) - 4 * (y - 1) / y + (y - 1) ** 2 / y ** 2, 0) * PUSH / GAP ** 2
            C, at = (w[:, :, None] * n[:, None, :]).reshape(len(q), 12), dof(q).ravel()
            D = coo_matrix(((C * np.sqrt(b2)[:, None]).ravel(), (np.repeat(np.arange(len(q)), 12), at)), shape=(len(q), 3 * N)).tocsc()
            G = J.T @ r + np.bincount(at, (C * b1[:, None]).ravel(), 3 * N)
            dx = splu((J.T @ J + D.T @ D + .02 * eye).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0,
                      options=dict(SymmetricMode=True)).solve(-G).reshape(N, 3)
            a, ok = min(1, REACH / max(np.linalg.norm(dx, axis=1).max(), 1e-9)), False
            for _ in range(12):
                Y = X + a * dx
                if np.abs(Y - X0).max() < 2 * REACH and not contact.crossing(Y):
                    new = state(Y, want, kh)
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
                X0, now = X, state(X, want, kh)
            elif not ok:
                break
            if ok and e - now[0] < 1e-4 * max(e, 1e-3):
                break
        shapes.append(X)
    strain = float(np.abs(np.linalg.norm(X[B[:, 1]] - X[B[:, 0]], axis=1) / L0 - 1).max())
    return shapes, strain, step == steps + press, X, seen


_ONE = threading.Lock()         # the window and the background thread may both ask for the next part


def _pieces(mesh, chosen):
    """The chosen creases in connected pieces, the largest first."""
    up = {}

    def find(a):
        while up.setdefault(a, a) != a:
            up[a] = up[up[a]]
            a = up[a]
        return a
    ids = np.flatnonzero(chosen)
    for h in ids:
        up[find(mesh.hinges[h][0])] = find(mesh.hinges[h][1])
    got = defaultdict(list)
    for h in ids:
        got[find(mesh.hinges[h][0])].append(h)
    out = []
    for hs in sorted(got.values(), key=len, reverse=True):
        m = np.zeros(len(chosen), bool)
        m[hs] = True
        out.append(m)
    return out


def _lay(shapes):
    """A closed base often ends up standing on its edge, where it can't be looked at from above.  Tip it over
    onto its broad side, a little more with every shape."""
    end = shapes[-1] - shapes[-1].mean(0)
    _, size, axes = np.linalg.svd(end, full_matrices=False)
    n = axes[2] * (1 if axes[2][2] >= 0 else -1)
    angle = math.acos(min(1.0, n[2]))
    if angle < .5 or size[2] > .5 * size[1]:
        return shapes
    k = np.cross(n, (0.0, 0.0, 1.0))
    k /= np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    out = []
    for i, X in enumerate(shapes):
        a = angle * i / max(1, len(shapes) - 1)
        R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
        mid = X.mean(0)
        Y = (X - mid) @ R.T + mid
        Y[:, 2] -= Y[:, 2].min()
        out.append(Y)
    return out


def _follow(X, ref, still):
    """X moved and turned, as a whole, so that its corners `still` stay where they are in ref; then set down
    on the table."""
    if still.sum() < 6:
        still = np.ones(len(X), bool)
    a, b = X[still], ref[still]
    U, _, Vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    Y = (X - a.mean(0)) @ R + b.mean(0)
    Y[:, 2] -= Y[:, 2].min()
    return Y


class Parts:
    """The closing of a sheet part by part, the way a folding video goes.  It is one movement of one sheet:
    every crease is first gathered most of the way shut, then each part in turn is pressed the rest of the
    way.  A part starts from exactly the paper the part before left, so nothing is ever opened again.
    """

    def __init__(self, g=None, mesh=None, parts=None):
        """g: a GridPattern; or else the mesh and the parts, for a pattern that isn't one."""
        if mesh is None:
            try:
                mesh = Mesh(g)
            except ValueError:                          # a facet with a hole in it
                mesh = Mesh(g, False)
        self.mesh = mesh
        self.parts = stages.split(g, mesh) if parts is None else parts
        self.contact = self.name = None
        N = len(mesh.verts)
        self.flat = np.c_[mesh.flat - mesh.flat.mean(0), np.zeros(N)]
        self.X = self.flat.copy()                       # the paper after the parts made so far
        self.X[:, 2] = .02 + np.random.default_rng(0).uniform(0, .02, N)
        sign = np.array(mesh.sign)
        self.part_of = np.full(len(mesh.hinges), len(self.parts) - 1)
        for i in range(len(self.parts) - 1, -1, -1):
            self.part_of[self.parts[i]["creases"] & (sign != 0)] = i
        self.seen = np.zeros(len(mesh.hinges))
        self.on = np.zeros(len(mesh.hinges), bool)
        self.turn = 0.0
        self.done = []          # per part made: dict(shapes, times, shut, strain, ok, act, before, turn, gathered)

    def make(self, stop=lambda: False):
        """Simulate the next part.  False if it was interrupted, and is still to be made."""
        with _ONE:
            return len(self.done) == len(self.parts) or self._make(stop)

    def _make(self, stop):
        i = len(self.done)
        self.name = self.name or background.name_of(self.mesh, self.parts)
        got = background.load(self.name, i)
        if got is None:
            got = background.work(self.name, self, stop) if background.REMOTE else self.work(stop)
            if got is None:
                return False
            background.save(self.name, i, got)
        entry, self.X, self.seen, self.on, self.turn = got
        self.done.append(entry)
        return True

    def state(self):
        """What the next part starts from."""
        return self.X, self.seen, self.on, self.turn, len(self.done)

    @classmethod
    def resume(cls, mesh, parts, state):
        """The same sheet in another process."""
        sheet = cls.__new__(cls)
        sheet.mesh, sheet.parts, sheet.contact = mesh, parts, None
        sheet.flat = np.c_[mesh.flat - mesh.flat.mean(0), np.zeros(len(mesh.verts))]
        sheet.X, sheet.seen, sheet.on, sheet.turn, made = state
        sheet.done = [None] * made
        sign = np.array(mesh.sign)
        sheet.part_of = np.full(len(mesh.hinges), len(parts) - 1)
        for i in range(len(parts) - 1, -1, -1):
            sheet.part_of[parts[i]["creases"] & (sign != 0)] = i
        return sheet

    def work(self, stop=lambda: False):
        """Fold the next part.  Returns (its entry, then what the part after starts from), or None."""
        mesh, H = self.mesh, np.array(self.mesh.hinges)
        if self.contact is None:
            self.contact = _Contact(mesh)
        sign = np.array(mesh.sign, float)
        i, n = len(self.done), len(self.parts)
        new = self.parts[i]["creases"] & (sign != 0)
        before = (self.part_of < i) & (sign != 0)
        # where the creases stand, and go: those pressed already are shut, the others wait part of the way
        wait = GATHER if n > 1 else 0.0
        moves = []                                      # (how many aims, how shut each crease is at aim s of 0..1)
        if not i and n > 1:
            moves.append((GATHERING, lambda s: np.full(len(H), GATHER * s)))
        moves.append((PRESSING if n > 1 else GATHERING,
                      lambda s: np.where(self.part_of < i, 1.0, np.where(self.part_of == i, wait + (1 - wait) * s, wait))))
        X, seen, shapes, gathered = self.X, self.seen, [self.X], 0
        insist = np.where(sign == 0, FREE, PULL)
        halt = stop
        for count, how in moves:
            for k in range(1, count + 1):
                got = _close(mesh, self.contact, X, seen, sign * np.pi * how(k / count), insist, SUB, 0, halt=halt)
                if stop():
                    return None
                shapes, X, seen = shapes + got[0][1:], got[3], got[4]
            if count == GATHERING and len(moves) == 2:
                gathered = len(shapes) - 1
        if i == len(self.parts) - 1:                    # press the base flat, as far as the paper lets itself
            got = _close(mesh, self.contact, X, seen, sign * np.pi, insist, 2, PRESS, halt=halt)
            if stop():
                return None
            shapes, X, seen = shapes + got[0][1:], got[3], got[4]
        strain = got[1]
        # what has been pressed already stays where it is; the rest comes to it
        still = np.zeros(len(mesh.verts), bool)
        still[H[before].ravel()] = True
        out = [shapes[0]]
        for Y in shapes[1:]:
            out.append(_follow(Y, out[-1], still))
        if i == len(self.parts) - 1:
            out = _lay(out)
        shut = float((sign * seen)[new].mean() / np.pi) if new.any() else 1.0
        self.X, self.seen, self.on = out[-1], seen, self.on | new
        entry = dict(shapes=out, shut=shut, strain=strain, ok=strain < BROKEN, act=new, before=before)
        # the sheet is turned so that the part being folded is nearest
        end = out[-1]
        m = end[np.unique(H[new][:, :2])].mean(0)[:2] - end.mean(0)[:2]
        if np.linalg.norm(m) > .7:                      # turning the sheet for every step is hard to follow
            wanted = -math.pi / 2 - math.atan2(m[1], m[0])
            if not i or abs((wanted - self.turn + math.pi) % (2 * math.pi) - math.pi) > BEHIND:
                self.turn = wanted
        entry["turn"] = self.turn
        times, even = _even(out, 120 if gathered else 90)
        entry.update(times=times, shapes=even, gathered=_time_of(out, gathered))
        return entry, self.X, self.seen, self.on, self.turn


def _progress(shapes):
    return np.cumsum([0.0] + [float(np.linalg.norm(b - a, axis=1).mean()) + .002 for a, b in zip(shapes, shapes[1:])])


def _time_of(shapes, k):
    at = _progress(shapes)
    return float(at[k] / at[-1])


def _even(shapes, count=180):
    """The same motion at an even pace.  Only shapes that were checked are used, never a blend of two."""
    at = _progress(shapes)
    keep = sorted({int(np.abs(at - x).argmin()) for x in np.linspace(0, at[-1], count)})
    return [at[k] / at[-1] for k in keep], [shapes[k] for k in keep]
