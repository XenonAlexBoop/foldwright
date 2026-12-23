"""How the sheet closes into the folded base, for the animation.

The grid triangles are merged into the real facets first, so only true creases bend.  Then, for
each small step, a damped Gauss-Newton solve finds the shape in which edges keep their length,
facets stay flat and creases close evenly, on the way between the two shapes known exactly.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import splu


BAR, FOLD, STIFF, PULL = 60.0, 0.05, 1.0, 0.3        # keep lengths, close creases, stay flat, follow the way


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


def base_shape(g, mesh):
    """Corners of the mesh in the folded base: limbs spread out, pleats standing up."""
    out = []
    for v in mesh.verts:
        k, p, q, d = g.spot(*v)
        t = d / (2 * int(g.lengths[k]))
        out.append([*(g.node_xy[p] * (1 - t) + g.node_xy[q] * t), float(g.z[v])])
    return np.array(out)


def fold(g, steps=30, rounds=40, tell=None):
    """(mesh, shapes from the flat sheet to the folded base).

    Both ends are known exactly.  Between them the corners are led along a straight blend, while
    facets keep their size and stay flat and creases close evenly in their own direction.
    """
    try:
        mesh = Mesh(g)
    except ValueError:                                  # a facet with a hole in it
        mesh = Mesh(g, False)
    N = len(mesh.verts)
    flat = np.c_[mesh.flat - mesh.flat.mean(0), np.zeros(N)]
    end = base_shape(g, mesh)
    end -= end.mean(0)
    U, _, Vt = np.linalg.svd(end[:, :2].T @ flat[:, :2])
    end[:, :2] = end[:, :2] @ (U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt)
    B = np.array(mesh.bars)
    L0 = np.linalg.norm(flat[B[:, 0]] - flat[B[:, 1]], axis=1)
    H = np.array(mesh.hinges)
    s = np.array(mesh.sign, float)
    len_h = np.linalg.norm(flat[H[:, 0]] - flat[H[:, 1]], axis=1)
    kb = np.sqrt(BAR / L0)
    kh = np.sqrt(np.where(s != 0, FOLD, STIFF) * len_h)
    mass = np.zeros(N)
    for t in mesh.tris:
        a, b, c = flat[list(t)]
        mass[list(t)] += np.linalg.norm(np.cross(b - a, c - a)) / 6
    kg = np.repeat(np.sqrt(PULL * mass), 3)
    nb, nh = len(B), len(H)
    rb = np.repeat(np.arange(nb), 6)
    cb = np.stack([3 * B[:, 0], 3 * B[:, 0] + 1, 3 * B[:, 0] + 2, 3 * B[:, 1], 3 * B[:, 1] + 1, 3 * B[:, 1] + 2], 1).ravel()
    rh = np.repeat(np.arange(nh), 12) + nb
    ch = np.stack([3 * H[:, q] + a for q in range(4) for a in range(3)], 1).ravel()
    rows, cols = np.r_[rb, rh, np.arange(3 * N) + nb + nh], np.r_[cb, ch, np.arange(3 * N)]
    eye = identity(3 * N, format="csc")
    shut, _ = _angles(end, H)
    shut = np.where(np.abs(shut) > 3.0, np.where(s != 0, s * np.pi, 0.0), shut)

    def state(X, want, goal):
        d = X[B[:, 1]] - X[B[:, 0]]
        L = np.linalg.norm(d, axis=1)
        th, grad = _angles(X, H)
        off = (th - want + np.pi) % (2 * np.pi) - np.pi
        return np.r_[kb * (L - L0), kh * off, kg * (X - goal).ravel()], d / np.maximum(L, 1e-9)[:, None], grad

    twin = _mirror(g, mesh, flat, end)
    X, out, strain = flat + 0.0, [flat], 0.0
    for q in range(1, steps):
        t = q / steps
        goal = flat * (1 - t) + end * t
        want = shut * t
        X = X + (end - flat) / steps
        damp = 1e-3
        r, u, grad = state(X, want, goal)
        cost = r @ r
        for _ in range(rounds):
            vb = (kb[:, None] * np.c_[-u, u]).ravel()
            vh = (kh[:, None] * np.c_[grad[0], grad[1], grad[2], grad[3]]).ravel()
            J = coo_matrix((np.r_[vb, vh, kg], (rows, cols)), shape=(nb + nh + 3 * N, 3 * N)).tocsc()
            A, b = (J.T @ J).tocsc(), -(J.T @ r)
            moved = False
            for _ in range(7):
                dx = splu(A + damp * eye).solve(b).reshape(N, 3)
                big = np.abs(dx).max()
                if big > 1.0:
                    dx *= 1.0 / big
                r2, u2, grad2 = state(X + dx, want, goal)
                c2 = r2 @ r2
                if c2 < cost:
                    gain = (cost - c2) / max(cost, 1e-12)
                    X, r, u, grad, cost = X + dx, r2, u2, grad2, c2
                    damp = max(damp / 4, 1e-6)
                    moved = True
                    break
                damp *= 6
            if not moved or gain < 3e-3:
                break
        strain = max(strain, float(np.abs(np.linalg.norm(X[B[:, 1]] - X[B[:, 0]], axis=1) / L0 - 1).max()))
        if twin is not None:
            X = (X + twin(X)) / 2
        out.append(X.copy())
        if tell:
            tell(t)
    out.append(end)
    for _ in range(3):                                  # no jerks
        out = [out[0]] + [(a + 2 * b + c) / 4 for a, b, c in zip(out, out[1:], out[2:])] + [out[-1]]
    mesh.strain = strain
    mesh.last = float(np.linalg.norm(out[-1] - out[-2], axis=1).max())
    return mesh, out


def _mirror(g, mesh, flat, end):
    """Function that reflects a shape in the axis of symmetry, if the folds agree on both sides."""
    if not g.axis:
        return None
    look = [mesh.index.get(g.mirror(v)) for v in mesh.verts]
    if None in look:
        return None
    R = np.diag([-1.0, 1, 1]) if g.axis == "book" else np.array([[0, 1.0, 0], [1, 0, 0], [0, 0, 1]])
    if max(np.abs(P[look] @ R - P).max() for P in (flat, end)) > .3:
        return None
    way = {frozenset(h[:2]): q for h, q in zip(mesh.hinges, mesh.sign) if q}
    same = [way.get(frozenset(look[i] for i in h)) == q for h, q in way.items()]
    return (lambda X: X[look] @ R) if np.mean(same) > .8 else None
