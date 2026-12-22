"""Working with drawn outlines: finding the skeleton inside, and the outline fold."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

from .engine import FigureError


def simplify(points, tol):
    """Ramer-Douglas-Peucker."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-12:
        d = np.linalg.norm(P - a, axis=1)
    else:
        d = np.abs(ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])) / L
    k = int(np.argmax(d))
    if d[k] <= tol or k in (0, len(P) - 1):
        return np.array([a, b])
    return np.vstack([simplify(P[:k + 1], tol)[:-1], simplify(P[k:], tol)])


# ------------------------------------------------------------------ raster and skeleton

def _inside(poly, X, Y):
    inside = np.zeros(X.shape, bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        if y0 == y1:
            continue
        hit = (y0 > Y) != (y1 > Y)
        inside ^= hit & (X < (x1 - x0) * (Y - y0) / (y1 - y0) + x0)
    return inside


def raster(outlines, size=170, pad=3):
    """Union of outlines as a mask.  Returns mask, cell size, origin."""
    pts = np.vstack(outlines)
    lo, hi = pts.min(0), pts.max(0)
    cell = (hi - lo).max() / size
    if cell <= 0:
        raise FigureError("That shape is too small to read.")
    w, h = np.ceil((hi - lo) / cell).astype(int) + 2 * pad
    org = lo - pad * cell
    X, Y = np.meshgrid(org[0] + (np.arange(w) + .5) * cell, org[1] + (np.arange(h) + .5) * cell)
    mask = np.zeros(X.shape, bool)
    for o in outlines:
        mask |= _inside(np.asarray(o, float), X, Y)
    return mask, cell, org


def _thin(mask):
    """Zhang-Suen thinning."""
    a = mask.astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(np.roll(a, dy, 0), dx, 1) for dy, dx in
                 ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            B = sum(p)
            A = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0)
            else:
                c = (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            kill = (a == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if kill.any():
                a[kill] = 0
                changed = True
        if not changed:
            return a.astype(bool)


def skeleton(outlines, detail=0.5, spots=False):
    """Centre-line tree of a drawn shape.  detail 0..1: how small a bump still counts as a limb.

    Returns nodes {id: (x, y, 0)}, edges, and with `spots` also [(x, y, radius)] along the lines.
    """
    mask, cell, org = raster(outlines)
    lab, n = ndimage.label(mask)
    if n == 0:
        raise FigureError("Draw a closed outline first.")
    if n > 1:
        mask = lab == 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=1) | ndimage.binary_erosion(mask)
    dist = ndimage.distance_transform_edt(mask)
    ys, xs = np.nonzero(_thin(mask))
    if len(ys) < 3:
        raise FigureError("That shape has no limbs to find. The outline fold may suit it better.")
    ids = {(y, x): k for k, (y, x) in enumerate(zip(ys, xs))}
    r = [dist[y, x] for y, x in zip(ys, xs)]
    I, J, W = [], [], []
    for (y, x), k in ids.items():
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            q = ids.get((y + dy, x + dx))
            if q is not None:
                I.append(k), J.append(q), W.append(math.hypot(dy, dx))
    T = minimum_spanning_tree(csr_matrix((W, (I, J)), shape=(len(ids),) * 2)).tocoo()
    adj = defaultdict(set)
    for a, b in zip(T.row, T.col):
        adj[a].add(b), adj[b].add(a)
    # keep the piece with most pixels
    seen, best = set(), []
    for s in list(adj):
        if s not in seen:
            comp, st = [], [s]
            seen.add(s)
            while st:
                v = st.pop()
                comp.append(v)
                for w in adj[v] - seen:
                    seen.add(w), st.append(w)
            best = max(best, comp, key=len)
    adj = {k: adj[k] & set(best) for k in best}
    size = max(mask.shape)
    need = size * (0.16 - 0.13 * detail)

    def branches():
        for tip in [k for k in adj if len(adj[k]) == 1]:
            path, prev, cur = [tip], None, tip
            while True:
                nxt = [q for q in adj[cur] if q != prev]
                if (cur != tip and len(adj[cur]) != 2) or not nxt:
                    break
                prev, cur = cur, nxt[0]
                path.append(cur)
            L = sum(math.hypot(ys[a] - ys[b], xs[a] - xs[b]) for a, b in zip(path, path[1:]))
            yield L + r[tip] - r[path[-1]], path        # how far it sticks out of the body

    while True:                                         # drop bumps, smallest first
        bs = [b for b in branches() if len(adj[b[1][-1]]) >= 3]
        if not bs:
            break
        out, path = min(bs, key=lambda b: b[0])
        if out >= need:
            break
        for a in path[:-1]:
            for q in adj.pop(a):
                if q in adj:
                    adj[q].discard(a)
    P = np.c_[xs, ys].astype(float)
    nodes, edges = {}, []
    key = {k for k in adj if len(adj[k]) != 2}
    done = set()
    fresh = iter(range(10 ** 6, 2 * 10 ** 6))
    conv = lambda p: (float(org[0] + (p[0] + .5) * cell), float(org[1] + (p[1] + .5) * cell), 0.0)
    for a in key:
        for b in adj[a]:
            path, prev, cur = [a], a, b
            while cur not in key:
                path.append(cur)
                prev, cur = cur, next(q for q in adj[cur] if q != prev)
            path.append(cur)
            if (cur, path[-2]) in done:
                continue
            done.add((a, b))
            line = P[path].copy()
            for end in (0, -1):                         # reach out to the outline
                k = path[end]
                if len(adj[k]) == 1:
                    back = P[path[min(len(path) - 1, 8)] if end == 0 else path[max(-len(path), -9)]]
                    d = P[k] - back
                    tip = P[k] + d / (np.linalg.norm(d) + 1e-9) * r[k]
                    line = np.vstack([[tip], line]) if end == 0 else np.vstack([line, [tip]])
            line = simplify(line, size * 0.02)
            names = [a] + [next(fresh) for _ in line[1:-1]] + [cur]
            for k, p in zip(names, line):
                nodes[k] = conv(p)
            edges += list(zip(names, names[1:]))
    if spots:
        keep = list(adj)
        return nodes, edges, np.array([[*conv(P[k])[:2], r[k] * cell] for k in keep])
    return nodes, edges


# ------------------------------------------------------------------ folding excess paper behind

def _cut(poly, p, d):
    """Split a convex polygon by the line through p along d: (left part, right part)."""
    s = d[0] * (poly[:, 1] - p[1]) - d[1] * (poly[:, 0] - p[0])
    L, R = [], []
    n = len(poly)
    for i in range(n):
        a, b, sa, sb = poly[i], poly[(i + 1) % n], s[i], s[(i + 1) % n]
        if sa >= -1e-9:
            L.append(a)
        if sa <= 1e-9:
            R.append(a)
        if (sa > 1e-9 and sb < -1e-9) or (sa < -1e-9 and sb > 1e-9):
            q = a + (b - a) * sa / (sa - sb)
            L.append(q), R.append(q)
    f = lambda Q: np.array(Q) if len(Q) >= 3 and area(np.array(Q)) > 1e-7 else None
    return f(L), f(R)


def area(P):
    Q = np.roll(P, -1, 0)
    return abs((P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]).sum()) / 2


def fold_behind(target, paper=(1.0, 1.0), limit=30):
    """Simple folds taking the sheet to a convex polygon (counter-clockwise corners).

    Each layer is (polygon, colour side up?), listed front to back.
    Returns steps [(layers before, line start, line end, layers after)].
    """
    W, H = paper
    layers = [(np.array([[0, 0], [W, 0], [W, H], [0, H]], float), True)]
    T = np.asarray(target, float)
    steps = []
    while len(steps) < limit:
        best = None
        for i in range(len(T)):
            p, d = T[i], T[(i + 1) % len(T)] - T[i]
            d = d / np.linalg.norm(d)
            out = [(_cut(L, p, d)) for L, _ in layers]
            reach = max((float(np.max(-(d[0] * (R[:, 1] - p[1]) - d[1] * (R[:, 0] - p[0]))))
                         for _, R in out if R is not None), default=0)
            if reach > 4e-3 and (best is None or reach > best[0]):
                best = (reach, i, p, d, out)
        if best is None:
            break
        _, i, p, d, out = best
        stay = [(L, c) for (L, _), (_, c) in zip(out, layers) if L is not None]
        n = np.array([-d[1], d[0]])
        moved = [((R - 2 * ((R - p) @ n)[:, None] * n)[::-1], not c)
                 for (_, R), (_, c) in zip(out, layers) if R is not None]
        after = stay + moved[::-1]
        t = [float((v - p) @ d) for L, R in out if R is not None and L is not None
             for v in R if abs((v - p) @ n) < 1e-7]
        if not t:
            t = [0, float(np.linalg.norm(T[(i + 1) % len(T)] - T[i]))]
        steps.append((layers, p + d * min(t), p + d * max(t), after))
        layers = after
    return steps


def _hull(P):
    P = sorted(map(tuple, np.round(P, 9)))
    def half(pts):
        h = []
        for p in pts:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return np.array(half(P) + half(P[::-1]))


def outline_fold(outlines, G=8, sides=7):
    """The shape's convex outline with its corners on points of a folded G x G grid."""
    mask, cell, org = raster(outlines)
    if not mask.any():
        raise FigureError("Draw a closed outline first.")
    H = _hull(np.vstack(outlines))
    full = area(H)
    while len(H) > 3:                                   # drop the corner that matters least
        loss = [area(np.array([H[i - 1], H[i], H[(i + 1) % len(H)]])) for i in range(len(H))]
        k = int(np.argmin(loss))
        if len(H) <= sides and loss[k] > 0.012 * full:
            break
        H = np.delete(H, k, 0)
    X, Y = np.meshgrid(org[0] + (np.arange(mask.shape[1]) + .5) * cell, org[1] + (np.arange(mask.shape[0]) + .5) * cell)
    best = None
    lo, hi = H.min(0), H.max(0)
    s = G / (hi - lo).max()
    for f in np.linspace(1, .8, 9):
        for ox in (0, .5):
            for oy in (0, .5):
                T = (H - (lo + hi) / 2) * s * f + G / 2 + [ox, oy]
                Q = np.clip(np.rint(T), 0, G)
                Q = _hull(Q)
                if len(Q) < 3 or area(Q) < 1:
                    continue
                back = (Q - G / 2 - [ox, oy]) / (s * f) + (lo + hi) / 2
                inside = _inside(back, X, Y)
                match = (inside & mask).sum() / (inside | mask).sum()
                score = match + .02 * area(Q) / G ** 2
                if best is None or score > best[0]:
                    best = (score, Q, match)
    return dict(polygon=best[1], match=float(best[2]))
