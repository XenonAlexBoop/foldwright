"""The folding maths.

Drawing -> tree -> polygon packed into the paper -> crease pattern -> folded base.

How it works
------------
1. A stick figure is a *tree*: limbs meet at joints and end in tips.
2. Walking round the outside of the tree visits every tip once.  If the tips are
   placed on the paper as the corners of a convex polygon so that
     * neighbouring tips are exactly as far apart as they are along the tree, and
     * no two tips are closer than they are along the tree,
   then the polygon can always be folded so that its rim collapses onto the tree.
   This is Robert Lang's "universal molecule" theorem.
3. `pack` finds the largest such polygon that fits on the sheet.
4. `molecule` shrinks the polygon inwards and records where corners merge or where
   it has to split.  Those tracks are the creases.
5. `CreasePattern.check` folds the result and measures that no paper stretched.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, least_squares, minimize


class FigureError(ValueError):
    """The drawing can't be turned into a base; the message is for the user."""


# ------------------------------------------------------------------ tree

@dataclass
class Limb:
    u: int
    v: int
    points: np.ndarray          # drawn polyline from u to v
    length: float | None = None # defaults to the drawn length


@dataclass
class Tree:
    pos: dict                   # node -> drawn (x, y), y up
    limbs: list
    names: dict = field(default_factory=dict)
    order: dict | None = None   # node -> neighbours counter-clockwise; None = as drawn

    symmetry = None
    dropped = ()

    def __post_init__(self):
        self._finish()

    def _finish(self):
        self.adj = defaultdict(list)
        for k, e in enumerate(self.limbs):
            if e.length is None:
                e.length = float(np.linalg.norm(np.diff(e.points, axis=0), axis=1).sum())
            self.adj[e.u].append((e.v, k))
            self.adj[e.v].append((e.u, k))
        self.total = sum(e.length for e in self.limbs)
        self.leaves = []
        self.embed = {}
        branch = [n for n in self.adj if len(self.adj[n]) >= 3]
        if not branch:
            return
        root = max(branch, key=lambda n: len(self.adj[n]))
        self.embed[root] = np.zeros(2)
        self._walk(root, None, 0.0)
        self._distances()

    def _angle(self, a, b):
        d = np.subtract(self.pos[b], self.pos[a])
        return math.atan2(d[1], d[0])

    def _walk(self, n, parent, back):
        """Visit tips counter-clockwise; also lay the tree out with straight limbs."""
        if len(self.adj[n]) == 1:
            self.leaves.append(n)
        if self.order:                                  # an even fan keeps the given order
            ring = self.order[n]
            i = ring.index(parent) if parent is not None else -1
            names = [ring[(i + 1 + q) % len(ring)] for q in range(len(ring) - (parent is not None))]
            gap = 2 * math.pi / len(ring)
            kids = [(v, self.limb_between(n, v), back + gap * (q + (parent is not None))) for q, v in enumerate(names)]
        else:
            base = self._angle(n, parent) if parent is not None else 0.0
            kids = sorted(((v, k, self._angle(n, v)) for v, k in self.adj[n] if v != parent),
                          key=lambda c: (c[2] - base) % (2 * math.pi))
        for v, k, a in kids:
            self.embed[v] = self.embed[n] + self.limbs[k].length * np.array([math.cos(a), math.sin(a)])
            self._walk(v, n, a + math.pi)

    def _distances(self):
        n = len(self.leaves)
        self.D = np.zeros((n, n))
        self.paths = {}
        for i, a in enumerate(self.leaves):
            stack = [(a, None, [(a, 0.0)])]
            while stack:
                x, par, path = stack.pop()
                if len(self.adj[x]) == 1 and x != a:
                    j = self.leaves.index(x)
                    self.D[i, j] = path[-1][1]
                    self.paths[i, j] = path
                for v, k in self.adj[x]:
                    if v != par:
                        stack.append((v, x, path + [(v, path[-1][1] + self.limbs[k].length)]))

    def limb_between(self, a, b):
        return next(k for v, k in self.adj[a] if v == b)

    def name(self, n):
        return self.names.get(n) or ""

    def copy(self):
        t = Tree(dict(self.pos), [Limb(e.u, e.v, e.points.copy(), e.length) for e in self.limbs], dict(self.names),
                 self.order)
        t.symmetry, t.dropped = self.symmetry, self.dropped
        return t

    def stretched(self, factors):
        """Copy with limb k lengthened by factors[k] (its drawn direction is unchanged)."""
        t = self.copy()
        for e, f in zip(t.limbs, factors):
            e.length *= f
        t._finish()
        return t


MAX_TIPS = 24


def build_tree(nodes, edges, names=None, min_part=0.006, bundle=0.0):
    """nodes: {id: (x, y, r)} (y up, r = radius of a drawn head), edges: [(a, b)].

    bundle: where a limb ends in several tips all shorter than this share of the figure
    (fingers, toes), keep only the longest one.
    """
    names = dict(names or {})
    adj = defaultdict(set)
    for a, b in edges:
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    if not adj:
        raise FigureError("Draw something first.")
    xy = {n: np.array(nodes[n][:2], float) for n in adj}
    keep = {n for n in adj if len(adj[n]) != 2}
    if not keep:
        raise FigureError("That drawing is one closed loop. Add limbs that stick out, or use Shape mode.")
    limbs, seen = [], set()
    for a in keep:
        for b in adj[a]:
            path, prev, cur = [a], a, b
            while cur not in keep:
                path.append(cur)
                prev, cur = cur, next(x for x in adj[cur] if x != prev)
            path.append(cur)
            if (cur, path[-2]) in seen:
                continue
            seen.add((a, b))
            pts = [xy[p] for p in path]
            for end, inner in ((0, 1), (-1, -2)):      # a round head reaches past its centre
                n = path[end]
                r = nodes[n][2] if len(nodes[n]) > 2 else 0
                if r and len(adj[n]) == 1:
                    d = pts[end] - pts[inner]
                    pts[end] = pts[end] + d / (np.linalg.norm(d) + 1e-12) * r
            limbs.append(Limb(a, cur, np.array(pts)))
    pos = {}
    for e in limbs:
        pos[e.u], pos[e.v] = e.points[0], e.points[-1]
    tree = Tree(pos, limbs, names)
    drawn = set(tree.leaves)
    # By default only stray specks go; the simpler option passes a larger min_part.
    while True:
        cut = min_part * tree.total
        small = sorted((e.length, k) for k, e in enumerate(tree.limbs) if e.length < cut)
        for n in tree.adj if bundle else ():
            tips = sorted((tree.limbs[k].length, k) for v, k in tree.adj[n] if len(tree.adj[v]) == 1)
            if len(tips) > 1 and len(tips) == len(tree.adj[n]) - 1 and tips[-1][0] < bundle * tree.total:
                small = tips[:-1]
                break
        if not small or len(tree.limbs) <= 1:
            break
        e = tree.limbs[small[0][1]]
        du, dv = len(tree.adj[e.u]), len(tree.adj[e.v])
        rest = [x for x in tree.limbs if x is not e]
        if du > 1 and dv > 1:                           # merge two close junctions
            mid = (tree.pos[e.u] + tree.pos[e.v]) / 2
            for x in rest:
                x.points = x.points.copy()
                for end, n in ((0, x.u), (-1, x.v)):
                    if n in (e.u, e.v):
                        x.points[end] = mid
                        x.length = None
                x.u = e.u if x.u == e.v else x.u
                x.v = e.u if x.v == e.v else x.v
            tree.pos[e.u] = mid
        # a tiny tip is simply dropped; then any junction with two limbs left becomes a bend
        deg = defaultdict(list)
        for x in rest:
            deg[x.u].append(x)
            deg[x.v].append(x)
        for n, xs in deg.items():
            if len(xs) == 2 and xs[0] is not xs[1]:
                p, q = xs
                A = p.points if p.v == n else p.points[::-1]
                B = q.points if q.u == n else q.points[::-1]
                a = p.u if p.v == n else p.v
                b = q.v if q.u == n else q.u
                rest = [x for x in rest if x is not p and x is not q]
                rest.append(Limb(a, b, np.vstack([A, B[1:]])))
                break
        used = {n for x in rest for n in (x.u, x.v)}
        tree = Tree({n: p for n, p in tree.pos.items() if n in used}, rest, names)
    if len(tree.leaves) < 3:
        raise FigureError("The figure needs at least three ends (for example a head and two legs).")
    if len(tree.leaves) > MAX_TIPS:
        raise FigureError(f"That figure has {len(tree.leaves)} ends. The limit is {MAX_TIPS}; "
                          "beyond that the paper gets too thick to fold.")
    tree.dropped = sorted(drawn - set(tree.leaves))
    return tree


# ------------------------------------------------------------------ packing

@dataclass
class Packing:
    points: np.ndarray          # tip positions, paper units
    scale: float                # paper units per drawing unit
    kind: str
    tree: Tree
    partner: list | None = None # mirror tip of each tip


def _cyclic_polygon(sides):
    """Polygon with these side lengths whose corners lie on a circle."""
    s = np.asarray(sides, float)
    big = int(np.argmax(s))
    others = np.delete(s, big)
    lo = s.max() / 2 * (1 + 1e-12)
    f = lambda R: np.arcsin(np.minimum(1, s / (2 * R))).sum() - math.pi
    if f(lo) >= 0:
        R = brentq(f, lo, s.sum() * 10)
        ang = 2 * np.arcsin(np.minimum(1, s / (2 * R)))
    else:                                               # centre outside the longest side
        g = lambda R: np.arcsin(np.minimum(1, others / (2 * R))).sum() - math.asin(min(1, s[big] / (2 * R)))
        hi = lo * 2
        while g(hi) < 0 and hi < 1e9 * lo:
            hi *= 2
        R = brentq(g, lo, hi)
        ang = 2 * np.arcsin(np.minimum(1, s / (2 * R)))
        ang[big] = 2 * math.pi - (ang.sum() - ang[big])
    t = np.concatenate([[0], np.cumsum(ang)[:-1]])
    return np.c_[np.cos(t), np.sin(t)] * R


def _relaxed_polygon(D, rng, partner=None):
    """A convex polygon with the right sides whose other corners keep their distance.

    Works on the turn at each corner, so it stays convex by construction and copes with many
    tiny limbs.  Returns corner positions for scale 1, or None.
    """
    n = len(D)
    side = np.array([D[i, (i + 1) % n] for i in range(n)])
    pi, pj = np.triu_indices(n, 2)
    keep = (pi - pj) % n != 1
    pi, pj = pi[keep], pj[keep]
    size = side.sum() / 4
    need = D[pi, pj]
    share = np.eye(n)
    if partner:
        share = (share + share[partner]) / 2

    def shape(q):
        q = share @ q
        w = np.exp(q - q.max())
        turn = 2 * math.pi * w / w.sum()                # turn at corner i, before side i
        a = np.cumsum(turn)
        step = np.c_[np.cos(a), np.sin(a)] * side[:, None]
        P = np.vstack([[0, 0], np.cumsum(step, axis=0)])
        return P[:-1], P[-1]

    def miss(q):
        P, gap = shape(q)
        d = np.sqrt(((P[pi] - P[pj]) ** 2).sum(1))
        return np.r_[gap * 4, np.maximum(0, need * 1.002 - d), 0.002 * size * (share @ q - (share @ q).mean())] / size

    # equal turning per length is a circle; longer sides either side of a corner turn it more
    start = np.log((side + np.roll(side, 1)) / side.sum() + 0.02) + rng.normal(0, 0.35, n)
    res = least_squares(miss, start, max_nfev=60)
    P, gap = shape(res.x)
    P = P - np.linspace(0, 1, n, endpoint=False)[:, None] * gap
    return P - P.mean(0)


def _solve(D, paper, x0, mirror=None):
    n = len(D)
    W, H = paper
    I = np.arange(n)
    J = (I + 1) % n
    K = (I + 2) % n
    pi, pj = np.triu_indices(n, 1)
    far = ((pj - pi) % n != 1) & ((pi - pj) % n != 1)
    pi, pj = pi[far], pj[far]

    def dist(x, a, b):
        P = x[:-1].reshape(n, 2)
        d = P[a] - P[b]
        L = np.sqrt((d ** 2).sum(1)) + 1e-12
        val = L - x[-1] * D[a, b]                       # plain distances keep tiny limbs well scaled
        J_ = np.zeros((len(a), 2 * n + 1))
        r = np.arange(len(a))
        for c in (0, 1):
            J_[r, 2 * a + c] = d[:, c] / L
            J_[r, 2 * b + c] = -d[:, c] / L
        J_[:, -1] = -D[a, b]
        return val, J_

    def convex(x):
        P = x[:-1].reshape(n, 2)
        a, b = P[J] - P[I], P[K] - P[J]
        val = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        G = np.zeros((n, 2 * n + 1))
        r = np.arange(n)
        for idx, dax, day, dbx, dby in ((I, -1, -1, 0, 0), (J, 1, 1, -1, -1), (K, 0, 0, 1, 1)):
            G[r, 2 * idx] += dax * b[:, 1] - a[:, 1] * dbx
            G[r, 2 * idx + 1] += a[:, 0] * dby - day * b[:, 0]
        return val, G

    A = b = None
    if mirror:
        partner, axis = mirror
        A = np.zeros((2 * n, 2 * n + 1))
        b = np.zeros(2 * n)
        for i, j in enumerate(partner):
            if axis == "book":                          # x -> W - x
                A[2 * i, 2 * i] += 1
                A[2 * i, 2 * j] += 1
                b[2 * i] = W
                A[2 * i + 1, 2 * i + 1] += 1
                A[2 * i + 1, 2 * j + 1] -= 1
            else:                                       # swap x and y
                A[2 * i, 2 * i] += 1
                A[2 * i, 2 * j + 1] -= 1
                A[2 * i + 1, 2 * i + 1] += 1
                A[2 * i + 1, 2 * j] -= 1
        q, r_ = np.linalg.qr(A.T)                       # independent rows only
        u, s, vt = np.linalg.svd(A)
        rank = int((s > 1e-9).sum())
        b = (u.T @ b)[:rank] / s[:rank]
        A = vt[:rank]

    def eq(x):
        v = dist(x, I, J)[0]
        return v if A is None else np.r_[v, A @ x - b]

    def eq_j(x):
        g = dist(x, I, J)[1]
        return g if A is None else np.vstack([g, A])

    if A is not None:                                   # equal sides appear twice when mirrored
        partner = mirror[0]
        uniq, seen = [], set()
        for i in range(n):
            key = frozenset((frozenset((i, (i + 1) % n)), frozenset((partner[i], partner[(i + 1) % n]))))
            if key not in seen:
                seen.add(key)
                uniq.append(i)
        uniq = np.array(uniq)
        eq = lambda x: np.r_[dist(x, uniq, J[uniq])[0], A @ x - b]
        eq_j = lambda x: np.vstack([dist(x, uniq, J[uniq])[1], A])

    cons = [{"type": "eq", "fun": eq, "jac": eq_j},
            {"type": "ineq", "fun": lambda x: convex(x)[0], "jac": lambda x: convex(x)[1]}]
    if len(pi):
        cons.append({"type": "ineq", "fun": lambda x: dist(x, pi, pj)[0], "jac": lambda x: dist(x, pi, pj)[1]})
    grad = np.zeros(2 * n + 1)
    grad[-1] = -1
    try:
        res = minimize(lambda x: -x[-1], x0, jac=lambda x: grad, method="SLSQP",
                       bounds=[(0, W), (0, H)] * n + [(1e-4, None)], constraints=cons,
                       options={"maxiter": 250, "ftol": 1e-12})
    except (ValueError, np.linalg.LinAlgError):
        return None
    x = res.x
    if not np.all(np.isfinite(x)):
        return None
    for _ in range(6):                                  # polish the equalities with Newton steps
        r = eq(x)
        if np.abs(r).max() < 1e-14:
            break
        x = x - np.linalg.lstsq(eq_j(x), r, rcond=None)[0]
    P, m = x[:-1].reshape(n, 2), x[-1]
    if m < 1e-3 or np.abs(eq(x)).max() > 1e-10:
        return None
    if len(pi):
        gap = np.linalg.norm(P[pi] - P[pj], axis=1) - m * D[pi, pj]
        if gap.min() < -2e-7:
            return None
    if convex(x)[0].min() < -1e-7 or P.min() < -1e-6 or (P - [W, H]).max() > 1e-6:
        return None
    return P, m


def _mirror(tree, tol=0.12):
    """Find a left/right symmetry of the tips, tidying nearly equal limbs to match."""
    n, D = len(tree.leaves), tree.D
    best = None
    for c in range(n):
        p = [(c - i) % n for i in range(n)]
        err = np.abs(D - D[np.ix_(p, p)]).max() / D.max()
        fixed = sum(p[i] == i for i in range(n))
        key = (err > 0.02, round(err, 3), -fixed)
        if err < tol and (best is None or key < best[0]):
            best = (key, p)
    if not best:
        return None
    p = best[1]
    # average limb lengths over the symmetry
    node_map = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                a = [x for x, _ in tree.paths[i, j]]
                b = [x for x, _ in tree.paths[p[i], p[j]]]
                if len(a) != len(b):
                    return None
                node_map.update(zip(a, b))
    factors = []
    for e in tree.limbs:
        k = tree.limb_between(node_map[e.u], node_map[e.v])
        factors.append((e.length + tree.limbs[k].length) / 2 / e.length)
    return p, tree.stretched(factors)


def _fit(P, m, paper):
    """Turn and enlarge a finished layout to fill another sheet."""
    best = None
    for a in np.linspace(0, math.pi, 91):
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        Q = P @ R.T
        s = min(np.array(paper) / (Q.max(0) - Q.min(0)))
        if best is None or s > best[0]:
            best = (s, (Q - (Q.max(0) + Q.min(0)) / 2) * s + np.array(paper) / 2)
    return best[1], m * best[0]


def pack(tree, paper=(1.0, 1.0), starts=10, seed=1, progress=None):
    """Return feasible packings of several kinds, unsorted."""
    rng = np.random.default_rng(seed)
    W, H = paper
    out = []
    sym = _mirror(tree)
    jobs = [("free", tree, None)] * starts
    if sym:
        jobs += [("book", sym[1], (sym[0], "book"))] * (starts // 2)
        if abs(W - H) < 1e-9:
            jobs += [("diagonal", sym[1], (sym[0], "diagonal"))] * (starts // 2)
    for k, (kind, t, mir) in enumerate(jobs):
        if progress:
            progress(k / len(jobs))
        unit = t.D.max()                                # solve in units of the figure, not of the canvas
        D = t.D / unit
        n = len(D)
        relaxed = n > 6 or k % 2
        base = (_relaxed_polygon(D, rng, mir[0] if mir else None) if relaxed
                else _cyclic_polygon([D[i, (i + 1) % n] for i in range(n)]))
        base = base - base.mean(0)
        if mir:                                         # line the symmetry axis up with the paper's
            c = (mir[0][0]) % n
            mid = base[0] + base[c]
            if np.linalg.norm(mid) < 1e-9 * np.abs(base).max():
                e = base[c] - base[0]
                mid = np.array([-e[1], e[0]])
            a = math.atan2(mid[1], mid[0])
            want = (math.pi / 2 if mir[1] == "book" else math.pi / 4) + (math.pi if k % 2 else 0)
            th = want - a
        else:
            th = rng.uniform(0, 2 * math.pi)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        P = base @ R.T
        if not relaxed and (not mir or k % 4 > 1):                        # vary elongation between starts
            q = rng.uniform(0.55, 1.0)
            P = P * ([q, 1] if mir and mir[1] == "book" or rng.random() < .5 else [1, 1])
        size = P.max(0) - P.min(0)
        m = (1 if relaxed else 0.85) * min(W / size[0], H / size[1])
        x0 = np.r_[((P - (P.max(0) + P.min(0)) / 2) * m + [W / 2, H / 2]).ravel(), m * (1 if relaxed else 0.9)]
        if not mir:
            x0[:-1] += rng.normal(0, 0 if relaxed else 0.03 * (k % 3) / 2 * min(W, H), 2 * n)
        if mir or abs(W - H) < 1e-9:
            got = _solve(D, paper, x0, mir)
        else:                                           # settle on a square first, then fill the sheet
            x0[:-1] = ((x0[:-1].reshape(n, 2) - [W / 2, H / 2]) / min(W, H) + .5).ravel()
            x0[-1] /= min(W, H)
            got = _solve(D, (1.0, 1.0), x0)
            if got:
                got = _fit(*got, paper)
                more = _solve(D, paper, np.r_[got[0].ravel(), got[1]])
                got = more if more and more[1] > got[1] else got
        if got:
            out.append(Packing(got[0], got[1] / unit, kind, t, mir[0] if mir else None))
    return out


# ------------------------------------------------------------------ crease pattern

class CreasePattern:
    """Mesh of the folded polygon.  `flat` is on the paper, `fold` is the 3-D base."""

    def __init__(self, packing):
        self.tree = packing.tree
        self.scale = packing.scale
        self.kind = packing.kind
        self.partner = packing.partner
        self.corners = packing.points
        self.flat, self.fold, self.where = [], [], []
        self.faces, self.tags = [], {}
        self.rules = []                 # how each corner crease is found
        self._grid = {}
        self._molecule()
        self.flat = np.array(self.flat)
        self.fold = np.array(self.fold)
        self._classify()
        self._merge()

    # -- mesh building
    def _vertex(self, p, i, j, s, h):
        """Paper point p lies distance s along the tree path from tip i to tip j, height h."""
        g = 2e-5
        kx, ky = int(math.floor(p[0] / g)), int(math.floor(p[1] / g))
        for a in (kx, kx - 1, kx + 1):
            for b in (ky, ky - 1, ky + 1):
                v = self._grid.get((a, b))
                if v is not None and abs(self.flat[v][0] - p[0]) + abs(self.flat[v][1] - p[1]) < g:
                    return v
        path = self.tree.paths[i, j]
        m = self.scale
        for (n0, d0), (n1, d1) in zip(path, path[1:]):
            if s <= d1 * m + 1e-9 or n1 == path[-1][0]:
                t = min(1, max(0, (s / m - d0) / (d1 - d0)))
                xy = self.tree.embed[n0] * (1 - t) + self.tree.embed[n1] * t
                k = self.tree.limb_between(n0, n1)
                self.where.append((k, t if self.tree.limbs[k].u == n0 else 1 - t))
                break
        self.flat.append(np.array(p, float))
        self.fold.append(np.array([xy[0] * m, xy[1] * m, h]))
        self._grid[kx, ky] = len(self.flat) - 1
        return len(self.flat) - 1

    def _tag(self, a, b, tag):
        if a != b:
            self.tags[min(a, b), max(a, b)] = tag

    def _between(self, A, B):
        """Tree junctions strictly between two moving corners: [(node, distance from tip A)]."""
        i, si = A[0], A[1]
        j, sj = B[0], B[1]
        end = self.D[i, j] - sj
        return [(n, d * self.scale) for n, d in self.tree.paths[i, j][1:-1]
                if si + 1e-6 < d * self.scale < end - 1e-6]

    def _row(self, A, B, h):
        u = B[2] - A[2]
        L = np.linalg.norm(u)
        u = u / L if L > 0 else u
        row = [self._vertex(A[2], A[0], B[0], A[1], h)]
        nodes = self._between(A, B)
        for _, d in nodes:
            row.append(self._vertex(A[2] + u * (d - A[1]), A[0], B[0], d, h))
        row.append(self._vertex(B[2], A[0], B[0], self.D[A[0], B[0]] - B[1], h))
        return row

    def _molecule(self):
        self.D = self.tree.D * self.scale
        D, eps = self.D, 1e-6
        n = len(D)
        todo = [([(i, 0.0, self.corners[i].copy()) for i in range(n)], 0.0)]
        guard = 0
        while todo:
            guard += 1
            if guard > 5000:
                raise FigureError("This layout did not settle; try another option.")
            V, h = todo.pop()
            left = lambda a, b: D[a[0], b[0]] - a[1] - b[1] if a[0] != b[0] else 0.0
            # 1. corners that have met become one
            k = 0
            while len(V) > 1 and k < len(V):
                a, b = V[k], V[(k + 1) % len(V)]
                if left(a, b) < eps * 2 or np.linalg.norm(a[2] - b[2]) < eps * 2:
                    V = [v for v in V if v is not b]
                    k = 0
                else:
                    k += 1
            m = len(V)
            if m == 1:
                continue
            if m == 2:
                self._row(V[0], V[1], h)
                continue
            P = np.array([v[2] for v in V])
            Q = np.roll(P, -1, 0)
            if abs((P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]).sum()) / 2 < 1e-7:
                continue
            # 2. two non-neighbours that can get no closer: split along the line between them
            best = None
            for a in range(m):
                for b in range(a + 2, m):
                    if a == 0 and b == m - 1:
                        continue
                    gap = np.linalg.norm(P[a] - P[b]) - left(V[a], V[b])
                    if gap < eps and (best is None or gap < best[0]):
                        best = (gap, a, b)
            if best:
                _, a, b = best
                todo.append((V[a:b + 1], h))
                todo.append((V[b:] + V[:a + 1], h))
                continue
            # 3. otherwise shrink until the next event
            cot, vel = np.zeros(m), np.zeros((m, 2))
            for a in range(m):
                u = P[a - 1] - P[a]
                w = P[(a + 1) % m] - P[a]
                u, w = u / np.linalg.norm(u), w / np.linalg.norm(w)
                ang = math.acos(max(-1, min(1, float(u @ w))))
                if ang > math.pi - 1e-7:
                    bis = np.array([-w[1], w[0]])
                else:
                    bis = (u + w) / np.linalg.norm(u + w)
                cot[a] = 1 / math.tan(ang / 2) if ang < math.pi - 1e-7 else 0.0
                vel[a] = bis / math.sin(ang / 2)
            step = math.inf
            for a in range(m):
                b = (a + 1) % m
                if cot[a] + cot[b] > 1e-12:
                    step = min(step, left(V[a], V[b]) / (cot[a] + cot[b]))
                for x, y, ca in ((V[a], V[b], cot[a]), (V[b], V[a], cot[b])):
                    between = self._between(x, y)
                    if between and ca > 1e-12:
                        step = min(step, (between[0][1] - x[1]) / ca)
            for a in range(m):
                for b in range(a + 2, m):
                    if a == 0 and b == m - 1:
                        continue
                    dp, dv = P[a] - P[b], vel[a] - vel[b]
                    l, c = left(V[a], V[b]), cot[a] + cot[b]
                    qa, qb, qc = dv @ dv - c * c, 2 * (dp @ dv + l * c), dp @ dp - l * l
                    if abs(qa) < 1e-14:
                        roots = [-qc / qb] if abs(qb) > 1e-14 else []
                    else:
                        disc = qb * qb - 4 * qa * qc
                        roots = [] if disc < 0 else [(-qb - math.sqrt(disc)) / (2 * qa),
                                                    (-qb + math.sqrt(disc)) / (2 * qa)]
                    for r in roots:
                        if 1e-9 < r < step:
                            step = r
            if not math.isfinite(step):
                raise FigureError("This layout did not settle; try another option.")
            new = [(V[a][0], V[a][1] + cot[a] * step, P[a] + vel[a] * step) for a in range(m)]
            if h == 0:
                for a in range(m):
                    self.rules.append((V[a][0], V[a - 1][0], V[(a + 1) % m][0]))
            for a in range(m):
                b = (a + 1) % m
                A, B = V[a], V[b]
                low = self._row(A, B, h)
                u = (B[2] - A[2]) / np.linalg.norm(B[2] - A[2])
                up = np.array([-u[1], u[0]]) * step
                top = [self._vertex(new[a][2], A[0], B[0], new[a][1], h + step)]
                for _, d in self._between(A, B):
                    top.append(self._vertex(A[2] + u * (d - A[1]) + up, A[0], B[0], d, h + step))
                top.append(self._vertex(new[b][2], A[0], B[0], D[A[0], B[0]] - new[b][1], h + step))
                for q in range(len(low)):
                    edge = q in (0, len(low) - 1)
                    key = (min(low[q], top[q]), max(low[q], top[q]))
                    if edge or key not in self.tags:
                        self._tag(low[q], top[q], "ridge" if edge else "hinge")
                for q in range(len(low) - 1):
                    f = []
                    for v in (low[q], low[q + 1], top[q + 1], top[q]):
                        if v not in f:
                            f.append(v)
                    if len(f) >= 3:
                        self.faces.append(f)
            todo.append((new, h + step))

    # -- crease types
    def _classify(self):
        users = defaultdict(list)
        for k, f in enumerate(self.faces):
            for a, b in zip(f, f[1:] + f[:1]):
                users[min(a, b), max(a, b)].append(k)
        self.normals = []
        for f in self.faces:
            P = self.fold[f]
            nrm = sum(np.cross(P[i] - P[0], P[i + 1] - P[0]) for i in range(1, len(f) - 1))
            self.normals.append(nrm / (np.linalg.norm(nrm) + 1e-15))
        self.edges = {}                 # (a, b) -> (M/V/F/B, ridge/gusset/hinge/contour/rim)
        zc = [self.fold[f][:, 2].mean() for f in self.faces]
        for (a, b), fs in users.items():
            if len(fs) == 1:
                self.edges[a, b] = ("B", "rim")
                continue
            tag = self.tags.get((a, b))
            if tag is None:
                z = self.fold[a][2]
                above = [zc[k] > z for k in fs]
                if all(above):
                    self.edges[a, b] = ("V", "gusset")
                elif not any(above):
                    self.edges[a, b] = ("M", "ridge")
                else:
                    self.edges[a, b] = ("F", "contour")
            elif tag == "ridge":
                self.edges[a, b] = ("M", "ridge")
            else:
                f = self.faces[fs[0]]
                i = f.index(a)
                A, B = (a, b) if f[(i + 1) % len(f)] == b else (b, a)
                e = self.fold[B] - self.fold[A]
                n0, n1 = self.normals[fs[0]], self.normals[fs[1]]
                size = np.linalg.norm(e)
                turn = math.degrees(math.atan2(np.cross(n0, n1) @ e / size, n0 @ n1)) if size > 1e-9 else 0.0
                self.edges[a, b] = ("F" if abs(turn) < 4 else "M" if turn > 0 else "V", "hinge")

    def _merge(self):
        """Join collinear mesh edges into the creases a person would actually fold."""
        used = set()
        self.creases = []               # dicts: a, b, mv, role, node, edges
        at = defaultdict(list)
        for e, (mv, role) in self.edges.items():
            if role in ("ridge", "gusset", "hinge"):
                at[e[0]].append(e)
                at[e[1]].append(e)
        for e0, kind in self.edges.items():
            if kind[1] not in ("ridge", "gusset", "hinge") or e0 in used:
                continue
            used.add(e0)
            chain, ends = [e0], list(e0)
            for side in (0, 1):
                while True:
                    v = ends[side]
                    d0 = self.flat[v] - self.flat[ends[1 - side]]
                    d0 = d0 / np.linalg.norm(d0)
                    for e in at[v]:
                        w = e[1] if e[0] == v else e[0]
                        d = self.flat[w] - self.flat[v]
                        if e not in used and self.edges[e] == kind and d @ d0 / np.linalg.norm(d) > 1 - 1e-7:
                            used.add(e)
                            chain.append(e)
                            ends[side] = w
                            break
                    else:
                        break
            node = None
            if kind[1] == "hinge":
                q = self.fold[ends[0]][:2]
                node = min((x for x in self.tree.adj if len(self.tree.adj[x]) > 1),
                           key=lambda x: np.linalg.norm(self.tree.embed[x] * self.scale - q))
            self.creases.append(dict(a=ends[0], b=ends[1], mv=kind[0], role=kind[1], node=node, edges=chain))

    # -- numbers
    def check(self):
        """Largest stretch in the folded base, and paper area not covered by the pattern."""
        worst = 0.0
        for f in self.faces:
            for i in range(len(f)):
                for j in range(i):
                    a = np.linalg.norm(self.flat[f[i]] - self.flat[f[j]])
                    b = np.linalg.norm(self.fold[f[i]] - self.fold[f[j]])
                    worst = max(worst, abs(a - b))
        area = 0.0
        for f in self.faces:
            P = self.flat[f]
            Q = np.roll(P, -1, 0)
            area += (P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]).sum() / 2
        P, Q = self.corners, np.roll(self.corners, -1, 0)
        full = (P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]).sum() / 2
        return worst, abs(area - full)

    def limb_width(self, k):
        """Height profile of the folded paper along limb k: [(t, height)]."""
        pts = defaultdict(float)
        for v, (kk, t) in enumerate(self.where):
            if kk == k:
                pts[round(t, 4)] = max(pts[round(t, 4)], self.fold[v][2])
        e = self.tree.limbs[k]
        for t, n in ((0.0, e.u), (1.0, e.v)):
            q = self.tree.embed[n] * self.scale
            d = np.linalg.norm(self.fold[:, :2] - q, axis=1) < 1e-5
            if d.any():
                pts[t] = max(pts[t], self.fold[d, 2].max())
        return sorted(pts.items())

    def layers(self):
        area = sum(abs(np.trapezoid([z for _, z in w], [t for t, _ in w])) * self.tree.limbs[k].length * self.scale
                   for k in range(len(self.tree.limbs)) for w in [self.limb_width(k)] if len(w) > 1)
        P, Q = self.corners, np.roll(self.corners, -1, 0)
        return (P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]).sum() / 2 / max(area, 1e-9)

    def collapse_frames(self, count=30, iters=220):
        """Approximate motion from flat sheet to base (paper edges kept near full length)."""
        N = len(self.flat)
        flat = np.c_[self.flat, np.zeros(N)]
        flat -= flat.mean(0)
        end = self.fold.copy()
        shift = end.mean(0)
        end[:, :2] -= shift[:2]
        U, _, Vt = np.linalg.svd(end[:, :2].T @ flat[:, :2])
        S = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
        end[:, :2] = end[:, :2] @ (U @ S @ Vt)
        pairs = sorted({(min(a, b), max(a, b)) for f in self.faces for i, a in enumerate(f) for b in f[:i]})
        I, J = np.array(pairs).T
        L = np.linalg.norm(flat[I] - flat[J], axis=1)
        deg = np.bincount(np.r_[I, J], minlength=N)[:, None].astype(float)
        frames, X = [flat], flat.copy()
        for k in range(1, count + 1):
            t = k / count
            goal = flat * (1 - t) + end * t
            X = X + (goal - X) * 0.6
            for it in range(iters if k < count else 0):
                d = X[I] - X[J]
                l = np.linalg.norm(d, axis=1) + 1e-12
                c = d * ((L - l) / l * 0.5)[:, None]
                move = np.zeros_like(X)
                for ax in range(3):
                    move[:, ax] = np.bincount(I, c[:, ax], N) - np.bincount(J, c[:, ax], N)
                X = X + move / deg * 1.6
            if k == count:
                X = end
            frames.append(X.copy())
        return frames

    def to_fold(self):
        """The crease pattern in the open FOLD format (opens in Origami Simulator)."""
        ev, ea = [], []
        for (a, b), (mv, _) in self.edges.items():
            ev.append([int(a), int(b)])
            ea.append(mv)
        return {"file_spec": 1.1, "file_creator": "Foldwright", "file_classes": ["singleModel"],
                "frame_classes": ["creasePattern"],
                "vertices_coords": [[round(float(x), 9), round(float(y), 9)] for x, y in self.flat],
                "edges_vertices": ev, "edges_assignment": ea,
                "faces_vertices": [[int(v) for v in f] for f in self.faces]}


# ------------------------------------------------------------------ options

def design(tree, paper=(1.0, 1.0), starts=10, progress=None):
    """Best few verified ways to fold the tree, most useful first."""
    adjusted = False
    for attempt in range(7):
        packs = pack(tree, paper, starts, seed=attempt + 1, progress=progress)
        good = []
        for p in packs:
            try:
                cp = CreasePattern(p)
                stretch, missing = cp.check()
            except (FigureError, ValueError, ZeroDivisionError, KeyError):
                continue
            if stretch < 2e-4 and missing < 1e-4:
                good.append(cp)
        if good:
            break
        # Very short tips next to a long body can't be packed: lengthen tips slightly and retry.
        adjusted = True
        tree = tree.stretched([1.25 if min(len(tree.adj[e.u]), len(tree.adj[e.v])) == 1
                               and e.length < tree.total / len(tree.limbs) else 1.0 for e in tree.limbs])
    else:
        raise FigureError("I couldn't find a foldable layout. Try fewer limbs, or make the shortest ones longer.")
    good.sort(key=lambda c: -c.scale)
    picks = []

    def add(cp, title, why):
        if cp is None:
            return
        for q in picks:
            if abs(q.scale - cp.scale) < 0.01 * cp.scale and abs(len(q.creases) - len(cp.creases)) <= 1:
                return
        cp.title, cp.why = title, why
        cp.adjusted = adjusted
        picks.append(cp)

    first = lambda ks: next((c for c in good if c.kind in ks), None)
    sym = first(("book", "diagonal"))
    if sym is not None and sym.scale > 0.93 * good[0].scale:
        add(sym, "Symmetric", "Left and right match, so every crease on one side repeats on the other. The best place to start.")
        add(good[0], "Biggest figure", "Wastes the least paper, so the finished figure is as large as it can be.")
    else:
        add(good[0], "Biggest figure", "Wastes the least paper, so the finished figure is as large as it can be.")
        add(sym, "Symmetric", "Left and right match, so every crease on one side repeats on the other.")
    roomy = [c for c in good if c.scale > 0.6 * good[0].scale]
    add(min(roomy, key=lambda c: (len(c.creases), -c.scale)), "Fewest creases", "Less to fold, in exchange for a slightly smaller figure.")
    for kind, t in (("diagonal", "Symmetric, corner up"), ("book", "Symmetric, edge up")):
        add(first((kind,)), t, "Same symmetry, with the paper turned another way.")
    for c in good:
        if len(picks) >= 4:
            break
        if c.scale > 0.6 * good[0].scale:
            add(c, "Alternative layout", "A different arrangement of the same limbs.")
    return picks[:4]
