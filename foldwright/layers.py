"""Finds a real stacking of the paper for a grid pattern, and with it every mountain and valley.

The base is laid flat with all limbs on one line.  Each pair of overlapping facets gets a
yes/no unknown, "a lies above b".  Paper may not pass through a crease, and the order must be
consistent.  A SAT solver either returns a stacking or proves that none exists.
"""
from __future__ import annotations

import itertools
import time
from collections import defaultdict

import numpy as np

from .engine import FigureError


def flat_line(g):
    """Limbs on one line: {node: position}, {(inner, outer): direction}."""
    t = g.tree
    reach = lambda n, par: max((int(g.cells[k]) + reach(v, n) for v, k in t.adj[n] if v != par), default=0)
    at, way, stack = {g.root: 0}, {}, [(g.root, None, None)]
    while stack:
        n, par, d = stack.pop()
        kids = [v for v, _ in t.adj[n] if v != par]
        if d is None:                                   # longest limb one way, all others back
            kids.sort(key=lambda v: -(int(g.cells[t.limb_between(n, v)]) + reach(v, n)))
        for q, v in enumerate(kids):
            s = (1 if q == 0 else -1) if d is None else d
            way[n, v] = s
            at[v] = at[n] + s * int(g.cells[t.limb_between(n, v)])
            stack.append((v, n, s))
    return at, way


LIMIT, WIDE = 4000, 3


class Stack:
    def __init__(self, g):
        from pysat.solvers import Glucose4
        self.g = g
        at, way = flat_line(g)
        G = g.G
        X = {}
        for i in range(G + 1):
            for j in range(G + 1):
                k, p, q, s = g.spot(i, j)
                X[i, j] = at[p] + way[p, q] * s
        self.X = X
        P = [[(X[v], int(g.z[v])) for v in tri] for tri in g.tris]
        turn = [1 if (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]) > 0 else -1 for p in P]
        up = list(range(len(P)))

        def find(a):
            while up[a] != a:
                up[a] = up[up[a]]
                a = up[a]
            return a
        for e, ks in g.users.items():
            if len(ks) == 2 and turn[ks[0]] == turn[ks[1]]:
                up[find(ks[0])] = find(ks[1])
        raw = [find(k) for k in range(len(P))]
        ids = {r: k for k, r in enumerate(sorted(set(raw)))}
        self.F = F = [ids[r] for r in raw]
        self.side = side = {F[k]: turn[k] for k in range(len(P))}
        n = len(ids)
        # A unit tile of the strip is cut by its two diagonals into four quarters.
        tile = defaultdict(set)
        own = defaultdict(set)      # what each limb has at each place: swung out of the base, that is all one sees there
        for k, p in enumerate(P):
            xs, zs = [q[0] for q in p], [q[1] for q in p]
            x = min(xs)
            # the right-angled corner says which two quarters the triangle covers
            corner = next(q for q in p if sum(r[0] == q[0] for r in p) == 2 and sum(r[1] == q[1] for r in p) == 2)
            z = min(zs)
            limb = g.limb_of(k)[0]
            for quarter in ("l" if corner[0] == x else "r", "t" if corner[1] > z else "b"):
                tile[x, z, quarter].add(F[k])
                own[x, z, quarter, limb].add(F[k])
        self.var = np.zeros((n, n), int)
        count = 0
        for fs in tile.values():
            for a, b in itertools.combinations(sorted(fs), 2):
                if not self.var[a, b]:
                    count += 1
                    self.var[a, b], self.var[b, a] = count, -count
        self.S = S = Glucose4()
        var = self.var
        # Consistency (a over b over c means a over c) has millions of cases; `_solve` adds
        # only those that a trial answer breaks.
        self.tiles = [np.array(sorted(fs)) for fs in {frozenset(fs) for fs in tile.values()} if len(fs) > 2]
        self.places = sorted({tuple(sorted(fs)) for fs in own.values()}, key=lambda fs: (len(fs), fs))
        # creases and the paper running straight through where they land
        spots, across = defaultdict(list), defaultdict(set)
        self.mountain = {}
        for e, ks in g.users.items():
            if len(ks) != 2:
                continue
            a, b = e
            seg = tuple(sorted([(X[a], int(g.z[a])), (X[b], int(g.z[b]))]))
            f, h = F[ks[0]], F[ks[1]]
            if f == h:
                across[seg].add(f)
                continue
            other = next(v for v in g.tris[ks[0]] if v not in e)
            (ax, ay), (bx, by) = seg
            s = 1 if (bx - ax) * (int(g.z[other]) - ay) - (by - ay) * (X[other] - ax) > 0 else -1
            spots[seg].append((f, h, s))
            low, high = (f, h) if side[f] > 0 else (h, f)
            self.mountain[e] = int(var[low, high])      # true when the face-up side ends on top
        for seg in spots:
            (ax, ay), (bx, by) = seg
            if ay != by and ax != bx:                   # facets split the other way cross a diagonal
                x, z = min(ax, bx), min(ay, by)
                rising = (ax < bx) == (ay < by)
                fl, fr, fb, ft = (tile.get((x, z, q), set()) for q in "lrbt")
                whole = (fl & fb) | (fr & ft) if rising else (fl & ft) | (fr & fb)
                across[seg] |= whole
        for seg, cs in spots.items():
            for f, h, _ in cs:
                for c in across[seg]:
                    if c != f and c != h:
                        x, y = int(var[c, f]), int(var[c, h])
                        S.append_formula([[x, -y], [-x, y]])
            for (f, h, s), (a, b, s2) in itertools.combinations(cs, 2):
                if s != s2 or len({f, h, a, b}) < 4:
                    continue
                v = [int(var[f, a]), int(var[f, b]), int(var[h, a]), int(var[h, b])]
                for bits in itertools.product((0, 1), repeat=4):
                    fa, fb_, ha, hb = bits
                    if (fa != ha) != (fb_ != hb) and (fa != fb_) != (ha != hb):
                        S.add_clause([-x if q else x for x, q in zip(v, bits)])
        # consistency around creases is always needed, so it goes in at once
        near = defaultdict(set)
        for f in self.tiles:
            for x in f:
                near[int(x)] |= set(f.tolist())
        given = set()
        for cs in spots.values():
            for f, h, _ in cs:
                for c in near[f] & near[h] - {f, h}:
                    key = tuple(sorted((f, h, c)))
                    if key not in given and var[f, c] and var[h, c]:
                        given.add(key)
        T = np.array(sorted(given))
        if len(T):
            x, y, w = var[T[:, 0], T[:, 1]], var[T[:, 1], T[:, 2]], var[T[:, 0], T[:, 2]]
            S.append_formula(np.r_[np.c_[-x, -y, w], np.c_[x, y, -w]].tolist())
        self.count = n

    def _solve(self, assume=(), until=None):
        """Satisfiable?  None if time runs out."""
        S, var = self.S, self.var
        while S.solve(assumptions=list(assume)):
            truth = np.zeros(int(var.max()) + 2, bool)
            m = np.array(S.get_model())
            m = m[(m > 0) & (m < len(truth))]
            truth[m] = True
            over = np.where(var > 0, truth[np.abs(var)], ~truth[np.abs(var)])
            clauses = set()
            for f in self.tiles:
                A = over[np.ix_(f, f)].copy()
                np.fill_diagonal(A, False)
                loops = (A.astype(np.int32) @ A.astype(np.int32) > 0) & A.T     # a>b>c but c>a
                aa, cc = np.nonzero(loops)
                for a, c in zip(aa[:LIMIT], cc[:LIMIT]):
                    for b in np.nonzero(A[a] & A[:, c])[0][:WIDE]:
                        x, y, z = f[a], f[b], f[c]
                        q = np.argmin((x, y, z))
                        clauses.add(((x, y, z), (y, z, x), (z, x, y))[q])
            if not clauses:
                self.truth = over
                return True
            S.append_formula([[-int(var[x, y]), -int(var[y, z]), -int(var[z, x])] for x, y, z in clauses])
            if until and time.time() > until:
                return None
        return False

    def _colour(self):
        """One switch per limb and place that, when on, keeps the back of the paper inside that limb."""
        switch, out = int(self.var.max()), []
        for fs in self.places:                          # thin flaps first: they are what is seen
            switch += 1
            up = [f for f in fs if self.side[f] > 0]
            down = [f for f in fs if self.side[f] < 0]
            if not up or not down:
                continue
            for f in down:                              # not on top: something facing up lies over it
                self.S.add_clause([-switch] + [int(self.var[g, f]) for g in up])
            for f in up:                                # not at the bottom: something facing down lies under it
                self.S.add_clause([-switch] + [int(self.var[f, g]) for g in down])
            out.append(switch)
        return out

    def solve(self, mirror=None, patience=12.0):
        """Directions {edge: M or V} of a possible stacking, as regular as can be.

        First of all the front colour should be outside on every limb, as far as the paper allows.
        """
        S, m = self.S, self.mountain
        if not self._solve((), time.time() + 180):
            raise FigureError("I couldn't prove that this layout folds flat.")
        best, stop = self.truth, time.time() + patience
        keep = []

        def attempt(more):
            nonlocal best, keep
            if time.time() < stop and self._solve(keep + more, stop):
                best, keep = self.truth, keep + more
                return True
            return False

        first = int(self.var.max()) + len(self.places)      # switches are numbered: colour, then symmetry
        wishes = self._colour()
        twins = []
        if mirror:                                      # the same fold on both halves, if possible
            for e, v in m.items():
                w = m.get(mirror(e))
                if w is not None and w != v and e < mirror(e):
                    first += 1
                    S.append_formula([[-first, -v, w], [-first, v, -w]])
                    twins.append(first)
        # All of both if the paper allows it.  Where it doesn't, symmetry gives way before colour does.
        want = wishes + twins
        while want and time.time() < stop:
            done = self._solve(want, stop)
            if done:
                best, keep = self.truth, want
                break
            if done is None:
                break
            core = set(S.get_core() or want)
            drop = max(core & set(twins)) if core & set(twins) else max(core)
            want = [x for x in want if x != drop]
        if not keep:                                    # out of time: take what can still be had, one by one
            for wish in want:
                attempt([wish])
        # prefer whole pleat lines of one direction: valleys low, mountains high
        lines = defaultdict(list)
        for e, v in m.items():
            if self.g.edges[e][1] == "pleat":
                a, b = e
                lines[(0, a[1]) if a[1] == b[1] else (1, a[0])].append(v if self.g.top[e] else -v)
        for _, vs in sorted(lines.items(), key=lambda q: -len(q[1])):
            attempt(vs)
        value = np.zeros(int(self.var.max()) + 1, bool)
        value[self.var[self.var > 0]] = best[self.var > 0]
        self.over = best
        return {e: "M" if value[abs(v)] == (v > 0) else "V" for e, v in m.items()}
