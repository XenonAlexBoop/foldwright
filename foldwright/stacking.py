"""Which layer lies on which when a drawn crease pattern is folded flat.

The folded pieces are cut into small areas, each covered by one fixed set of pieces.  Every pair of pieces
that share an area gets a yes/no unknown, "a lies above b"; paper may not pass through a fold, and the order
must be consistent.  A SAT solver either finds a stacking or shows that the pattern can't be folded as drawn.
It is the same idea as layers.py, for folds that run any way at all.
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict

import numpy as np

from .engine import FigureError
from .pattern import planarize, trace

LIMIT, WIDE = 4000, 3
MOST = 60_000               # unknowns; past this it would take far too long
TURNS = 80                  # up to this many folds turned, the fewest possible is searched for


def _inside(points, poly):
    """Which of the points lie inside the polygon."""
    a, b = poly, np.roll(poly, -1, 0)
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return ((x < at) & crosses).sum(1) % 2 == 1


class Stack:
    def __init__(self, folded, tol=2e-6):
        from pysat.solvers import Glucose4
        self.folded = folded
        n = len(folded.faces)
        segments = []
        for poly in folded.polys:
            segments += [(tuple(a), tuple(b), 0) for a, b in zip(poly, np.roll(poly, -1, 0))]
        self.points, edges = planarize(segments, tol)
        P = self.points
        self.cells = trace(P, edges)
        probe = []
        for loop in self.cells:
            Q = P[loop]
            d = np.roll(Q, -1, 0) - Q
            k = int(np.argmax(np.linalg.norm(d, axis=1)))
            normal = np.array([-d[k][1], d[k][0]]) / np.linalg.norm(d[k])
            probe.append(Q[k] + d[k] / 2 + normal * min(tol * 3, .25 * np.linalg.norm(d[k])))
        probe = np.array(probe)
        cover = np.array([_inside(probe, poly) for poly in folded.polys]).T    # cells x faces
        self.cover = cover
        sets = [np.flatnonzero(row) for row in cover]
        self.var = np.zeros((n, n), int)
        count = 0
        for fs in sets:
            for a, b in itertools.combinations(fs.tolist(), 2):
                if not self.var[a, b]:
                    count += 1
                    self.var[a, b], self.var[b, a] = count, -count
            if count > MOST:
                raise FigureError("There are too many layers on top of each other in this pattern to work out.")
        self.count = count
        self.tiles = [np.array(sorted(fs)) for fs in {frozenset(fs.tolist()) for fs in sets if len(fs) > 2}]
        self.S = S = Glucose4()
        var = self.var
        # the two cells beside every short piece of line
        beside = {}
        for c, loop in enumerate(self.cells):
            for a, b in zip(loop, loop[1:] + loop[:1]):
                beside.setdefault((min(a, b), max(a, b)), []).append(c)
        self.beside = beside
        keys = list(beside)
        mids = np.array([(P[a] + P[b]) / 2 for a, b in keys])
        folds = defaultdict(list)               # piece -> [(face, face, which side they are on)]
        self.mountain = []                      # per crease: the unknown that is true for a mountain fold
        for f, g, (i, j), _ in folded.creases:
            loop = folded.faces[f]
            a, b = folded.polys[f][loop.index(i)], folded.polys[f][loop.index(j)]
            d = b - a
            L2 = float(d @ d)
            t = (mids - a) @ d / L2
            off = np.abs((mids - a)[:, 0] * d[1] - (mids - a)[:, 1] * d[0]) / math.sqrt(L2)
            for k in np.flatnonzero((off < tol * 3) & (t > 0) & (t < 1)):
                cells = beside[keys[k]]
                side = next((q for q, c in enumerate(cells) if cover[c, f]), None)
                if side is not None:
                    folds[keys[k]].append((f, g, side))
            up, down = (f, g) if not folded.flipped[f] else (g, f)
            self.mountain.append(int(var[up, down]))       # true when the face-up side ends on top
        given = set()
        for piece, here in folds.items():
            cells = beside[piece]
            if len(cells) == 2:
                through = np.flatnonzero(cover[cells[0]] & cover[cells[1]])
                for f, g, _ in here:
                    for h in through.tolist():
                        if h != f and h != g and var[h, f] and var[h, g]:
                            x, y = int(var[h, f]), int(var[h, g])
                            if (x, y) not in given:
                                given.add((x, y))
                                S.append_formula([[x, -y], [-x, y]])
            for (f, h, s), (a, b, s2) in itertools.combinations(here, 2):
                if s != s2 or len({f, h, a, b}) < 4:
                    continue
                v = [int(var[f, a]), int(var[f, b]), int(var[h, a]), int(var[h, b])]
                if not all(v) or tuple(v) in given:
                    continue
                given.add(tuple(v))
                for bits in itertools.product((0, 1), repeat=4):
                    fa, fb, ha, hb = bits
                    if (fa != ha) != (fb != hb) and (fa != fb) != (ha != hb):
                        S.add_clause([-x if q else x for x, q in zip(v, bits)])

    def _solve(self, assume, until):
        """Satisfiable?  None if time runs out."""
        S, var = self.S, self.var
        while S.solve(assumptions=list(assume)):
            truth = np.zeros(self.count + 2, bool)
            m = np.array(S.get_model() or [], int)
            m = m[(m > 0) & (m < len(truth))]
            truth[m] = True
            over = np.where(var > 0, truth[np.abs(var)], np.where(var < 0, ~truth[np.abs(var)], False))
            clauses = set()
            for f in self.tiles:
                A = over[np.ix_(f, f)]
                loops = (A.astype(np.int32) @ A.astype(np.int32) > 0) & A.T     # a>b>c but c>a
                aa, cc = np.nonzero(loops)
                for a, c in zip(aa[:LIMIT], cc[:LIMIT]):
                    for b in np.nonzero(A[a] & A[:, c])[0][:WIDE]:
                        x, y, z = int(f[a]), int(f[b]), int(f[c])
                        q = int(np.argmin((x, y, z)))
                        clauses.add(((x, y, z), (y, z, x), (z, x, y))[q])
            if not clauses:
                self.over = over
                return True
            S.append_formula([[-int(var[x, y]), -int(var[y, z]), -int(var[z, x])] for x, y, z in clauses])
            if time.time() > until:
                return None
        return False

    def _holds(self, lit):
        a, b = self.pair[abs(lit)]
        return bool(self.over[a, b]) == (lit > 0)

    def _fewest(self, wishes, until):
        """A layer order that goes against as few of the wishes as can be: the wishes it keeps, or None.

        A counter is added to the solver ("more than k wishes broken"), and k is raised until it works.
        """
        from pysat.card import ITotalizer
        most = min(len(wishes), TURNS)
        counter = ITotalizer([-w for w in wishes], ubound=most, top_id=max(self.count, self.S.nof_vars()) + 1)
        for clause in counter.cnf.clauses:
            self.S.add_clause(clause)
        for k in range(1, min(most, len(counter.rhs))):
            done = self._solve([-counter.rhs[k]], until)
            if done:
                return [w for w in wishes if self._holds(w)]
            if done is None:
                break
        return None

    def solve(self, directions, outside=None, patience=20.0):
        """directions: "M", "V" or "U" per crease.  outside: "front" or "back", the side of the paper to show
        as much as possible.

        Returns (directions as folded, numbers of the creases that had to be changed).
        """
        until = time.time() + patience
        want = {}                               # literal -> crease number
        for k, (lit, mv) in enumerate(zip(self.mountain, directions)):
            if lit and mv in ("M", "V"):
                want[lit if mv == "M" else -lit] = k
        assume, dropped = list(want), []
        above = np.argwhere(self.var > 0)
        self.pair = {int(self.var[a, b]): (int(a), int(b)) for a, b in above}
        if not self._solve(assume, until):              # the directions as given can't all be so
            if self._solve([], until) is False:
                raise FigureError("No order of the layers lets this pattern fold flat. Check for a missing or extra line.")
            kept = self._fewest(assume, until)
            if kept is not None:
                assume, dropped = kept, [k for lit, k in want.items() if lit not in set(kept)]
        while True:                                     # (or, if that took too long, give up wishes one clash at a time)
            done = self._solve(assume, until)
            if done:
                break
            if done is None:
                raise FigureError("This pattern is too involved to check in a reasonable time.")
            core = [x for x in (self.S.get_core() or []) if x in want]
            if not core:
                raise FigureError("No order of the layers lets this pattern fold flat. "
                                  "Check for a missing or extra line.")
            worst = core[-1]
            assume.remove(worst)
            dropped.append(want[worst])
        best = self.over
        if outside:                             # as much of one colour as the folds allow
            front = outside == "front"
            switch = max(self.count, self.S.nof_vars()) + 1
            wishes = []
            flipped = self.folded.flipped
            for fs in sorted(self.tiles, key=len):
                up = [int(f) for f in fs if not flipped[f]]
                down = [int(f) for f in fs if flipped[f]]
                shown, hidden = (up, down) if front else (down, up)
                if not shown or not hidden:
                    continue
                for h in hidden:                # not on top: a face showing the wanted side lies over it
                    self.S.add_clause([-switch] + [int(self.var[s, h]) for s in shown])
                wishes.append(switch)
                switch += 1
            want_now = wishes[:]
            stop = min(until, time.time() + 8)
            while want_now and time.time() < stop:
                done = self._solve(assume + want_now, stop)
                if done:
                    best = self.over
                    break
                if done is None:
                    break
                core = [x for x in (self.S.get_core() or []) if x in want_now]
                if not core:
                    break
                want_now.remove(max(core))
        self.over = best
        out = []
        for k, lit in enumerate(self.mountain):
            if not lit:
                out.append(directions[k] if directions[k] != "U" else "V")
                continue
            a, b = np.argwhere(self.var == abs(lit))[0]
            truth = bool(best[a, b])            # the unknown with number |lit|
            out.append("M" if truth == (lit > 0) else "V")
        return out, dropped

    def seen(self, below=False):
        """Per cell: (the face on top, or at the bottom; how many layers)."""
        out = []
        for row in self.cover:
            fs = np.flatnonzero(row)
            if not len(fs):
                out.append((-1, 0))
                continue
            under = self.over[np.ix_(fs, fs)].sum(1)        # how many each lies above
            out.append((int(fs[np.argmin(under) if below else np.argmax(under)]), len(fs)))
        return out
