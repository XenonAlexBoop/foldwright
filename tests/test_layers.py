"""Proves that grid patterns fold flat with no layer passing through another.  Needs python-sat.

Every pair of overlapping facets gets a variable "a lies above b".  Creases may not trap or
cross other layers (taco-taco and taco-tortilla), and the order must be consistent.
"""
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pysat.solvers import Cadical153

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foldwright.layers import flat_line  # noqa: E402


def foldable(g, use_directions=True):
    t = g.tree
    x0, way = flat_line(g)
    def X(v):
        k, p, q, s = g.spot(*v)
        return x0[p] + way[p, q] * s
    P = [[(X(v), int(g.z[v])) for v in tri] for tri in g.tris]
    turn = [np.sign((p[1][0]-p[0][0])*(p[2][1]-p[0][1]) - (p[1][1]-p[0][1])*(p[2][0]-p[0][0])) for p in P]
    # join triangles that stay flat
    up = list(range(len(P)))
    def find(a):
        while up[a] != a:
            up[a] = up[up[a]]; a = up[a]
        return a
    for e, ks in g.users.items():
        if len(ks) == 2 and turn[ks[0]] == turn[ks[1]]:
            up[find(ks[0])] = find(ks[1])
    F = [find(k) for k in range(len(P))]
    side = {F[k]: turn[k] for k in range(len(P))}
    for k in range(len(P)):
        assert side[F[k]] == turn[k]
    # quarter tiles covered by each facet
    tile = defaultdict(set)
    for k, p in enumerate(P):
        x, y = min(q[0] for q in p), min(q[1] for q in p)
        for name, c in (("l", (x + 1/6, y + .5)), ("r", (x + 5/6, y + .5)), ("b", (x + .5, y + 1/6)), ("t", (x + .5, y + 5/6))):
            s = [(b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]) for a, b in zip(p, p[1:] + p[:1])]
            if all(v > 0 for v in s) or all(v < 0 for v in s):
                tile[x, y, name].add(F[k])
    var, S = {}, Cadical153()
    def above(a, b):
        if a < b:
            return var.setdefault((a, b), len(var) + 1)
        return -var.setdefault((b, a), len(var) + 1)
    pairs = {tuple(sorted(c)) for fs in tile.values() for c in itertools.combinations(fs, 2)}
    done = set()
    for fs in tile.values():
        for a, b, c in itertools.combinations(sorted(fs), 3):
            if (a, b, c) not in done:
                done.add((a, b, c))
                x, y, z = above(a, b), above(b, c), above(a, c)
                S.add_clause([-x, -y, z]); S.add_clause([x, y, -z])
    # creases by where they land
    spots = defaultdict(list)
    for e, ks in g.users.items():
        if len(ks) == 2 and F[ks[0]] != F[ks[1]]:
            a, b = e
            seg = tuple(sorted([(X(a), int(g.z[a])), (X(b), int(g.z[b]))]))
            f, h = F[ks[0]], F[ks[1]]
            other = next(v for v in g.tris[ks[0]] if v not in e)
            (ax, ay), (bx, by) = seg
            sd = np.sign((bx-ax)*(int(g.z[other])-ay) - (by-ay)*(X(other)-ax))
            spots[seg].append((f, h, sd))
            mv = g.edges[e][0]
            if use_directions and mv in "MV":
                # paper's coloured side up on facets with turn +1: a valley puts the partner above it
                lo = f if side[f] > 0 else h
                hi = h if lo == f else f
                S.add_clause([above(hi, lo) if mv == "V" else above(lo, hi)])
    across = defaultdict(set)               # facets that run straight through a segment
    for e, ks in g.users.items():
        if len(ks) == 2 and F[ks[0]] == F[ks[1]]:
            seg = tuple(sorted([(X(v), int(g.z[v])) for v in e]))
            across[seg].add(F[ks[0]])
    for k, p in enumerate(P):               # a segment can also cut through the middle of a triangle
        for seg in spots:
            (ax, ay), (bx, by) = seg
            if ay != by and ax != bx:
                xs, ys = [q[0] for q in p], [q[1] for q in p]
                if min(xs) == min(ax, bx) and min(ys) == min(ay, by):
                    s = [np.sign((bx-ax)*(q[1]-ay) - (by-ay)*(q[0]-ax)) for q in p]
                    if 1 in s and -1 in s:
                        across[seg].add(F[k])
    for seg, cs in spots.items():
        for f, h, _ in cs:
            for c in across[seg]:
                if c in (f, h):
                    continue
                x, y = above(c, f), above(c, h)
                S.add_clause([x, -y]); S.add_clause([-x, y])
        for (f, h, s), (a, b, s2) in itertools.combinations(cs, 2):
            if s != s2 or len({f, h, a, b}) < 4:
                continue
            # a, b may not interleave with f, h: count of "between" must be 0 or 2
            v = [above(f, a), above(f, b), above(h, a), above(h, b)]
            for bits in itertools.product((0, 1), repeat=4):
                fa, fb, ha, hb = bits
                a_in, b_in = fa != ha, fb != hb
                f_in, h_in = fa != fb, ha != hb
                if (a_in != b_in and f_in != h_in):
                    S.add_clause([-x if q else x for x, q in zip(v, bits)])
    ok = S.solve()
    return ok, len(set(F)), len(var)


if __name__ == "__main__":
    from foldwright import grid
    from foldwright.app import read_drawing, tree_levels
    from foldwright.figure import FIGURES, SHAPES
    bad = n = 0
    jobs = [(k, dict(mode="stick", figure=f, stout=.5)) for k, f in FIGURES.items()]
    jobs += [(k, dict(mode="shape", outlines=SHAPES[k], detail=1.0)) for k in ("Shark", "Wolf")]
    for name, job in jobs:
        src = read_drawing(job)
        for t, M in [(next(x[1]()), x[2]) for G in (16, 32) for x in tree_levels(src, True, G)]:
            if M == 16 and len(t.leaves) > 7:
                continue
            s = t.symmetry
            par = [t.leaves.index(s.twin[l]) for l in t.leaves] if s else None
            for ax in (("diagonal", "book") if s else (None,)):
                r = next(iter(grid.layouts(t, M, par, ax)), None)
                for deep in (1, 2, 4) if r else ():
                    g = grid.GridPattern(t, r[0], r[1], M, ax, par, deep).settle()
                    ok = foldable(g)[0] and g.check() == (0.0, 0)
                    bad, n = bad + (not ok), n + 1
                    if not ok:
                        print("WRONG", name, 2 * M, ax, deep, flush=True)
    print(n, "patterns stack flat with the printed directions,", bad, "bad")
    sys.exit(bool(bad))
