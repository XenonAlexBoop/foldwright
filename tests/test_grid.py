"""Random figures: every crease on the grid, no stretch, Maekawa and Kawasaki at every point."""
import math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foldwright import engine, grid, symmetry
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
done = none = bad = 0; slow = 0
for i in range(40):
    nodes, edges = {0: (0, 0, 0)}, []
    for k in range(1, rng.integers(5, 13)):
        p = int(rng.integers(0, k)); a, l = rng.uniform(0, math.tau), rng.uniform(.8, 3)
        nodes[k] = (nodes[p][0] + l * math.cos(a), nodes[p][1] + l * math.sin(a), 0); edges.append((p, k))
    try: t, s = symmetry.balance(lambda j: engine.build_tree(nodes, edges, join=j))
    except engine.FigureError: continue
    t = symmetry.arrange(t, s) if s else t
    par = [t.leaves.index(s.twin[l]) for l in t.leaves] if s else None
    for ax in (("diagonal", "book") if s else (None,)):
        t0 = time.time(); r = next(iter(grid.layouts(t, 8, par, ax)), None)
        if not r: none += 1; continue
        try: g = grid.GridPattern(t, r[0], r[1], 8, ax, par, 1 + i % 4).settle()
        except engine.FigureError as e: bad += 1; print("refused:", e); continue
        stretch, wrong = g.check(); done += 1; slow = max(slow, time.time() - t0)
        if stretch or wrong: bad += 1; print("WRONG", i, ax, stretch, wrong)
print(done, "patterns correct,", none, "too big for this grid,", bad, "bad, slowest %.1fs" % slow)

# the grid turned 45 degrees: the sheet is a diamond on the lattice, and nothing may leave it
turned = 0
rng = np.random.default_rng(11)
for i in range(25):
    nodes, edges = {0: (0, 0, 0)}, []
    for k in range(1, rng.integers(5, 10)):
        p = int(rng.integers(0, k)); a, l = rng.uniform(0, math.tau), rng.uniform(.8, 3)
        nodes[k] = (nodes[p][0] + l * math.cos(a), nodes[p][1] + l * math.sin(a), 0); edges.append((p, k))
    try: t, s = symmetry.balance(lambda j: engine.build_tree(nodes, edges, join=j))
    except engine.FigureError: continue
    t = symmetry.arrange(t, s) if s else t
    par = [t.leaves.index(s.twin[l]) for l in t.leaves] if s else None
    for ax in (("diagonal", "book") if s else (None,)):
        r = next(iter(grid.layouts(t, 8, par, ax, turned=True)), None)
        if not r: continue
        try: g = grid.GridPattern(t, r[0], r[1], 8, ax, par, 1 + i % 4, turned=True).settle()
        except engine.FigureError as e: bad += 1; print("refused:", e); continue
        stretch, wrong = g.check(); turned += 1
        on_sheet = [g.at(v) for tri in g.tris for v in tri] + [g.at(p) for p in g.points]
        outside = any(not (0 <= a <= g.G and 0 <= b <= g.G) for a, b in on_sheet)
        area = len(g.tris) * .5         # triangles of half a square each must cover the whole sheet
        if stretch or wrong or outside or not math.isclose(area, g.side ** 2):
            bad += 1; print("WRONG turned", i, ax, stretch, wrong, outside, area, g.side ** 2)
print(turned, "turned patterns correct" if not bad else "turned patterns, some bad")
sys.exit(bool(bad or turned < 10))
