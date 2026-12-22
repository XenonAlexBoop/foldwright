"""Random messy drawings through the whole pipeline: only clean, readable refusals are allowed."""
import collections, math, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foldwright import engine
import foldwright.app as app
from foldwright.app import find_plans
_levels = app.tree_levels
app.tree_levels = lambda *a: _levels(*a)[:2]      # the fine grids are covered by test_layers
from foldwright.figure import Figure
rng = np.random.default_rng(3); out = collections.Counter()
import time
for i in range(25):
    t0 = time.time()
    f = Figure()
    for _ in range(rng.integers(2, 8)):
        if rng.random() < .2:
            c, r = rng.uniform(-150, 150, 2), rng.uniform(15, 45)
            f.add_stroke([(c[0] + r * math.cos(a), c[1] + r * math.sin(a)) for a in np.linspace(0, 6.2, 30)])
        else:
            p, q = rng.uniform(-230, 230, (2, 2)); t = np.linspace(0, 1, 40)[:, None]
            f.add_stroke(p + (q - p) * t + rng.normal(0, 14, 2) * np.sin(t * 5) + rng.normal(0, 1, (40, 2)))
    a = np.sort(rng.uniform(0, math.tau, rng.integers(5, 14))); r = rng.uniform(40, 230, len(a))
    blob = [(x, y) for x, y in np.c_[np.cos(a) * r, np.sin(a) * r]]
    for mode in ("stick", "shape"):
        job = dict(mode=mode, figure=f, outlines=[blob], detail=float(rng.random()), paper=[(20, 20), (21, 29.7), (30, 10)][i % 3])
        try:
            t0 = time.time(); plans = find_plans(job); print(i, mode, round(time.time() - t0, 1), [len(p.tree.leaves) for p in plans if p.model], flush=True) if time.time() - t0 > 8 else None; out[mode + " ok"] += 1
            assert all(s.title and s.text is not None for p in plans for s in p.steps)
        except engine.FigureError as e:
            out[mode + ": " + str(e)[:70]] += 1
print(dict(out))
