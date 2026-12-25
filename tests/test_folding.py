"""Folds random simple figures in simulation, part by part, on a table: each part must close, paper may never
pass through paper, and nothing may sink into the table."""
import math, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foldwright.app import find_plans
from foldwright.figure import Figure
from foldwright.simulate import _Contact

bad = n = 0
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
    r, f = np.random.default_rng(i), Figure()
    L = r.uniform(120, 260)
    f.add_stroke([(-L / 2 + L * k / 20, 0) for k in range(21)])
    for x in ((-L / 2, L / 2) if i % 2 else (-L * .4, L * .25)):
        a, l = r.uniform(.4, 1.3), r.uniform(50, 130)
        for s in (1, -1):
            f.add_stroke([(x + math.copysign(math.cos(a) * l * k / 20, x), s * math.sin(a) * l * k / 20) for k in range(21)])
    for p in find_plans(dict(mode="stick", figure=f, stout=.45, paper=(20, 20))):
        mesh = p.frames()
        c = _Contact(mesh)
        hit = sum(c.crossing(X, c.pierce) for d in p.sim.done for X in d["shapes"][1:])
        low = min(float(X[:, 2].min()) for d in p.sim.done for X in d["shapes"])
        broken = sum(not d["ok"] for d in p.sim.done)
        n, bad = n + 1, bad + (hit > 0 or mesh.shut < .8 or broken > 0 or low < -.4)
        print(i, len(p.tree.leaves), "tips", p.G, p.axis, f"{len(p.sim.done)} parts, closed {mesh.shut:.2f}", "crossings", hit, f"lowest {low:.2f}", flush=True)
print(n, "folds,", bad, "bad")
sys.exit(bool(bad))
