"""Checks the maths on known and random figures.  Run: python tests/test_engine.py"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foldwright import engine  # noqa: E402

PERSON = ({0: (0, 0, 0), 1: (0, 3, 0), 2: (0, 4.6, 0), 3: (-2.4, 2.4, 0), 4: (2.4, 2.4, 0),
           5: (-1.2, -3.5, 0), 6: (1.2, -3.5, 0)}, [(0, 1), (1, 2), (1, 3), (1, 4), (0, 5), (0, 6)])
STAR = ({0: (0, 0, 0), **{k + 1: (math.cos(k * math.tau / 5), math.sin(k * math.tau / 5), 0) for k in range(5)}},
        [(0, k + 1) for k in range(5)])
DOG = ({0: (0, 0, 0), 1: (4, 0, 0), 2: (5.5, 1.5, 0), 3: (-1.5, 1, 0), 4: (-.4, -2, 0), 5: (.5, -2.1, 0),
        6: (3.6, -2, 0), 7: (4.5, -2.1, 0)}, [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5), (1, 6), (1, 7)])


def random_figure(rng, tips):
    nodes, edges = {0: (0, 0, 0)}, []
    while sum(1 for n in nodes if sum(n in e for e in edges) <= 1) < tips or len(nodes) < 4:
        p = rng.choice(list(nodes))
        a, l = rng.uniform(0, math.tau), rng.uniform(.6, 3)
        k = len(nodes)
        nodes[k] = (nodes[p][0] + l * math.cos(a), nodes[p][1] + l * math.sin(a), 0)
        edges.append((int(p), k))
        if len(nodes) > 40:
            break
    return nodes, edges


def tip_errors(cp):
    """Compare distances between folded tips with the drawing."""
    n = len(cp.tree.leaves)
    tips = [int(np.argmin(np.linalg.norm(cp.flat - c, axis=1))) for c in cp.corners]
    return max(np.linalg.norm(cp.fold[t][:2] - cp.tree.embed[l] * cp.scale) for t, l in zip(tips, cp.tree.leaves)) if n else 0


def run():
    rng = np.random.default_rng(7)
    figs = [("person", PERSON), ("star", STAR), ("dog", DOG)]
    figs += [(f"random{i}", random_figure(rng, 3 + i % 9)) for i in range(40)]
    bad = 0
    for name, (nodes, edges) in figs:
        t0 = time.time()
        try:
            tree = engine.build_tree(nodes, edges)
        except engine.FigureError as e:
            print(f"{name:10} skipped: {e}")
            continue
        try:
            opts = engine.design(tree)
        except engine.FigureError as e:
            bad += 1
            print(f"{name:10} tips={len(tree.leaves)} FAILED: {e}")
            continue
        for o in opts:
            s, m = o.check()
            assert s < 2e-4 and m < 1e-4 and tip_errors(o) < 1e-4, name
        print(f"{name:10} tips={len(tree.leaves):2} {time.time()-t0:5.1f}s adj={opts[0].adjusted} "
              + " | ".join(f"{o.title}: {o.scale*tree.total:.2f} c{len(o.creases)} e{o.check()[0]:.0e}" for o in opts))
    print("failures:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
