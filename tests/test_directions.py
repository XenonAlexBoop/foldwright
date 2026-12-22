"""Exact check of crease positions and mountain/valley directions.

Lays each base flat (at every joint one limb points right, the rest left) and tests every
interior point against Kawasaki's theorem (angles) and Maekawa's theorem (directions).
"""
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from foldwright import engine  # noqa: E402
from foldwright.figure import FIGURES  # noqa: E402
from test_engine import random_figure  # noqa: E402


def check(cp):
    t = cp.tree
    joints = [n for n in t.adj if len(t.adj[n]) > 2]
    order = {}
    for n in joints:
        ks = sorted(t.adj[n], key=lambda c: math.atan2(*(t.embed[c[0]] - t.embed[n])[::-1]))
        order[n] = {k: i for i, (_, k) in enumerate(ks)}
    users = defaultdict(list)
    for f in cp.faces:
        c = cp.fold[f][:, :2].mean(0) / cp.scale
        limb = min(range(len(t.limbs)), key=lambda k: abs(
            np.linalg.norm(c - t.embed[t.limbs[k].u]) + np.linalg.norm(c - t.embed[t.limbs[k].v]) - t.limbs[k].length))
        for a, b in zip(f, f[1:] + f[:1]):
            users[min(a, b), max(a, b)].append((a, b, limb))
    at, rim = defaultdict(list), set()
    for (a, b), (mv, role) in cp.edges.items():
        if role == "rim":
            rim |= {a, b}
            continue
        if role == "contour":
            continue
        if role == "hinge":
            q = cp.fold[a][:2] / cp.scale
            n = min(joints, key=lambda j: np.linalg.norm(t.embed[j] - q))
            before, after = sorted(users[a, b], key=lambda e: cp.fold[e[0]][2] - cp.fold[e[1]][2])
            i, j = order[n][before[2]], order[n][after[2]]
            mv = None if (i == 0) != (j == 0) else "V" if j > i else "M"
        if mv in ("M", "V"):
            for v, w in ((a, b), (b, a)):
                d = cp.flat[w] - cp.flat[v]
                at[v].append((math.atan2(d[1], d[0]), mv, np.linalg.norm(d)))
    good = bad = 0
    for v, es in at.items():
        if v in rim or min(e[2] for e in es) < 1e-3:
            continue
        es.sort()
        m = sum(1 if e[1] == "M" else -1 for e in es)
        gaps = [(es[(k + 1) % len(es)][0] - es[k][0]) % math.tau for k in range(len(es))]
        if len(es) % 2 == 0 and abs(m) == 2 and abs(sum(gaps[::2]) - math.pi) < 1e-3 or not es:
            good += 1
        elif len(es) == 2 and m in (2, -2) and abs(gaps[0] - math.pi) < 1e-3:
            good += 1
        else:
            bad += 1
    return good, bad


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    figs = [f.tree_input()[:2] for f in FIGURES.values()] + [random_figure(rng, 3 + i % 8) for i in range(60)]
    G = B = N = 0
    for nodes, edges in figs:
        try:
            opts = engine.design(engine.build_tree(nodes, edges))
        except engine.FigureError as e:
            print(e)
            continue
        for cp in opts:
            g, b = check(cp)
            G, B, N = G + g, B + b, N + 1
    print(f"{N} patterns, {G} interior points correct, {B} wrong")
    sys.exit(bool(B))
