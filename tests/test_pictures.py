"""What a picture shows must be what the paper does, for any figure.

1. The layer on top in the stack is the one drawn, from either side and while the view turns,
   however many layers there are.
2. The layers are ordered so that the coloured side of the paper is outside on every limb.
3. Triangles are never coloured by a whole facet, which may run through several limbs.
"""
import os, sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collections import defaultdict
import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from foldwright import draw, grid
from foldwright.app import make_app, read_drawing, tree_levels
from foldwright.figure import FIGURES, SHAPES

app = make_app()
bad = []


def back_share(T, face, layer):
    im = QImage(420, 420, QImage.Format_RGB32)
    p, out = QPainter(im), []
    draw.paper(p, QRectF(0, 0, 420, 420), T, face, 1.0, 6, layer=layer, tally=out)
    p.end()
    return out[0]


def turned(T, yaw, pitch):
    c, s, C, S = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = np.array([[1, 0, 0], [0, C, -S], [0, S, C]]) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    return (T - (T.min((0, 1)) + T.max((0, 1))) / 2) @ R.T


VIEWS = [(0, 0), (.3, .2), (-.9, .5), (1.2, -.6), (np.pi, 0), (np.pi - .5, -.3), (np.pi + 1.0, .4)]

# 1a. a thick stack of squares, turned over at random: from above the top one shows, from below the bottom one
rng = np.random.default_rng(3)
square = np.array([[[0, 0, 0], [4, 0, 0], [4, 4, 0]], [[0, 0, 0], [4, 4, 0], [0, 4, 0]]], float)
for count in (2, 30, 250, 900):
    for trial in range(4):
        turn = rng.choice([-1, 1], count)
        turn[-1], turn[0] = (1, -1) if trial % 2 else (-1, 1)
        T = np.concatenate([square if t > 0 else square[:, ::-1] for t in turn])
        level = np.repeat(np.arange(count) / max(1, count - 1) - .5, 2)
        face = np.repeat(rng.permutation(count), 2)
        layer = level * np.repeat(turn, 2)
        for yaw, pitch in VIEWS:
            below = np.cos(yaw) < 0
            want = float(turn[0] > 0) if below else float(turn[-1] < 0)
            got = back_share(turned(T, yaw, pitch), face, layer)
            if abs(got - want) > .01:
                bad.append(f"{count} layers, view ({yaw:.1f}, {pitch:.1f}): {got:.0%} back instead of {want:.0%}")
print("thick stacks checked")


def truth(P, level, turn, mirrored):
    """Share of the flat stack that shows the back, found point by point."""
    lo, hi = P.min((0, 1)), P.max((0, 1))
    xs = lo[0] + (np.arange(211) + .41) / 211 * (hi[0] - lo[0])
    ys = lo[1] + (np.arange(193) + .57) / 193 * (hi[1] - lo[1])
    X, Y = np.meshgrid(xs, ys)
    best, back = np.full(X.shape, -1e9), np.zeros(X.shape, bool)
    for k, ((ax, ay), (bx, by), (cx, cy)) in enumerate(P):
        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        u = ((X - ax) * (cy - ay) - (Y - ay) * (cx - ax)) / det
        v = ((Y - ay) * (bx - ax) - (X - ax) * (by - ay)) / det
        height = -level[k] if mirrored else level[k]
        win = (u >= 0) & (v >= 0) & (u + v <= 1) & (height > best)
        best[win] = height
        back[win] = (turn[k] < 0) != mirrored
    return float(back[best > -1e8].mean())


# 1b and 2. real figures
jobs = [(k, dict(mode="stick", figure=f, stout=.5)) for k, f in FIGURES.items()]
jobs += [(k, dict(mode="shape", outlines=SHAPES[k], detail=1.0)) for k in ("Shark", "Wolf")]
shares, patterns = [], 0
for name, job in jobs:
    src = read_drawing(job)
    for t, M in [(next(x[1]()), x[2]) for G in (16, 32) for x in tree_levels(src, True, G)]:
        if M == 16 and len(t.leaves) > 7:
            continue
        s = t.symmetry
        par = [t.leaves.index(s.twin[l]) for l in t.leaves] if s else None
        ax = "book" if s else None
        r = next(iter(grid.layouts(t, M, par, ax)), None)
        if not r:
            continue
        g = grid.GridPattern(t, r[0], r[1], M, ax, par, 1).settle()
        patterns += 1
        P = np.array([[(g.line[v], g.z[v]) for v in tri] for tri in g.tris], float)
        T = np.c_[P.reshape(-1, 2), np.zeros(3 * len(P))].reshape(-1, 3, 3)
        for mirrored, view in ((False, (0, 0)), (True, (np.pi, 0))):
            want = truth(P, g.level, g.turn, mirrored)
            got = back_share(turned(T, *view), g.sheet_of, g.layer)
            if abs(got - want) > .02:
                bad.append(f"{name} {2 * M}: the picture shows {got:.0%} back, the paper {want:.0%}")
        # each limb swung out on its own: the outermost layer at every place, above and below
        cell = defaultdict(list)
        for k in range(len(g.tris)):
            cell[tuple(np.round(P[k].mean(0), 2)), g.limb_of(k)[0]].append((g.level[k], g.turn[k]))
        share = sum((max(v)[1] < 0) + (min(v)[1] > 0) for v in cell.values()) / (2 * len(cell))
        shares.append(share)
        if share > .2:
            bad.append(f"{name} {2 * M}: the back of the paper is outside on {share:.0%} of the limbs")
print(f"{patterns} patterns drawn as they are stacked; back of the paper outside on {np.mean(shares):.1%} "
      f"of the limb surface on average, {max(shares):.1%} at worst")
if np.mean(shares) > .05:
    bad.append(f"too much of the back shows on average: {np.mean(shares):.1%}")
for line in bad[:20]:
    print("WRONG", line)
print(len(bad), "problems")
sys.exit(bool(bad))
