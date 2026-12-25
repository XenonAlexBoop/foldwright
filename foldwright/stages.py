"""Splits the closing of the base into small parts a person can do one at a time.

Each limb's tip is gathered on its own, then what is left of the body in pieces.  A part is a
handful of the creases; the simulation closes them while the rest of the sheet stays loose.
"""
from __future__ import annotations

import numpy as np

BODY = 60                   # creases at most in one piece of the body
SMALL = 5                   # fewer than this isn't worth a step of its own
HUGE = 130                  # more than this is too much to watch at once, whatever it belongs to


def _inside(p, poly):
    c = False
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            c = not c
    return c


def facet_limbs(g, mesh):
    """The limb each facet of the mesh belongs to: that of most of its grid triangles."""
    cent = np.array([np.mean(t, 0) for t in g.tris])
    limb = [g.limb_of(k)[0] for k in range(len(g.tris))]
    out = []
    for poly in mesh.polys:
        P = mesh.flat[poly]
        lo, hi = P.min(0), P.max(0)
        near = np.flatnonzero(((cent > lo) & (cent < hi)).all(1))
        found = [limb[k] for k in near if _inside(cent[k], P)]
        out.append(max(set(found), key=found.count) if found else -1)
    return out


def split(g, mesh):
    """[{limb: the limb whose tip this makes, or None for the body, creases: bool per hinge}] in folding order."""
    t = g.tree
    face = facet_limbs(g, mesh)
    side = {}
    for k, tri in enumerate(mesh.tris):
        for q in range(3):
            side[tri[q], tri[(q + 1) % 3]] = face[mesh.face[k]]
    beside = [(side[a, b], side[b, a]) for a, b, _, _ in mesh.hinges]
    left = np.array(mesh.sign) != 0
    H = np.array(mesh.hinges)
    mid = (mesh.flat[H[:, 0]] + mesh.flat[H[:, 1]]) / 2
    middle = mesh.flat.mean(0)
    tips, twin, seen = [], t.symmetry.twin if t.symmetry else {}, set()
    for leaf in t.leaves:
        if leaf in seen:
            continue
        both = [leaf] + [n for n in (twin.get(leaf, leaf),) if n != leaf]     # mirror twins close together
        seen |= set(both)
        ks = [t.adj[n][0][1] for n in both]
        own = np.array([bool(set(ks) & set(s)) for s in beside]) & left
        if own.any():
            # tips nearest the middle of the sheet's edges first, those in its corners last: the simulation closes
            # far more sheets this way round than the other
            at = mesh.flat[mesh.index[tuple(int(c) for c in g.points[t.leaves.index(leaf)])]]
            tips.append((-round(float(np.abs(at - middle).max()), 3), -round(float(np.abs(at - middle).sum()), 3), len(tips), ks[0], own))
    out = []
    for *_, k, own in sorted(tips, key=lambda x: x[:3]):
        new = own & left
        if not new.any() or new.sum() > HUGE:           # most of the sheet: that is the body, in pieces
            continue
        left = left & ~new
        out.append(dict(limb=k, creases=new))
    out.reverse()                                       # creases shared by two tips belong to the one closed last
    rest = np.flatnonzero(left)
    if len(rest):
        # the body, in bands across its longest direction, starting from the end nearest the first tip
        P = mid[rest] - mid[rest].mean(0)
        _, _, Vt = np.linalg.svd(P, full_matrices=False)
        along = P @ Vt[0]
        if out and float((mid[out[-1]["creases"]].mean(0) - mid[rest].mean(0)) @ Vt[0]) > 0:
            along = -along
        count = -(-len(rest) // BODY)
        for band in np.array_split(rest[np.argsort(along, kind="stable")], count):
            new = np.zeros(len(left), bool)
            new[band] = True
            out.append(dict(limb=None, creases=new))
    merged = []
    for part in out:
        if merged and part["creases"].sum() < SMALL:
            merged[-1]["creases"] = merged[-1]["creases"] | part["creases"]
        else:
            merged.append(part)
    return merged
