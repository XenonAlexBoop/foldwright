"""Reads a drawing as a tree: limbs that meet at joints and end in tips."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


class FigureError(ValueError):
    """The drawing can't be turned into a base; the message is for the user."""


# ------------------------------------------------------------------ tree

@dataclass
class Limb:
    u: int
    v: int
    points: np.ndarray          # drawn polyline from u to v
    length: float | None = None # defaults to the drawn length


@dataclass
class Tree:
    pos: dict                   # node -> drawn (x, y), y up
    limbs: list
    names: dict = field(default_factory=dict)
    order: dict | None = None   # node -> neighbours counter-clockwise; None = as drawn

    symmetry = None
    girth = None                # per limb: [(share of the way from u to v, drawn thickness)]
    dropped = ()
    kind = "none"
    roles, sure, said, factor = {}, frozenset(), {}, {}     # what the limbs are, see roles.py

    def __post_init__(self):
        self._finish()

    def _finish(self):
        self.adj = defaultdict(list)
        for k, e in enumerate(self.limbs):
            if e.length is None:
                e.length = float(np.linalg.norm(np.diff(e.points, axis=0), axis=1).sum())
            self.adj[e.u].append((e.v, k))
            self.adj[e.v].append((e.u, k))
        self.total = sum(e.length for e in self.limbs)
        self.leaves = []
        self.embed = {}
        branch = [n for n in self.adj if len(self.adj[n]) >= 3]
        if not branch:
            return
        root = max(branch, key=lambda n: len(self.adj[n]))
        self.embed[root] = np.zeros(2)
        self._walk(root, None, 0.0)
        self._distances()

    def _angle(self, a, b):
        d = np.subtract(self.pos[b], self.pos[a])
        return math.atan2(d[1], d[0])

    def _walk(self, n, parent, back):
        """Visit tips counter-clockwise; also lay the tree out with straight limbs."""
        if len(self.adj[n]) == 1:
            self.leaves.append(n)
        if self.order:                                  # an even fan keeps the given order
            ring = self.order[n]
            i = ring.index(parent) if parent is not None else -1
            names = [ring[(i + 1 + q) % len(ring)] for q in range(len(ring) - (parent is not None))]
            gap = 2 * math.pi / len(ring)
            kids = [(v, self.limb_between(n, v), back + gap * (q + (parent is not None))) for q, v in enumerate(names)]
        else:
            base = self._angle(n, parent) if parent is not None else 0.0
            kids = sorted(((v, k, self._angle(n, v)) for v, k in self.adj[n] if v != parent),
                          key=lambda c: (c[2] - base) % (2 * math.pi))
        for v, k, a in kids:
            self.embed[v] = self.embed[n] + self.limbs[k].length * np.array([math.cos(a), math.sin(a)])
            self._walk(v, n, a + math.pi)

    def _distances(self):
        n = len(self.leaves)
        self.D = np.zeros((n, n))
        self.paths = {}
        for i, a in enumerate(self.leaves):
            stack = [(a, None, [(a, 0.0)])]
            while stack:
                x, par, path = stack.pop()
                if len(self.adj[x]) == 1 and x != a:
                    j = self.leaves.index(x)
                    self.D[i, j] = path[-1][1]
                    self.paths[i, j] = path
                for v, k in self.adj[x]:
                    if v != par:
                        stack.append((v, x, path + [(v, path[-1][1] + self.limbs[k].length)]))

    def limb_between(self, a, b):
        return next(k for v, k in self.adj[a] if v == b)

    def name(self, n):
        return self.names.get(n) or ""

    def copy(self):
        t = Tree(dict(self.pos), [Limb(e.u, e.v, e.points.copy(), e.length) for e in self.limbs], dict(self.names),
                 self.order)
        t.symmetry, t.dropped, t.girth = self.symmetry, self.dropped, self.girth
        t.roles, t.sure, t.said, t.factor, t.kind = self.roles, self.sure, self.said, self.factor, self.kind
        return t


MAX_TIPS = 24           # limb ends one sheet can take
MAX_DRAWN = 96          # limb ends a drawing may have; over MAX_TIPS the smallest are left out (planner.ladder)


def build_tree(nodes, edges, names=None, min_part=0.006, join=0.0):
    """nodes: {id: (x, y, r)} (y up, r = radius of a drawn head), edges: [(a, b)].

    join: junctions closer than this share of the figure become one, so that a pair of legs
    drawn side by side leaves the body at the same place.
    """
    names = dict(names or {})
    adj = defaultdict(set)
    for a, b in edges:
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    if not adj:
        raise FigureError("Draw something first.")
    xy = {n: np.array(nodes[n][:2], float) for n in adj}
    keep = {n for n in adj if len(adj[n]) != 2}
    if not keep:
        raise FigureError("That drawing is one closed loop. Add limbs that stick out, or use Shape mode.")
    limbs, seen = [], set()
    for a in keep:
        for b in adj[a]:
            path, prev, cur = [a], a, b
            while cur not in keep:
                path.append(cur)
                prev, cur = cur, next(x for x in adj[cur] if x != prev)
            path.append(cur)
            if (cur, path[-2]) in seen:
                continue
            seen.add((a, b))
            pts = [xy[p] for p in path]
            for end, inner in ((0, 1), (-1, -2)):      # a round head reaches past its centre
                n = path[end]
                r = nodes[n][2] if len(nodes[n]) > 2 else 0
                if r and len(adj[n]) == 1:
                    d = pts[end] - pts[inner]
                    pts[end] = pts[end] + d / (np.linalg.norm(d) + 1e-12) * r
            limbs.append(Limb(a, cur, np.array(pts)))
    pos = {}
    for e in limbs:
        pos[e.u], pos[e.v] = e.points[0], e.points[-1]
    tree = Tree(pos, limbs, names)
    drawn = set(tree.leaves)
    # By default only stray specks go; the simpler option passes a larger min_part.
    while True:
        cut = min_part * tree.total
        inner = lambda e: len(tree.adj[e.u]) > 2 and len(tree.adj[e.v]) > 2
        small = sorted((e.length, k) for k, e in enumerate(tree.limbs)
                       if e.length < (max(cut, join * tree.total) if inner(e) else cut))
        if not small or len(tree.limbs) <= 1:
            break
        e = tree.limbs[small[0][1]]
        du, dv = len(tree.adj[e.u]), len(tree.adj[e.v])
        rest = [x for x in tree.limbs if x is not e]
        if du > 1 and dv > 1:                           # merge two close junctions
            mid = (tree.pos[e.u] + tree.pos[e.v]) / 2
            for x in rest:
                x.points = x.points.copy()
                for end, n in ((0, x.u), (-1, x.v)):
                    if n in (e.u, e.v):
                        x.points[end] = mid
                        x.length = None
                x.u = e.u if x.u == e.v else x.u
                x.v = e.u if x.v == e.v else x.v
            tree.pos[e.u] = mid
        # a tiny tip is simply dropped; then any junction with two limbs left becomes a bend
        deg = defaultdict(list)
        for x in rest:
            deg[x.u].append(x)
            deg[x.v].append(x)
        for n, xs in deg.items():
            if len(xs) == 2 and xs[0] is not xs[1]:
                p, q = xs
                A = p.points if p.v == n else p.points[::-1]
                B = q.points if q.u == n else q.points[::-1]
                a = p.u if p.v == n else p.v
                b = q.v if q.u == n else q.u
                rest = [x for x in rest if x is not p and x is not q]
                rest.append(Limb(a, b, np.vstack([A, B[1:]])))
                break
        used = {n for x in rest for n in (x.u, x.v)}
        tree = Tree({n: p for n, p in tree.pos.items() if n in used}, rest, names)
    if len(tree.leaves) < 3:
        raise FigureError("The figure needs at least three ends (for example a head and two legs).")
    if len(tree.leaves) > MAX_DRAWN:
        raise FigureError(f"That figure has {len(tree.leaves)} ends, too many to work with. "
                          f"One sheet takes at most {MAX_TIPS}.")
    tree.dropped = sorted(drawn - set(tree.leaves))
    return tree
