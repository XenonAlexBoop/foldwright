"""Finds the body's axis and its left/right pairs, however the figure was drawn.

A side view puts both arms on the same side of the spine.  On paper they still belong on
opposite sides of the sheet's centre line, so pairs are matched by shape, not by position.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .engine import Limb, Tree


@dataclass
class Symmetry:
    spine: list                 # nodes along the axis, in order
    twin: dict                  # node -> its mirror node (spine nodes map to themselves)
    cost: float
    pairs: list = field(default_factory=list)   # (node on spine, first child left, first child right)


def _length(t, a, b):
    return t.limbs[t.limb_between(a, b)].length


def _match(t, pa, a, pb, b, memo):
    """Best way to mirror the branch pa->a onto pb->b: (cost, {node: node}) or None."""
    key = (pa, a, pb, b)
    if key in memo:
        return memo[key]
    la, lb = _length(t, pa, a), _length(t, pb, b)
    ka = [n for n, _ in t.adj[a] if n != pa]
    kb = [n for n, _ in t.adj[b] if n != pb]
    out = None
    if len(ka) == len(kb) and min(la, lb) > 0.5 * max(la, lb) or \
       len(ka) == len(kb) and abs(la - lb) < 0.03 * t.total:
        cost, nodes = abs(la - lb), {a: b, b: a}
        if ka:
            best = None
            perms = itertools.permutations(kb) if len(kb) <= 5 else [tuple(kb)]
            for perm in perms:
                got = [_match(t, a, x, b, y, memo) for x, y in zip(ka, perm)]
                if all(got):
                    c = sum(g[0] for g in got)
                    if best is None or c < best[0]:
                        best = (c, got)
            if best:
                cost += best[0]
                for g in best[1]:
                    nodes.update(g[1])
                out = (cost, nodes)
        else:
            out = (cost, nodes)
    memo[key] = out
    return out


def _pairings(items):
    if not items:
        yield []
        return
    a, rest = items[0], items[1:]
    for k, b in enumerate(rest):
        for more in _pairings(rest[:k] + rest[k + 1:]):
            yield [(a, b)] + more


def find(t, limit=0.12):
    """Best axis of the tree, or None if left and right really differ."""
    memo, best = {}, None
    nodes = list(t.adj)
    parent = {}
    for s in nodes:
        parent[s] = {s: None}
        stack = [s]
        while stack:
            x = stack.pop()
            for y, _ in t.adj[x]:
                if y not in parent[s]:
                    parent[s][y] = x
                    stack.append(y)
    side = {}

    def hanging(n, used):
        key = (n, frozenset(used))
        if key not in side:
            kids = [k for k, _ in t.adj[n] if k not in used]
            top = None
            if len(kids) % 2 == 0 and len(kids) <= 8:
                for ps in _pairings(kids):
                    got = [_match(t, n, a, n, b, memo) for a, b in ps]
                    if all(got):
                        c = sum(g[0] for g in got)
                        if top is None or c < top[0]:
                            top = (c, ps, got)
            side[key] = top
        return side[key]

    for i, s in enumerate(nodes):
        for e in nodes[i:]:
            path = [e]
            while parent[s][path[-1]] is not None:
                path.append(parent[s][path[-1]])
            cost, twin, pairs, ok = 0.0, {n: n for n in path}, [], True
            for k, n in enumerate(path):
                got = hanging(n, set(path[max(0, k - 1):k + 2]) - {n})
                if got is None:
                    ok = False
                    break
                cost += got[0]
                pairs += [(n, a, b) for a, b in got[1]]
                for g in got[2]:
                    twin.update(g[1])
            if not ok or not pairs:
                continue
            length = sum(_length(t, a, b) for a, b in zip(path, path[1:]))
            bend = 0.0                                  # a body runs on; it doesn't turn off into a leg
            for a, b, c in zip(path, path[1:], path[2:]):
                bend += 1 - np.cos(t._angle(a, b) - t._angle(b, c))
            score = cost - 0.02 * length + 0.2 * t.total * bend
            if cost < limit * t.total and (best is None or score < best[0]):
                best = (score, Symmetry(path, twin, cost / t.total, pairs))
    return best[1] if best else None


def arrange(t, sym):
    """Tree with twins on opposite sides of the axis and equal in length."""
    order = {}
    spine = sym.spine
    on = set(spine)

    def drawn(n, parent, kids):
        base = t._angle(n, parent)
        return sorted(kids, key=lambda k: (t._angle(n, k) - base) % (2 * np.pi))

    def branch(n, parent):
        """Order inside a side branch, copied in reverse to its twin."""
        kids = drawn(n, parent, [k for k, _ in t.adj[n] if k != parent])
        order[n] = [parent] + kids
        order[sym.twin[n]] = [sym.twin[parent]] + [sym.twin[k] for k in reversed(kids)]
        for k in kids:
            branch(k, n)

    for i, n in enumerate(spine):
        ahead = [spine[i + 1]] if i + 1 < len(spine) else []
        back = [spine[i - 1]] if i else []
        right = [a for m, a, b in sym.pairs if m == n]
        if ahead:
            right = drawn(n, ahead[0], right)
        order[n] = ahead + right + back + [sym.twin[a] for a in reversed(right)]
        for a in right:
            branch(a, n)
    limbs = []
    for e in t.limbs:
        f = t.limbs[t.limb_between(sym.twin[e.u], sym.twin[e.v])]
        limbs.append(Limb(e.u, e.v, e.points.copy(), (e.length + f.length) / 2))
    out = Tree(dict(t.pos), limbs, dict(t.names), order)
    out.symmetry = sym
    out.dropped = getattr(t, "dropped", [])
    return out
