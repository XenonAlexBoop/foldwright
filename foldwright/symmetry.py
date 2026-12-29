"""Finds the body's axis and its left/right pairs, however the figure was drawn.

A side view puts both arms on the same side of the spine.  On paper they still belong on
opposite sides of the sheet's centre line, so pairs are matched by shape, not by position.
Limbs without a twin (a dorsal fin, a trunk) stay on the axis.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .engine import FigureError, Limb, Tree


SAME_SIDE = 0.01                # price of a pair drawn on one side of the body: left goes with right if it can
UNLIKE = 0.06                   # price of pairs that point different ways: all lie side by side, or all mirror each other
UPRIGHT = 0.008                 # what an upright axis is worth
LONELY = 0.06                   # price of a tip without a twin: the axis has little room


@dataclass
class Symmetry:
    spine: list                 # nodes along the axis, in order
    twin: dict                  # node -> its mirror node (axis nodes map to themselves)
    cost: float
    pairs: list = field(default_factory=list)   # (node on spine, first child left, first child right)
    singles: list = field(default_factory=list) # (node on spine, first child) of limbs on the axis


def _length(t, a, b):
    return t.limbs[t.limb_between(a, b)].length


class _Matcher:
    def __init__(self, t, pair, single):
        self.t, self.memo, self.hang, self.sides, self.beside = t, {}, {}, False, False
        self.pair = {a: b for a, b in (pair or {}).items() if a in t.adj and b in t.adj}
        self.single = set(single or ())

    def match(self, pa, a, pb, b):
        """Best way to mirror the branch pa->a onto pb->b: (cost, {node: node}) or None."""
        beside = getattr(self, "beside", False)
        key = (pa, a, pb, b, beside)
        if key in self.memo:
            return self.memo[key]
        t = self.t
        ra, rb = (t.said.get(t.limb_between(p, q)) for p, q in ((pa, a), (pb, b)))
        if ra and rb and ra != rb:                      # a wing is never the twin of a leg
            self.memo[key] = None
            return None
        la, lb = _length(t, pa, a), _length(t, pb, b)
        ka = [n for n, _ in t.adj[a] if n != pa]
        kb = [n for n, _ in t.adj[b] if n != pb]
        told = self.pair.get(a) == b
        out = None
        if len(ka) == len(kb) and (told or min(la, lb) > 0.5 * max(la, lb) or abs(la - lb) < 0.03 * t.total):
            cost, nodes = (0.0 if told else abs(la - lb)), {a: b, b: a}
            if not ka:
                free = self.pair.get(a, b) == b and self.pair.get(b, a) == a and a not in self.single and b not in self.single
                out = (cost, nodes) if free else None
            else:
                # Which finger goes with which: like lengths, and where they point.  Mirrored limbs turn
                # the opposite way from the limb they grow on; on a figure seen from the side, the same way.
                turn = lambda n, q, back: t._angle(n, q) - t._angle(n, back)
                gap = lambda x: abs((x + np.pi) % (2 * np.pi) - np.pi)
                best = None
                for perm in itertools.permutations(kb) if len(kb) <= 5 else [tuple(kb)]:
                    got = [self.match(a, x, b, y) for x, y in zip(ka, perm)]
                    if all(got):
                        c = sum(g[0] for g in got)
                        askew = 0.05 * t.total * sum(gap(turn(a, x, pa) + (-1 if beside else 1) * turn(b, y, pb))
                                                     for x, y in zip(ka, perm)) / np.pi
                        if best is None or c + askew < best[0]:
                            best = (c + askew, c, got)
                if best:
                    for g in best[2]:
                        nodes.update(g[1])
                    out = (cost + best[1], nodes)
        self.memo[key] = out
        return out

    def branch(self, n, a):
        nodes, stack = [], [(a, n)]
        while stack:
            x, p = stack.pop()
            nodes.append(x)
            stack += [(y, x) for y, _ in self.t.adj[x] if y != p]
        return nodes

    def hanging(self, n, used):
        """Split the limbs at n into pairs and limbs that stay on the axis: (cost, pairs, singles)."""
        key = (n, frozenset(used), self.beside)
        if key in self.hang:
            return self.hang[key]
        t = self.t

        def split(kids):
            """(cost, pairs, singles, price of pairs on one side)."""
            if not kids:
                return 0.0, [], [], 0.0
            a, rest = kids[0], kids[1:]
            nodes = self.branch(n, a)
            best = None
            if not any(q in self.pair and self.pair[q] not in nodes for q in nodes):
                loose = sum(len(t.adj[q]) == 1 and q not in self.single for q in nodes)
                got = split(rest)
                best = (got[0] + LONELY * loose * t.total, got[1], [a] + got[2], got[3]) if got else None
            for i, b in enumerate(rest):
                m = self.match(n, a, n, b)
                got = split(rest[:i] + rest[i + 1:]) if m else None
                if got:
                    side = got[3] + (SAME_SIDE * t.total if self.sides and ahead and flank(a) == flank(b) and self.pair.get(a) != b else 0.0)
                    odd = 0.0 if self.pair.get(a) == b else UNLIKE * t.total * unlike(a, b)
                    if best is None or got[0] + m[0] + odd + side < best[0] + best[3]:
                        best = (got[0] + m[0] + odd, [(a, b, m)] + got[1], got[2], side)
            return best

        kids = [k for k, _ in t.adj[n] if k not in used]
        ahead = [t._angle(n, q) for q in used]          # which side of the body each limb is drawn on
        axis = ahead[0] if ahead else 0.0
        if len(ahead) == 2:                             # the body runs through here
            axis = np.arctan2(np.sin(ahead[0]) - np.sin(ahead[1]), np.cos(ahead[0]) - np.cos(ahead[1]))

        def flank(a):
            far = max(self.branch(n, a), key=lambda q: np.hypot(*np.subtract(t.pos[q], t.pos[n])))
            return np.sign(np.sin(t._angle(n, far) - axis))

        def unlike(a, b):
            x, y = t._angle(n, a), t._angle(n, b)
            gap = lambda q: abs((q + np.pi) % (2 * np.pi) - np.pi)
            return gap(x - y if self.beside else x + y - 2 * axis) / np.pi if ahead else 0.0
        got = split(kids) if len(kids) <= 8 else None
        out = got[:3] if got else (None, None, None)
        self.hang[key] = out
        return out


def find(t, pair=None, single=None, limit=0.14, line=None):
    """Best axis of the tree, or None if no two limbs form a pair.

    line: two points; the axis then runs between the joints or tips nearest to them.
    """
    M, best = _Matcher(t, pair, single), None
    nodes = list(t.adj)
    ends = None
    if line:
        ends = [min(nodes, key=lambda n: np.hypot(*np.subtract(t.pos[n], q))) for q in line]
        if ends[0] == ends[1]:
            return None
        limit = 9.0
    parent = {}
    for s in nodes:
        parent[s], stack = {s: None}, [s]
        while stack:
            x = stack.pop()
            for y, _ in t.adj[x]:
                if y not in parent[s]:
                    parent[s][y] = x
                    stack.append(y)
    for i, s in enumerate(nodes):
        for e in nodes[i:]:
            if ends and {s, e} != set(ends):
                continue
            path = [e]
            while parent[s][path[-1]] is not None:
                path.append(parent[s][path[-1]])
            if ends:                                    # the person's axis beats an earlier pair
                M.pair = {a: b for a, b in M.pair.items() if a not in path and b not in path}
                M.memo, M.hang = {}, {}
            if any(n in M.pair for n in path):
                continue
            for M.beside in (False, True):              # seen from above, or from the side
                cost = LONELY * t.total * sum(len(t.adj[n]) == 1 for n in {s, e})
                off, twin, pairs, alone, ok = 0.0, {n: n for n in path}, [], [], True
                for k, n in enumerate(path):
                    c, ps, ss = M.hanging(n, set(path[max(0, k - 1):k + 2]) - {n})
                    if c is None:
                        ok = False
                        break
                    cost += c
                    for a, b, m in ps:
                        pairs.append((n, a, b))
                        twin.update(m[1])
                        off += m[0]
                    for a in ss:
                        alone.append((n, a))
                        twin.update({q: q for q in M.branch(n, a)})
                if not ok or not pairs or off > limit * t.total:
                    continue
                length = sum(_length(t, a, b) for a, b in zip(path, path[1:]))
                bend = 0.0                                  # a body runs on; it doesn't turn off into a leg
                for a, b, c in zip(path, path[1:], path[2:]):
                    bend += 1 - np.cos(t._angle(a, b) - t._angle(b, c))
                for n in path:                              # wings lie opposite each other; so do head and tail
                    facing = sum(np.cos(t._angle(n, a) - t._angle(n, b)) < -.75 for m, a, b in pairs if m == n)
                    if sum(m == n for m, _, _ in pairs) <= 2:   # with more limbs, as on an insect, it says nothing
                        cost += 0.15 * t.total * max(0, facing - 1)
                if len(path) == 1:
                    cost += .16 * t.total               # a body is more than one point
                elif not M.beside:                  # people draw a figure seen from above head up
                    run = np.subtract(t.pos[path[0]], t.pos[path[-1]])
                    cost -= UPRIGHT * t.total * abs(run[1]) / max(np.hypot(*run), 1e-9)
                score = cost - 0.06 * length + 0.1 * t.total * bend
                if best is None or score < best[0]:
                    best = (score, Symmetry(path, twin, off / t.total, pairs, alone))
                    best[1].plain = (cost - 0.06 * length) / t.total
                    best[1].beside = M.beside
    if best:
        # the axis is settled; now left goes with right wherever limbs of like length allow it
        sym, M.sides, M.hang, M.beside = best[1], True, {}, best[1].beside
        path, twin, pairs, alone = sym.spine, {n: n for n in sym.spine}, [], []
        for k, n in enumerate(path):
            _, ps, ss = M.hanging(n, set(path[max(0, k - 1):k + 2]) - {n})
            for a, b, m in ps:
                pairs.append((n, a, b))
                twin.update(m[1])
            for a in ss:
                alone.append((n, a))
                twin.update({q: q for q in M.branch(n, a)})
        sym.twin, sym.pairs, sym.singles = twin, pairs, alone
        best[1].score = best[0] / t.total
        if not ends:
            _extend(t, best[1])
    return best[1] if best else None


def _extend(t, s):
    """Let the axis run on through the longest lone limb at each end."""
    for side in (0, -1):
        while True:
            end = s.spine[side]
            ways = [a for n, a in s.singles if n == end]
            if not ways or len(s.spine) == 1 and side == -1 and len(ways) < 1:
                break
            behind = s.spine[1 if side == 0 else -2] if len(s.spine) > 1 else None

            def fit(a):                                 # straight on, and long
                turn = np.cos(t._angle(end, a) - t._angle(behind, end)) if behind is not None else 0
                return _length(t, end, a) / t.total + .25 * turn
            a = max(ways, key=fit)
            if behind is not None and np.cos(t._angle(end, a) - t._angle(behind, end)) < -.2:
                break
            s.singles.remove((end, a))
            s.spine.insert(0, a) if side == 0 else s.spine.append(a)
            s.singles += [(a, k) for k, _ in t.adj[a] if k != end and s.twin[k] == k]
            for k, _ in t.adj[a]:
                if k != end and s.twin[k] != k and not any(m == a and k in (x, y) for m, x, y in s.pairs):
                    s.pairs.append((a, k, s.twin[k]))


def balance(build, pair=None, single=None, line=None):
    """Tree with its symmetry, trying to bring junctions of a pair together.

    build(join) makes the tree.  Returns (tree, Symmetry or None).  Joints are only merged to make
    better pairs, never to straighten the body: a short neck is part of the animal.
    """
    best = None
    first = build(0.0)
    for join in (0.0, 0.03, 0.06, 0.09, 0.12) + ((0.16, 0.2) if pair else ()):
        try:
            t = build(join) if join else first
        except FigureError:
            continue
        s = find(t, pair, single, line=line)
        if s:
            lost = len(first.leaves) - len(t.leaves)
            score = s.plain + 0.6 * join + 0.2 * lost
            if best is None or score < best[0] - 1e-9:
                best = (score, t, s)
    if line and not best:
        raise FigureError("No limbs mirror each other across that axis. Drag it along the middle of the body, from one end to the other.")
    return (best[1], best[2]) if best else (first, None)


def arrange(t, sym):
    """Tree with twins on opposite sides of the axis and equal in length."""
    order, spine = {}, sym.spine

    def drawn(n, parent, kids):
        base = t._angle(n, parent)
        return sorted(kids, key=lambda k: (t._angle(n, k) - base) % (2 * np.pi))

    def branch(n, parent):
        """Order inside a side branch, copied in reverse to its twin."""
        kids = drawn(n, parent, [k for k, _ in t.adj[n] if k != parent])
        order[n] = [parent] + kids
        if sym.twin[n] != n:
            order[sym.twin[n]] = [sym.twin[parent]] + [sym.twin[k] for k in reversed(kids)]
        for k in kids:
            branch(k, n)

    for i, n in enumerate(spine):
        ahead = [spine[i + 1]] if i + 1 < len(spine) else []
        back = [spine[i - 1]] if i else []
        right = [a for m, a, b in sym.pairs if m == n]
        alone = [a for m, a in sym.singles if m == n]
        if ahead:
            right = drawn(n, ahead[0], right)
        order[n] = ahead + alone + right + back + [sym.twin[a] for a in reversed(right)]
        for a in right + alone:
            branch(a, n)
    limbs = []
    for e in t.limbs:
        f = t.limbs[t.limb_between(sym.twin[e.u], sym.twin[e.v])]
        limbs.append(Limb(e.u, e.v, e.points.copy(), (e.length + f.length) / 2))
    out = Tree(dict(t.pos), limbs, dict(t.names), order)
    out.symmetry, out.dropped, out.girth = sym, t.dropped, t.girth
    out.roles, out.sure, out.said, out.factor, out.kind = t.roles, t.sure, t.said, t.factor, t.kind
    return out
