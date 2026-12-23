"""Shape mode: every outline the person draws is one part of the figure.

Each part gets its own centre lines, then joins the part it touches.  Pairs of parts (two
legs, two fins) leave the body at the same point.  The person can override what the app
guesses: `body` is an outline's index, `pairs` lists two indices, `single` holds parts that
stay on the axis, and `double` holds parts drawn once that should exist on both sides.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .engine import FigureError
from .shapes import _inside, area, skeleton

BASE = 10 ** 8                  # node ids of part k start at k * BASE


class Part:
    def __init__(self, k, outline, detail):
        self.k, self.outline = k, np.asarray(outline, float)
        self.area = area(self.outline)
        self.centre = self.outline.mean(0)
        self.nodes, self.edges, self.spots = self._centre_lines(detail)
        self.parent = self.root = None
        self.reach = self._reach()

    def _centre_lines(self, detail):
        try:
            N, E, spots = skeleton([self.outline], detail, True)
            if not E:
                raise FigureError("")
        except FigureError:                             # a plain blob: its longest line through the middle
            c = self.outline.mean(0)
            w, v = np.linalg.eigh(np.cov((self.outline - c).T))
            d = v[:, 1]
            s = (self.outline - c) @ d
            side = np.abs((self.outline - c) @ v[:, 0]).max()
            N = {0: (*(c + d * s.min()), 0.0), 1: (*(c + d * s.max()), 0.0)}
            E, spots = [(0, 1)], np.array([[*(c + d * s.min() * .5), side], [*c, side], [*(c + d * s.max() * .5), side]])
        ids = {n: self.k * BASE + i for i, n in enumerate(N)}
        return {ids[n]: np.array(p[:2], float) for n, p in N.items()}, [(ids[a], ids[b]) for a, b in E], spots

    def near(self, n):
        return [b if a == n else a for a, b in self.edges if n in (a, b)]

    def tips(self):
        return [n for n in self.nodes if len(self.near(n)) == 1]

    def far(self, n):
        """Distances along the centre lines from node n, and the way back."""
        D, back, stack = {n: 0.0}, {n: None}, [n]
        while stack:
            x = stack.pop()
            for y in self.near(x):
                if y not in D:
                    D[y] = D[x] + float(np.linalg.norm(self.nodes[x] - self.nodes[y]))
                    back[y] = x
                    stack.append(y)
        return D, back

    def _reach(self):
        t = self.tips()
        return max((max(self.far(n)[0].values()) for n in t), default=1.0)

    def main_tip(self):
        D, _ = self.far(self.root)
        return max((n for n in self.tips() if n != self.root), key=lambda n: D[n])

    def only_main(self):
        """Forget side branches: keep the line from the root to the farthest tip."""
        _, back = self.far(self.root)
        n, keep = self.main_tip(), []
        while n is not None:
            keep.append(n)
            n = back[n]
        self.nodes = {n: self.nodes[n] for n in keep}
        self.edges = [e for e in self.edges if e[0] in self.nodes and e[1] in self.nodes]


class Figure:
    """The parts joined into one drawing for `engine.build_tree`."""

    def __init__(self, outlines, detail=0.5, body=None, pairs=(), single=(), double=()):
        if not outlines:
            raise FigureError("Draw a closed outline first.")
        self.parts = [Part(k, o, detail) for k, o in enumerate(outlines)]
        n = len(self.parts)
        ok = lambda k: isinstance(k, int) and 0 <= k < n
        self.body = body if ok(body) else max(range(n), key=lambda k: self.parts[k].area)
        self._rasters()
        self._attach()
        said = [tuple(p) for p in pairs if ok(p[0]) and ok(p[1]) and p[0] != p[1] and self.body not in p]
        self.single = {k for k in single if ok(k)}
        self.double = {k for k in double if ok(k) and k != self.body}
        self.pairs = said + self._guess({k for p in said for k in p} | self.single | self.double | {self.body})
        self._join()

    # -- which part touches which
    def _rasters(self):
        pts = np.vstack([p.outline for p in self.parts])
        lo, hi = pts.min(0), pts.max(0)
        self.cell = c = max((hi - lo).max() / 240, 1e-9)
        w, h = np.ceil((hi - lo) / c).astype(int) + 4
        self.org = lo - 2 * c
        X, Y = np.meshgrid(self.org[0] + (np.arange(w) + .5) * c, self.org[1] + (np.arange(h) + .5) * c)
        self.masks = [_inside(p.outline, X, Y) for p in self.parts]
        self.outside = [ndimage.distance_transform_edt(~m) * c for m in self.masks]

    def _off(self, k, p):
        """Distance from point p to part k; 0 inside it."""
        i, j = np.floor((p - self.org) / self.cell).astype(int)
        h, w = self.outside[k].shape
        return float(self.outside[k][min(max(j, 0), h - 1), min(max(i, 0), w - 1)])

    def _attach(self):
        done, todo = [self.body], [k for k in range(len(self.parts)) if k != self.body]
        self.order = []
        while todo:
            best = None
            for k in todo:
                for p in done:
                    m = self.masks[k]
                    gap = float(self.outside[p][m].min()) if m.any() else 1e9
                    share = (m & self.masks[p]).sum() / max(1, m.sum())
                    key = (round(gap / self.cell / 3), -share - (.6 if p == self.body else 0))
                    if best is None or key < best[0]:
                        best = (key, k, p)
            _, k, p = best
            self.parts[k].parent = p
            self._root(self.parts[k], p)
            done.append(k)
            todo.remove(k)
            self.order.append(k)

    def _root(self, part, p):
        """The end of the part that sits on its parent, and where on the parent's line it goes."""
        tips = part.tips() or list(part.nodes)
        other = self.parts[p]
        key = lambda n: (round(self._off(p, part.nodes[n]) / self.cell / 2), self._onto(other, part.nodes[n])[0])
        part.root = min(tips, key=key)
        # a tail fin touches the body with its middle, not with one of its points
        best = None
        for a, b in part.edges:
            for t in np.linspace(0, 1, 11):
                q = part.nodes[a] * (1 - t) + part.nodes[b] * t
                g = self._off(p, q)
                if best is None or g < best[0] - 1e-9:
                    best = (g, a, b, q)
        if best and best[0] < self._off(p, part.nodes[part.root]) - .08 * part.reach:
            _, a, b, q = best
            near = min((a, b), key=lambda n: np.linalg.norm(part.nodes[n] - q))
            if np.linalg.norm(part.nodes[near] - q) < .08 * part.reach and near not in tips:
                part.root = near
            else:
                part.root = part.k * BASE + BASE // 2
                part.nodes[part.root] = q
                part.edges.remove((a, b))
                part.edges += [(a, part.root), (part.root, b)]
        part.at = self._onto(other, part.nodes[part.root])[1]

    @staticmethod
    def _onto(part, p):
        best = None
        for a, b in part.edges:
            A, B = part.nodes[a], part.nodes[b]
            d = B - A
            t = float(np.clip((p - A) @ d / (d @ d + 1e-12), 0, 1))
            q = A + t * d
            g = float(np.linalg.norm(q - p))
            if best is None or g < best[0]:
                best = (g, q)
        return best

    def _guess(self, taken):
        """Pairs of similar parts that leave the same parent close together."""
        size = self.parts[self.body].reach
        free = [k for k in range(len(self.parts)) if k not in taken]
        ends = [self.parts[self.body].nodes[n] for n in self.parts[self.body].tips()]
        A, B = max(((a, b) for a in ends for b in ends), key=lambda q: np.linalg.norm(q[0] - q[1]))
        axis = math.atan2(*(B - A)[::-1])
        wrap = lambda a: abs((a + math.pi) % (2 * math.pi) - math.pi)
        aim = {k: math.atan2(*(self.parts[k].nodes[self.parts[k].main_tip()] - self.parts[k].at)[::-1]) for k in free}
        options = []
        for i, a in enumerate(free):
            for b in free[i + 1:]:
                A, B = self.parts[a], self.parts[b]
                if A.parent != B.parent:
                    continue
                gap = float(np.linalg.norm(A.at - B.at)) / size
                long = min(A.reach, B.reach) / max(A.reach, B.reach)
                big = min(A.area, B.area) / max(A.area, B.area)
                # twins point the same way (side view) or are mirrored across the body (top view)
                turn = min(wrap(aim[a] - aim[b]), wrap(aim[a] + aim[b] - 2 * axis) + .08)
                cost = gap * 2 + (1 - long) + .3 * (1 - big) + .7 * turn
                if gap < .25 and long > .5 and big > .25 and turn < .9 and cost < 1.35:
                    options.append((cost, a, b))
        out, used = [], set()
        for _, a, b in sorted(options):
            if a not in used and b not in used:
                out.append((a, b))
                used |= {a, b}
        return out

    # -- one drawing
    def _join(self):
        self.twin_tips, self.axis_tips = {}, set()
        for a, b in self.pairs:
            A, B = self.parts[a], self.parts[b]
            if A.parent == B.parent or b not in (A.parent,) and a not in (B.parent,):
                if A.parent == B.parent:
                    A.at = B.at = self._onto(self.parts[A.parent], (A.at + B.at) / 2)[1]
            if len(A.tips()) != len(B.tips()):
                A.only_main(), B.only_main()
        nodes = dict(self.parts[self.body].nodes)
        edges = list(self.parts[self.body].edges)
        self.tip_part = {n: self.body for n in self.parts[self.body].tips()}
        fresh = [len(self.parts) * BASE + BASE // 2]

        def split(p, q):
            """Node of the drawing at point q of part p's line."""
            own = [e for e in edges if p in (e[0] // BASE, e[1] // BASE) or p in (home.get(e[0]), home.get(e[1]))]
            best = None
            for e in own:
                A, B = nodes[e[0]], nodes[e[1]]
                d = B - A
                t = float(np.clip((q - A) @ d / (d @ d + 1e-12), 0, 1))
                r = A + t * d
                g = float(np.linalg.norm(r - q))
                if best is None or g < best[0] - 1e-9:
                    best = (g, e, r)
            _, e, r = best
            for n in e:
                if np.linalg.norm(nodes[n] - r) < .02 * self.parts[p].reach:
                    return n
            fresh[0] += 1
            n = fresh[0]
            nodes[n], home[n] = r, p
            edges.remove(e)
            edges.extend([(e[0], n), (n, e[1])])
            return n

        home = {}
        joints, self.joint = {}, {}
        for k in self.order:
            part = self.parts[k]
            j = split(part.parent, part.at)
            joints.setdefault(part.parent, set()).add(j)
            self.joint[k] = (j, nodes[j])
            home.setdefault(j, part.parent)
            copies = [0, 1] if k in self.double else [0]
            for c in copies:
                m = {n: (n if c == 0 else n + BASE // 4) for n in part.nodes}
                m[part.root] = j
                for n in part.nodes:
                    if n != part.root:
                        nodes[m[n]] = part.nodes[n]
                        home[m[n]] = k
                edges += [(m[a], m[b]) for a, b in part.edges]
                for n in part.tips():
                    if n != part.root:
                        self.tip_part[m[n]] = k
            if k in self.double:
                for n in part.tips():
                    if n != part.root:
                        self.twin_tips[n], self.twin_tips[n + BASE // 4] = n + BASE // 4, n
        for a, b in self.pairs:
            x, y = self.parts[a].main_tip(), self.parts[b].main_tip()
            self.twin_tips[x], self.twin_tips[y] = y, x
        for k in self.single:
            if k != self.body:
                self.axis_tips |= {n for n in self.parts[k].tips() if n != self.parts[k].root}
        # a rounded end of a part just past its last joint is not a limb
        for k, js in joints.items():
            part = self.parts[k]
            for n in list(part.tips()):
                mine = [e for e in edges if n in e]
                if n not in nodes or len(mine) != 1:
                    continue
                run, last, chain = 0.0, n, []
                while len(mine) == 1:
                    e = mine[0]
                    x = e[0] if e[1] == last else e[1]
                    run += float(np.linalg.norm(nodes[x] - nodes[last]))
                    chain.append((last, e))
                    last = x
                    mine = [f for f in edges if x in f and f != e]
                    if x in js:
                        break
                if last in js and run < 1.25 * self.girth_at([k], nodes[last]) / 2 + .02 * part.reach:
                    for q, e in chain:
                        edges.remove(e)
                        nodes.pop(q, None)
        used = {n for e in edges for n in e}
        self.nodes = {n: (float(p[0]), float(p[1]), 0.0) for n, p in nodes.items() if n in used}
        self.edges, self.home = edges, home

    def part_of(self, n):
        return self.home.get(n, n // BASE)

    def girth_at(self, parts, p):
        """Drawn thickness of these parts near point p."""
        best = None
        for k in parts:
            s = self.parts[k].spots
            d = np.hypot(s[:, 0] - p[0], s[:, 1] - p[1])
            i = int(np.argmin(d))
            if best is None or d[i] < best[0]:
                best = (d[i], 2 * s[i, 2])
        return float(best[1])

    def girth(self, tree):
        """Thickness along every limb of a tree built from this drawing."""
        out = []
        for e in tree.limbs:
            a, b = self.part_of(e.u), self.part_of(e.v)
            own = {a, b}
            if len(own) > 1:                            # a leg is as thick as a leg, not as the body
                own = {x for x in own if self.parts[x].parent in own} or own
            P = e.points
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            # a limb that runs from the body into another part changes thickness where they meet
            meet = None
            if a != b:
                child = b if self.parts[b].parent == a else a if self.parts[a].parent == b else None
                if child is not None and self.joint[child][0] not in (e.u, e.v):
                    i = int(np.argmin(np.linalg.norm(P - self.joint[child][1], axis=1)))
                    meet = (s[i] / s[-1], child == b, child, self.parts[child].parent)
            row = []
            for t in np.linspace(0, 1, 9):
                p = np.array([np.interp(t * s[-1], s, P[:, 0]), np.interp(t * s[-1], s, P[:, 1])])
                use = own
                if meet:
                    use = {meet[2] if (t > meet[0]) == meet[1] else meet[3]}
                row.append((float(t), self.girth_at(use, p)))
            out.append(row)
        return out


def plain_girth(tree, stout=0.5, thick=None):
    """Thickness for a stick figure: a body and tapering limbs.  stout: 0 thin .. 1 chunky.

    thick: {tip: how much thicker than usual its limb is}; a twin follows.
    """
    thick, twin = thick or {}, tree.symmetry.twin if tree.symmetry else {}
    size = float(tree.D.max())
    body = (0.05 + 0.2 * stout) * size
    out = []
    spine = set(tree.symmetry.spine) if tree.symmetry else set()
    for e in tree.limbs:
        leaf = [len(tree.adj[n]) == 1 for n in (e.u, e.v)]
        core = e.u in spine and e.v in spine or not any(leaf) and not spine
        row = []
        tip = e.v if leaf[1] else e.u if leaf[0] else None
        extra = thick.get(tip) or thick.get(twin.get(tip)) or 1.0
        for t in np.linspace(0, 1, 9):
            if core:
                w = body
                if any(leaf):
                    near = (1 - t) if leaf[1] else t    # 1 at the body, 0 at the tip
                    w *= 0.15 + 0.85 * near if extra == 1 else (1 + (extra - 1) * min(1, 4 * (1 - near))) * min(1, .1 + 1.6 * near)
            else:
                far = (1 - t) if leaf[1] else t if leaf[0] else 1
                w = min(0.45 * body, 0.4 * e.length + 0.1 * body) * (0.45 + 0.55 * far) * extra
            row.append((float(t), float(w)))
        out.append(row)
    return out
