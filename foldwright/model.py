"""The finished figure in 3-D, and the bends that lead from the straight base to it."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .shapes import simplify


class Model:
    """Works in grid cells.  Limbs are as thick as drawn, where the folded paper is wide enough.

    moves: bends in folding order, each {limbs, kind, angle, cells, node}.  facets(done) builds
    the figure with only the first `done` moves made; the rest of the limbs stay straight.
    """

    def __init__(self, g, thick=None, drawn=None):
        self.g, t = g, g.tree
        self.have = [g.widths(k).astype(float) for k in range(len(t.limbs))]
        self.want = thick or [np.ones_like(h) for h in self.have]
        self.tree = t
        # tips that came out longer than drawn, because the grid has no shorter ones: {limb: length to keep, in squares}
        self.short = {}
        for k, e in enumerate(t.limbs):
            if drawn is not None and 1 in (len(t.adj[e.u]), len(t.adj[e.v])) and g.cells[k] > max(1.3 * drawn[k], drawn[k] + .5):
                self.short[k] = max(.6, float(drawn[k]))
        sym = t.symmetry
        self.spine = spine = sym.spine if sym else []
        self.on = on = set(spine)
        self.twin = sym.twin if sym else {}
        self.cells = [int(q) for q in g.cells]
        ks = [t.limb_between(a, b) for a, b in zip(spine, spine[1:])]
        self.core = {k for k in ks if len(t.adj[t.limbs[k].u]) > 1 and len(t.adj[t.limbs[k].v]) > 1}
        # start from the thickest part of the body
        self.root = max((n for n in t.adj if len(t.adj[n]) > 2),
                        key=lambda n: (n in on, max([self.cells[k] for v, k in t.adj[n] if k in self.core] or [0]), len(t.adj[n])))
        self.flip, self._where = None, {}
        self._segments()
        self._side()
        self._moves()
        self.legs = self._legs()

    def _segments(self):
        """Each limb as straight pieces: absolute drawn angle and whole number of cells."""
        t = self.tree
        self.walk, stack = [], [(self.root, None)]
        self.seg = {}
        while stack:
            n, par = stack.pop()
            for v, k in t.adj[n]:
                if v == par:
                    continue
                e = t.limbs[k]
                P = e.points if e.u == n else e.points[::-1]
                P = simplify(P, min(t.total * .01, .05 * np.linalg.norm(np.diff(P, axis=0), axis=1).sum()))
                d = np.diff(P, axis=0)
                L = np.linalg.norm(d, axis=1)
                cut = np.rint(np.cumsum(L) / L.sum() * self.cells[k]).astype(int)
                cut[-1] = self.cells[k]
                out, last = [], 0
                for q, c in enumerate(cut):             # bends sit on crease lines of the grid
                    a = math.atan2(d[q, 1], d[q, 0])
                    if c > last:
                        out.append([a, int(c - last)])
                        last = c
                self.seg[k] = out
                self.walk.append((n, v, k, par))
                stack.append((v, n))

    def _side(self):
        t, sym, votes = self.tree, self.tree.symmetry, 0
        for n, a, b in (sym.pairs if sym else []):
            i = self.spine.index(n)
            c = self.spine[i + 1] if i + 1 < len(self.spine) else self.spine[i - 1] if i else None
            if c is not None:
                ax = t.pos[c] - t.pos[n]
                s = [ax[0] * d[1] - ax[1] * d[0] for d in (t.pos[a] - t.pos[n], t.pos[b] - t.pos[n])]
                votes += 1 if s[0] * s[1] > 0 else -1
        # a fin drawn off the axis without a twin can only be seen from the side
        off = 0
        for n, a in (sym.singles if sym else []):
            i = self.spine.index(n) if n in self.spine else None
            c = None if i is None else self.spine[i + 1] if i + 1 < len(self.spine) else self.spine[i - 1] if i else None
            if c is not None:
                off += abs(math.sin(t._angle(n, a) - t._angle(n, c))) > .4
        self.side_view = votes > 0 or off > 0

    def _moves(self):
        """Joints first, then bends, body before limbs and big before small."""
        t = self.tree
        wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
        self.first = next((k for n, v, k, par in self.walk if k in self.core), self.walk[0][2])
        self.base = self.seg[self.first][0][0]
        come = {}
        for n, v, k, par in self.walk:
            come[k] = next((q for a, b, q, _ in self.walk if b == n), None)
        raw = []
        self.rel, self.rest = {}, {}
        order = {k: i for i, (_, _, k, _) in enumerate(self.walk)}
        for n, v, k, par in self.walk:
            into = self.seg[come[k]][-1][0] if come[k] is not None else self.base
            for q, (a, c) in enumerate(self.seg[k]):
                prev = into if q == 0 else self.seg[k][q - 1][0]
                r = wrap(a - prev)
                rest = 0.0 if q or abs(r) < math.pi / 2 else math.pi
                self.rel[k, q], self.rest[k, q] = r, rest
                turn = abs(wrap(r - rest))
                if turn > math.radians(12) and not (k == self.first and q == 0):
                    raw.append((k, q, n, v, math.degrees(turn), sum(s[1] for s in self.seg[k][:q])))
        groups, used = [], set()
        for k, q, n, v, ang, at in raw:
            if (k, q) in used:
                continue
            small = len(t.adj[v]) == 1 and q == 0 and len(t.adj[n]) > 3 and n not in self.on
            keys = [(k, q)]
            if small:                                   # fingers of one hand open together
                keys += [(x[0], x[1]) for x in raw if x[2] == n and x[1] == 0 and x[0] != k and len(t.adj[x[3]]) == 1]
            m, w = self.twin.get(n), self.twin.get(v)
            if w is not None and w != v:
                j = t.limb_between(m, w)
                near = sorted((abs(x[5] - at), x[0], x[1]) for x in raw if x[0] == j and (x[0], x[1]) not in used)
                keys += [near[0][1:]] if near else []
                if small:
                    keys += [(x[0], x[1]) for x in raw if x[2] == m and x[1] == 0 and len(t.adj[x[3]]) == 1]
            keys = [q_ for i, q_ in enumerate(keys) if q_ not in used and q_ not in keys[:i]]
            used |= set(keys)
            groups.append(dict(keys=keys, limb=k, node=n, tip=v, angle=ang, cells=at, spread=small,
                               kind="body" if k in {t.limb_between(a, b) for a, b in zip(self.spine, self.spine[1:])} else "limb"))
        depth = {self.root: 0}
        for n, v, k, par in self.walk:
            depth[v] = depth[n] + 1
        groups.sort(key=lambda g: (g["kind"] != "body", g["spread"], depth[g["node"]], order[g["limb"]], g["cells"]))
        self.moves = groups

    def _legs(self):
        """A figure seen from above with two pairs of bent limbs or more can stand: {(limb, piece): slope}.

        Legs go up from the body and down from the knee.  Limbs folded back on themselves, like a
        mantis's arms, are held up; straight ones, like wings, are lifted a little.
        """
        t, rise, legs = self.tree, {}, 0
        if self.side_view or not t.symmetry:
            return rise
        for n, a, b in t.symmetry.pairs:
            for v in (a, b):
                k = t.limb_between(n, v)
                turn = sum(abs(math.degrees(self.rel[k, q])) for q in range(1, len(self.seg[k])))
                count = len(self.seg[k])
                role = t.roles.get(k)
                if role == "leg" and count < 2:
                    slope, legs = [-28.0], legs + 1
                elif role and role not in ("leg", "claw", "arm") or not role and (len(t.adj[v]) > 1 or count < 2 or turn < 25):
                    slope = [9.0] * count
                elif role in ("claw", "arm") or not role and turn > 170:
                    slope = [24.0] + [16.0] * (count - 2) + [-12.0] * (count > 1)
                else:
                    slope, legs = [30.0] + [-12.0] * (count - 2) + [-58.0], legs + 1
                rise.update({(k, q): math.radians(x) for q, x in enumerate(slope)})
        return rise if legs >= 4 else {}

    def paths(self, done, stand=0.0):
        """Polylines per limb with the first `done` moves made: {limb: (points, heights, squares along it)}."""
        part = {q: min(1.0, max(0.0, done - i)) for i, m in enumerate(self.moves) for q in m["keys"]}
        at, ang, out, up = {self.root: np.zeros(2)}, {self.root: self.base}, {}, {self.root: 0.0}
        for n, v, k, par in self.walk:
            a, p, P, Z, S = ang[n], at[n], [at[n]], [up[n]], [0]
            for q, (_, c) in enumerate(self.seg[k]):
                a = a + self.rest[k, q] + ((self.rel[k, q] - self.rest[k, q] + math.pi) % (2 * math.pi) - math.pi) * part.get((k, q), 1.0)
                e = self.legs.get((k, q), 0.0) * stand
                p = p + c * math.cos(e) * np.array([math.cos(a), math.sin(a)])
                P.append(p)
                Z.append(Z[-1] + c * math.sin(e))
                S.append(S[-1] + c)
            at[v], ang[v], up[v] = p, a, Z[-1]
            out[k] = np.array(P), np.array(Z), np.array(S, float)
        return out, at

    def width(self, k, slim=1.0):
        """Thickness at every grid line of limb k, from its u end to its v end.  slim: 0 as folded, 1 as drawn."""
        w = self.have[k] * (1 - slim) + np.minimum(self.have[k], np.maximum(self.want[k], .5)) * slim
        if len(w) > 2:                                  # paper bends smoothly between grid lines
            w = np.r_[w[0], (w[:-2] + 2 * w[1:-1] + w[2:]) / 4, w[-1]]
        return np.maximum(w, .06)

    def _frame(self, k, path, up):
        """Arc length, points and side directions along limb k; side directions lean towards `up`."""
        P, Z, S = path
        d = np.diff(P, axis=0)
        L = np.linalg.norm(d, axis=1)
        u = d / L[:, None]
        n = np.c_[-u[:, 1], u[:, 0]]
        if n[0] @ up < 0:
            n = -n
        joint = [n[0]]
        for a, b in zip(n, n[1:]):
            c = a + b
            q = np.linalg.norm(c)
            joint.append(c / q / max(q / 2, .7) if q > .2 else a)
        return S, P, np.array(joint + [n[-1]]), Z

    def shape(self, done=None, slim=2.0):
        """The posed paper after `done` bends (may be a fraction), turned so that its front colour shows on the outside of the body."""
        if self.flip is None:                           # which half of the sheet lies on top of the flat stack
            g = self.g
            half = np.array([np.sign(sum(self._half(v) for v in tri)) for tri in g.tris])
            self.flip = 1 if float((g.level * half).sum()) >= 0 else -1
        return self._shape(done, slim)

    def _half(self, v):
        """Which side of the axis of symmetry a point of the sheet is on: +1, -1, or 0."""
        g = self.g
        if not g.axis:
            return 0.0
        return float(np.sign(v[1] - v[0]) if g.axis == "diagonal" else np.sign(g.G / 2 - v[0]))

    def _split(self):
        """Per limb: may the two halves of the sheet be opened away from each other?

        Only if one really lies above the other in the flat stack; where their layers are woven
        together, pulling them apart would push paper through paper.
        """
        g = self.g
        flat = [[(g.line[v], int(g.z[v])) for v in tri] for tri in g.tris]
        cells = [defaultdict(list) for _ in self.tree.limbs]
        for q, tri in enumerate(g.tris):
            half = np.sign(sum(self._half(v) for v in tri)) * self.flip
            spot = tuple(round(sum(p[i] for p in flat[q]) / 3, 2) for i in (0, 1))
            cells[g.limb_of(q)[0]][spot].append((float(g.level[q]), half))
        out = []
        for spots in cells:
            both = [v for v in spots.values() if {h for _, h in v} >= {1, -1}]
            clean = sum(min(l for l, h in v if h == 1) > max(l for l, h in v if h == -1) for v in both)
            out.append(1.0 if clean >= .95 * len(both) else 0.0)
        return out

    def _shape(self, done, slim):
        """The folded paper itself, set in the drawn pose.

        (corners of all grid triangles n x 3 x 3, limb of each, facet of each, {tip: position}).
        Each point of the sheet lies on a limb, some way along it and some height up its pleats.
        slim: 0 straight from the base, 1 limbs slimmed, 2 small tips shortened as well, 3 standing on its legs.
        """
        stand, short, slim = max(0.0, slim - 2), min(1.0, max(0.0, slim - 1)), min(1.0, slim)
        done = len(self.moves) if done is None else done
        g, t = self.g, self.tree
        paths, at = self.paths(done, stand)
        order = {}
        for a, b in zip(self.spine, self.spine[1:]):
            order[a, b] = order[b, a] = True
        # which way is "up" for each limb: the back of the body, then whatever its parent does
        run = (t.pos[self.spine[0]] - t.pos[self.spine[-1]] if self.legs else at[self.spine[0]] - at[self.spine[-1]]) if len(self.spine) > 1 else np.array([1.0, 0])
        back = np.array([-run[1], run[0]])
        if (back[1] if abs(back[1]) > .3 * np.linalg.norm(back) else -back[0]) < 0:
            back = -back
        lean, frame = {self.root: back}, {}
        for n, v, k, par in self.walk:
            frame[k] = self._frame(k, paths[k], lean[n])
            lean[v] = frame[k][2][-1]
        half, flip = self._half, self.flip
        # near and far side of the body: a limb stays on the side its paper comes from
        tip = {leaf: flip * half(g.points[i]) for i, leaf in enumerate(t.leaves)}
        side, deep = {self.root: 0}, {}

        def own(v, n):
            while len(t.adj[v]) > 1:
                v, n = next((x, v) for x, _ in t.adj[v] if x != n)
            return tip[v]
        wide = max((self.width(k, slim).max() for k in range(len(t.limbs)) if self.on and {t.limbs[k].u, t.limbs[k].v} <= self.on), default=1.0)
        for n, v, k, par in self.walk:
            side[v] = side[n] or (own(v, n) if self.side_view and not (v in self.on and n in self.on) else 0)
            deep[k] = side[v]
        inner = {k: n for n, v, k, par in self.walk}
        # twins are equal on the sheet, so either may take either pose: the one drawn lower goes in front
        tip_of = lambda v: own(v, next(n for n, a, b in t.symmetry.pairs if v in (a, b)))
        for n, a, b in (t.symmetry.pairs if t.symmetry and (self.side_view or self.legs) else []):
            low, high = (a, b) if t.pos[a][1] <= t.pos[b][1] else (b, a)
            if n not in self.on or side.get(low, 0) >= 0 and not self.legs:
                continue
            if self.legs and (tip_of(low) > 0) != (float((t.pos[low] - t.pos[n]) @ back) < 0):
                pass                                    # standing: every limb leaves from its own half of the paper
            elif self.legs:
                continue
            stack = [(low, n)]
            while stack:
                v, u = stack.pop()
                k = t.limb_between(u, v)
                j = t.limb_between(self.twin[u], self.twin[v])
                if self.cells[k] == self.cells[j]:
                    frame[k], frame[j] = frame[j], frame[k]
                stack += [(x, v) for x, _ in t.adj[v] if x != u]
        ratio, stretch, slip = {}, {}, {}
        for k, e in enumerate(t.limbs):
            w = self.width(k, slim)
            w = (w if e.u == inner[k] else w[::-1]).copy()
            if len(t.adj[e.v if e.u == inner[k] else e.u]) == 1:
                w[-1] += (.05 - w[-1]) * slim                             # tips are narrowed to points
            ratio[k] = w / np.maximum(self.have[k] if e.u == inner[k] else self.have[k][::-1], 1)
            stretch[k] = 1 - short * (1 - min(1.0, self.short[k] / self.cells[k])) if k in self.short else 1.0
            slip[k] = w
        if self._where.get("flip") != flip:             # where each grid point sits on its limb never changes
            K, S, V = [], [], [(i, j) for i in range(g.G + 1) for j in range(g.G + 1)]
            for v in V:
                k, p, q, s = g.spot(*v)
                full = self.cells[k]
                node = p if s == 0 else q if s == full else None
                if node is not None and len(t.adj[node]) > 1:   # at a joint the thicker, inner limb rules
                    ks = [x for _, x in t.adj[node]]
                    k = min(ks, key=lambda x: (not {t.limbs[x].u, t.limbs[x].v} <= self.on, side[t.limbs[x].u] != 0 and side[t.limbs[x].v] != 0,
                                               t.limbs[x].v == node if inner[x] == t.limbs[x].u else t.limbs[x].u == node, x))
                    s = 0 if inner[k] == node else self.cells[k]
                elif p != inner[k]:
                    s = full - s
                K.append(k)
                S.append(s)
            ix = {v: q for q, v in enumerate(V)}
            tris = np.array([[ix[v] for v in tri] for tri in g.tris])
            self._where = dict(flip=flip, K=np.array(K), S=np.array(S), z=np.array([g.z[v] for v in V], float),
                               f=np.array([half(v) * flip for v in V]), split=self._split(), tris=tris,
                               limb=np.array([g.limb_of(q)[0] for q in range(len(g.tris))]),
                               tips={leaf: ix[tuple(int(c) for c in g.points[i])] for i, leaf in enumerate(t.leaves)})
        W = self._where
        X, flat = np.zeros((len(W["K"]), 3)), np.zeros((len(W["K"]), 2))
        where = []                                      # per limb: what the second pass needs
        core = {k for k, e in enumerate(t.limbs) if e.u in self.on and e.v in self.on}
        for k in range(len(t.limbs)):
            m = W["K"] == k
            if not m.any():
                continue
            arc, P, N, Z = frame[k]
            s = W["S"][m]
            x = s * stretch[k]
            at_ = lambda Q: np.c_[np.interp(x, arc, Q[:, 0]), np.interp(x, arc, Q[:, 1])]
            w = slip[k][s]
            h = np.minimum(W["z"][m] * ratio[k][s], w)
            where.append((k, m, x, w, 1 - h / np.maximum(w, 1e-6), h - w / 2, at_(P), at_(N), np.interp(x, arc, Z)))
            flat[m] = where[-1][6] + where[-1][7] * where[-1][5][:, None]
        # a limb can be turned over in the drawn pose: which way is then "up" in the stack of its layers
        a, b, c = (flat[W["tris"][:, q]] for q in range(3))
        ccw = np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        over = {k: 1.0 if float((ccw * g.turn)[W["limb"] == k].sum()) >= 0 else -1.0 for k in range(len(t.limbs))}
        for k, m, x, w, open_, across, P, N, Z in where:    # the pleats meet along the back and part at the belly
            if deep[k]:
                out_ = deep[k] * (.16 * wide + .06 * x + .05 * open_)
            else:
                # a body opens to a depth that follows the thickness it was drawn with; thin parts stay closed,
                # as they are on a real model, so that the inside of their paper never shows
                depth = (.3 if self.side_view else .4 * stand) if k in core else 0.0
                out_ = over[k] * W["f"][m] * W["split"][k] * open_ * depth * w
            # the body turns its back up, like a roof; one that can't be opened stays flat and keeps its width
            roll = stand * ((math.pi / 2 if W["split"][k] else 0.0) if k in core else math.radians(28))
            X[m, :2] = P + N * (across * math.cos(roll) - out_ * math.sin(roll))[:, None]
            X[m, 2] = across * math.sin(roll) + out_ * math.cos(roll) + Z
        return X[W["tris"]], W["limb"], np.asarray(g.sheet_of), {n: X[q] for n, q in W["tips"].items()}
