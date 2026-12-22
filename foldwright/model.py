"""The finished figure in 3-D, and the bends that lead from the straight base to it."""
from __future__ import annotations

import math

import numpy as np

from .shapes import simplify


class Model:
    """Works in grid cells.  Limbs are as thick as drawn, where the folded paper is wide enough.

    moves: bends in folding order, each {limbs, kind, angle, cells, node}.  facets(done) builds
    the figure with only the first `done` moves made; the rest of the limbs stay straight.
    """

    def __init__(self, g, thick=None):
        self.g, t = g, g.tree
        self.have = [g.widths(k).astype(float) for k in range(len(t.limbs))]
        self.want = thick or [np.ones_like(h) for h in self.have]
        self.tree = t
        sym = t.symmetry
        self.spine = spine = sym.spine if sym else []
        self.on = on = set(spine)
        self.twin = sym.twin if sym else {}
        self.cells = [2 * int(q) for q in g.lengths]
        ks = [t.limb_between(a, b) for a, b in zip(spine, spine[1:])]
        self.core = {k for k in ks if len(t.adj[t.limbs[k].u]) > 1 and len(t.adj[t.limbs[k].v]) > 1}
        # start from the thickest part of the body
        self.root = max((n for n in t.adj if len(t.adj[n]) > 2),
                        key=lambda n: (n in on, max([self.cells[k] for v, k in t.adj[n] if k in self.core] or [0]), len(t.adj[n])))
        self._segments()
        self._side()
        self._moves()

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
                P = simplify(P, t.total * .01)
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

    def paths(self, done):
        """Polylines per limb with the first `done` moves made: {limb: (points, tip end?)}."""
        made = {q for m in self.moves[:done] for q in m["keys"]}
        pend = {q for m in self.moves[done:] for q in m["keys"]}
        at, ang, out = {self.root: np.zeros(2)}, {self.root: self.base}, {}
        for n, v, k, par in self.walk:
            a, p, P = ang[n], at[n], [at[n]]
            for q, (_, c) in enumerate(self.seg[k]):
                a = a + (self.rest[k, q] if (k, q) in pend else self.rel[k, q])
                p = p + c * np.array([math.cos(a), math.sin(a)])
                P.append(p)
            at[v], ang[v] = p, a
            out[k] = np.array(P)
        return out, at

    def width(self, k, slim=True):
        """Thickness at every grid line of limb k, from its u end to its v end."""
        w = np.minimum(self.have[k], np.maximum(self.want[k], .5)) if slim else self.have[k]
        if len(w) > 2:                                  # paper bends smoothly between grid lines
            w = np.r_[w[0], (w[:-2] + 2 * w[1:-1] + w[2:]) / 4, w[-1]]
        return np.maximum(w, .06)

    def facets(self, done=None, slim=True):
        """([(corners 4x3, limb, outward normal)], {tip: position})."""
        done = len(self.moves) if done is None else done
        t = self.tree
        paths, at = self.paths(done)
        out = []
        sign, depth = {self.root: 0}, {self.root: 0.0}
        first = {}
        for n, a, b in (t.symmetry.pairs if t.symmetry else []):
            first[n, a], first[n, b] = 1, -1
        low = {n: p[1] for n, p in at.items()}
        for n, a, b in (t.symmetry.pairs if t.symmetry else []):
            if low.get(a, 0) > low.get(b, 0):           # the twin drawn lower is the nearer one
                first[n, a], first[n, b] = -1, 1
        wide = {}
        for k, e in enumerate(t.limbs):
            w = self.width(k, slim)
            if e.u in self.on and e.v in self.on:
                wide[e.u], wide[e.v] = max(wide.get(e.u, 0), w[0]), max(wide.get(e.v, 0), w[-1])
        for n, v, k, par in self.walk:
            s = sign[n] or (first.get((n, v), 0) if self.side_view else 0)
            sign[v] = s
            z0 = depth[n] if sign[n] or not s else s * (.12 + .2 * wide.get(n, 1))
            depth[v] = z0 + s * .1 * self.cells[k]
            if n in self.on and v in self.on:
                continue
            w = self.width(k, slim)
            w = w if t.limbs[k].u == n else w[::-1]
            if len(t.adj[v]) == 1:
                w = np.r_[w[:-1], .05]
            self._strip(out, [k], [paths[k]], z0, depth[v], np.linspace(0, 1, len(w)), w)
        if len(self.spine) > 1:
            ks = [t.limb_between(a, b) for a, b in zip(self.spine, self.spine[1:])]
            chain = [paths[k] if np.allclose(paths[k][0], at[a]) else paths[k][::-1] for k, a in zip(ks, self.spine)]
            w = []
            for k, a, b in zip(ks, self.spine, self.spine[1:]):
                q = self.width(k, slim)
                q = (q if t.limbs[k].u == a else q[::-1]).copy()
                q[0], q[-1] = [.05 if len(t.adj[n]) == 1 else wide[n] for n in (a, b)]
                w += list(q[1:] if w else q)
            self._strip(out, ks, chain, 0.0, 0.0, np.linspace(0, 1, len(w)), w)
        return out, {n: np.array([*at[n], depth[n]]) for n in t.leaves}

    def _strip(self, out, ks, paths, z0, z1, stops, widths):
        P = np.vstack([paths[0]] + [q[1:] for q in paths[1:]])
        ends = np.cumsum([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in paths])
        d = np.diff(P, axis=0)
        L = np.linalg.norm(d, axis=1)
        u = d / L[:, None]
        n = np.c_[-u[:, 1], u[:, 0]]
        lead = n[int(np.argmax(L))]
        if (lead[1] if abs(lead[1]) > .3 else -lead[0]) < 0:
            n = -n
        joint = [n[0]]
        for a, b in zip(n, n[1:]):
            c = a + b
            q = np.linalg.norm(c)
            joint.append(c / q / max(q / 2, .62) if q > .2 else a)
        joint = np.array(joint + [n[-1]])
        s = np.r_[0, np.cumsum(L)] / L.sum()
        tt = np.unique(np.round(np.r_[s, stops, np.linspace(0, 1, 7 if len(ks) == 1 else 29)], 9))
        rows = []
        for t in tt:
            c = np.array([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])
            v = np.array([np.interp(t, s, joint[:, 0]), np.interp(t, s, joint[:, 1])])
            w = float(np.interp(t, stops, widths))
            z = z0 + (z1 - z0) * t
            if self.side_view:
                rows.append(np.array([[*(c + v * w / 2), z], [*(c - v * w / 2), z + .2 * w], [*(c - v * w / 2), z - .2 * w]]))
            else:
                rows.append(np.array([[*c, z + .3 * w], [*(c + v * w / 2), z], [*(c - v * w / 2), z]]))
        for p, q, t in zip(rows, rows[1:], (tt[1:] + tt[:-1]) / 2):
            k = ks[min(int(np.searchsorted(ends, t * ends[-1])), len(ks) - 1)]
            inside = (p[1] + p[2] + q[1] + q[2]) / 4
            for j in (1, 2):
                f = np.array([p[0], q[0], q[j], p[j]])
                m = np.cross(f[2] - f[0], f[3] - f[1])
                size = np.linalg.norm(m)
                if size > 1e-12:
                    m = m / size
                    out.append((f, k, -m if m @ (f.mean(0) - inside) < 0 else m))
