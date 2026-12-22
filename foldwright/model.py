"""The finished figure in 3-D: each limb a narrow folded strip, posed like the drawing."""
from __future__ import annotations

import math

import numpy as np


class Model:
    """Facets of the posed figure.

    facets: list of (4x3 corners, limb index, outward normal); lines: (limb, 2x3 points).
    Lengths come from the crease pattern.  Widths are what a folder would narrow the flaps to.
    """

    def __init__(self, cp):
        self.cp, t = cp, cp.tree
        self.tree = t
        m = cp.scale
        sym = t.symmetry
        spine = sym.spine if sym else []
        on = set(spine)
        root = max((n for n in t.adj if len(t.adj[n]) > 2), key=lambda n: (n in on, len(t.adj[n])))
        self.widths, self.lines, self.facets = [0.0] * len(t.limbs), [], []
        # 1. chain the drawn polylines at their true lengths
        self.paths, start = {}, {root: np.zeros(2)}
        walk, stack = [], [(root, None)]
        while stack:
            n, par = stack.pop()
            for v, k in t.adj[n]:
                if v == par:
                    continue
                e = t.limbs[k]
                P = e.points if e.u == n else e.points[::-1]
                drawn = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
                P = (P - P[0]) * (e.length * m / drawn) + start[n]
                self.paths[k] = P
                start[v] = P[-1]
                walk.append((n, v, k))
                stack.append((v, n))
        # 2. widths
        high = [max(z for _, z in cp.limb_width(k)) for k in range(len(t.limbs))]
        body = sum(t.limbs[t.limb_between(a, b)].length for a, b in zip(spine, spine[1:])) * m
        node_w = {}
        for i, n in enumerate(spine):
            if len(t.adj[n]) == 1:
                continue
            near = [t.limbs[t.limb_between(n, q)].length * m for q in spine[max(0, i - 1):i + 2] if q != n]
            w = min([0.13 * body] + [0.45 * q for q in near]) if near else 0.12 * t.total * m / 2
            w = max(w, 0.06 * float(t.D.max()) * m)     # a short middle must still carry its limbs
            node_w[n] = w * (0.5 if i in (0, len(spine) - 1) and near else 1)

        def reach(n, par):
            return max((t.limbs[k].length * m + reach(v, n) for v, k in t.adj[n] if v != par), default=0.0)

        begin, finish = {}, {}
        for n, v, k in walk:
            L = t.limbs[k].length * m
            full = L + reach(v, n)
            begin[k] = node_w[n] if n in on and v in on else min(0.22 * full if full > 1.3 * L else 0.26 * L, high[k])
            if n in node_w and not (v in on):
                begin[k] = min(begin[k], node_w[n] * 1.1)
        for n, v, k in walk:
            if len(t.adj[v]) == 1:
                finish[k] = 0.0
            elif v in node_w:
                finish[k] = node_w[v]
            else:
                finish[k] = min(begin[k], 1.15 * max(begin[q] for w, q in t.adj[v] if w != n))
            self.widths[k] = max(begin[k], finish[k])
        self.high = high
        # 3. which way the drawing looks at the figure
        votes = 0
        for n, a, b in (sym.pairs if sym else []):
            i = spine.index(n)
            c = spine[i + 1] if i + 1 < len(spine) else spine[i - 1] if i else None
            if c is None:
                continue
            ax = t.pos[c] - t.pos[n]
            s = [ax[0] * d[1] - ax[1] * d[0] for d in (t.pos[a] - t.pos[n], t.pos[b] - t.pos[n])]
            votes += 1 if s[0] * s[1] > 0 else -1
        self.side_view = votes > 0
        # 4. depth of every node: twins sit on either side of the body
        depth, sign = {root: 0.0}, {root: 0}
        first = {}
        for n, a, b in (sym.pairs if sym else []):
            first[n, a], first[n, b] = 1, -1
        for n, v, k in walk:
            s = sign[n] or (first.get((n, v), 0) if self.side_view else 0)
            sign[v] = s
            base = depth[n]
            if s and not sign[n]:
                base = s * node_w.get(n, 0) * 0.2
            depth[v] = base + s * 0.1 * t.limbs[k].length * m
            if not (v in on and n in on):
                w = begin[k]
                stops = ([0, .2, 1], [w, w * .98, w * .02]) if finish[k] == 0 else ([0, 1], [w, finish[k]])
                self._strip([k], [self.paths[k]], base, depth[v], *stops)
        if len(spine) > 1:                              # the body is one unbroken strip, tip to tip
            ks = [t.limb_between(a, b) for a, b in zip(spine, spine[1:])]
            chain = [self.paths[k] if np.allclose(self.paths[k][0], start[a]) else self.paths[k][::-1]
                     for k, a in zip(ks, spine)]
            at = np.r_[0, np.cumsum([t.limbs[k].length for k in ks])]
            self._strip(ks, chain, 0.0, 0.0, at / at[-1], [node_w.get(n, 0.0) + body * .002 for n in spine])
        allp = np.vstack([f[0] for f in self.facets])
        self.centre = (allp.max(0) + allp.min(0)) / 2
        self.size = allp.max(0) - allp.min(0)
        self.tips = {n: np.array([*start[n], depth[n]]) for n in t.leaves}

    def _strip(self, ks, paths, z0, z1, stops, widths):
        P = np.vstack([paths[0]] + [q[1:] for q in paths[1:]])
        ends = np.cumsum([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in paths])
        d = np.diff(P, axis=0)
        L = np.linalg.norm(d, axis=1)
        keep = np.r_[True, L > 1e-9]
        P, d, L = P[keep], d[keep[1:]], L[keep[1:]]
        u = d / L[:, None]
        n = np.c_[-u[:, 1], u[:, 0]]
        lead = n[int(np.argmax(L))]
        if (lead[1] if abs(lead[1]) > 0.3 else -lead[0]) < 0:
            n = -n
        joint = [n[0]]
        for a, b in zip(n, n[1:]):
            c = a + b
            q = np.linalg.norm(c)
            joint.append(c / q / max(q / 2, 0.62) if q > 0.2 else a)
        joint.append(n[-1])
        joint = np.array(joint)
        s = np.r_[0, np.cumsum(L)] / L.sum()
        tt = np.unique(np.round(np.r_[s, stops, np.linspace(0, 1, 7 if len(ks) == 1 else 25)], 9))
        rows = []
        for t in tt:
            c = np.array([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])
            v = np.array([np.interp(t, s, joint[:, 0]), np.interp(t, s, joint[:, 1])])
            w = float(np.interp(t, stops, widths))
            z = z0 + (z1 - z0) * t
            if self.side_view:
                ridge, a, b = [*(c + v * w / 2), z], [*(c - v * w / 2), z + .2 * w], [*(c - v * w / 2), z - .2 * w]
            else:
                ridge, a, b = [*c, z + .3 * w], [*(c + v * w / 2), z], [*(c - v * w / 2), z]
            rows.append(np.array([ridge, a, b]))
        for p, q, t in zip(rows, rows[1:], (tt[1:] + tt[:-1]) / 2):
            k = ks[min(int(np.searchsorted(ends, t * ends[-1])), len(ks) - 1)]
            inside = (p[1] + p[2] + q[1] + q[2]) / 4
            for j in (1, 2):
                f = np.array([p[0], q[0], q[j], p[j]])
                nrm = np.cross(f[2] - f[0], f[3] - f[1])
                size = np.linalg.norm(nrm)
                if size < 1e-14:
                    continue
                nrm = nrm / size
                if nrm @ (f.mean(0) - inside) < 0:
                    nrm = -nrm
                self.facets.append((f, k, nrm))
