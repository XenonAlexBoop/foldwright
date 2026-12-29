"""Grid folding (uniaxial box pleating): every crease lies on a folded grid or through its corners.

The sheet is M x M units and every limb is a whole number of units long.  Tips sit on grid
points.  Measure distance as max(|dx|, |dy|).  If two tips are always at least as far apart
on the sheet as along the figure, this map folds the paper onto the figure:

    depth(p) = max over tips i of ( reach_i - distance(p, tip_i) )

p goes to the point `depth` units from the figure's centre towards the winning tip.  Its
height rises and falls across the direction of travel, up to the thickness of the drawn body.  Because all numbers
are whole, every crease is a grid line, a half line, or a 45 degree line through grid points.
Paper with negative depth belongs to no limb and is pleated away along the longest one.

The sheet may also be turned 45 degrees to the grid, so that the grid runs corner to corner.  All of
the above stays as it is: the paper is then the diamond |x - M| + |y - M| <= M of the lattice.  Its side
is M * sqrt(2) squares, its corners are the middles of the lattice's sides, and M is even, so that
its edges run along triangle sides.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .engine import FigureError


# ------------------------------------------------------------------ placing the tips

class _Layout:
    """Tip positions written as fixed + free variables, so mirror twins stay twins."""

    def __init__(self, n, partner, axis, turned=False):
        self.n, self.axis, self.turned = n, axis, turned
        self.expr = [None] * n          # (coef rows for x, y) over [vars..., N]
        cols = 0
        self.free = []
        for i in range(n):
            j = partner[i] if partner else i
            if self.expr[i] is not None:
                continue
            if partner is None or j != i:
                self.expr[i] = [{cols: 1.0}, {cols + 1: 1.0}]
                if partner:
                    self.expr[j] = ([{cols: -1.0, "N": 1.0}, {cols + 1: 1.0}] if axis == "book"
                                    else [{cols + 1: 1.0}, {cols: 1.0}])
                cols += 2
            else:
                self.expr[i] = [{"N": .5}, {cols: 1.0}] if axis == "book" else [{cols: 1.0}, {cols: 1.0}]
                cols += 1
        self.vars = cols
        self.C = np.zeros((n, 2, cols + 1))
        for i in range(n):
            for a in (0, 1):
                for k, v in self.expr[i][a].items():
                    self.C[i, a, cols if k == "N" else k] = v

    def points(self, q, N):
        return self.C @ np.r_[q, N]

    def walls(self, N):
        """A turned sheet as rows A q <= b on the free numbers, in a lattice N units a side."""
        if not self.turned:
            return np.zeros((0, self.vars)), np.zeros(0)
        A, b = [], []
        for sx in (-1, 1):
            for sy in (-1, 1):
                row = sx * self.C[:, 0] + sy * self.C[:, 1]
                A.append(row[:, :-1])
                b.append((.5 + .5 * sx + .5 * sy) * N - row[:, -1] * N)
        return np.vstack(A), np.concatenate(b)


def _choices(P, pi, pj):
    d = P[pi] - P[pj]
    ax = (np.abs(d[:, 1]) > np.abs(d[:, 0])).astype(int)
    sg = np.where(d[np.arange(len(pi)), ax] >= 0, 1.0, -1.0)
    return ax, sg


def _biggest(lay, D, starts, rng, tries):
    """Largest scale m (sheet = 1) by repeated linear programs."""
    n = lay.n
    pi, pj = np.triu_indices(n, 1)
    results = []
    pool = [np.asarray(s, float) for s in starts]
    W, w = lay.walls(1.0)
    W = np.c_[W, np.zeros(len(w))]                      # the walls don't move with the scale
    for k in range(tries):
        if k < len(pool):
            P = pool[k]
        elif results and k % 3:
            P = results[rng.integers(min(4, len(results)))][1] + rng.normal(0, rng.choice([.05, .15]), (n, 2))
        else:
            P = rng.random((n, 2))
        best = -1
        for _ in range(12):
            ax, sg = _choices(P, pi, pj)
            row = sg[:, None] * (lay.C[pi, ax] - lay.C[pj, ax])
            A = np.c_[-row[:, :-1], D[pi, pj]]          # m*D - sep <= 0
            b = row[:, -1]
            c = np.zeros(lay.vars + 1)
            c[-1] = -1
            r = linprog(c, A_ub=np.vstack([A, W]), b_ub=np.r_[b, w], bounds=[(0, 1)] * lay.vars + [(0, None)], method="highs")
            if r.status or r.x[-1] <= best + 1e-9:
                break
            best = r.x[-1]
            P = lay.points(r.x[:-1], 1.0)
        if best > 0:
            results.append((best, P))
            results.sort(key=lambda t: -t[0])
            del results[12:]
    return results


def _classes(tree, cells, axis, partner, M):
    """Which tips go on even and which on odd grid lines: up to two choices.

    Distances on the sheet and along the figure must agree in parity.  Twins share a class.  On an
    upright axis a tip has to be on the middle line, so its class is the parity of that line.
    """
    far = np.array([sum(int(cells[tree.limb_between(a, b)]) for (a, _), (b, _) in zip(tree.paths[0, j], tree.paths[0, j][1:])) if j else 0
                    for j in range(len(tree.leaves))]) % 2
    out = []
    for c in (0, 1):
        q = (far + c) % 2
        if partner and any(q[i] != q[j] for i, j in enumerate(partner)):
            return []
        if axis == "book" and any(q[i] != M % 2 for i, j in enumerate(partner) if i == j):
            continue
        out.append(q)
    return out


def _snap(lay, L, G, P, odd):
    """Whole-number positions near layout P for whole-number tip distances L, or None."""
    n = lay.n
    pi, pj = np.triu_indices(n, 1)
    P = P * G
    low = np.zeros(lay.vars)                            # the parity of every free number
    for i in range(n):
        for a in (0, 1):
            for k, v in lay.expr[i][a].items():
                if k != "N":
                    low[k] = odd[i]
    W, w = lay.walls(G)
    for _ in range(4):
        ax, sg = _choices(P, pi, pj)
        row = sg[:, None] * (lay.C[pi, ax] - lay.C[pj, ax])
        lo = L[pi, pj] - row[:, -1] * G
        # first the smallest total shortfall, so a near miss can improve its choices
        A = np.c_[row[:, :-1], np.eye(len(pi))]
        r = linprog(np.r_[np.zeros(lay.vars), np.ones(len(pi))], A_ub=np.vstack([-A, np.c_[W, np.zeros((len(w), len(pi)))]]), b_ub=np.r_[-lo, w],
                    bounds=[(q, G - q) for q in low] + [(0, None)] * len(pi), method="highs")
        if r.status:
            return None
        Q = lay.points(r.x[:lay.vars], G)
        if r.fun < 1e-7:
            inside = [LinearConstraint(2 * W, -np.inf, w - W @ low)] if len(w) else []
            res = milp(np.zeros(lay.vars), constraints=[LinearConstraint(2 * row[:, :-1], lo - row[:, :-1] @ low, np.inf), *inside],
                       integrality=np.ones(lay.vars), bounds=Bounds(0, (G - 2 * low) / 2), options={"time_limit": 1.0})
            if res.x is not None:
                Q = np.rint(lay.points(2 * np.rint(res.x) + low, G)).astype(int)
                sep = np.abs(Q[pi] - Q[pj]).max(1)
                if (not lay.turned or (np.abs(Q - G // 2).sum(1) <= G // 2).all()) and (sep >= L[pi, pj]).all() and Q.min() >= 0 and Q.max() <= G and (Q % 2 == np.asarray(odd)[:, None]).all():
                    return Q
            return None
        if np.abs(Q - P).max() < 1e-9:
            return None
        P = Q
    return None


def _tip_distances(tree, lengths):
    n = len(tree.leaves)
    L = np.zeros((n, n), int)
    for (i, j), path in tree.paths.items():
        L[i, j] = sum(lengths[tree.limb_between(a, b)] for (a, _), (b, _) in zip(path, path[1:]))
    return L


def layouts(tree, M, partner=None, axis=None, want=10, seeds=None, goal=None, turned=False):
    """Good layouts on a sheet of 2M x 2M cells: up to `want` of [(tip positions, limb lengths, scale)], in cells.

    goal: the length each limb should have, if not as drawn.  scale: cells per drawn unit, halved.
    The first thing that matters is that limbs keep their proportions, the second that the figure is big.
    """
    out = []
    for seed in seeds or range(1, 3 if M < 8 else 6):
        for found in _try_layout(tree, M, partner, axis, seed, goal, turned=turned):
            if not any(np.array_equal(found[0], f[0]) and np.array_equal(found[1], f[1]) for f in out):
                out.append(found)
    return sorted(out, key=lambda q: _unlike(q[1], goal if goal is not None else [e.length for e in tree.limbs], tree, M))[:want]


def level_goal(tree):
    """Drawn limb lengths, with legs that are nearly alike made alike: designers give an animal four equal legs."""
    goal = np.array([e.length for e in tree.limbs], float)
    roles, sym = getattr(tree, "roles", None) or {}, tree.symmetry
    if not sym:
        return goal
    for role in ("leg",):
        ks = [k for n, a, b in sym.pairs for k in (tree.limb_between(n, a), tree.limb_between(n, b)) if roles.get(k) == role]
        if len(ks) > 2:
            for k in list(ks):
                near = [j for j in ks if abs(math.log(tree.limbs[j].length / tree.limbs[k].length)) < .22]
                goal[k] = np.mean([tree.limbs[j].length for j in near])
    return goal


def _pieces(tree):
    """How many straight pieces each limb was drawn with.  Every piece needs a square of its own to bend."""
    if getattr(tree, "pieces", None) is None or len(tree.pieces) != len(tree.limbs):
        from .shapes import simplify
        tree.pieces = []
        for e in tree.limbs:
            d = np.diff(simplify(e.points, .06 * e.length), axis=0)
            a = np.arctan2(d[:, 1], d[:, 0])
            tree.pieces.append(1 + int((np.abs((np.diff(a) + math.pi) % (2 * math.pi) - math.pi) > math.radians(25)).sum()))
        tree.pieces = np.array(tree.pieces)
    return tree.pieces


def _unlike(cells, goal, tree, M):
    """How far a set of limb lengths is from a big figure with the right proportions; 0 is ideal."""
    goal, cells = np.asarray(goal, float), np.asarray(cells, float)
    s = cells @ goal / (goal @ goal)                    # the best common scale
    off = np.abs(cells - goal * s).sum() / cells.sum()
    worst = np.abs(np.log(cells / np.maximum(goal * s, .7))).max()
    stiff = np.maximum(0, _pieces(tree) - cells).sum()  # knees that would be lost
    return 4 * off + .06 * stiff + .25 * worst - 1.1 * s * tree.D.max() / (2 * M)


def _rounded(size, s, twin, tree, axis, partner, M):
    """Whole numbers of cells for limbs of relative size `size` at scale s."""
    tip = np.array([1 in (len(tree.adj[e.u]), len(tree.adj[e.v])) for e in tree.limbs])
    cells = np.maximum(np.where(tip, 2, 1), np.rint(size * s)).astype(int)
    if twin:
        cells = np.array([max(cells[k], cells[twin[k]]) for k in range(len(cells))])
    return cells


def _try_layout(tree, M, partner, axis, seed, goal, tests=14, want=3, turned=False):
    rng = np.random.default_rng(seed)
    n, G = len(tree.leaves), 2 * M
    goal = np.array([e.length for e in tree.limbs] if goal is None else goal, float)
    D0 = np.zeros((n, n))
    for (i, j), path in tree.paths.items():
        D0[i, j] = sum(goal[tree.limb_between(a, b)] for (a, _), (b, _) in zip(path, path[1:]))
    full = D0.max()
    lay = _Layout(n, partner, axis, turned)
    ring = np.array([[.5 + .5 * math.cos(a), .5 + .5 * math.sin(a)] for a in np.arange(n) * 2 * math.pi / n])
    found = _biggest(lay, D0 / full, [ring], rng, 40)
    if not found:
        return []
    size = goal / full
    twin = _twin_limbs(tree, partner) if partner else None
    top = found[0][0] * G                               # cells along the longest way through the figure
    starts = [P for _, P in found[:5]]
    pool = {}
    for s in np.linspace(.12, 1.15, 104) * top:
        cells = _rounded(size, s, twin, tree, axis, partner, M)
        even = 2 * np.maximum(1, np.rint(cells / 2 + 1e-6)).astype(int)
        # on a fine grid steps of two squares are exact enough, and fold with far fewer creases
        for c in (even if M >= 16 else cells, 2 * np.maximum(1, np.rint(size * s / 2)).astype(int) if not twin else even):
            for v in [c] + ([_level(c, tree, partner, k) for k in (-1, 1)] if axis == "book" else []):
                if v is not None and v.min() >= 1 and tuple(v) not in pool:
                    pool[tuple(v)] = _unlike(v, goal, tree, M)
    out, spent, floor = [], 0, None
    for key in sorted(pool, key=pool.get):
        cells = np.array(key)
        L = _tip_distances(tree, cells)
        if L.max() > 1.12 * top + 1 or floor is not None and (cells >= floor).all():
            continue
        odds = _classes(tree, cells, axis, partner, M)
        if not odds:
            continue
        spent += 1
        Q = None
        for m, P in _biggest(lay, L / L.max(), starts, rng, 8)[:4]:
            if m * G > .93 * L.max():
                Q = next((q for q in (_snap(lay, L, G, P, odd) for odd in odds) if q is not None), None)
                if Q is not None:
                    break
        if Q is not None:
            out.append((Q, cells, float(cells @ goal / (goal @ goal)) / 2))
            starts = [Q / G] + starts[:5]
            if len(out) == want:
                break
        elif floor is None or cells.sum() < floor.sum():
            floor = cells                               # anything longer won't fit either
        if spent >= tests and out or spent >= 4 * tests:
            break
    return out


def _level(cells, tree, partner, step):
    """Lengths whose tips on the axis all have one parity: an odd one out grows or shrinks by a cell."""
    on = [i for i, j in enumerate(partner) if i == j]
    if len(on) < 2:
        return None
    cells = cells.copy()
    L = _tip_distances(tree, cells)
    odd = [i for i in on if L[on[0], i] % 2]
    if not odd:
        return None
    few = odd if len(odd) * 2 <= len(on) else [i for i in on if i not in odd]
    for i in few:
        n = tree.leaves[i]
        cells[tree.adj[n][0][1]] += step
    return cells


def _twin_limbs(tree, partner):
    twin = {}
    for i in range(len(tree.leaves)):
        for j in range(len(tree.leaves)):
            if i != j:
                A, B = tree.paths[i, j], tree.paths[partner[i], partner[j]]
                for (a, _), (b, _), (c, _), (d, _) in zip(A, A[1:], B, B[1:]):
                    twin[tree.limb_between(a, b)] = tree.limb_between(c, d)
    return twin


# ------------------------------------------------------------------ crease pattern

class GridPattern:
    """Folded state on the half-unit lattice.

    points and cells (the length of every limb) are counted in cells; the sheet is G = 2M cells a side.
    A limb may be an odd number of cells long.  Then the tips beyond it sit on odd grid lines, both
    ways, so that all distances still agree.  Each cell is two triangles, split along the corners whose
    coordinates have equal parity; ridges can only run there.
    """

    turned = False                  # is the grid turned 45 degrees to the sheet?

    def __init__(self, tree, points, cells, M, axis=None, partner=None, height=1, turned=False):
        if turned and M % 2:
            raise FigureError("A turned grid needs an even number of squares.")
        self.turned = turned
        self.tree, self.points, self.cells = tree, np.asarray(points), np.asarray(cells)
        self.M, self.G, self.axis, self.partner = M, 2 * M, axis, partner
        self.height = height            # tallest pleat, in squares
        self._fold()
        self._crease()

    # -- the sheet, seen from the lattice
    @property
    def side(self):
        """The side of the sheet, in squares of the grid."""
        return self.M * math.sqrt(2) if self.turned else self.G

    @property
    def corners(self):
        """The sheet's corners on the lattice: bottom left, bottom right, top right, top left."""
        G, M = self.G, self.M
        return [(0, M), (M, 0), (G, M), (M, G)] if self.turned else [(0, 0), (G, 0), (G, G), (0, G)]

    def at(self, v):
        """Where lattice point v is on the sheet held upright, in the same units: 0 to G both ways."""
        if not self.turned:
            return (v[0], v[1])
        return (v[0] - v[1] + self.M, v[0] + v[1] - self.M)

    def across(self, q, along):
        """The grid line x = q (along 0) or y = q (along 1), from edge to edge of the sheet."""
        a, b = (0, self.G) if not self.turned else (self.M - min(q, self.G - q), self.M + min(q, self.G - q))
        return ((q, a), (q, b)) if along == 0 else ((a, q), (b, q))

    def _fold(self):
        t, G = self.tree, self.G
        n = len(t.leaves)
        # centre of the figure: junction with the smallest reach
        def reach(node):
            far, stack = {}, [(node, None, 0, [node])]
            while stack:
                x, par, d, path = stack.pop()
                far[x] = (d, path)
                for v, k in t.adj[x]:
                    if v != par:
                        stack.append((v, x, d + int(self.cells[k]), path + [v]))
            return far
        far = {x: reach(x) for x in t.adj if len(t.adj[x]) > 2}
        self.root = min(far, key=lambda x: max(far[x][l][0] for l in t.leaves))
        R = [far[self.root][l] for l in t.leaves]
        X, Y = np.meshgrid(np.arange(G + 1), np.arange(G + 1), indexing="ij")
        depth = np.array([R[i][0] - np.maximum(abs(X - self.points[i][0]), abs(Y - self.points[i][1])) for i in range(n)])
        self.owner = depth.argmax(0)
        self.depth = depth.max(0)
        # longest way out of the centre takes the spare paper
        i = max(range(n), key=lambda i: R[i][0])
        cap = R[i][0]
        spare = self.depth < 0
        d = (-self.depth) % (2 * cap)
        self.owner = np.where(spare, i, self.owner)
        self.pos = np.where(spare, np.where(d > cap, 2 * cap - d, d), self.depth)
        self.spare = spare
        # place on limbs: every vertex gets (limb, units from the limb's inner end)
        self.route = []
        for d_, path in R:
            steps, at = [], 0
            for a, b in zip(path, path[1:]):
                k = t.limb_between(a, b)
                steps.append((k, a, b, at, at + int(self.cells[k])))
                at = steps[-1][4]
            self.route.append(steps)
        self._embed()

    def _embed(self):
        """Figure laid out flat with straight limbs of the folded length."""
        t = self.tree
        xy = {self.root: np.zeros(2)}
        stack = [(self.root, None)]
        dirs = {}
        for k, e in enumerate(t.limbs):
            v = np.subtract(t.embed[e.v], t.embed[e.u])
            dirs[e.u, e.v] = v / np.linalg.norm(v)
            dirs[e.v, e.u] = -dirs[e.u, e.v]
        while stack:
            x, par = stack.pop()
            for v, k in t.adj[x]:
                if v != par:
                    xy[v] = xy[x] + dirs[x, v] * self.cells[k]
                    stack.append((v, x))
        self.node_xy = xy

    def spot(self, i, j):
        """(limb, inner node, outer node, distance from inner node) of lattice vertex (i, j)."""
        o, p = self.owner[i, j], self.pos[i, j]
        for k, a, b, s, e in self.route[o]:
            if p <= e:
                return k, a, b, p - s
        return k, a, b, e - s

    def _crease(self):
        G = self.G
        even = lambda i, j: (i + j) % 2 == 0
        self.tris = []                  # lattice corners, counter-clockwise
        self.run = []                   # 0: depth changes with x, 1: with y
        cell = {}
        for i in range(G):
            for j in range(G):
                a, b, c, d = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
                pair = ((a, b, c), (a, c, d)) if even(i, j) else ((a, b, d), (b, c, d))
                for tri in pair:
                    if self.turned and abs(sum(v[0] for v in tri) / 3 - self.M) + abs(sum(v[1] for v in tri) / 3 - self.M) > self.M:
                        continue                # off the sheet
                    odd = next(v for v in tri if not even(*v))
                    ex = next(v for v in tri if v != odd and v[1] == odd[1])
                    ey = next(v for v in tri if v != odd and v[0] == odd[0])
                    dx = self.pos[ex] != self.pos[odd]
                    dy = self.pos[ey] != self.pos[odd]
                    if dx == dy:
                        raise FigureError("This layout can't be pleated flat.")
                    cell.setdefault((i, j), []).append(len(self.tris))
                    self.tris.append(tri)
                    self.run.append(0 if dx else 1)
        self.cell = cell
        self._heights()
        users = defaultdict(list)
        for k, tri in enumerate(self.tris):
            for a, b in zip(tri, tri[1:] + tri[:1]):
                users[min(a, b), max(a, b)].append(k)
        self.users = users
        self.edges = {}                 # (a, b) -> (mv, role)
        self.top = {}                   # pleat edges: is this the upper edge of the pleat?
        for (a, b), ks in users.items():
            if len(ks) == 1:
                self.edges[a, b] = ("B", "rim")
                continue
            f, g = ks
            if a[0] != b[0] and a[1] != b[1]:           # diagonal of a cell
                if self.run[f] != self.run[g]:
                    self.edges[a, b] = ("?", "ridge")
                else:
                    self.edges[a, b] = ("F", "none")
                continue
            along = 0 if a[1] == b[1] else 1            # direction of this grid edge
            pf = next(v for v in self.tris[f] if v not in (a, b))
            pg = next(v for v in self.tris[g] if v not in (a, b))
            if self.run[f] == along:                    # travel runs along it
                if self.z[pf] == self.z[pg]:            # the paper turns back: a pleat
                    self.edges[a, b] = ("?", "pleat")
                    self.top[a, b] = bool(self.z[a] > self.z[pf])
                else:
                    self.edges[a, b] = ("F", "none")
                continue
            if self.place(pf) == self.place(pg):
                self.edges[a, b] = ("?", "turn")        # travel doubles back
            else:
                self.edges[a, b] = ("F", "hinge" if self._is_node(a) else "none")

    def _heights(self):
        """Height of every lattice vertex.

        Vertices joined along the direction of travel share a height; neighbours across it differ
        by one.  Heights count up from the tips, so limbs taper to points, and turn back at
        `height`, so the body gets as deep as it was drawn and no deeper.
        """
        up = {}

        def find(a):
            while up.setdefault(a, a) != a:
                up[a] = up[up[a]]
                a = up[a]
            return a
        steps = []
        for tri, r in zip(self.tris, self.run):
            odd = next(v for v in tri if (v[0] + v[1]) % 2)
            ex = next(v for v in tri if v != odd and v[1] == odd[1])
            ey = next(v for v in tri if v != odd and v[0] == odd[0])
            same, across = (ex, ey) if r == 0 else (ey, ex)
            up[find(odd)] = find(same)
            steps.append((odd, across))
        near = defaultdict(set)
        for a, b in steps:
            a, b = find(a), find(b)
            if a == b:
                raise FigureError("This layout can't be pleated flat.")
            near[a].add(b)
            near[b].add(a)
        far = {}
        # paper counted from tips on odd lines is one step behind that from tips on even lines
        odd = self.points[:, 0] % 2 == 1
        late = odd if odd.sum() * 2 <= len(odd) else ~odd
        first = {find((int(p[0]), int(p[1]))) for p in self.points[~late]}
        ring, d = {find((int(p[0]), int(p[1]))) for p in self.points[late]}, -1
        while ring or d < 1:
            if d == 0:
                ring |= first - set(far)
            for a in ring:
                far[a] = d
            ring = {b for a in ring for b in near[a] if b not in far}
            d += 1
        H = self.height
        self.z = np.zeros((self.G + 1, self.G + 1), int)
        for i in range(self.G + 1):
            for j in range(self.G + 1):
                q = far.get(find((i, j)), 0) % (2 * H)     # off the sheet: flat
                self.z[i, j] = min(q, 2 * H - q)
        for a, b in steps:
            if abs(int(self.z[a]) - int(self.z[b])) != 1:
                raise FigureError("This layout can't be pleated flat.")

    def widths(self, k):
        """Greatest paper height along limb k, one number per grid line from its u end to its v end."""
        n = int(self.cells[k])
        out = np.zeros(n + 1, int)
        e = self.tree.limbs[k]
        for i in range(self.G + 1):
            for j in range(self.G + 1):
                q, p, _, s = self.spot(i, j)
                c = None
                if q == k:
                    c = s if p == e.u else n - s
                else:
                    at = self.place((i, j))
                    if at == (e.u,):
                        c = 0
                    elif at == (e.v,):
                        c = n
                if c is not None:
                    out[c] = max(out[c], self.z[i, j])
        return out

    def place(self, v):
        """The point of the figure where lattice vertex v lands, in a comparable form."""
        k, p, q, s = self.spot(*v)
        full = int(self.cells[k])
        if s in (0, full):
            return (q if s else p,)
        return (k, s if p < q else full - s)

    def _is_node(self, v):
        k, p, q, s = self.spot(*v)
        return s in (0, int(self.cells[k]))

    def mirror(self, v):
        """The lattice point on the other side of the axis of symmetry."""
        return (self.G - v[0], v[1]) if self.axis == "book" else (v[1], v[0])

    def settle(self):
        """Mountain or valley for every crease, taken from a stacking that really exists."""
        from .layers import Stack
        across = (lambda e: tuple(sorted((self.mirror(e[0]), self.mirror(e[1]))))) if self.axis else None
        stack = Stack(self)
        for e, mv in stack.solve(across).items():
            self.edges[e] = (mv, self.edges[e][1])
        for e, (mv, role) in self.edges.items():
            if mv == "?":
                self.edges[e] = ("F", "none")
        self.line, self.sheet_of, self.over = stack.X, stack.F, stack.over     # the flat stack itself
        self._layers(stack)
        return self

    def _layers(self, stack):
        """Where each triangle lies in the flat stack, so that pictures show what is really on top.

        level: -0.5 (bottom) to 0.5 (top).  turn: +1 if its front faces up in the stack, -1 if down.
        layer: the two multiplied, which is the height counted along the triangle's own front.
        """
        below = (stack.var != 0) & stack.over           # below[a, b]: b lies under a
        np.fill_diagonal(below, False)
        level = np.zeros(stack.count)
        left = np.ones(stack.count, bool)
        waiting = below.sum(1)
        while left.any():                               # lowest first; a woven ring is cut at its weakest
            ready = np.flatnonzero(left & (waiting == waiting[left].min()))
            for f in ready:
                under = below[f] & ~left
                level[f] = level[under].max() + 1 if under.any() else 0
            left[ready] = False
            waiting = waiting - below[:, ready].sum(1)
        self.level = (level / max(1.0, level.max()) - .5)[stack.F]
        self.turn = np.array([stack.side[f] for f in stack.F])
        self.layer = self.level * self.turn

    def limb_of(self, k):
        """(limb, spare paper?) of triangle k."""
        tri = self.tris[k]
        v = max(tri, key=lambda q: self.pos[q])
        return self.spot(*v)[0], bool(min(self.depth[q] for q in tri) < 0)

    def folds(self):
        """About how many separate folds the pattern has, before mountains and valleys are known."""
        runs = {}
        for (a, b), (mv, role) in self.edges.items():
            if mv == "?":
                d = (b[0] - a[0], b[1] - a[1])
                runs.setdefault((d, a[0] * d[1] - a[1] * d[0]), {})[a] = b
        return sum(sum(a not in ends for a in step) for step in runs.values() for ends in (set(step.values()),))

    def creases(self, blind=False):
        """Creases joined into straight runs: [(a, b, mv, role)].

        blind: ignore direction, so a diagonal that alternates stays one long fold.
        """
        out, runs = [], defaultdict(dict)
        for (a, b), (mv, role) in self.edges.items():
            if mv in ("M", "V") :
                d = (b[0] - a[0], b[1] - a[1])
                mv = "" if blind else mv
                runs[d, a[0] * d[1] - a[1] * d[0], mv, "ridge" if role == "ridge" else "line"][a] = b
        for (d, _, mv, role), step in runs.items():
            ends = set(step.values())
            for a in sorted(step):
                if a not in ends:
                    b = a
                    while b in step:
                        b = step[b]
                    out.append((a, b, mv, role))
        return out

    def frames(self, count=24, iters=140):
        """Approximate motion from the flat sheet to the folded base."""
        G = self.G
        V = [(i, j) for i in range(G + 1) for j in range(G + 1)]
        ix = {v: k for k, v in enumerate(V)}
        flat = np.array([[i, j, 0.0] for i, j in V])
        end = []
        for v in V:
            k, p, q, s = self.spot(*v)
            t = s / (int(self.cells[k]))
            end.append([*(self.node_xy[p] * (1 - t) + self.node_xy[q] * t), float(self.z[v])])
        end = np.array(end)
        flat -= flat.mean(0)
        end[:, :2] -= end[:, :2].mean(0)
        U, _, Vt = np.linalg.svd(end[:, :2].T @ flat[:, :2])
        end[:, :2] = end[:, :2] @ (U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt)
        E = np.array([[ix[a], ix[b]] for a, b in self.users])
        I, J = E.T
        L = np.linalg.norm(flat[I] - flat[J], axis=1)
        N = len(V)
        deg = np.maximum(1, np.bincount(np.r_[I, J], minlength=N))[:, None].astype(float)
        X, out = flat.copy(), [flat]
        for q in range(1, count + 1):
            t = q / count
            X = X + (flat * (1 - t) + end * t - X) * .6
            for _ in range(iters if q < count else 0):
                d = X[I] - X[J]
                l = np.linalg.norm(d, axis=1) + 1e-12
                c = d * ((L - l) / l * .5)[:, None]
                X = X + np.stack([np.bincount(I, c[:, a], N) - np.bincount(J, c[:, a], N) for a in range(3)], 1) / deg * 1.6
            out.append(end if q == count else X.copy())
        self.index = ix
        return out

    # -- checks
    def check(self):
        """(largest stretch, grid points that break Maekawa or Kawasaki)."""
        worst = 0.0
        for tri in self.tris:
            for a, b in zip(tri, tri[1:] + tri[:1]):
                flat = math.dist(a, b)
                s = abs(int(self.pos[a]) - int(self.pos[b]))
                worst = max(worst, abs(flat - math.hypot(s, self.z[a] - self.z[b])))
        at = defaultdict(list)
        for (a, b), (mv, role) in self.edges.items():
            if mv in "MV" and role != "rim":
                for v, w in ((a, b), (b, a)):
                    at[v].append((math.atan2(w[1] - v[1], w[0] - v[0]), mv))
        bad = 0
        rim = {v for e, (mv, role) in self.edges.items() if role == "rim" for v in e}
        for v, es in at.items():
            if v in rim:
                continue
            es.sort()
            m = sum(1 if q == "M" else -1 for _, q in es)
            gaps = [(es[(k + 1) % len(es)][0] - es[k][0]) % math.tau for k in range(len(es))]
            if len(es) % 2 or abs(m) != 2 or abs(sum(gaps[::2]) - math.pi) > 1e-9:
                bad += 1
        return worst, bad
