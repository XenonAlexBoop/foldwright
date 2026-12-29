"""From a drawing to fold plans: which limbs to keep, which grid, which layout."""
from __future__ import annotations

import time

import numpy as np

from . import draw, engine, grid, parts, roles, shapes, symmetry
from .tutorial import GridPlan, OutlinePlan

GRIDS = (8, 16, 32)
SMALLEST = 0.9                  # cm: smaller grid squares are hard to fold by hand
KEEP = {8: (.07, 8), 16: (.03, 12), 32: (.015, 24)}      # tips to keep: at least this share of the figure, at most this many


def fitting_grid(paper):
    """The finest grid whose squares are still comfortable on this paper."""
    return max([G for G in GRIDS if min(paper) / G >= SMALLEST], default=8)


def grow_tree(source, wires, lost=(), symmetric=True, line=None, full=None):
    """The tree of a drawing.  full: the tree before small tips were left out, whose axis it keeps."""
    nodes, _, names, pair, single, girth = source
    if full is not None and full.symmetry and not line:
        left = {n for e in wires for n in e}
        spine = [n for n in full.symmetry.spine if n in left]
        if len(spine) > 1:
            try:
                return grow_tree(source, wires, lost, symmetric, [tuple(full.pos[n]) for n in (spine[0], spine[-1])], full)
            except engine.FigureError:
                pass
    tag = getattr(girth, "tag", lambda t: t)
    build = lambda join: tag(engine.build_tree(nodes, wires, names, join=join))
    t, s = symmetry.balance(build, pair, single, line) if symmetric else (build(0.0), None)
    t.dropped, t.symmetry = list(lost), s
    if full is not None and getattr(full, "roles", None):       # names found on the whole figure, by limb and by tip
        names = {}
        for k, e in enumerate(full.limbs):
            if k in full.roles:
                names[frozenset((e.u, e.v))] = full.roles[k]
                names.update({n: full.roles[k] for n in (e.u, e.v) if len(full.adj[n]) == 1})
        t.inherit = (full.kind, names)
    t.girth = girth(t)
    return symmetry.arrange(t, s) if s else t


def ladder(full, edges):
    """Ways to leave out small tips, from none to nearly all: [(tips left, smallest share, wires, tips left out)].

    Tips of about equal length go together, so twins and the fingers of a hand are never split.
    A figure with more ends than a sheet can take starts at the first way that fits, and gets
    there gently: one hand's fingers (and its twin's) at a time.
    """
    size = lambda n: full.limbs[full.adj[n][0][1]].length
    heads = {k for k, r in getattr(full, "roles", {}).items() if r == "head"}      # a figure keeps its head
    out = _ladder(full, edges, size, [n for n in full.leaves if full.adj[n][0][1] not in heads])
    if not out:                                         # so many mouth parts that some have to go too
        out = _ladder(full, edges, size, list(full.leaves))
    if not out:
        raise engine.FigureError(f"That figure has {len(full.leaves)} ends and one sheet takes at most {engine.MAX_TIPS}. "
                                 "Leave out some of the small parts.")
    return out


def _family(full, size, rest):
    """The smallest tip with the others like it on the same joint, and on that joint's twin."""
    first = rest[0]
    joint = full.adj[first][0][0]
    s = getattr(full, "symmetry", None)
    joints = {joint, s.twin.get(joint, joint)} if s else {joint}
    return [n for n in rest if full.adj[n][0][0] in joints and size(n) <= size(first) * 1.5]


def _ladder(full, edges, size, order):
    out = []
    order = sorted(order, key=size)
    cut = []
    while True:
        left = list(edges)
        for n in cut:
            while True:
                mine = [e for e in left if n in e]
                if len(mine) != 1:
                    break
                left.remove(mine[0])
                n = mine[0][0] if mine[0][1] == n else mine[0][1]
                if len(full.adj.get(n, ())) > 2:        # the hand stays, only its fingers go
                    break
        ends = [q for e in left for q in e]
        count = sum(ends.count(q) == 1 for q in set(ends))
        rest = [n for n in order if n not in cut]
        fits = count <= engine.MAX_TIPS
        if count < 3 or not rest or (out and size(cut[-1]) > .14 * full.total):
            break
        if fits and (not out or count < out[-1][0]):
            out.append((count, size(rest[0]) / full.total, left, list(cut)))
        if not fits:
            cut = cut + _family(full, size, rest)
            continue
        last = size(rest[0])
        cut = cut + [n for n in rest if size(n) <= last * 1.15]
    return out


def suggested(steps, G):
    """The rung of the ladder that suits a grid."""
    share, most = KEEP[G]
    return next((r for r in steps if r[1] >= share and r[0] <= most), steps[-1])


def tree_levels(source, symmetric=True, finest=32, tips=None, line=None):
    """[(level name, trees to try in turn, grid units, asked for?)], the finest grid first.

    tips: how many limb ends to keep on it; None picks a number that suits the grid.  If that many
    don't fit, the next simpler figure is tried.
    """
    full = grow_tree(source, source[1], (), symmetric, line)
    steps = ladder(full, source[1])
    first = suggested(steps, finest) if tips is None else min(steps, key=lambda r: abs(r[0] - tips))
    wanted = [("Your settings" if tips is not None else "Best for this paper", first, finest, True)]
    if finest > 8:
        wanted.append(("Fewer folds", min(first, suggested(steps, finest // 2), key=lambda r: r[0]), finest // 2, False))
    made = {}

    def tree(rung):
        if rung[0] not in made:
            made[rung[0]] = grow_tree(source, rung[2], rung[3], symmetric, line, full)
        return made[rung[0]]
    return [(name, (lambda rung=rung: (tree(r) for r in steps[steps.index(rung):])), G // 2, asked) for name, rung, G, asked in wanted]


def read_drawing(job):
    """(nodes, edges, names, pairs of tips, tips on the axis, thickness function) of a drawing."""
    if job["mode"] == "stick":
        f = job["figure"]
        nodes, edges, names = f.tree_input()
        pair = {}
        for a, b in f.twins:
            pair[a], pair[b] = b, a
        return nodes, edges, names, pair, set(f.alone), roles.Thickness(f, job.get("stout", .5))
    up = [[(x, -y) for x, y in o] for o in job["outlines"]]
    m = job.get("marks") or {}
    f = parts.Figure(up, job["detail"], m.get("body"), m.get("pairs", ()), m.get("single", ()), m.get("double", ()))
    job["parts"] = f
    return f.nodes, f.edges, {}, f.twin_tips, f.axis_tips, f.girth


def candidates(t, M, axis, drawn=None, coarse_ok=True, seeds=None, turned=False):
    """Creases for one tree on one grid with one axis: [(score, pattern, scale)], the best score first.

    The best has the least folding for a figure that is still big, thick and true to the drawing.
    """
    s = t.symmetry
    partner = [t.leaves.index(s.twin[n]) for n in t.leaves] if s else None
    drawn = np.array([e.length for e in t.limbs]) if drawn is None else drawn
    goal = grid.level_goal(t)
    on = set(s.spine) if s else set()
    body = [k for k, e in enumerate(t.limbs) if e.u in on and e.v in on] or list(range(len(t.limbs)))
    want = np.array([max(w for _, w in t.girth[k]) for k in body])
    out, problem = [], None
    for points, lengths, scale in grid.layouts(t, M, partner, axis, seeds=seeds, goal=goal, turned=turned):
        off = np.abs(lengths - drawn * scale * 2).sum() / lengths.sum()
        if not coarse_ok and off > .3:
            continue                                    # too coarse to look like the drawing
        deepest = max(want.max(), *(max(w for _, w in t.girth[k]) for k in range(len(t.limbs))))
        fit = min(max(1, int(np.ceil(deepest * scale * 2 - .25))), M)    # pleats as deep as the thickest limb
        for deep in sorted({fit, min(M, fit + 1), min(M, fit + 2)}):    # deeper ones mean fewer creases and some slimming later
            try:
                g = grid.GridPattern(t, points, lengths, M, axis, partner, deep, turned)
            except engine.FigureError as e:
                problem = e
                continue
            full = want * scale * 2 if s else np.ones(1)
            got = np.array([g.widths(k).max() for k in body]) if s else np.ones(1)
            thin = 1 - float(np.minimum(got, full).sum() / full.sum())
            work = sum(mv == "?" for mv, _ in g.edges.values()) / (2 * g.side ** 2 if turned else 4 * M * M)
            out.append((work + .006 * g.folds() + grid._unlike(lengths, goal, t, M) + 1.5 * thin + .05 * (deep - fit), len(out), g, scale))
    if problem and not out:
        raise problem
    return [(q[0], q[2], q[3]) for q in sorted(out, key=lambda q: q[:2])]


def one_plan(job, t, M, axis, level, asked, flip, turned=False):
    """The fold of one tree on one grid with one axis, or None if it doesn't fit."""
    problem = None
    for score, g, scale in candidates(t, M, axis, coarse_ok=M > 4 or asked, turned=turned):
        try:
            plan = GridPlan(g.settle(), scale, job["paper"], level, flip, job.get("one_colour", False))
            plan.score = score - (.15 if axis == usual_axis(t) else 0)
            return plan
        except engine.FigureError as e:
            problem = e
    if problem:
        raise problem
    return None


def usual_axis(t):
    """The way designers mostly lay out this kind of subject.

    Counted on published crease patterns with an axis of symmetry: four-legged animals and birds lie
    along the diagonal of the square, insects, crabs, butterflies and people along its middle.
    """
    return {"animal": "diagonal", "bird": "diagonal", "insect": "book", "person": "book"}.get(getattr(t, "kind", None)) if t.symmetry else None


def easier_plan(job, say=lambda text: None, stop=lambda: False, patience=75.0, beat=None):
    """Compare many slightly different versions of the figure and keep the one that folds best, or None.

    Limbs may grow or shrink by a few percent, which nobody sees but which often gives a much
    simpler crease pattern.  The most promising ones are folded in simulation.
    beat: a number of creases; only a version with clearly fewer is worth showing.
    """
    finest = job.get("finest") or fitting_grid(job["paper"])
    name, trees, M, _ = tree_levels(read_drawing(job), job.get("symmetric", True), finest, job.get("tips"), job.get("line"))[0]
    t = next(iter(trees()))
    drawn = np.array([e.length for e in t.limbs])
    axes = {"diagonal": ("diagonal",), "book": ("book",)}.get(job.get("axis"), ("diagonal", "book")) if t.symmetry else (None,)
    start, seen, best, tried = time.time(), set(), [], 0
    for i in range(400):
        if stop() or time.time() > start + patience:
            break
        rng, v = np.random.default_rng(i), t.copy()
        f = np.exp(rng.uniform(-.06, .06, len(drawn))) if i >= len(axes) else np.ones(len(drawn))
        for k, e in enumerate(v.limbs):                 # twins change together
            e.length = float(drawn[k] * f[min(k, roles._twin(t, k))])
        v._finish()
        try:
            got = candidates(v, M, axes[i % len(axes)], drawn, seeds=(1 + i % 7, 9 + i % 5))
        except engine.FigureError:
            continue
        for score, g, scale in got[:1]:
            tried += 1
            key = (axes[i % len(axes)], g.points.tobytes(), g.cells.tobytes())
            if key not in seen:
                seen.add(key)
                work = sum(mv == "?" for mv, _ in g.edges.values()) / (4 * M * M)
                best.append((score + work, len(seen), g, scale))     # here fewer folds count double
        best = sorted(best, key=lambda q: q[:2])[:8]
        say(f"Compared {tried} versions so far. The simplest ones will be folded in simulation next.")
    done, flip = [], job["figure"].flip if job["mode"] == "stick" else ()
    for n, (score, _, g, scale) in enumerate(best):
        if stop() or time.time() > start + 2.4 * patience and done:
            break
        say(f"Compared {tried} versions. Folding the best ones in simulation: {n + 1} of {len(best)}.")
        for k, e in enumerate(g.tree.limbs):
            e.length = float(drawn[k])
        try:
            plan = GridPlan(g.settle(), scale, job["paper"], "Easiest to fold", flip, job.get("one_colour", False))
        except engine.FigureError:
            continue
        if beat and len(plan.creases) > .95 * beat:
            continue
        back = 0.0 if job.get("one_colour") or flip else draw.back_showing(plan)
        if back > .06 and n < len(best) - 1:            # the wrong colour would show
            continue
        plan.frames(stop)
        if not plan.moving:
            break
        mesh = plan.frames()
        merit = len(plan.creases) / 60 + 3 * max(0, .95 - mesh.shut) + max(0, .6 - mesh.worst) + max(0, mesh.strain - .12) + 2 * back
        done.append((merit, n, plan))
        if len(done) >= 4 and min(done)[2].frames().shut > .92:
            break
    if not done:
        return None
    plan = min(done, key=lambda q: q[:2])[2]
    plan.why += f" The best of {tried} versions."
    return plan


def find_plans(job, progress=None, found=None):
    """All plans for a drawing.  `found` is called with each one as soon as it is ready."""
    if job["mode"] == "pattern":                        # the folds are given: nothing to design
        from . import patternplan
        return patternplan.find_plans(job, progress, found)
    plans, problem = [], None

    def add(plan):
        plans.append(plan)
        if found:
            found(plan)

    flip = job["figure"].flip if job["mode"] == "stick" else ()
    outline = None
    if job["mode"] == "shape":
        up = [[(x, -y) for x, y in o] for o in job["outlines"]]
        fit = shapes.outline_fold(up)
        outline = OutlinePlan(fit, job["paper"])
        if fit["match"] > .85:
            add(outline)
    try:
        finest = job.get("finest") or fitting_grid(job["paper"])
        levels = tree_levels(read_drawing(job), job.get("symmetric", True), finest, job.get("tips"), job.get("line"))
        axes = {"diagonal": ("diagonal",), "book": ("book",)}.get(job.get("axis"), ("diagonal", "book"))
        for i, (level, trees, M, asked) in enumerate(levels):
            for k, t in enumerate(trees()):
                made = []
                s = t.symmetry
                for q, axis in enumerate(axes if s else (None,)):
                    if progress:
                        progress((i + q / len(axes)) / len(levels))
                    try:
                        plan = one_plan(job, t, M, axis, level, asked, flip)
                    except engine.FigureError as e:
                        problem = e
                        continue
                    if plan:
                        if k:
                            plan.why += " More don't fit on this grid."
                        made.append(plan)
                for plan in sorted(made, key=lambda p: p.score):
                    if plan.title == "Fewer folds" and any(len(p.creases) <= len(plan.creases) for p in plans if p.model):
                        plan.title = "Bigger squares"
                    if any(p.title == plan.title for p in plans):     # no two options go by the same name
                        plan.title = "Another way" if asked else plan.title + ", another way"
                    add(plan)
                if made:
                    break
        if job["mode"] == "stick" and plans:
            if progress:
                progress(.97)
            for plan in turned_plans(job, plans, flip):
                add(plan)
    except engine.FigureError as e:
        problem = e
    if outline is not None and outline not in plans:
        add(outline)
    if not plans:
        raise problem or engine.FigureError("I couldn't fit that figure on the grid. Try fewer limbs, or make the shortest ones longer.")
    return plans


TURNED = (8, 16)        # half diagonals of turned grids: each diagonal is halved down to 16 or 32 parts


def turned_plans(job, plans, flip):
    """The same figure on a grid that runs corner to corner, one for each axis it fits with.

    It packs limbs that stick out every way more tightly, often with far fewer creases, and suits long
    figures with few limbs less well: the person sees both and chooses.
    """
    grids = [p for p in plans if p.model]
    if not grids:
        return []
    first = grids[0]
    t = first.tree
    finest = job.get("finest") or fitting_grid(job["paper"])
    # the axis the person asked for is one of the sheet; on a turned grid it is the other one of the lattice
    axes = {"diagonal": ("book",), "book": ("diagonal",)}.get(job.get("axis"), ("book", "diagonal")) if t.symmetry else (None,)
    out = []
    for axis in axes:
        found = []
        for M in TURNED:
            if 2 * M > finest:
                continue
            try:
                plan = one_plan(job, t, M, axis, "Diagonal grid", False, flip, turned=True)
            except engine.FigureError:
                continue
            if plan and plan.match >= .6:
                back = 0.0 if job.get("one_colour") or flip else draw.back_showing(plan)
                found.append((back > .06, len(plan.creases) / plan.unit ** 2, M, plan))     # few creases, a big figure
        if not found:
            continue
        shows, _, _, plan = min(found, key=lambda q: q[:3])
        dropped = len(plan.tree.dropped)
        plan.why = " ".join(filter(None, (f"Axis of symmetry: {plan.axis_name}." if plan.axis else "No axis of symmetry.",
                                          dropped and f"Leaves out {dropped} small tips.", compared(plan, first), shows and "Some white shows.")))
        out.append(plan)
    out.sort(key=lambda p: p.score)
    if len(out) == 2:
        out[1].title = "Diagonal grid, another way"
    return out


def compared(plan, first):
    """How a plan on a turned grid differs from the first option, in a sentence."""
    n, was = len(plan.creases), len(first.creases)
    creases = f"{n} creases, not {was}" if abs(n - was) > .1 * was else "Creases like the first"
    size = plan.unit / first.unit
    return creases + (", bigger figure." if size >= 1.08 else ", smaller figure." if size <= .92 else ".")


def beginner_plan(job, say=lambda text: None, stop=lambda: False):
    """The same drawing made easy: big squares and only the longest limb ends, or None if even that won't fit."""
    say("Looking for a simpler shape with fewer folds…")
    flip = job["figure"].flip if job["mode"] == "stick" else ()
    source = read_drawing(job)
    for finest in (8, 16):
        best = None
        for tips in (6, 5, 4, 3):
            if stop():
                return None
            _, trees, M, _ = tree_levels(source, job.get("symmetric", True), finest, tips, job.get("line"))[0]
            for t in trees():                           # if that many don't fit, the next simpler figure
                if stop():
                    return None
                axes = {"diagonal": ("diagonal",), "book": ("book",)}.get(job.get("axis"), ("diagonal", "book")) if t.symmetry else (None,)
                made = []
                for axis in axes:
                    try:
                        plan = one_plan(job, t, M, axis, "For beginners", False, flip)
                    except engine.FigureError:
                        continue
                    if plan:
                        made.append(plan)
                if made:
                    plan = min(made, key=lambda p: (len(p.creases), p.score))
                    if best is None or len(plan.creases) < len(best.creases):
                        best = plan
                    break
            if best is not None and len(best.creases) <= 60:        # easy enough: keep as many limbs as this has
                break
        if best is not None:
            drawn = len(grow_tree(source, source[1], (), job.get("symmetric", True), job.get("line")).leaves)
            kept = len(best.tree.leaves)
            best.why = ("Made for a first try: big squares. " + (
                f"Keeps {kept} of your {drawn} limb ends; the smallest parts are left out." if kept < drawn else "Every limb end you drew."))
            return best
    return None
