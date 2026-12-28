"""Turns a design into ordered steps.  Every fold names what lands on what."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import simulate
from .model import Model
from .shapes import fold_behind

LETTERS = [*"ABCDEFGHJKLMNPQRSTUVWXYZ", "AA", "BB", "CC"]
PART = {2: "half", 4: "quarter", 8: "eighth", 16: "sixteenth", 32: "thirty-second"}


@dataclass
class Step:
    title: str
    text: str
    kind: str                   # finish, square, sheet, limb, collapse, base, layers
    data: dict = field(default_factory=dict)


def join(words):
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


class Plan:
    G = 8
    animated = False            # is there a closing to watch?
    printable = False           # is there a crease pattern to print and export?
    gridded = True              # do the folds sit on a G x G grid?

    def __init__(self, paper_cm):
        self.sheet = paper_cm
        side = min(paper_cm)
        self.paper_cm = (side, side)        # everything is folded from a square
        self.cell = side / self.G
        self.flip, self.axis, self.paper = set(), None, (1.0, 1.0)

    def start(self):
        w, h = self.sheet
        if abs(w - h) < .05:
            return []
        return [Step("Make a square", "Fold a short edge down onto the long edge next to it, so the crease runs from the corner. "
                     "Cut off the strip that sticks out, then unfold.", "square", {})]

    def grid_steps(self):
        """Halve the sheet again and again: each fold brings an edge onto a crease that exists."""
        out, n = [], 2
        while n <= self.G:
            u = self.G // n
            new = [q * u for q in range(1, n, 2)]
            if n == 2:
                t = "Fold in half, both ways"
                x = "Bring the left edge exactly onto the right edge. Crease and unfold. Then bring the bottom edge onto the top edge. Crease and unfold."
            elif n == 4:
                t = "Fold the edges to the middle"
                x = "Bring the left edge, then the right edge, onto the middle crease. Unfold. Do the same with the top and bottom edges."
            else:
                t = f"Divide into {n}"
                x = ("Halve every space again. Bring the left edge onto the first crease, then the third, " + ("then the fifth, and so on, " if n > 8 else "")
                     + "and unfold each time. The arrows show where it lands. Do the same from the right, the top and the bottom.")
            if n == self.G:
                x += f"\n\nThe grid is ready: {n} × {n} squares of {self.cell:.1f} cm. The numbers along the edges count its lines."
            out.append(Step(t, x, "sheet", {"grid": n // 2, "new": new, "numbers": n == self.G}))
            n *= 2
        return out


class OutlinePlan(Plan):
    """Fold the sheet's edges behind, through grid points, until the shape's outline is left."""

    def __init__(self, fit, paper_cm):
        super().__init__(paper_cm)
        self.fit = fit
        self.title, self.model = "Outline fold", None
        T = fit["polygon"]
        folds = fold_behind(T / self.G)
        self.why = "Fold the edges behind until only the outline is left. It can't make notches or gaps."
        self.stats = [f"{len(folds)} folds after the grid", f"{fit['match'] * 100:.0f}% match to your outline", "Easy"]
        self.steps = self.start() + self.grid_steps()
        for k, (before, a, b, after) in enumerate(folds):
            i = min(range(len(T)), key=lambda i: self._off(T[i], T[(i + 1) % len(T)], a * self.G, b * self.G))
            p, q = (tuple(int(round(v)) for v in T[j]) for j in (i, (i + 1) % len(T)))
            self.steps.append(Step(f"Fold an edge behind ({k + 1} of {len(folds)})",
                                   f"Mountain-fold along the line through grid points {p[0]},{p[1]} and {q[0]},{q[1]}. The shaded part goes to the back."
                                   + (" Fold all the layers together." if len(before) > 1 else ""),
                                   "layers", {"before": before, "after": after, "a": a, "b": b, "dots": [np.array(p) / self.G, np.array(q) / self.G]}))
        final = folds[-1][3] if folds else [(T / self.G, True)]
        self.steps.append(Step("Finished outline", "Press it flat. " + ("It matches your drawing closely." if fit["match"] > .9 else
                               "Hollows in your outline are bridged by a straight edge."), "layers",
                               {"before": final, "after": None, "a": None, "b": None}))

    @staticmethod
    def _off(p, q, a, b):
        d = (q - p) / np.linalg.norm(q - p)
        return sum(abs(d[0] * (v - p)[1] - d[1] * (v - p)[0]) for v in (a, b))


class Closing:
    """A plan whose base is closed in simulation: its sheet is `sim`, its parts are steps of kind "collapse"."""
    animated = True
    _frames = None

    @property
    def moving(self):
        """Has all of the folding been simulated?"""
        return self._frames is not None

    def frames(self, stop=lambda: False, on_part=None):
        """Simulate every part of the closing and say how it went: the mesh, or None if interrupted."""
        while self._frames is None:
            made = len(self.sim.done)
            if made < len(self.sim.parts):
                if self.part(made, stop) is None:
                    return None
                if on_part:
                    on_part()
                continue
            done, mesh = self.sim.done, self.sim.mesh
            mesh.shut = float(np.mean([d["shut"] for d in done]))           # how far the parts close,
            mesh.worst, mesh.strain = min(d["shut"] for d in done), max(d["strain"] for d in done)  # and the hardest one
            self._frames = mesh
        return self._frames

    def ready(self, part):
        """Is there something to animate yet for this part?"""
        return len(self.sim.done) > part

    def part(self, i, stop=lambda: False):
        """The simulated closing of part i: shapes, times, ok and so on.  Works them out if need be."""
        while len(self.sim.done) <= i:
            if stop() or not self.sim.make(stop):
                return None
            self._note(len(self.sim.done) - 1)
        return self.sim.done[i]

    def _note(self, i):
        """Add to the step what only the simulation can tell."""
        step = next(s for s in self.steps if s.kind == "collapse" and s.data["part"] == i)
        made = self.sim.done[i]
        if not made["ok"]:
            step.text += ("\n\nThe simulation couldn't close this part by itself, so there is no movement to show. The picture shows the "
                          "creases to fold. Take it slowly, a few creases at a time.")
        elif made["alone"]:
            step.text += ("\n\nThis one is too tight for the simulation to fold on top of the others, so its picture starts from a flat "
                          "sheet. On your paper, keep the earlier folds.")
            if made["twin"]:
                step.text += " The two sides are mirror images: the picture shows one. Then do the other the same way."
        elif any(d["alone"] for d in self.sim.done[:i]):
            step.text += "\n\nThe folds from the steps shown on a flat sheet are not in this picture. Keep them on your paper."


class GridPlan(Closing, Plan):
    printable = True

    def __init__(self, g, scale, paper_cm, level, flip=(), one_colour=False):
        self.G = g.G
        super().__init__(paper_cm)
        t = g.tree
        self.g, self.tree, self.one_colour, self.level = g, t, one_colour, level
        self.flip = {n for n in flip if n in t.leaves}
        self.axis = g.axis
        thick = None
        if t.girth:                                     # drawn thickness, in squares, at every grid line
            thick = []
            for row, h in zip(t.girth, (int(q) for q in g.cells)):
                thick.append(np.interp(np.linspace(0, 1, h + 1), [a for a, _ in row], [b * scale * 2 for _, b in row]))
        drawn = np.array([e.length for e in t.limbs]) * scale
        self.model = m = Model(g, thick, 2 * drawn)
        body = [k for k, e in enumerate(t.limbs) if e.u in m.on and e.v in m.on] or range(len(t.limbs))
        got = sum(float(np.minimum(m.have[k], m.want[k]).sum()) for k in body)
        self.stout = got / max(1e-9, sum(float(m.want[k].sum()) for k in body))
        twin = t.symmetry.twin if t.symmetry else {}
        self.letter, fresh = {}, iter(LETTERS)
        for n in t.leaves:
            other = twin.get(n, n)
            self.letter[n] = self.letter[other] + "′" if other in self.letter and other != n else next(fresh)
        self.creases = g.creases()
        self.diagonals = [c for c in g.creases(blind=True) if c[3] == "ridge"]
        self.region = [g.limb_of(k) for k in range(len(g.tris))]
        kept = np.array([m.short.get(k, g.cells[k]) / 2 for k in range(len(t.limbs))])
        self.match = 1 - np.abs(kept - drawn).sum() / max(kept.sum(), drawn.sum())
        self._shapes = {}
        pts = self.shape()[0].reshape(-1, 3)
        self.size = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))) * self.cell
        where = {"diagonal": "corner to corner", "book": "edge to edge", None: "none"}[self.axis]
        self.title = level
        self.axis_name = where
        self.why = (f"Axis of symmetry: {where}. " if self.axis else "No axis of symmetry. ") + (
            f"Leaves out {len(t.dropped)} small tips." if t.dropped else "Every limb you drew."
            if self.match > .7 else "Every limb you drew, some longer or shorter than drawn.")
        hard = {8: "Easy", 16: "Medium", 32: "Hard"}[self.G]
        if len(self.creases) > 260:
            hard = "Hard"
        self.stats = [f"{self.G} × {self.G} grid", self.time_needed(), f"{len(self.creases)} creases", f"lengths {self.match * 100:.0f}%, thickness {self.stout * 100:.0f}% as drawn",
                      f"figure {self.size:.0f} cm", hard]
        self.steps = self._steps()

    def tip(self, n):
        return f"{self.letter[n]} ({self.tree.names[n]})" if self.tree.names.get(n) else self.letter[n]

    @property
    def pose(self):
        """How far the finished figure is shaped: standing, if it has legs for it."""
        return 3.0 if self.model.legs else 2.0

    def time_needed(self):
        """A rough idea of how long a first try takes: the grid, the diagonals, closing and shaping."""
        minutes = (2 * (self.G - 1) * .35 + len(self.diagonals) * .4 + len(self.creases) * .15 + len(self.tree.leaves) * 3)
        for top, words in ((25, "about 20 min"), (45, "30–45 min"), (80, "about 1 hour"), (150, "1–2 hours"), (250, "2–4 hours")):
            if minutes <= top:
                return words
        return "half a day"

    @property
    def comfortable(self):
        """The side of a sheet, in cm, whose squares are easy to handle."""
        return 5 * math.ceil(self.G * 1.5 / 5)

    def shape(self, done=None, slim=2.0):
        """The folded paper after `done` bends (kept, since drawing asks for it again and again)."""
        if (done or 0) % 1 or slim % 1:                 # a moment of an animation
            return self.model.shape(done, slim)
        if (done, slim) not in self._shapes:
            self._shapes[done, slim] = self.model.shape(done, slim)
        return self._shapes[done, slim]

    # -- naming limbs
    def limb_name(self, k):
        t = self.tree
        e = t.limbs[k]
        for n in (e.u, e.v):
            if len(t.adj[n]) == 1:
                return f"limb {self.tip(n)}"
        if k in self.model.core:
            return "the body"
        n, v = next((n, v) for n, v, q, _ in self.model.walk if q == k)
        tips, stack = [], [(v, n)]
        while stack:
            x, par = stack.pop()
            if len(t.adj[x]) == 1:
                tips.append(self.letter[x])
            stack += [(y, x) for y, _ in t.adj[x] if y != par]
        return f"the limb that carries {join(sorted(tips))}"

    def both(self, k):
        """Limb k and its mirror twin."""
        e, tw = self.tree.limbs[k], self.model.twin
        if not tw:
            return [k]
        j = self.tree.limb_between(tw[e.u], tw[e.v])
        return [k] if j == k else [k, j]

    def group(self, k):
        """Limb k with its twin; the pieces of the body count as one."""
        core = sorted(self.model.core)
        return core if k in core else self.both(k)

    def both_name(self, k):
        ks = self.both(k)
        if len(ks) == 1:
            return self.limb_name(k)
        e = self.tree.limbs[k]
        n = next((n for n in (e.u, e.v) if len(self.tree.adj[n]) == 1), None)
        if n is not None and "′" in self.letter[n]:
            n = self.model.twin[n]
        return f"limbs {self.tip(n)} and {self.tip(self.model.twin[n])}" if n is not None else self.limb_name(k) + ", and its twin"

    # -- closing the base, part by part
    def _part_steps(self):
        g, t = self.g, self.tree
        sim = self.sim = simulate.Parts(g)
        n = len(sim.parts)
        bodies = [i for i, part in enumerate(sim.parts) if part["limb"] is None]
        out = []
        for i, part in enumerate(sim.parts):
            k = part["limb"]
            start = ""
            if i == 0 and n > 1:
                start = (f"The base is closed in {n} steps. The picture is seen from above, with your paper on the table, and each "
                         "step carries on from the one before: what you have folded stays folded. The red and blue dashed lines are "
                         "the folds to make now.\n\n")
            pinch = ("1.  Turn your paper like the picture. The small map shows where on the sheet you are.\n"
                     "2.  Pinch each red line, so that its ridge points up at you (mountain).\n"
                     "3.  Bring the red ridges together. The blue lines sink between them (valley).\n"
                     "4.  Keep what you folded before as it is.")
            if n == 1:
                title = "Close the base"
                text = "All the creases fold together.\n\n" + pinch + "\n5.  Press the base flat."
            elif k is not None:
                leaves = [q for q in t.leaves if any(x in self.both(k) for _, x in t.adj[q])]
                ends = [f"{self.letter[q]} at {int(g.points[t.leaves.index(q)][0])},{int(g.points[t.leaves.index(q)][1])}" for q in leaves]
                title = f"Gather {self.both_name(k)}"
                text = start + f"Tip{'s' * (len(ends) > 1)}: {join(ends)} (line across, line up).\n\n" + pinch
            else:
                many = f" ({bodies.index(i) + 1} of {len(bodies)})" if len(bodies) > 1 else ""
                title = f"Gather the body{many}"
                text = start + "Now the middle of the sheet.\n\n" + pinch
            out.append(Step(title, text, "collapse", {"part": i}))
        if n > 1:
            out.append(Step("Close the base",
                            "Every part is folded now. Go round the sheet once more, pushing each tip a little further, until the paper "
                            "is as narrow as in the picture. Then press it flat.\n\nIf a spot resists, open it and look for a crease "
                            "that points the wrong way.", "finish", {"done": 0, "slim": 0.0}))
        return out

    # -- steps
    def _steps(self):
        g, t, G = self.g, self.tree, self.G
        difficulty = self.stats[-1]
        out = [Step("What you are going to fold",
                    f"Difficulty: {difficulty}. A first try takes {self.time_needed()}, roughly.\n"
                    f"Paper: yours is a square of {self.paper_cm[0]:g} cm. "
                    + (f"{self.comfortable} cm or more is comfortable for this grid.\n\n" if self.paper_cm[0] < self.comfortable else "That is a comfortable size.\n\n")
                    + ("Both sides are the same colour, so either can face up. " if self.one_colour else
                       "Start with the front colour facing you. It ends up on the outside. ")
                    + "\n\nThere is nothing to measure. First you fold a grid by bringing edges onto creases. Every later crease is part of that "
                    "grid, or a diagonal through its corners. Red dash-dot lines are mountain folds, blue dashed lines are valley folds.",
                    "finish", {"done": None, "slim": self.pose})]
        out += self.start() + self.grid_steps()
        ridge = self.diagonals
        if self.axis == "diagonal":
            out.append(Step("Fold the axis of symmetry", "Bring the top left corner onto the bottom right corner. Crease and unfold. "
                            "Everything on one side of this line repeats on the other.",
                            "sheet", {"grid": G, "numbers": True, "axis": True, "arrow": ((0, G), (G, 0))}))
        elif self.axis == "book":
            out.append(Step("Find the axis of symmetry", f"The axis is the vertical middle crease, line {G // 2}. "
                            "Everything on its left repeats on its right.", "sheet", {"grid": G, "numbers": True, "axis": True}))
        # diagonals, grouped by the limb they shape
        near = {}
        for q, (a, b, mv, _) in enumerate(ridge):
            m = np.add(a, b) / 2
            c = min(range(len(g.tris)), key=lambda k: float(np.abs(np.mean(g.tris[k], 0) - m).sum()))
            k = self.region[c][0]
            near.setdefault(min(self.group(k)), []).append(q)
        order = {}
        for n, v, k, _ in self.model.walk:
            order.setdefault(min(self.group(k)), len(order))
        chunks = []
        for k in sorted(near, key=lambda k: order.get(k, 99)):
            done, pairs = set(), []
            for q in near[k]:
                if q in done:
                    continue
                a, b = ridge[q][:2]
                mate = None
                if self.axis:
                    want = {g.mirror(a), g.mirror(b)}
                    mate = next((r for r in range(len(ridge)) if r != q and {ridge[r][0], ridge[r][1]} == want), None)
                done |= {q, mate}
                pairs.append((q, mate))
            for i in range(0, len(pairs), 5):
                chunks.append((k, pairs[i:i + 5]))
        made = set()
        for i, (k, pairs) in enumerate(chunks):
            new, lines, spots = [], [], []
            for q, mate in pairs:
                if q in made:
                    continue
                a, b = ridge[q][:2]
                new += [q] + ([mate] if mate is not None else [])
                spots += [a, b]
                lines.append(f"•  from {a[0]},{a[1]} to {b[0]},{b[1]}" + ("  (corner to corner)" if abs(a[0] - b[0]) == G else ""))
            new = [q for q in new if q not in made]
            if not new:
                continue
            first = "Points are written as line across, line up. To fold a diagonal, line up the grid: the vertical line through one point lands on the horizontal line through the other. Crease only between the two dots, then unfold.\n" if not made else "Crease only between the dots, then unfold.\n"
            out.append(Step(f"Diagonals for {self.both_name(k)}", first + "\n".join(lines) + ("\nRepeat on the other side of the axis." if self.axis else ""),
                            "sheet", {"grid": G, "numbers": True, "lines": [ridge[q][:2] for q in made], "now": [ridge[q][:2] for q in new],
                                      "dots": sorted(set(spots)), "axis": bool(self.axis)}))
            made |= set(new)
        out.append(Step("Set the mountains and valleys", "All the creases exist now. Go over them so that each red line points up at you and each blue line points away. "
                        "Grid lines with no colour stay flat.\n\nCircles mark where the tips are.",
                        "sheet", {"grid": G, "numbers": True, "old": list(range(len(self.creases))), "tips": True}))
        out += self._part_steps()
        rows = []
        for n in t.leaves:
            if "′" in self.letter[n]:
                continue
            k = t.adj[n][0][1]
            rows.append(f"•  {self.both_name(k)}: {g.cells[k]} squares long, {g.cells[k] * self.cell:.1f} cm")
        out.append(Step("Lay the figure flat", "Swing the limbs left or right, like pages of a book, until the model lies flat. You should count:\n" + "\n".join(rows),
                        "finish", {"done": 0, "slim": 0.0}))
        thin, marks = [], []
        for k in sorted({min(self.both(k)) for k in range(len(t.limbs))}, key=lambda k: order.get(k, 0)):
            wide, goal = self.model.have[k].max(), max(1, round(float(np.percentile(self.model.want[k], 80))))
            if wide >= goal + 1:
                thin.append(f"•  {self.both_name(k)}: from {wide:.0f} to {goal} square{'s' * (goal != 1)} wide")
                marks += self.both(k)
        if thin:
            out.append(Step("Slim the limbs", "These flaps came out wider than you drew them. Fold their long edges inwards along the grid creases, the same on both sides:\n"
                            + "\n".join(dict.fromkeys(thin)) + "\nAnything not listed keeps its full depth.", "finish", {"done": 0, "slim": 1.0, "mark": marks}))
        if self.model.short:
            rows = {min(self.both(k)): f"•  {self.both_name(k)}: keep {self.model.short[k] * self.cell:.1f} cm, "
                    f"fold {(g.cells[k] - self.model.short[k]) * self.cell:.1f} cm inside" for k in sorted(self.model.short, reverse=True)}
            out.append(Step("Shorten the small tips", "The grid can't make tips this small, so they came out longer than you drew them. Open each one a little, "
                            "push the end back inside itself and flatten:\n" + "\n".join(rows.values()), "finish", {"done": 0, "mark": sorted(self.model.short)}))
        turned = [self.tip(n) for n in t.leaves if n in self.flip]
        moves = self.model.moves
        for i, m in enumerate(moves):
            ks = sorted({q[0] for q in m["keys"]})
            a = 5 * round(m["angle"] / 5)
            name = self.both_name(m["limb"])
            if m["spread"]:
                title, text = "Spread the small tips", "Fan them out to the sides so each one can be seen."
            elif m["cells"] == 0:
                title = f"Swing out {name}"
                text = (f"Fold at the joint where it leaves the body, by about {a}°. " if m["kind"] == "limb" else f"Bend the body here by about {a}°. ") + \
                    "Open the end slightly, push the crease through to the other side, and flatten (an inside reverse fold)."
            else:
                title = f"Bend {name}"
                text = (f"Count {m['cells']} square{'s' * (m['cells'] != 1)} from the joint. That crease is already there. Bend by about {a}° on it, "
                        "with an inside reverse fold.")
            out.append(Step(f"{title}", text, "finish", {"done": i + 1, "mark": ks}))
        if turned and not self.one_colour:
            out.append(Step("Show the back colour", "Open each of these tips slightly and turn it inside out, so the hidden colour comes outside:\n"
                            + "\n".join("•  " + x for x in turned), "finish", {"done": len(moves), "mark": [t.adj[n][0][1] for n in t.leaves if n in self.flip]}))
        if self.model.legs:
            out.append(Step("Stand it on its legs", "Fold every leg up a little where it leaves the body, and sharply down at the knee, so the tips touch the table. "
                            "Press the body into a low roof along its middle. Lift the other limbs slightly.\n\nBend each leg by the same amount and it will stand on its own.",
                            "finish", {"done": len(moves), "slim": 3.0}))
        out.append(Step("Finish the shape", "Narrow the tips to points. Open the layers of the body a little to give it volume.\n\n"
                        "This is the finished base in the pose you drew. Rounding and expression are up to you.", "finish", {"done": None, "slim": self.pose}))
        for a, b in zip(out, out[1:]):                  # each of these pictures moves on from the one before
            if a.kind == b.kind == "finish":
                was, now = [(len(moves) if q.data.get("done") is None else q.data["done"], q.data.get("slim", 2.0)) for q in (a, b)]
                if was != now:
                    b.data["was"] = was
        return out
