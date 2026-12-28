"""Turns a crease pattern that was drawn or read from a picture into ways to fold it, step by step."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPolygonF

from . import draw, simulate
from .draw import INK, MOUNTAIN, PAPER, SOFT, VALLEY, WHITE, Frame, pen, tint
from .engine import FigureError
from .pattern import Pattern
from .stacking import Stack
from .tutorial import Closing, Plan, Step

WAYS = {"grid": ("Fold a grid, then the lines", "Nothing to measure or print: every line runs between grid points."),
        "print": ("Over a printed pattern", "Print the pattern at full size and crease along its lines. The surest way."),
        "ruler": ("With ruler and pencil", "Mark each corner by its distance from two edges, then crease from mark to mark.")}
BATCH = 6           # lines to a step
PIECE = 42          # folds closed in one step, about


def lines_of(pattern):
    """[(start, end)]: folds that run straight on from one another are one line to crease."""
    groups = defaultdict(list)
    P = pattern.points
    for a, b, _ in pattern.creases():
        d = P[b] - P[a]
        angle = math.atan2(d[1], d[0]) % math.pi
        if angle > math.pi - 1e-4:
            angle = 0.0
        n = np.array([-math.sin(angle), math.cos(angle)])
        groups[round(angle, 3), round(float(P[a] @ n), 3)].append((P[a], P[b]))
    out = []
    for (angle, _), segs in groups.items():
        t = np.array([math.cos(angle), math.sin(angle)])
        spans = sorted((tuple(sorted((p, q), key=lambda v: float(v @ t))) for p, q in segs), key=lambda s: float(s[0] @ t))
        start, end = spans[0]
        for p, q in spans[1:]:
            if float(p @ t) > float(end @ t) + 1e-4:
                out.append((start, end))
                start, end = p, q
            elif float(q @ t) > float(end @ t):
                end = q
        out.append((start, end))
    return out


def broken(pattern):
    """The points where the lines themselves are wrong, so that no choice of mountain and valley would help."""
    return [q for q in pattern.problems() if q[1] in ("end", "odd", "angles")]


def repair(pattern):
    """The pattern with a line added at every point that lacks one: (pattern, how many were added)."""
    added = 0
    for _ in range(40):
        for v, kind, _ in pattern.problems():
            if kind not in ("odd", "end"):
                continue
            got = pattern.suggest(v)
            if not got:
                continue
            here = tuple(pattern.points[v])
            more = Pattern(pattern.segments() + [(here, got[0][0], "U")], pattern.grid)
            if len(more.problems()) <= len(pattern.problems()):
                pattern, added = more, added + 1
                break
        else:
            break
    return pattern, added


class Solved:
    """A pattern with every fold's direction settled, and how its layers lie when closed flat."""

    def __init__(self, pattern, outside="front", free=False, patience=20.0):
        folded = pattern.fold()
        if folded.error > 1e-4:
            raise FigureError("The folds don't meet up when closed: some angles in the pattern are off.")
        stack = Stack(folded)
        said = ["U" if free else mv for _, _, _, mv in folded.creases]
        got, dropped = stack.solve(said, outside, patience)
        turned = {e: mv for (_, _, e, _), mv in zip(folded.creases, got)}
        out = Pattern.__new__(Pattern)
        out.grid, out.points = pattern.grid, pattern.points
        out.edges = [(a, b, turned.get((min(a, b), max(a, b)), mv)) for a, b, mv in pattern.edges]
        self.pattern, self.folded, self.stack = out, folded, stack
        self.changed = sum(a != b and a != "U" for a, b in zip((c[3] for c in folded.creases), got))
        self.front = self._front()

    def _front(self):
        """Share of what one sees, from both sides together, that is the front colour."""
        total = good = 0.0
        for below in (False, True):
            for loop, (f, _) in zip(self.stack.cells, self.stack.seen(below)):
                if f < 0:
                    continue
                x, y = self.stack.points[loop].T
                size = abs(float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum())) / 2
                total += size
                good += size * (bool(self.folded.flipped[f]) == below)
        return good / max(total, 1e-12)


class PatternMesh(simulate.Mesh):
    """The sheet of a drawn pattern, as the simulation wants it."""

    def __init__(self, pattern, faces, G):
        self.flat = np.round(np.array(pattern.points, float) * G, 9)
        self.verts = [tuple(float(q) for q in v) for v in self.flat]
        self.index = {v: k for k, v in enumerate(self.verts)}
        self.polys = [list(f) for f in faces]
        if any(len(set(p)) != len(p) for p in self.polys):
            raise ValueError("a facet touches itself")
        self.owner = list(range(len(self.polys)))
        self.tris, self.face = [], []
        for k, poly in enumerate(self.polys):
            for t in self._triangles(poly):
                self.tris.append(t)
                self.face.append(k)
        way = {(min(a, b), max(a, b)): {"M": -1, "V": 1}.get(mv, 1) for a, b, mv in pattern.creases()}
        side = {}
        for t in self.tris:
            for q in range(3):
                side[t[q], t[(q + 1) % 3]] = t[(q + 2) % 3]
        self.hinges, self.sign = [], []
        for (a, b), c in side.items():
            if a < b and (b, a) in side:
                self.hinges.append((a, b, c, side[b, a]))
                self.sign.append(way.get((a, b), 0))
        self.bars = sorted({(min(a, b), max(a, b)) for a, b in side})
        self.outline = [(a, b) for (a, b) in side if (b, a) not in side]


def split(mesh, G):
    """The folds in handfuls that lie close together, those far from the middle first."""
    ids = np.flatnonzero(np.array(mesh.sign) != 0)
    H = np.array(mesh.hinges)
    mid = (mesh.flat[H[ids, 0]] + mesh.flat[H[ids, 1]]) / 2
    k = min(10, max(1, round(len(ids) / PIECE)))
    centres = [mid[np.argmax(np.linalg.norm(mid - G / 2, axis=1))]]
    for _ in range(k - 1):
        centres.append(mid[np.argmax(np.min([np.linalg.norm(mid - c, axis=1) for c in centres], 0))])
    centres = np.array(centres)
    for _ in range(12):
        near = np.argmin(np.linalg.norm(mid[:, None] - centres[None], axis=2), 1)
        centres = np.array([mid[near == j].mean(0) if (near == j).any() else centres[j] for j in range(k)])
    parts = []
    for j in sorted(range(k), key=lambda j: -float(np.abs(centres[j] - G / 2).max())):
        mask = np.zeros(len(mesh.hinges), bool)
        mask[ids[near == j]] = True
        if mask.any():
            parts.append(dict(limb=None, creases=mask))
    return parts


def fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


class PatternPlan(Closing, Plan):
    printable = True

    def __init__(self, title, way, pattern, solved, paper_cm, one_colour=False, note=""):
        self.gridded = bool(pattern.grid)
        self.G = pattern.grid or 16
        super().__init__(paper_cm)
        self.pattern, self.solved, self.way, self.one_colour = pattern, solved, way, one_colour
        self.tree, self.model, self.letter, self.diagonals = None, None, {}, []
        G, P = self.G, pattern.points
        self.creases = [((float(P[a][0] * G), float(P[a][1] * G)), (float(P[b][0] * G), float(P[b][1] * G)), mv if mv in "MV" else "V", "fold")
                        for a, b, mv in pattern.creases()]
        self.lines = sorted(lines_of(pattern), key=lambda s: (self._family(s), -float(np.linalg.norm(s[1] - s[0])), tuple(s[0])))
        self.problems = pattern.problems()
        self.title = title
        self.why = note or WAYS[way][1]
        n = len(self.creases)
        hard = "Easy" if n <= 60 and G <= 16 else "Medium" if n <= 160 and G <= 32 else "Hard"
        faithful = (f"{len(self.problems)} points to fix, shown as the picture has it" if self.problems else
                    f"the picture's folds, {solved.changed} changed to match" if solved and solved.changed else "the folds exactly as drawn")
        self.stats = [f"{n} folds", self.time_needed(), faithful, hard]
        self.sim = None
        if solved is not None:
            try:
                mesh = PatternMesh(pattern, solved.folded.faces, G)
                self.sim = simulate.Parts(mesh=mesh, parts=split(mesh, G))
            except ValueError:
                pass
        self.animated = self.sim is not None
        self.steps = self._steps()

    @staticmethod
    def _family(s):
        angle = math.degrees(math.atan2(*(s[1] - s[0])[::-1])) % 180
        return 0 if min(angle % 90, 90 - angle % 90) < .5 else 1 if abs(angle % 90 - 45) < .5 else 2

    def time_needed(self):
        minutes = len(self.creases) * .22 + len(self.lines) * (.5 if self.way == "ruler" else .15) + (2 * (self.G - 1) * .35 if self.way == "grid" else 0)
        for top, words in ((25, "about 20 min"), (45, "30–45 min"), (80, "about 1 hour"), (150, "1–2 hours"), (250, "2–4 hours")):
            if minutes <= top:
                return words
        return "half a day"

    def thumbnail(self, p, rect):
        if self.solved:
            flat(p, rect, self, False, .8, True)
        else:
            sheet(p, rect, self, {"colour": True}, .8, True)

    # -- steps
    def _steps(self):
        G = self.G
        what = (f"{self.stats[-1]}: {len(self.creases)} folds on a square of {self.paper_cm[0]:g} cm. A first try takes "
                f"{self.time_needed()}, roughly.\n\nA crease pattern gives the flat base of a model. ")
        if self.solved:
            out = [Step("What you are going to fold", what + "This is how it looks when every fold is closed and pressed flat. The last shaping, "
                        "opening flaps and posing, is not in a crease pattern: take that from a photo of the model.\n\nRed dash-dot "
                        "lines are mountain folds, blue dashed lines are valley folds. To have the other colour of the paper outside, "
                        "start with the other side up.", "flat", {"below": False})]
        else:
            out = [Step("Before you start", what + f"As read, this one has {len(self.problems)} points that can't lie flat (the first page "
                        "marks them), so there is no picture of the result. Fix them on the drawing page for a full guide.",
                        "cp", {"colour": True, "bad": [v for v, _, _ in self.problems], "grid": self.gridded})]
        out += self.start()
        out += getattr(self, "_" + self.way)()
        out.append(Step("Set the mountains and valleys", "Every crease exists now. Go over them so that each red line points up at you "
                        "(mountain) and each blue line points away (valley)." + (" Grid lines with no colour stay flat." if self.way == "grid" else ""),
                        "cp", {"colour": True, "grid": self.way == "grid"}))
        if self.sim is not None:
            n = len(self.sim.parts)
            for i in range(n):
                text = ("Close the folds marked in red and blue, a few at a time, without pressing hard yet. The small map shows where on "
                        "the sheet you are. What you have closed stays closed.\n\n1.  Pinch the red lines, so they point up at you.\n"
                        "2.  Bring them together; the blue lines sink between them.")
                out.append(Step("Close the folds" if n == 1 else f"Close the folds ({i + 1} of {n})", text, "collapse", {"part": i}))
        else:
            out.append(Step("Close the folds", "Close the folds a few at a time, starting at the corners of the sheet and working towards the "
                            "middle. Don't press anything hard until all of it has come together.", "cp", {"colour": True}))
        if self.solved:
            out.append(Step("Press it flat", "With all folds closed, square up the edges and press. It should look like this from one side. "
                            "If a spot resists, open it and look for a crease that points the wrong way.", "flat", {"below": False}))
            out.append(Step("Turn it over", "And like this from the other side.", "flat", {"below": True}))
            out.append(Step("Shape it", "The crease pattern ends here. Open and swing the flaps to bring out the figure, using a photo of the "
                            "finished model as your guide.", "flat", {"below": False}))
        return out

    def _xy(self, v):
        return f"{fmt(v[0] * self.G)},{fmt(v[1] * self.G)}"

    def _batches(self, lines, title, first, describe, extra):
        """Steps that crease `lines`, a handful at a time.  describe(line) is its row of text."""
        out, n = [], math.ceil(len(lines) / BATCH)
        size = math.ceil(len(lines) / max(n, 1))        # even shares: no last step with a line or two
        for i in range(n):
            some = lines[i * size:(i + 1) * size]
            data = dict(now=some, old=lines[:i * size], **extra(some))
            text = (first + "\n\n" if i == 0 else "") + "\n".join("•  " + describe(s) for s in some) + "\nCrease, then unfold."
            out.append(Step(title if n == 1 else f"{title} ({i + 1} of {n})", text, "cp", data))
        return out

    def _grid(self):
        G = self.G

        def on_grid(s):
            (ax, ay), (bx, by) = s[0] * G, s[1] * G
            return any(abs(a - b) < 1e-6 and abs(a - round(a)) < 1e-6 for a, b in ((ax, bx), (ay, by)))
        left = [s for s in self.lines if not on_grid(s)]
        return self.grid_steps() + self._batches(
            left, "Crease the slanted lines", "Points are written as line across, line up. Crease only between the two dots.",
            lambda s: f"from {self._xy(s[0])} to {self._xy(s[1])}",
            lambda some: dict(grid=True, numbers=True, dots=[tuple(v) for s in some for v in s]))

    def _print(self):
        cm = self.paper_cm[0]
        out = [Step("Print the pattern", f"Use One file… → Full-size template to get the pattern at true size ({cm:g} × {cm:g} cm). Print it at 100%, "
                    "then lay it on your paper and clip the two together. A sheet too large for your printer can be printed in "
                    "tiles, or print it smaller and use a smaller square.", "cp", {"colour": True})]
        names = {0: "Crease the upright and level lines", 1: "Crease the 45° lines", 2: "Crease the other slants"}
        for fam, name in names.items():
            some = [s for s in self.lines if self._family(s) == fam]
            if not some:
                continue
            n = max(1, round(len(some) / (4 * BATCH)))
            step = math.ceil(len(some) / n)
            for i in range(n):
                out.append(Step(name if n == 1 else f"{name} ({i + 1} of {n})",
                                "Score each blue dashed line over the print with a ruler and an empty ballpoint, so it marks the sheet "
                                "below. Then lift the print off, fold on each mark and unfold.",
                                "cp", {"now": some[i * step:(i + 1) * step], "old": some[:i * step], "plain": True}))
        return out

    def _ruler(self):
        cm = self.paper_cm[0]
        name = {}

        def number(v):
            key = (round(float(v[0]), 6), round(float(v[1]), 6))
            return name.setdefault(key, len(name) + 1)

        def place(v):
            x, y = float(v[0]) * cm, float(v[1]) * cm
            return f"{x:.1f} across, {y:.1f} up"

        def extra(some):
            marks = {number(v): (tuple(v), str(number(v))) for s in some for v in s}
            return dict(marks=[marks[k] for k in sorted(marks)])

        def describe(s):
            return f"{number(s[0])} ({place(s[0])})  to  {number(s[1])} ({place(s[1])})"
        return self._batches(self.lines, "Mark and crease", f"Distances are in cm on your {cm:g} cm square: from the left edge, then up from the "
                             "bottom edge. Pencil a small dot for each, then crease from dot to dot.", describe, extra)

    def fold_data(self):
        """The crease pattern in the open FOLD format."""
        P = self.pattern.points
        return {"file_spec": 1.1, "file_creator": "Foldwright", "file_classes": ["singleModel"], "frame_classes": ["creasePattern"],
                "vertices_coords": [[float(x), float(y)] for x, y in P],
                "edges_vertices": [[a, b] for a, b, _ in self.pattern.edges],
                "edges_assignment": [mv for _, _, mv in self.pattern.edges],
                "faces_vertices": [list(map(int, f)) for f in (self.solved.folded.faces if self.solved else [])]}


def find_plans(job, progress=None, found=None):
    """All ways to fold a drawn pattern.  `found` is called with each as soon as it is ready."""
    pattern, paper, one = job["pattern"], job["paper"], job.get("one_colour", False)
    if len(pattern) < 1:
        raise FigureError("Draw some folds first, or open a picture of a crease pattern.")
    plans = []

    def add(*args, **kw):
        plans.append(PatternPlan(*args, paper_cm=paper, one_colour=one, **kw))
        if found:
            found(plans[-1])
        if progress:
            progress(min(1.0, len(plans) / 4))

    def attempt(p, **kw):
        try:
            return Solved(p, **kw), ""
        except FigureError as e:
            return None, str(e)

    ways = lambda p: (["grid"] if p.grid in (4, 8, 16, 32) else []) + ["print", "ruler"]
    solved, left_flat, everything = None, 0, None
    # Grey lines may be folds, or only creases that stay open.  If red and blue alone already make sense,
    # they are taken to stay open (and folding them too is offered as well); otherwise they are folds.
    bare = Pattern([s for s in pattern.segments() if s[2] != "U"], pattern.grid)
    if 0 < len(bare) < len(pattern) and not bare.problems():
        solved, _ = attempt(bare)
        if solved:
            if not broken(pattern):
                everything, _ = attempt(pattern, patience=10.0)
            left_flat, pattern = len(pattern) - len(bare), bare
    if solved is None and not broken(pattern):          # colours that don't add up are for the solver to sort out
        solved, why = attempt(pattern)
    if solved is None and 0 < len(bare) < len(pattern) and not broken(bare):
        solved, _ = attempt(bare)
        if solved:
            left_flat, pattern = len(pattern) - len(bare), bare
    if solved is None:
        fixed, added = repair(pattern)
        if added and not broken(fixed):
            got, _ = attempt(fixed)
            if got:
                add(f"With {added} line{'s' * (added != 1)} added", ways(fixed)[0], got.pattern, got,
                    note=f"The app added {added} line{'s' * (added != 1)} so that every point can lie flat. Check against your picture.")
        add("As the picture has it", "print", pattern, None,
            note="Can't be checked or previewed as it is. Fix the marked points for a full guide.")
        return plans
    said = []
    if solved.changed:
        said.append(f"{solved.changed} fold{'s' * (solved.changed != 1)} turned from the picture's colour, so it lies flat.")
    if left_flat:
        said.append("Grey lines left unfolded.")
    for way in ways(solved.pattern):
        add(WAYS[way][0], way, solved.pattern, solved, note=" ".join(said))
    first = ways(solved.pattern)[0]
    if everything:
        add("Grey lines folded too", ways(everything.pattern)[0], everything.pattern, everything,
            note="If the grey lines in your picture are folds and not only creases.")
    other, _ = attempt(pattern, outside="back", patience=10.0)
    if other and solved.front - other.front > .08:
        add("Layers the other way", first, other.pattern, other, note="The same folds, stacked so that more of the back colour shows.")
    free, _ = attempt(pattern, free=True, patience=10.0)
    if free and free.front > solved.front + .1:
        changed = sum(a[2] != b[2] for a, b in zip(free.pattern.edges, solved.pattern.edges))
        add("More of the front colour", first, free.pattern, free,
            note=f"{changed} folds reversed to show more front colour. Not the designer's layout.")
    return plans


# ------------------------------------------------------------------ pictures

def sheet(p, rect, plan, data, u=1.0, thumb=False):
    """The open sheet.  data: colour (all folds), now and old (lines), dots, marks, bad (points), grid, numbers, plain."""
    G = plan.G
    fr = Frame(rect, (0, 0), (G, G), 6 * u if thumb else 28 * u)
    p.setPen(pen(INK, 1.6 * u))
    p.setBrush(tint(PAPER["front"], .86))
    p.drawPolygon(fr.poly([(0, 0), (G, 0), (G, G), (0, G)]))
    if data.get("grid") and plan.gridded:
        p.setPen(pen(QColor("#B7BECA"), .7 * u))
        for q in range(1, G):
            p.drawLine(fr((q, 0)), fr((q, G)))
            p.drawLine(fr((0, q)), fr((G, q)))
    if data.get("colour"):
        for a, b, mv, _ in plan.creases:
            p.setPen(pen({"M": MOUNTAIN, "V": VALLEY}[mv], (1.0 if thumb else 1.8 if len(plan.creases) < 150 else 1.3) * u, mv))
            p.drawLine(fr(a), fr(b))
    for s in data.get("old", ()):
        p.setPen(pen(SOFT, 1.1 * u))
        p.drawLine(fr(s[0] * G), fr(s[1] * G))
    for s in data.get("now", ()):
        p.setPen(pen(VALLEY, (2.0 if data.get("plain") else 3.0) * u, "V"))
        p.drawLine(fr(s[0] * G), fr(s[1] * G))
    if thumb:
        return
    if data.get("numbers") and plan.gridded:
        draw._numbers(p, fr, G, 1, u)
    for v in data.get("dots", ()):
        p.setPen(Qt.NoPen)
        p.setBrush(INK)
        p.drawEllipse(fr((v[0] * G, v[1] * G)), 4 * u, 4 * u)
    for v, text in data.get("marks", ()):
        at = fr((v[0] * G, v[1] * G))
        draw._chip(p, at, text, u * .85, WHITE, INK)
    for v in data.get("bad", ()):
        q = plan.pattern.points[v]
        p.setPen(pen(QColor("#E8890C"), 2.6 * u))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(fr((q[0] * G, q[1] * G)), 9 * u, 9 * u)


def flat(p, rect, plan, below=False, u=1.0, thumb=False):
    """The paper with every fold closed, as seen from above or from the other side."""
    s, folded = plan.solved.stack, plan.solved.folded
    G = plan.G
    P = s.points * G
    if below:
        P = P * [-1, 1]
    fr = Frame(rect, P.min(0), P.max(0), 6 * u if thumb else 30 * u)
    seen = s.seen(below)
    for loop, (f, layers) in zip(s.cells, seen):
        if f < 0:
            continue
        front = bool(folded.flipped[f]) == below
        c = PAPER["front" if front or plan.one_colour else "back"]
        k = max(.8, 1.02 - .014 * min(layers, 14))
        c = QColor(*(min(255, int(v * k)) for v in (c.red(), c.green(), c.blue())))
        p.setPen(pen(c, .8))
        p.setBrush(c)
        p.drawPolygon(fr.poly(P[loop]))
    for (a, b), cells in s.beside.items():
        faces = [seen[c][0] for c in cells]
        if len(faces) == 1:
            p.setPen(pen(INK, (1.2 if thumb else 1.8) * u))
        elif faces[0] != faces[1]:
            p.setPen(pen(QColor(70, 56, 30, 200), (.8 if thumb else 1.2) * u))
        else:
            continue
        p.drawLine(fr(P[a]), fr(P[b]))


def step(p, rect, plan, s, u=1.0):
    if s.kind == "cp":
        sheet(p, rect, plan, s.data, u)
    else:
        flat(p, rect, plan, s.data.get("below", False), u)
