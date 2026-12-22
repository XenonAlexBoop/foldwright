"""Turns a chosen design into an ordered list of steps with text and a drawing recipe."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .shapes import fold_behind, simplify

LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


@dataclass
class Step:
    title: str
    text: str
    kind: str                   # pattern, layers, collapse, base, pose
    data: dict = field(default_factory=dict)


class Plan:
    """One option on the Choose page, with its steps."""

    def __init__(self, paper_cm, trim=False):
        self.paper_cm = paper_cm
        self.paper = (1.0, paper_cm[1] / paper_cm[0])
        self.trim = trim

    def cm(self, d):
        return f"{d * self.paper_cm[0]:.1f} cm"

    def near(self, p):
        """Describe where a paper point is, for someone holding a ruler."""
        W, H = self.paper
        x, y = max(0, p[0]), max(0, p[1])
        e = 0.0025
        lr = "on the left edge" if x < e else "on the right edge" if x > W - e else None
        bt = "on the bottom edge" if y < e else "on the top edge" if y > H - e else None
        if lr and bt:
            return f"the {bt.split()[2]} {lr.split()[2]} corner of the paper"
        if lr:
            return f"{lr}, {self.cm(y)} up from the bottom"
        if bt:
            return f"{bt}, {self.cm(x)} from the left"
        return f"{self.cm(x)} from the left, {self.cm(y)} up from the bottom"

    def _excess(self, polygon, noun):
        """Steps that bring the sheet down to a convex polygon."""
        W, H = self.paper
        folds = fold_behind(polygon, self.paper)
        if not folds:
            return []
        if self.trim:
            return [Step("Cut off the extra paper", f"Cut along the {noun}. The grey areas are not used.",
                         "pattern", {"trim": True, "show": set()})]
        out = []
        for k, (before, a, b, after) in enumerate(folds):
            out.append(Step(f"Fold the extra paper behind ({k + 1} of {len(folds)})",
                            "Mountain-fold along the dashed line, so the shaded part goes to the back. "
                            + ("Fold every layer together. " if len(before) > 1 else "")
                            + ("The front now shows only the shape you need." if k == len(folds) - 1 else ""),
                            "layers", {"before": before, "after": after, "a": a, "b": b, "target": polygon}))
        return out


class OutlinePlan(Plan):
    """Fold the sheet's edges behind until the shape's outline is left."""

    def __init__(self, fit, paper_cm, trim=False):
        super().__init__(paper_cm, False)
        self.fit = fit
        self.title = "Outline fold"
        n = len(fit["steps"])
        self.why = "Fold the edges behind until the outline is left. The easiest option, but it can't make notches or gaps."
        self.stats = [f"{n} folds", f"{fit['match'] * 100:.0f}% match to your outline", "Easy"]
        self.steps = [Step("Start with the coloured side facing you",
                           f"You need a sheet of {paper_cm[0]:g} × {paper_cm[1]:g} cm. The line shows the shape you are heading for.",
                           "layers", {"before": fit["steps"][0][0] if fit["steps"] else [], "after": None, "a": None, "b": None,
                                      "target": fit["polygon"]})]
        self.steps += self._excess(fit["polygon"], "outline")
        for s in self.steps[1:]:
            s.title = s.title.replace("the extra paper", "an edge")
        last = self.steps[-1].data
        final = last["after"] or last["before"]
        note = ("It matches your drawing closely." if fit["match"] > .9 else
                "Hollows in the outline are bridged by a straight edge. Make small pleats or reverse folds there if you want them.")
        self.steps.append(Step("Finished outline", f"Turn it over to check the back is flat. {note}", "layers",
                               {"before": final, "after": None, "a": None, "b": None, "target": fit["polygon"], "done": True}))


class BasePlan(Plan):
    """A uniaxial base from the crease-pattern engine."""

    def __init__(self, cp, paper_cm, trim=False):
        super().__init__(paper_cm, trim)
        self.cp, self.tree = cp, cp.tree
        self.title, self.why = cp.title, cp.why
        self._frames = None
        t = self.tree
        self.letter = {n: LETTERS[i] for i, n in enumerate(t.leaves)}
        self.vert = {i: int(np.argmin(np.linalg.norm(cp.flat - c, axis=1))) for i, c in enumerate(cp.corners)}
        label = {v: self.letter[t.leaves[i]] for i, v in self.vert.items()}
        # number the interior points where creases meet
        degree = {}
        for c in cp.creases:
            for v in (c["a"], c["b"]):
                degree[v] = degree.get(v, 0) + 1
        rim = {v for e, (m, _) in cp.edges.items() if m == "B" for v in e}
        inner = [v for v in degree if v not in rim]
        inner.sort(key=lambda v: (-round(cp.flat[v][1], 2), cp.flat[v][0]))
        for k, v in enumerate(inner):
            label[v] = str(k + 1)
        self.label, self.rim = label, rim
        n = len(cp.creases)
        self.level = "Beginner" if n <= 8 else "Medium" if n <= 24 else "Hard" if n <= 55 else "Very hard"
        self.stats = [f"{n} creases", f"longest limb {self.cm(max(e.length for e in t.limbs) * cp.scale)}", self.level]
        self.steps = self._steps()

    def tip(self, n):
        return f"{self.letter[n]} ({self.tree.name(n)})" if self.tree.name(n) else self.letter[n]

    def frames(self):
        if self._frames is None:
            self._frames = self.cp.collapse_frames()
        return self._frames

    def _side(self, v):
        """Position of a rim point along the polygon side it is on."""
        cp, n = self.cp, len(self.cp.corners)
        p = cp.flat[v]
        for i in range(n):
            a, b = cp.corners[i], cp.corners[(i + 1) % n]
            d = b - a
            L = np.linalg.norm(d)
            s = (p - a) @ d / L
            if abs(d[0] * (p - a)[1] - d[1] * (p - a)[0]) / L < 1e-5 and -1e-6 < s < L + 1e-6:
                A, B = self.letter[self.tree.leaves[i]], self.letter[self.tree.leaves[(i + 1) % n]]
                return f"on side {A}–{B}, {self.cm(s)} from {A}"
        return ""

    def _steps(self):
        cp, t = self.cp, self.tree
        n = len(cp.corners)
        L = self.letter
        out = [Step("What you are going to fold",
                    f"Use a sheet of {self.paper_cm[0]:g} × {self.paper_cm[1]:g} cm, coloured side up. Thin, strong paper works best. "
                    "Red dash-dot lines are mountain folds (the crease points up at you). Blue dashed lines are valley folds "
                    "(the crease points away).\n\nTip: print the full-size template from the Save menu and you can skip the measuring.",
                    "pattern", {"show": set(range(len(cp.creases))), "labels": "corners"})]
        rows = "\n".join(f"•  {self.tip(l)}: {self.near(cp.corners[i])}" for i, l in enumerate(t.leaves))
        out.append(Step("Mark the corners", "Make a small pencil mark at each lettered point. Each one becomes the tip of a limb.\n" + rows,
                        "pattern", {"show": set(), "labels": "corners", "marks": [self.vert[i] for i in range(n)]}))
        out += self._excess(cp.corners, "outer line")

        shown = set()

        def crease_step(title, text, idx, **data):
            nonlocal shown
            idx = set(idx) - shown
            if not idx:
                return
            out.append(Step(title, text, "pattern", {"show": set(shown), "now": idx, "labels": "all", **data}))
            shown |= idx

        corners = set(self.vert.values())
        C = list(enumerate(cp.creases))
        diag = [k for k, c in C if c["role"] == "gusset" and c["a"] in corners and c["b"] in corners]
        if diag:
            txt = "; ".join(f"{self.label[C[k][1]['a']]} to {self.label[C[k][1]['b']]}" for k in diag)
            crease_step("Fold the long diagonals", f"Valley-fold and unfold: {txt}. Bring one letter's side of the paper over so the "
                        "crease runs exactly through both points.", diag)
        for i, leaf in enumerate(t.leaves):
            v = self.vert[i]
            idx = [k for k, c in C if c["role"] == "ridge" and v in (c["a"], c["b"])]
            pairs = [(L[t.leaves[a]], L[t.leaves[b]]) for q, a, b in cp.rules if q == i]
            me = L[leaf]
            how = " Then ".join(f"lay line {me}–{a} on top of line {me}–{b}." for a, b in pairs)
            ends = [self.label.get(c["b"] if c["a"] == v else c["a"]) for k, c in C if k in idx]
            stop = ", ".join(e for e in ends if e)
            crease_step(f"Halve corner {self.tip(leaf)}",
                        f"{how[:1].upper() + how[1:]} Crease only the part from {me}"
                        + (f" to point {stop}" if stop else " as far as the red line shows") + ", then unfold. These are mountain folds.", idx)
        inner = [k for k, c in C if c["role"] in ("ridge", "gusset") and k not in shown]
        inner.sort(key=lambda k: -cp.fold[[C[k][1]["a"], C[k][1]["b"]]][:, 2].min())
        inner = inner[::-1]
        size = 4
        for q in range(0, len(inner), size):
            part = inner[q:q + size]
            words = []
            for k in part:
                c = C[k][1]
                a, b = self.label.get(c["a"], "the edge"), self.label.get(c["b"], "the edge")
                words.append(f"•  {'mountain' if c['mv'] == 'M' else 'valley'} fold from {a} to {b}")
            more = f" ({q // size + 1} of {-(-len(inner) // size)})" if len(inner) > size else ""
            crease_step("Connect the inner points" + more,
                        "Crease only between the two points each time, then unfold. Scoring along a ruler with an empty pen helps.\n"
                        + "\n".join(words), part)
        nodes = []
        for k, c in C:
            if c["role"] == "hinge" and c["node"] not in nodes:
                nodes.append(c["node"])
        for j, node in enumerate(nodes):
            idx = [k for k, c in C if c["role"] == "hinge" and c["node"] == node]
            spots = []
            for k in idx:
                for v in (C[k][1]["a"], C[k][1]["b"]):
                    if v in self.rim and v not in corners and self._side(v) not in spots:
                        spots.append(self._side(v))
            near = [self.tip(x) for x, _ in t.adj[node] if x in L]
            who = " and ".join([", ".join(near[:-1]), near[-1]] if len(near) > 1 else near) or "the body"
            crease_step(f"Joint {j + 1}: where {who} bend" + ("s" if len(near) < 2 else ""),
                        "These creases meet the edge at a right angle. Fold the edge back along itself so the crease passes through "
                        "the mark, then unfold. Start points:\n" + "\n".join(f"•  {s}" for s in spots)
                        + ("\nThe grey lines stay flat in this pose. Crease them lightly." if any(C[k][1]["mv"] == "F" for k in idx) else ""),
                        idx, dots=[v for k in idx for v in (C[k][1]["a"], C[k][1]["b"]) if v in self.rim])
        out.append(Step("Sharpen every crease", "Go over the whole pattern once more. Pinch each red line so it points up at you, "
                        "and each blue line so it points away. Good creases do most of the work in the next step.",
                        "pattern", {"show": set(range(len(cp.creases))), "labels": "none"}))
        out.append(Step("Collapse: start all corners together",
                        "Hold the paper loosely and pinch every corner along its red line at the same time. The middle rises and the "
                        "edges start to pull in. Don't finish one corner before the others.",
                        "collapse", {"from": 0.0, "to": 0.45}))
        out.append(Step("Collapse: bring the edges together",
                        "Keep pushing the edges inwards. The blue lines sink between the limbs. If something fights back, open the paper a "
                        "little and check which crease is pointing the wrong way.", "collapse", {"from": 0.45, "to": 0.85}))
        out.append(Step("Collapse: close the flaps",
                        "Press each limb closed so the rim of the paper lies along your stick figure. This is the finished base. "
                        "It stands up like a fence drawn along the figure.", "collapse", {"from": 0.85, "to": 1.0}))
        flaps, self.halves = [], []
        for k, e in enumerate(t.limbs):
            prof = cp.limb_width(k)
            w = max((z for _, z in prof), default=0)
            tips = [x for x in (e.u, e.v) if x in L]
            halve = max(0, min(2, math.ceil(math.log2(max(w / (e.length * cp.scale * .3), 1)))))
            self.halves.append(halve)
            if tips:
                flaps.append((tips[0], e, w, halve))
        out.append(Step("Find the limbs", "Press the base flat, swinging the flaps to the left or right like pages of a book. You should count these:\n"
                        + "\n".join(f"•  {self.tip(n)}: {self.cm(e.length * cp.scale)} long" for n, e, _, _ in flaps),
                        "base", {}))
        lines = []
        for h in (1, 2):
            who = [self.tip(n) for n, _, _, q in flaps if q == h]
            if any(q == h for q, e in zip(self.halves, t.limbs) if e.u not in L and e.v not in L):
                who.append("the body")
            if who:
                lines.append(f"•  {'once' if h == 1 else 'twice'}: {', '.join(who)}")
        if lines:
            out.append(Step("Make the limbs thinner", "Fold these flaps in half lengthwise, wrapping the layers evenly to both sides:\n"
                            + "\n".join(lines) + "\nThick paper may only allow one.", "pose", {"narrow": True, "bend": False}))
        bends = []
        for k, e in enumerate(t.limbs):
            P = e.points if e.v in L or e.u not in L else e.points[::-1]
            tip = e.v if e.v in L else e.u if e.u in L else None
            S = simplify(P, e.length * .06)
            run = 0.0
            for a, b, c in zip(S, S[1:], S[2:]):
                run += np.linalg.norm(b - a)
                u, w = b - a, c - b
                ang = abs(math.degrees(math.atan2(u[0] * w[1] - u[1] * w[0], u @ w)))
                if ang > 14:
                    bends.append(f"•  {self.tip(tip) if tip else 'the body'}: bend {ang:.0f}°, "
                                 f"{self.cm(min(run, e.length) * cp.scale)} from " + ("where it joins the body" if tip else "one end"))
        out.append(Step("Pose it like your drawing", "Fold each limb out from the body to the angle in the picture."
                        + (" Then add the bends:\n" + "\n".join(bends) if bends else "")
                        + "\n\nYou now have the basic shape. Rounding, feet and faces are up to you.", "pose", {"narrow": True, "bend": True}))
        return out
