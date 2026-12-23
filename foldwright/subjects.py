"""Ready drawings to start from.

Drawn for Foldwright.  The proportions, the joints and the way limbs fan out follow what published
origami designs have in common; see LEARNED.md.  Coordinates: x to the right, y down.
"""
from __future__ import annotations

from .figure import FIGURES, Figure


class _Draft:
    def __init__(self, kind):
        self.d = Figure()
        self.d.kind = kind

    def node(self, p, r=0.0):
        self.d._next += 1
        self.d.nodes[self.d._next] = [float(p[0]), float(p[1]), float(r)]
        return self.d._next

    def path(self, start, points, role=None, size=1.0):
        """A limb from node `start` through `points`; gives back its nodes."""
        out = []
        for p in points:
            n = self.node(p)
            self.d.edges.append([start, n])
            if role or size != 1:
                self.d.tags[tuple(sorted((start, n)))] = [role, size]
            out.append(n)
            start = n
        return out


def _above(kind, axis, limbs):
    """A figure seen from above or from the front.  axis: [(y, role of the piece that ends here)].

    limbs: (index on the axis, right-hand points, role, [(points, role) that branch off its end]).
    """
    g = _Draft(kind)
    line = [g.node((0, axis[0][0]))]
    for y, role in axis[1:]:
        line += g.path(line[-1], [(0, y)], role)
    for at, points, role, *more in limbs:
        for s in (-1, 1):
            tip = g.path(line[at], [(s * x, y) for x, y in points], role)[-1]
            for branch, r in (more[0] if more else ()):
                g.path(tip, [(s * x, y) for x, y in branch], r)
    return g.d


def _beside(kind, back, limbs):
    """A figure seen from the side.  back: [(point, role)] from the rump to the muzzle.

    limbs: (index on the back, points, role), or two point lists for a pair.
    """
    g = _Draft(kind)
    line = [g.node(back[0][0])]
    for p, role in back[1:]:
        line += g.path(line[-1], [p], role)
    for at, points, role in limbs:
        both = points if isinstance(points[0], list) else [points]
        for q in both:
            g.path(line[at], q, role)
    return g.d


def _cat(neck=(125, -50), nose=(178, -42), tail=((-125, -60), (-160, -115)), legs=120, ears=30, length=80, kind="animal", back=-10):
    a, b, h = -length, length, legs
    return _beside(kind, [((a, back), None), ((b, back), "body"), (neck, "neck"), (nose, "head")], [
        (0, list(tail), "tail"),
        (0, [[(a - 34, .42 * h), (a - 14, h)], [(a + 12, .46 * h), (a + 36, h)]], "leg"),
        (1, [[(b - 14, .5 * h), (b - 22, h)], [(b + 26, .48 * h), (b + 20, h)]], "leg"),
        (2, [[(neck[0] - 20, neck[1] - ears)], [(neck[0] + 6, neck[1] - ears - 6)]], "ear")])


SUBJECTS = {
    "Cat": _cat(),
    "Fox": _cat(neck=(118, -48), nose=(192, -28), tail=((-140, -28), (-215, 8)), ears=36, legs=104),
    "Wolf": _cat(neck=(122, -52), nose=(202, -34), tail=((-120, 10), (-150, 62)), ears=30, legs=132),
    "Horse": _cat(neck=(142, -104), nose=(206, -66), tail=((-122, 14), (-140, 86)), ears=38, legs=158),
    "Giraffe": _cat(neck=(132, -196), nose=(186, -176), tail=((-92, 26), (-98, 66)), ears=40, legs=172, length=62),
    "Rabbit": _cat(neck=(74, -62), nose=(118, -46), tail=((-86, -26),), ears=92, legs=84, length=52),
    "Elephant": _beside("animal", [((-88, -20), None), ((78, -28), "body"), ((128, -52), "neck"), ((166, -28), "trunk"), ((186, 84), "trunk")], [
        (0, [(-124, 40)], "tail"),
        (0, [[(-104, 50), (-100, 120)], [(-66, 52), (-56, 120)]], "leg"),
        (1, [[(64, 50), (58, 120)], [(98, 50), (100, 120)]], "leg"),
        (2, [[(74, -96)], [(104, -118)]], "ear")]),
    "Deer": _beside("animal", [((-78, -10), None), ((76, -12), "body"), ((122, -88), "neck"), ((176, -66), "head")], [
        (0, [(-108, -34)], "tail"),
        (0, [[(-108, 62), (-88, 142)], [(-64, 64), (-42, 142)]], "leg"),
        (1, [[(62, 66), (54, 142)], [(100, 62), (94, 142)]], "leg"),
        (2, [[(84, -136), (92, -186)], [(140, -146), (132, -196)]], "horn")]),
    "Spider": _above("insect", [(-62, None), (-28, "head"), (96, "abdomen")], [
        (1, [(52, -92), (74, -196)], "leg"), (1, [(92, -58), (186, -104)], "leg"),
        (1, [(92, 12), (190, 74)], "leg"), (1, [(62, 58), (112, 176)], "leg")]),
    "Scorpion": _above("insect", [(-92, None), (-58, "head"), (-6, "body"), (206, "tail")], [
        (1, [(74, -82), (92, -132)], "arm", [([(62, -198)], "finger"), ([(118, -192)], "finger")]),
        (1, [(82, -34), (150, -56)], "leg"), (2, [(78, 6), (150, 44)], "leg"), (2, [(56, 58), (104, 134)], "leg")]),
    "Beetle": _above("insect", [(-86, None), (-44, "body"), (6, "body"), (142, "abdomen")], [
        (0, [(46, -124), (30, -186)], "horn"),
        (1, [(70, -72), (128, -122)], "leg"), (2, [(82, 12), (156, 46)], "leg"), (2, [(66, 74), (122, 164)], "leg")]),
    "Butterfly": _above("insect", [(-64, None), (-30, "head"), (12, "body"), (92, "abdomen")], [
        (0, [(38, -132)], "horn"), (1, [(188, -128)], "wing"), (2, [(138, 112)], "wing")]),
    "Dragonfly": _above("insect", [(-122, None), (-88, "head"), (-52, "body"), (188, "abdomen")], [
        (1, [(206, -122)], "wing"), (2, [(204, -10)], "wing")]),
    "Crab": _above("insect", [(-46, None), (-8, "body"), (56, "abdomen")], [
        (0, [(92, -82), (84, -136)], "arm", [([(48, -178)], "finger"), ([(112, -184)], "finger")]),
        (1, [(104, -44), (182, -22)], "leg"), (1, [(108, 6), (182, 64)], "leg"), (1, [(82, 52), (132, 142)], "leg")]),
    "Frog": _above("animal", [(-104, None), (-46, "head"), (60, "body")], [
        (1, [(74, -22), (96, -92)], "arm"), (2, [(106, -4), (58, 82), (134, 146)], "leg")]),
    "Turtle": _above("animal", [(-140, None), (-60, "head"), (56, "body"), (104, "tail")], [
        (1, [(74, -88), (126, -58)], "fin"), (2, [(86, 104)], "fin")]),
    "Dragon": _above("animal", [(-226, None), (-166, "head"), (-62, "neck"), (52, "body"), (212, "tail")], [
        (1, [(44, -214)], "horn"), (2, [(200, -126)], "wing"),
        (2, [(78, -6), (92, 56)], "arm"), (3, [(82, 78), (104, 152)], "leg")]),
    "Swan": _above("bird", [(-168, None), (-14, "neck"), (96, "tail")], [
        (1, [(192, -64)], "wing")]),
    "Owl": _above("bird", [(-92, None), (-50, "head"), (52, "body"), (128, "tail")], [
        (0, [(38, -136)], "ear"), (1, [(176, -14)], "wing"), (2, [(52, 124)], "leg")]),
    "Fish": _above("fish", [(-150, None), (-60, "head"), (92, "body")], [
        (1, [(84, 8)], "fin"), (2, [(74, 162)], "fin")]),
    "Dancer": _above("person", [(-150, None), (-92, "head"), (18, "body")], [
        (1, [(84, -122), (112, -206)], "arm"), (2, [(66, 98), (44, 196)], "leg")]),
    "Palm tree": _above("plant", [(190, None), (-30, "branch"), (-132, "branch")], [
        (1, [(92, -112)], "petal"), (1, [(136, -30)], "petal"), (1, [(92, 56)], "petal")]),
}
SUBJECTS.update({k: v for k, v in FIGURES.items()})
