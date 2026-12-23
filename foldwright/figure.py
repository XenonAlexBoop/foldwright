"""The editable stick figure: free strokes become joints and limbs that always form a tree."""
from __future__ import annotations

import copy
import math

import numpy as np

from .shapes import simplify

SNAP = 24.0


class Figure:
    """Coordinates are canvas units with y pointing down."""

    def __init__(self):
        self.nodes = {}         # id -> [x, y, radius]
        self.edges = []         # [a, b]
        self.names = {}
        self.flip = set()       # tips that show the back colour
        self.tags = {}          # bone (a, b), a < b -> [role or None, how much thicker than usual]
        self.kind = "auto"      # what the whole drawing is, see roles.KINDS
        self.twins = []         # pairs of tips the person set
        self.alone = set()      # tips the person keeps on the axis
        self._next = 0

    # -- basics
    def _add(self, x, y, r=0.0):
        self._next += 1
        self.nodes[self._next] = [float(x), float(y), float(r)]
        return self._next

    def neighbours(self, n):
        return [b if a == n else a for a, b in self.edges if n in (a, b)]

    def component(self, n):
        seen, stack = {n}, [n]
        while stack:
            for m in self.neighbours(stack.pop()):
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        return seen

    def chain(self, n):
        """Bones from tip n to the next junction."""
        out, prev = [], None
        while True:
            nxt = [m for m in self.neighbours(n) if m != prev]
            if len(nxt) != 1 or len(out) > len(self.edges):
                return out
            out.append(tuple(sorted((n, nxt[0]))))
            prev, n = n, nxt[0]
            if len(self.neighbours(n)) != 2:
                return out

    def tips(self):
        return [n for n in self.nodes if len(self.neighbours(n)) == 1]

    def _on_bone(self, e, p):
        a, b = np.array(self.nodes[e[0]][:2]), np.array(self.nodes[e[1]][:2])
        d = b - a
        t = float(np.clip((np.subtract(p, a) @ d) / (d @ d + 1e-12), 0, 1))
        q = a + t * d
        return float(np.linalg.norm(q - p)), t, q

    def node_at(self, p, reach=SNAP):
        best = None
        for n, (x, y, r) in self.nodes.items():
            d = max(0.0, math.hypot(x - p[0], y - p[1]) - r)
            if d <= reach and (best is None or d < best[0]):
                best = (d, n)
        return best[1] if best else None

    def bone_at(self, p, reach=SNAP):
        best = None
        for e in self.edges:
            d, t, q = self._on_bone(e, p)
            if d <= reach and (best is None or d < best[0]):
                best = (d, e, q)
        return best[1:] if best else None

    def _split(self, e, q):
        for n in e:
            if math.hypot(self.nodes[n][0] - q[0], self.nodes[n][1] - q[1]) < 6:
                return n
        n = self._add(*q)
        tag = self.tags.pop(tuple(sorted(e)), None)
        if tag:                                         # both halves stay what they were
            for m in e:
                self.tags[tuple(sorted((m, n)))] = list(tag)
        self.edges.remove(e)
        self.edges += [[e[0], n], [n, e[1]]]
        return n

    def _anchor(self, p, avoid=(), reach=SNAP):
        """Existing joint near p, making one on a limb if needed."""
        n = self.node_at(p, reach * .7)
        if n is not None and n not in avoid:
            return n
        hit = self.bone_at(p, reach)
        if hit and not set(hit[0]) & set(avoid):
            return self._split(*hit)
        n = self.node_at(p, reach)
        return n if n not in avoid else None

    # -- drawing
    def add_stroke(self, points):
        """Add a freehand stroke.  Returns True if it changed the figure."""
        P = np.asarray(points, float)
        if len(P) < 2:
            return False
        length = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        if length < 14:
            return False
        x, y = P[:, 0], P[:, 1]
        loop = abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2
        if np.linalg.norm(P[0] - P[-1]) < 0.25 * length and loop > 0.045 * length ** 2:
            c = (P.max(0) + P.min(0)) / 2               # a round head
            r = float(np.linalg.norm(P - c, axis=1).mean())
            old = set(self.nodes)
            n = None
            if old:
                near = min(old, key=lambda k: abs(math.hypot(self.nodes[k][0] - c[0], self.nodes[k][1] - c[1]) - r))
                if math.hypot(self.nodes[near][0] - c[0], self.nodes[near][1] - c[1]) < r * 1.9 + SNAP:
                    n = near
            head = self._add(*c, r)
            if n is not None:
                self.edges.append([n, head])
            return True
        S = simplify(P, 9.0)
        old_edges = [list(e) for e in self.edges]
        old_nodes = set(self.nodes)
        start = self._anchor(S[0]) if old_nodes else None
        end = self._anchor(S[-1]) if old_nodes else None
        if start is not None and end is not None and end in self.component(start):
            end = None                                  # would close a loop
        ids = [start if start is not None else self._add(*S[0])]
        ids += [self._add(*p) for p in S[1:-1]]
        ids.append(end if end is not None else self._add(*S[-1]))
        new = [[a, b] for a, b in zip(ids, ids[1:]) if a != b]
        self.edges += new
        if old_edges:                                   # join where the stroke crosses other limbs
            changed = True
            while changed:
                changed = False
                mine = self.component(ids[1])
                for e in [e for e in self.edges if e[0] in mine]:
                    for f in [f for f in self.edges if f[0] not in mine]:
                        q = self._cross(e, f)
                        if q is not None:
                            a, b = self._split(e, q), self._split(f, q)
                            self._fuse(a, b)
                            changed = True
                            break
                    if changed:
                        break
        return True

    def _fuse(self, a, b):
        self.nodes[a][2] = max(self.nodes[a][2], self.nodes[b][2])
        self.edges = [[a if n == b else n for n in e] for e in self.edges]
        self.edges = [e for e in self.edges if e[0] != e[1]]
        del self.nodes[b]

    def _cross(self, e, f):
        a, b, c, d = (np.array(self.nodes[n][:2]) for n in (*e, *f))
        r, s = b - a, d - c
        den = r[0] * s[1] - r[1] * s[0]
        if abs(den) < 1e-9:
            return None
        w = c - a
        t = (w[0] * s[1] - w[1] * s[0]) / den
        u = (w[0] * r[1] - w[1] * r[0]) / den
        return a + t * r if 0 <= t <= 1 and 0 <= u <= 1 else None

    def erase_at(self, p):
        n = self.node_at(p, 10)
        if n is not None and self.nodes[n][2] == 0 and len(self.neighbours(n)) > 1:
            n = None
        if n is not None:
            self.edges = [e for e in self.edges if n not in e]
            del self.nodes[n]
        else:
            hit = self.bone_at(p, 14)
            if not hit:
                return False
            self.edges.remove(hit[0])
        for k in list(self.nodes):
            if not self.neighbours(k) and self.nodes[k][2] == 0:
                del self.nodes[k]
        self.names = {k: v for k, v in self.names.items() if k in self.nodes}
        self.flip &= set(self.nodes)
        left = {tuple(sorted(e)) for e in self.edges}
        self.tags = {k: v for k, v in self.tags.items() if k in left}
        self.alone &= set(self.nodes)
        self.twins = [t for t in self.twins if t[0] in self.nodes and t[1] in self.nodes]
        return True

    # -- output
    def joined(self):
        """Copy with separate pieces connected at their closest points."""
        g = copy.deepcopy(self)
        while g.nodes:
            comp = g.component(next(iter(g.nodes)))
            rest = [n for n in g.nodes if n not in comp]
            if not rest:
                break
            best = None
            for side, other in ((comp, rest), (rest, comp)):
                other = set(other)
                for n in side:
                    p = np.array(g.nodes[n][:2])
                    for m in other:
                        d = math.hypot(*(p - g.nodes[m][:2])) - g.nodes[m][2]
                        if best is None or d < best[0] - 1e-6:
                            best = (d, n, m, None)
                    for e in g.edges:
                        if e[0] in other:
                            d, _, q = g._on_bone(e, p)
                            if best is None or d < best[0] - 1e-6:
                                best = (d, n, e, q)
            _, n, target, q = best
            m = g._split(target, q) if q is not None else target
            g.edges.append([n, m])
        return g

    def tree_input(self):
        g = self.joined()
        return {n: (x, -y, r) for n, (x, y, r) in g.nodes.items()}, [tuple(e) for e in g.edges], g.names

    def to_json(self):
        return {"nodes": {str(k): v for k, v in self.nodes.items()}, "edges": self.edges,
                "names": {str(k): v for k, v in self.names.items()}, "flip": sorted(self.flip), "twins": self.twins, "alone": sorted(self.alone),
                "tags": [[a, b, *v] for (a, b), v in self.tags.items()], "kind": self.kind}

    @classmethod
    def from_json(cls, d):
        g = cls()
        g.nodes = {int(k): [float(c) for c in v] for k, v in d["nodes"].items()}
        g.edges = [[int(a), int(b)] for a, b in d["edges"]]
        if any(n not in g.nodes for e in g.edges for n in e):
            raise ValueError("damaged drawing")
        g.names = {int(k): str(v) for k, v in d.get("names", {}).items()}
        g.flip = {int(k) for k in d.get("flip", [])}
        g.twins = [[int(a), int(b)] for a, b in d.get("twins", [])]
        g.kind = str(d.get("kind", "auto"))
        bones = {tuple(sorted(e)) for e in g.edges}
        for a, b, role, size in d.get("tags", []):
            if tuple(sorted((a, b))) in bones:
                g.tags[tuple(sorted((int(a), int(b))))] = [role, min(4.0, max(.25, float(size)))]
        for n, size in d.get("thick", {}).items():      # drawings saved by version 4.5
            for e in g.chain(int(n)):
                g.tags[e] = [None, min(4.0, max(.25, float(size)))]
        g.alone = {int(k) for k in d.get("alone", [])}
        g._next = max(g.nodes, default=0)
        return g


def _make(nodes, edges, names, kind="auto"):
    return Figure.from_json({"nodes": {k: (list(v) + [0])[:3] for k, v in nodes.items()}, "edges": edges, "names": names, "kind": kind})


FIGURES = {
    "T. rex": _make({1: (-251, -128), 2: (-195, -124), 3: (-232, -105), 4: (-194, -140), 5: (-172, -139), 6: (-186, -123), 7: (-143, -120), 8: (-117, -59), 9: (-129, -60), 10: (-150, -60), 11: (-159, -49), 12: (-169, -42), 13: (-174, -39), 14: (-162, -32), 15: (-152, -36), 16: (-130, -46), 17: (-129, -31), 18: (-139, -20), 19: (-128, -16), 20: (-117, -19), 21: (12, -31), 22: (69, -5), 23: (251, 38), 24: (-39, 8), 25: (-6, 58), 26: (21, 53), 27: (5, 104), 28: (-24, 110), 29: (-45, 115), 30: (-21, 125), 31: (-4, 141), 32: (5, 7), 33: (39, 48), 34: (59, 44), 35: (49, 97), 36: (25, 104), 37: (37, 113), 38: (31, 122), 39: (56, 138)},
                    [[1, 2], [2, 6], [3, 6], [4, 6], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12], [12, 13], [11, 14], [11, 15], [8, 16], [16, 17], [17, 18], [17, 19], [17, 20], [8, 21], [21, 22], [22, 23], [21, 24], [24, 25], [25, 26], [26, 27], [27, 28], [28, 29], [27, 30], [27, 31], [21, 32], [32, 33], [33, 34], [34, 35], [35, 36], [35, 37], [37, 38], [35, 39]],
                    {}),
    "Mantis": _make({1: (-243, -114), 2: (-198, -93), 3: (-120, -57), 4: (15, 7), 5: (233, 110), 6: (-241, -73), 7: (-210, -139), 8: (-80, 14), 9: (-163, 15), 10: (-210, -50), 11: (-40, -70), 12: (-92, -135), 13: (-173, -130), 14: (-38, 53), 15: (-125, 58), 16: (-160, 89), 17: (17, -63), 18: (-35, -133), 19: (-34, -180), 20: (32, 93), 21: (60, 162), 22: (28, 200), 23: (91, -35), 24: (163, -57), 25: (172, -106), 26: (189, 175), 27: (256, 34)},
                    [[1, 2], [2, 3], [3, 4], [4, 5], [2, 6], [2, 7], [3, 8], [8, 9], [9, 10], [3, 11], [11, 12], [12, 13], [4, 14], [14, 15], [15, 16], [4, 17], [17, 18], [18, 19], [4, 20], [20, 21], [21, 22], [4, 23], [23, 24], [24, 25], [4, 26], [4, 27]],
                    {1: 'head', 5: 'abdomen'}, "insect"),
    "Person": _make({1: (0, 60), 2: (0, -70), 3: (0, -135, 32), 4: (-75, -20), 5: (-120, 30), 6: (75, -20), 7: (120, 30),
                     8: (-55, 200), 9: (55, 200)},
                    [[1, 2], [2, 3], [2, 4], [4, 5], [2, 6], [6, 7], [1, 8], [1, 9]],
                    {3: "head", 5: "left arm", 7: "right arm", 8: "left leg", 9: "right leg"}),
    "Dog": _make({1: (-90, -10), 2: (90, -10), 3: (135, -85), 4: (195, -75), 5: (-165, -70), 6: (-115, 110), 7: (-65, 110),
                  8: (70, 110), 9: (118, 110)},
                 [[1, 2], [2, 3], [3, 4], [1, 5], [1, 6], [1, 7], [2, 8], [2, 9]],
                 {4: "head", 5: "tail", 6: "back leg 1", 7: "back leg 2", 8: "front leg 1", 9: "front leg 2"}),
    "Bird": _make({1: (0, 0), 2: (0, -75), 3: (45, -120), 4: (-190, -40), 5: (190, -40), 6: (0, 130)},
                  [[1, 2], [2, 3], [1, 4], [1, 5], [1, 6]],
                  {3: "head", 4: "left wing", 5: "right wing", 6: "tail"}),
    "Lizard": _make({1: (0, -70), 2: (0, 40), 3: (0, -150), 4: (-85, -115), 5: (85, -115), 6: (-85, 85), 7: (85, 85),
                     8: (0, 130), 9: (60, 210)},
                    [[1, 2], [1, 3], [1, 4], [1, 5], [2, 6], [2, 7], [2, 8], [8, 9]],
                    {3: "head", 4: "front left leg", 5: "front right leg", 6: "back left leg", 7: "back right leg", 9: "tail"}),
}


def _flip(points, s, dx, dy):
    return [(dx + x * s, dy - y * s) for x, y in points]


SHAPES = {
        "Shark": [[(-216, 29), (-173, 23), (-145, 14), (-170, 9), (-208, 7), (-197, -7), (-205, -5), (-186, -19),
        (-160, -29), (-141, -33), (-80, -34), (-54, -31), (-23, -32), (76, -56), (63, -48), (48, -32), (106, -33),
        (139, -27), (158, -26), (179, -29), (217, -39), (196, -23), (184, -9), (183, -3), (184, 13), (191, 35), (182,
        25), (174, 8), (164, 3), (151, 2), (91, 26), (32, 35), (-73, 40), (-121, 36), (-186, 36)], [(-18, -53), (-34,
        -45), (-45, -34), (-47, -28), (-47, -7), (-43, 1), (-18, -5), (-24, -28), (-24, -41)], [(-50, 4), (-50, 11),
        (-38, 24), (-8, 43), (15, 52), (37, 56), (36, 53), (16, 42), (0, 28), (-11, 13), (-16, -1)]],
        "Wolf": [[(-59, -21), (-12, -26), (71, -24), (92, -18), (110, -11), (123, 1), (123, 9), (117, 20), (102, 31),
        (40, 38), (-11, 50), (-50, 46), (-69, 41), (-87, 31), (-98, 18), (-102, 7), (-99, -7), (-91, -15), (-74,
        -20)], [(-154, -119), (-141, -89), (-125, -91), (-112, -77), (-104, -58), (-104, -36), (-98, -19), (-92, -14),
        (-102, 6), (-119, -18), (-133, -31), (-160, -25), (-176, -25), (-176, -34), (-156, -41), (-156, -45), (-201,
        -42), (-214, -46), (-216, -54), (-208, -64), (-174, -70), (-157, -78), (-167, -96), (-167, -103), (-158, -93),
        (-148, -88)], [(-67, 18), (-50, 46), (-48, 66), (-55, 92), (-68, 106), (-75, 108), (-75, 102), (-62, 88),
        (-61, 74), (-70, 46)], [(-59, 9), (-46, 11), (-38, 74), (-40, 106), (-49, 116), (-65, 116), (-66, 112), (-51,
        103), (-49, 89), (-51, 79), (-65, 43)], [(78, 5), (67, 8), (63, 15), (61, 35), (82, 55), (82, 73), (67, 80),
        (67, 84), (71, 86), (88, 76), (96, 59), (96, 23), (89, 7)], [(102, 0), (89, 1), (82, 13), (77, 28), (77, 40),
        (84, 50), (104, 54), (96, 76), (92, 96), (82, 94), (75, 96), (74, 101), (82, 105), (108, 105), (116, 89),
        (124, 56), (123, 45), (112, 25), (108, 9)], [(112, -7), (129, -31), (139, -40), (153, -42), (169, -34), (180,
        -22), (185, -11), (191, 13), (197, 25), (212, 40), (218, 56), (215, 68), (201, 75), (183, 73), (175, 65),
        (172, 31), (166, 10), (160, 1), (145, -9), (129, -9)]],
    "Dinosaur": _flip([(0, 0), (1, 0), (1.2, 2), (3, 2.1), (3.1, 0), (4, 0), (4.2, 2.5), (7, 4), (4, 4), (3, 4.2), (1, 4),
                       (.5, 6.5), (-1.5, 7), (-1.7, 6), (-.3, 5.7), (-.6, 3)], 52, -138, 182),
    "Starfish": [(math.sin(k * math.pi / 5) * r, -math.cos(k * math.pi / 5) * r + 10)
                 for k in range(10) for r in [190 if k % 2 == 0 else 72]],
    "Gingerbread": _flip([(-1, 0), (-.2, 0), (0, 2), (.2, 0), (1, 0), (.7, 3), (2.5, 3.2), (2.5, 4), (.6, 4), (.5, 4.4),
                          (.8, 5), (.4, 5.8), (-.4, 5.8), (-.8, 5), (-.5, 4.4), (-.6, 4), (-2.5, 4), (-2.5, 3.2), (-.7, 3)],
                         66, 0, 190),
    "House": _flip([(0, 0), (4, 0), (4, 3), (2, 5), (0, 3)], 72, -144, 180),
}
