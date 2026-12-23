"""What each limb is: a leg, a wing, a head...  The role decides how thick it gets and how it is posed.

The app guesses the roles of a whole figure from its shape.  Anything the person says wins, and a
limb's twin always follows it.
"""
from __future__ import annotations

import math

import numpy as np

# role: (name in the menu, group)
ROLES = {
    "body": ("Body", 0), "head": ("Head", 0), "neck": ("Neck", 0), "abdomen": ("Abdomen, full and round", 0), "tail": ("Tail", 0),
    "leg": ("Leg", 1), "arm": ("Arm", 1), "claw": ("Folded arm, like a mantis", 1), "finger": ("Finger or toe", 1),
    "wing": ("Wing", 2), "fin": ("Fin", 2), "ear": ("Ear", 2), "petal": ("Leaf or petal", 2),
    "horn": ("Antenna, horn or whisker", 3), "branch": ("Branch, thinner as it splits", 3),
}
SHORT = {"body": "body", "head": "head", "neck": "neck", "abdomen": "abdomen", "tail": "tail", "leg": "leg", "arm": "arm", "claw": "folded arm",
         "finger": "", "wing": "wing", "fin": "fin", "ear": "ear", "petal": "leaf", "horn": "antenna", "branch": ""}
KINDS = {"auto": "Let the app guess", "insect": "An insect", "animal": "An animal", "bird": "A bird", "fish": "A fish", "person": "A person",
         "plant": "A plant or tree", "none": "Something else, no labels"}
WORDS = {"head": ("head", "cap", "beak", "snout"), "tail": ("tail", "coad"), "abdomen": ("abdomen",), "wing": ("wing", "arip"), "leg": ("leg", "foot", "picior", "lab"),
         "arm": ("arm", "brat", "braț", "hand", "man"), "ear": ("ear", "ureche"), "horn": ("horn", "antenna", "corn"), "fin": ("fin", "inot"), "neck": ("neck", "gat")}

# thickness from the inner end (0) to the outer end (1), as a share of the widest place
PROFILE = {
    "abdomen": [(0, .5), (.3, 1), (.6, .95), (.85, .5), (1, .05)], "head": [(0, .7), (.35, 1), (.7, .7), (1, .12)],
    "tail": [(0, 1), (1, .1)], "leg": [(0, 1), (.4, .75), (1, .3)], "arm": [(0, 1), (.4, .75), (1, .3)],
    "claw": [(0, .7), (.35, 1), (.65, .85), (1, .2)], "finger": [(0, 1), (1, .3)], "horn": [(0, 1), (1, .3)],
    "ear": [(0, .6), (.4, 1), (1, .05)], "wing": [(0, .4), (.4, 1), (.7, .85), (1, .05)], "fin": [(0, 1), (1, .05)],
    "petal": [(0, .3), (.5, 1), (1, .05)],
}


BUILD = {"insect": .5, "animal": .85, "bird": .85, "person": .8, "fish": 1.2, "plant": .8}       # how stout the body of each kind is


def _widest(role, L, B):
    """Greatest thickness of a limb of length L on a figure whose body is B thick."""
    return {
        "body": B, "neck": .62 * B, "abdomen": min(max(2.3 * B, .36 * L), .62 * L), "head": min(max(1.3 * B, .35 * L), 1.1 * L),
        "tail": .85 * B, "leg": max(.14 * B, min(.5 * B, .3 * L)), "arm": max(.14 * B, min(.45 * B, .3 * L)), "claw": min(.8 * B, .3 * L),
        "finger": min(.24 * B, .35 * L), "horn": min(.22 * B, .3 * L), "ear": .45 * L, "wing": min(max(.28 * L, .8 * B), .42 * L),
        "fin": min(.5 * L, 1.2 * B), "petal": .42 * L,
    }[role]


def _side(t, k):
    """The outer node of limb k, seen from the body."""
    e = t.limbs[k]
    return e.v if t.out_[e.v] > t.out_[e.u] else e.u


def _measure(t):
    """How far every node is from the body's axis, and how many tips lie beyond it."""
    start = list(t.symmetry.spine) if t.symmetry else [max(t.adj, key=lambda n: len(t.adj[n]))]
    t.out_, order = {n: 0 for n in start}, list(start)
    for n in order:
        for v, _ in t.adj[n]:
            if v not in t.out_:
                t.out_[v] = t.out_[n] + 1
                order.append(v)
    t.tips_ = {n: 0 for n in t.adj}
    for n in reversed(order):
        t.tips_[n] = 1 if len(t.adj[n]) == 1 else sum(t.tips_[v] for v, _ in t.adj[n] if t.out_[v] > t.out_[n])


def owners(t, bones):
    """{bone: limb it belongs to}.  bones: {key: (point, point)} in the tree's coordinates."""
    out = {}
    for key, (a, b) in bones.items():
        m = (np.asarray(a, float) + np.asarray(b, float)) / 2
        best = None
        for k, e in enumerate(t.limbs):
            P, d = e.points[:-1], np.diff(e.points, axis=0)
            s = np.clip(((m - P) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            q = float(np.linalg.norm(P + d * s[:, None] - m, axis=1).min())
            if best is None or q < best[0]:
                best = (q, k)
        out[key] = best[1]
    return out


def told(t, figure):
    """What the person said: ({limb: role}, {limb: thickness factor})."""
    votes, size = {}, {}
    if not figure.tags:
        return {}, {}
    where = owners(t, {e: tuple((figure.nodes[n][0], -figure.nodes[n][1]) for n in e) for e in figure.tags})
    for e, (role, factor) in figure.tags.items():
        k = where[e]
        L = math.dist(figure.nodes[e[0]][:2], figure.nodes[e[1]][:2])
        if role in ROLES:
            votes.setdefault(k, {}).setdefault(role, 0)
            votes[k][role] += L
        if factor != 1:
            size[k] = factor
    return {k: max(v, key=v.get) for k, v in votes.items()}, size


def _twin(t, k):
    if not t.symmetry:
        return k
    tw, e = t.symmetry.twin, t.limbs[k]
    return t.limb_between(tw[e.u], tw[e.v])


def _word(name):
    name = name.lower()
    return next((r for r, ws in WORDS.items() if any(w in name for w in ws)), None)


def seen_from_side(t):
    """Are both legs of a pair drawn on one side of the body?"""
    sym, vote = t.symmetry, 0
    for n, a, b in sym.pairs if sym else []:
        i = sym.spine.index(n)
        c = sym.spine[i + 1] if i + 1 < len(sym.spine) else sym.spine[i - 1] if i else None
        if c is not None:
            s = [math.sin(t._angle(n, x) - t._angle(n, c)) for x in (a, b)]
            vote += 1 if s[0] * s[1] > 0 else -1
    return vote > 0


def guess(t, kind="auto", said=None):
    """{limb: role} for the whole figure."""
    said, sym, size = dict(said or {}), t.symmetry, float(t.D.max())
    if kind == "none":
        return {}
    for k, e in enumerate(t.limbs):                     # a name the person gave counts too
        for n in (e.u, e.v):
            w = _word(t.names.get(n) or "") if len(t.adj[n]) == 1 else None
            if w and k not in said:
                said[k] = w
    if not sym:
        if kind == "auto" and (len(t.leaves) < 7 or said):
            return {}
        return {k: "branch" for k in range(len(t.limbs))}
    twigs = lambda n, a: any(len(t.adj[v]) > 1 for v, _ in t.adj[a] if v != n)
    off = [(n, x) for n, a, b in sym.pairs for x in (a, b)] + list(sym.singles)
    if kind == "auto" and any(twigs(n, a) for n, a in off):     # limbs that split and split again
        kind = "plant"
    t.kind = kind
    if kind == "plant":
        return {k: "branch" for k in range(len(t.limbs))}
    spine, side = sym.spine, seen_from_side(t)
    ks = [t.limb_between(a, b) for a, b in zip(spine, spine[1:])]
    if not ks:
        return {}
    pairs = [(n, a, t.limb_between(n, a)) for n, a, _ in sym.pairs]
    long = lambda k: t.limbs[k].length
    reach = lambda n, a: long(t.limb_between(n, a)) + max([reach(a, v) for v, _ in t.adj[a] if v != n], default=0)
    # which end is the head?
    at = np.r_[0, np.cumsum([long(k) for k in ks])]

    def headness(q):
        n, k = spine[q], ks[0 if q == 0 else -1]
        other = ks[-1 if q == 0 else 0]
        s = 1.5 if len(t.adj[n]) > 1 else (1.0 if long(k) < .8 * long(other) else 0.0)
        s += sum(.8 for m, a, _ in pairs if reach(m, a) < .13 * size and abs(at[spine.index(m)] - at[q]) < .28 * at[-1])
        if side:
            s += .7 if t.pos[n][1] > t.pos[spine[-1 if q == 0 else 0]][1] else 0
        return s + {"head": 20, "neck": 9, "tail": -20, "abdomen": -20}.get(said.get(k), 0)
    if headness(0) < headness(-1):
        spine, ks = spine[::-1], ks[::-1]
        at = at[-1] - at[::-1]
    place = {n: at[i] / max(at[-1], 1e-9) for i, n in enumerate(spine)}
    big = sorted([(place[n], n, a, k) for n, a, k in pairs if reach(n, a) >= .13 * size], key=lambda q: q[0])

    def turn(k):
        d = np.diff(t.limbs[k].points, axis=0)
        a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        return math.degrees(np.abs(np.diff(a)).sum())
    legless = len(t.adj[spine[-1]]) > 1                 # the axis ends where two limbs start: a person
    if kind == "auto":
        straight = [q for q in big if turn(q[3]) < 25]
        kind = ("insect" if not side and len(big) >= 3 else "person" if legless and len(big) == 2 and not side else
                "bird" if not side and len(big) == 1 and len(straight) == 1 else "animal")
    t.kind = kind
    roles = {}
    first = min((q for q in (place[n] for n, _, _ in pairs) if q > .08), default=1.0)
    for i, k in enumerate(ks):
        tip = len(t.adj[spine[0]]) == 1 and i == 0
        last = len(t.adj[spine[-1]]) == 1 and i == len(ks) - 1
        if tip:
            roles[k] = "head"
        elif last:
            roles[k] = "abdomen" if kind == "insect" else "tail"
        else:
            roles[k] = "neck" if at[i + 1] / max(at[-1], 1e-9) <= first + 1e-9 and kind != "insect" and i <= 1 and len(ks) > 2 else "body"

    def below(n, a, role):
        """Limbs that branch off a limb: fingers, or smaller branches of the same thing."""
        for v, k in t.adj[a]:
            if v != n:
                roles[k] = "finger" if role in ("leg", "arm", "claw") else role
                below(a, v, role)

    def put(n, a, role):
        roles[t.limb_between(n, a)] = role
        below(n, a, role)
    for q, (n, a, b) in enumerate(sym.pairs):
        k, p = t.limb_between(n, a), place[n]
        ends = len(t.adj[spine[0]]) > 1 and n == spine[0]   # the axis stops where the jaws begin
        if ends and kind == "animal" and reach(n, a) >= max(reach(m, c) for m, c, _ in pairs if m == n) - 1e-6:
            role = "head"
        elif reach(n, a) < .13 * size:
            role = "horn" if kind == "insect" else "fin" if kind == "fish" else "ear" if p < .15 else "arm" if big and p < big[-1][0] else "horn"
        elif kind == "fish":
            role = "fin"
        elif kind == "person":
            role = "arm" if (p, n, a, k) in big[:-1] or p < .6 and len(big) > 1 else "leg"
        elif kind == "bird":
            role = "wing" if reach(n, a) >= max(reach(m, c) for _, m, c, _ in big) - 1e-6 else "leg"
        elif kind == "insect":
            back = math.cos(t._angle(n, a) - t._angle(spine[0], spine[-1])) > .5
            role = "claw" if turn(k) > 170 else "wing" if turn(k) < 25 and back and len(big) > 3 else "leg"
        else:
            role = "leg"
            if len(big) > 1 and big[0][1] == n and reach(n, a) < .62 * max(reach(m, c) for _, m, c, _ in big):
                role = "arm"
        for x in (a, b):
            put(n, x, role)
    for n, a in sym.singles:
        put(n, a, "fin" if kind == "fish" or side else "horn" if reach(n, a) < .13 * size else "fin")
    return roles


def _beyond(t):
    """How many tips each branch carries, counted from the foot of the plant, the lowest tip."""
    root, out = min(t.leaves, key=lambda n: t.pos[n][1]), {}

    def walk(n, par):
        total = 0 if par is None else len(t.adj[n]) == 1
        for v, k in t.adj[n]:
            if v != par:
                out[k] = walk(v, n)
                total += out[k]
        return total
    walk(root, None)
    return out


def tidy(figure, t):
    """The same figure with a straight body and two equal halves, or None if it is drawn from the side."""
    sym = t.symmetry
    if not sym or len(sym.spine) < 2 or seen_from_side(t):
        return None
    a, b = (np.array(t.pos[sym.spine[q]], float) for q in (0, -1))
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    if min(abs(d)) < math.sin(math.radians(9)):         # nearly level or upright: make it exactly so
        d = np.round(d)
    mid = (a + b) / 2
    flat = lambda q: mid + d * ((np.asarray(q) - mid) @ d)
    flip = lambda q: 2 * flat(q) - np.asarray(q)
    on, pos = set(sym.spine), {}
    side = lambda q: float(np.sign((np.asarray(q) - mid) @ np.array([-d[1], d[0]])))
    turned = set()                                      # twins drawn on one side: the second one crosses over
    for n, x, y in sym.pairs:
        if side(t.pos[x]) == side(t.pos[y]):
            stack = [(y, n)]
            while stack:
                v, u = stack.pop()
                turned.add(v)
                stack += [(z, v) for z, _ in t.adj[v] if z != u]
    here = lambda n: flip(t.pos[n]) if n in turned else np.asarray(t.pos[n], float)
    for n in t.adj:
        m = sym.twin[n]
        pos[n] = flat(t.pos[n]) if m == n and (n in on) else here(n) if m == n else (here(n) + flip(here(m))) / 2
    out = type(figure)()
    out.kind, out.names, out.flip = figure.kind, dict(figure.names), set(figure.flip)
    out.twins, out.alone = [list(q) for q in figure.twins], set(figure.alone)
    out._next = max(list(figure.nodes) + list(t.adj))
    put = lambda q: [float(q[0]), float(-q[1]), 0.0]
    for n in t.adj:
        out.nodes[n] = put(pos[n])

    def line(k, start):
        e = t.limbs[k]
        P = e.points if e.u == start else e.points[::-1]
        cross = e.u in turned or e.v in turned
        P = np.array([flip(q) if cross else q for q in P])
        S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        return P, S / S[-1]
    for k, e in enumerate(t.limbs):
        P, S = line(k, e.u)
        if e.u in on and e.v in on:
            bends = []
        else:
            j = _twin(t, k)
            if j != k:
                Q, R = line(j, sym.twin[e.u])
                both = sorted([*S[1:-1], *R[1:-1]])
                shares = []
                while both:                             # a knee on one side goes with the knee on the other
                    near = [x for x in both if x - both[0] < .1]
                    shares.append(sum(near) / len(near))
                    both = both[len(near):]
                look = lambda A, B, x: np.array([np.interp(x, B, A[:, 0]), np.interp(x, B, A[:, 1])])
                near = lambda A, B, x: A[int(np.argmin(np.abs(B - x)))] if np.abs(B - x).min() < .1 else look(A, B, x)
                bends = [(near(P, S, x) + flip(near(Q, R, x))) / 2 for x in shares]
            else:
                bends = list(P[1:-1])
        last, tag = e.u, [e_said(t, k), t.factor.get(k, 1.0)]
        for q in bends:
            out._next += 1
            out.nodes[out._next] = put(q)
            out.edges.append([last, out._next])
            last = out._next
        out.edges.append([last, e.v])
        if tag != [None, 1.0]:
            path = [e.u] + list(range(out._next - len(bends) + 1, out._next + 1)) + [e.v]
            for x, y in zip(path, path[1:]):
                out.tags[tuple(sorted((x, y)))] = list(tag)
    for n in t.leaves:                                  # a round head keeps its circle
        r = figure.nodes[n][2] if n in figure.nodes else 0
        if r:
            x, y = out.nodes[n][:2]
            q = out.nodes[out.neighbours(n)[0]]
            L = math.hypot(x - q[0], y - q[1]) or 1.0
            out.nodes[n] = [x - (x - q[0]) / L * r, y - (y - q[1]) / L * r, r]
    out.names = {n: v for n, v in out.names.items() if n in out.nodes}
    out.flip &= set(out.nodes)
    out.alone &= set(out.nodes)
    out.twins = [q for q in out.twins if q[0] in out.nodes and q[1] in out.nodes]
    return out


def e_said(t, k):
    """The role the person gave limb k or its twin, if any."""
    return t.said.get(k) or t.said.get(_twin(t, k))


class Thickness:
    """Works out roles and thickness for the tree of a stick figure."""

    def __init__(self, figure, stout=.5):
        self.figure, self.stout = figure, stout

    def tag(self, t):
        """Attach what the person said, so that pairs are only made of the same kind."""
        t.said, t.factor = told(t, self.figure)
        return t

    def __call__(self, t):
        """Per limb [(share of the way from u to v, thickness)]; also sets t.roles and t.sure."""
        _measure(t)
        t.kind = self.figure.kind
        said, factor = dict(t.said), dict(t.factor)
        for k in range(len(t.limbs)):                   # twins follow each other
            j = _twin(t, k)
            if j != k and j in t.said and k not in said:
                said[k] = t.said[j]
            if j != k and j in t.factor and k not in factor:
                factor[k] = t.factor[j]
        t.roles = {**guess(t, self.figure.kind, said), **said}
        t.sure, t.factor = set(said), factor
        B = (0.05 + 0.2 * self.stout) * float(t.D.max()) * BUILD.get(t.kind, 1.0)
        on = set(t.symmetry.spine) if t.symmetry else set()
        rows = []
        beyond = _beyond(t) if "branch" in t.roles.values() else {}
        for k, e in enumerate(t.limbs):
            role, outer = t.roles.get(k), _side(t, k)
            leaf = len(t.adj[outer]) == 1
            core = e.u in on and e.v in on
            if core and not leaf and len(t.adj[e.u if outer == e.v else e.v]) == 1:
                outer, leaf = (e.u if outer == e.v else e.v), True
            share = [q / 12 for q in range(13)]
            f = factor.get(k, 1.0)
            if role is None:                            # nobody knows what it is: a plain tapering limb
                if core or not leaf and not on:
                    w = [B * (1 - .85 * s if leaf else 1) for s in share]
                else:
                    top = min(.45 * B, .4 * e.length + .1 * B)
                    w = [top * (.45 + .55 * (1 - s if leaf else 1)) for s in share]
            elif role == "branch":
                far = beyond[k]
                top = 1.15 * B * math.sqrt(far / len(t.leaves))
                w = [min(top, .5 * e.length) * (1 - .7 * s if leaf and far == 1 else 1 - .1 * s) for s in share]
            elif role in ("body", "neck"):
                w = [_widest(role, e.length, B) * (1 - .8 * max(0, s - .5) * 2 if leaf else 1) for s in share]
            else:
                x, y = zip(*PROFILE[role])
                w = [_widest(role, e.length, B) * float(np.interp(s, x, y)) for s in share]
                if not leaf:                            # it goes on in fingers or toes
                    w = [max(q, .45 * max(w)) for q in w]
            w = [q * f for q in w]
            rows.append(list(zip(share, w if outer == e.v else w[::-1])))
        return rows
