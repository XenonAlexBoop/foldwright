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
    "trunk": ("Trunk or tentacle", 0),
    "leg": ("Leg", 1), "arm": ("Arm", 1), "claw": ("Folded arm, like a mantis", 1), "finger": ("Finger or toe", 1),
    "wing": ("Wing", 2), "fin": ("Fin", 2), "ear": ("Ear", 2), "petal": ("Leaf or petal", 2),
    "horn": ("Antenna, horn or whisker", 3), "branch": ("Branch, thinner as it splits", 3),
}
SHORT = {"body": "body", "head": "head", "neck": "neck", "abdomen": "abdomen", "tail": "tail", "trunk": "trunk", "leg": "leg", "arm": "arm", "claw": "folded arm",
         "finger": "", "wing": "wing", "fin": "fin", "ear": "ear", "petal": "leaf", "horn": "antenna", "branch": ""}
KINDS = {"auto": "Let the app guess", "insect": "An insect", "animal": "An animal", "bird": "A bird", "fish": "A fish", "person": "A person",
         "plant": "A plant or tree", "none": "Something else, no labels"}
WORDS = {"trunk": ("trunk", "tentac", "tromp"), "head": ("head", "cap", "beak", "snout"), "tail": ("tail", "coad"), "abdomen": ("abdomen",), "wing": ("wing", "arip"), "leg": ("leg", "foot", "picior", "lab"),
         "arm": ("arm", "brat", "braț", "hand", "man"), "ear": ("ear", "ureche"), "horn": ("horn", "antenna", "corn"), "fin": ("fin", "inot"), "neck": ("neck", "gat")}

# thickness from the inner end (0) to the outer end (1), as a share of the widest place
PROFILE = {
    "abdomen": [(0, .5), (.3, 1), (.6, .95), (.85, .5), (1, .05)], "head": [(0, .7), (.35, 1), (.7, .7), (1, .12)],
    "tail": [(0, 1), (1, .1)], "trunk": [(0, 1), (.35, .7), (1, .3)], "leg": [(0, 1), (.4, .75), (1, .3)], "arm": [(0, 1), (.4, .75), (1, .3)],
    "claw": [(0, .7), (.35, 1), (.65, .85), (1, .2)], "finger": [(0, 1), (1, .3)], "horn": [(0, 1), (1, .3)],
    "ear": [(0, .6), (.4, 1), (1, .05)], "wing": [(0, .4), (.4, 1), (.7, .85), (1, .05)], "fin": [(0, 1), (1, .05)],
    "petal": [(0, .3), (.5, 1), (1, .05)],
}


BUILD = {"insect": .5, "animal": .85, "bird": .85, "person": .8, "fish": 1.2, "plant": .8}       # how stout the body of each kind is


def _widest(role, L, B):
    """Greatest thickness of a limb of length L on a figure whose body is B thick."""
    return {
        "body": B, "neck": .62 * B, "abdomen": min(max(2.3 * B, .36 * L), .62 * L), "head": min(max(1.3 * B, .35 * L), 1.1 * L),
        "tail": .85 * B, "trunk": .6 * B, "leg": max(.14 * B, min(.5 * B, .3 * L)), "arm": max(.14 * B, min(.45 * B, .3 * L)), "claw": min(.8 * B, .3 * L),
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
    def twigs(n, a, far=0.0):
        """Does the limb n->a split, and split again?  A hand or a foot at its end doesn't count:
        fingers or toes, short beside the limb that carries them."""
        far += t.limbs[t.limb_between(n, a)].length
        for v, _ in t.adj[a]:
            if v == n or len(t.adj[v]) == 1:
                continue
            ends = [w for w, _ in t.adj[v] if w != a]
            reach = far + t.limbs[t.limb_between(a, v)].length
            longest = max(t.limbs[t.limb_between(v, w)].length for w in ends)
            hand = all(len(t.adj[w]) == 1 for w in ends) and longest <= (.5 if len(ends) > 2 else .2) * reach
            if not hand:
                return True
        return False
    off = [(n, x) for n, a, b in sym.pairs for x in (a, b)] + list(sym.singles)
    if kind == "auto" and any(twigs(n, a) for n, a in off):     # limbs that split and split again
        kind = "plant"
    t.kind = kind
    if kind == "plant":
        return {k: "branch" for k in range(len(t.limbs))}
    if len(sym.spine) < 2 or not sym.pairs:
        return {}
    side = seen_from_side(t)
    long = lambda k: t.limbs[k].length

    def reach(n, a):
        return long(t.limb_between(n, a)) + max([reach(a, v) for v, _ in t.adj[a] if v != n], default=0)

    def turn(k):
        d = np.diff(t.limbs[k].points, axis=0)
        a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        return math.degrees(np.abs(np.diff(a)).sum())

    def tip(n, a):
        """Where a limb ends: the far end of its longest branch."""
        while len(t.adj[a]) > 1:
            n, a = a, max((v for v, _ in t.adj[a] if v != n), key=lambda v: reach(a, v))
        return np.asarray(t.pos[a], float)

    # one line per pair of limbs
    P = [dict(n=n, a=a, b=b, k=t.limb_between(n, a), long=(reach(n, a) + reach(n, b)) / 2, forks=len(t.adj[a]) > 1,
              turn=(turn(t.limb_between(n, a)) + turn(t.limb_between(n, b))) / 2,
              way=(tip(n, a) + tip(n, b)) / 2 - np.asarray(t.pos[n], float)) for n, a, b in sym.pairs]
    most = max(q["long"] for q in P)

    def face(spine):
        """How much the start of this axis looks like the head, with everything measured from there."""
        ks = [t.limb_between(a, b) for a, b in zip(spine, spine[1:])]
        at = np.r_[0, np.cumsum([long(k) for k in ks])]
        n, m = spine[0], spine[-1]
        ahead = np.asarray(t.pos[n], float) - np.asarray(t.pos[m], float)
        ahead = ahead / max(np.linalg.norm(ahead), 1e-9)
        score = {"head": 20, "neck": 9, "tail": -20, "abdomen": -20, "trunk": 20}.get(said.get(ks[0]), 0) + 6 * (n in t.round)
        for q in P:
            place = at[spine.index(q["n"])] / at[-1]
            q["place"], q["on"] = place, float(q["way"] @ ahead) / max(q["long"], 1e-9)
            small = q["long"] < .6 * most and q["long"] < .45 * at[-1]
            q["up"] = side and q["way"][1] > 0
            if small and place < .42 and (q["up"] if side else q["on"] > .3 or q["long"] < .13 * size):
                score += 1.4                            # ears, antennae, horns
        if len(t.adj[n]) > 1:                           # the axis stops where two limbs start: jaws, or a pair of legs?
            fork = max((q["long"] for q in P if q["n"] == n), default=0.0)
            score += 1.2 if fork < .3 * at[-1] else 0 if fork < .58 * at[-1] else -2.0
        elif len(t.adj[m]) == 1:
            score += (.4 if side else .8) * float(np.sign(round(long(ks[-1]) / long(ks[0]) - 1, 1)))
        if side:
            height = lambda k: float(t.limbs[k].points[:, 1].max())
            score += .9 * float(np.sign(round((height(ks[0]) - height(ks[-1])) / size, 2)))
            E = t.limbs[ks[0]].points
            d = np.diff(E if t.limbs[ks[0]].u == n else E[::-1], axis=0)      # from the tip inwards
            if len(d) > 1 and len(t.adj[n]) == 1:       # a neck goes up, then the muzzle points forward
                rise = lambda v: math.degrees(math.asin(-v[1] / max(np.linalg.norm(v), 1e-9)))
                score += 1.2 if rise(d[-1]) > 25 and rise(d[0]) < rise(d[-1]) - 20 else 0
        else:
            score += .9 * (ahead[1] > .5) - .9 * (ahead[1] < -.5)            # most people draw the head at the top
        return score
    spine = max((list(sym.spine), list(sym.spine)[::-1]), key=face)
    face(spine)                                         # leaves the measurements for this direction in P
    ks = [t.limb_between(a, b) for a, b in zip(spine, spine[1:])]
    if not ks:
        return {}
    at = np.r_[0, np.cumsum([long(k) for k in ks])]
    axis = at[-1]
    # Shorter than this is a small part.  A few very long limbs, like a cricket's jumping legs, make the whole
    # figure wide without making its other legs any less of a leg, so the body's length counts too.
    short = .13 * min(size, 2 * axis)
    P.sort(key=lambda q: (q["place"], -q["on"]))
    for q in P:                                         # what grows forwards from the very front, or carries pincers there
        q["front"] = not q["up"] and (q["place"] < .02 and q["on"] > .3 or q["place"] < .45 and q["on"] > .3 and q["forks"]
                                          or q["place"] < .25 and q["on"] > .3 and q["long"] < min(.25 * size, .75 * most))
        q["big"] = q["long"] >= short and not q["up"]
    big = [q for q in P if q["big"] and not q["front"]]
    straight = lambda q: q["turn"] < 15 and not q["forks"]
    legless = len(t.adj[spine[-1]]) > 1                 # the axis ends where two limbs start: a person
    top = sorted(big, key=lambda q: -q["long"])
    winged = bool(not side and len(top) > 1 and straight(top[0]) and not straight(top[1]) and top[0]["long"] > 1.1 * top[1]["long"]
                  and top[0]["place"] <= top[1]["place"] + .05 and top[0]["on"] > -.5 and len(top) < 4)
    if kind == "auto":
        if side:
            kind = "animal"
        elif len(big) >= 3 and all(straight(q) for q in big) and len({q["n"] for q in big}) == 1 and max(long(ks[0]), long(ks[-1])) > 1.05 * most:
            kind = "plant"
        elif len(big) >= 3:
            kind = "animal" if winged else "insect"
        elif len(big) == 2:
            wings = all(straight(q) and q["long"] > .6 * axis for q in big)
            kind = ("person" if legless else "insect" if wings else
                    "bird" if straight(top[0]) and top[0]["long"] > 1.6 * top[1]["long"] else "insect" if any(q["front"] and q["forks"] for q in P) else "animal")
        else:
            kind = "bird" if len(big) == 1 and straight(big[0]) else "animal"
    t.kind = kind
    if kind == "plant":
        roles = {k: "branch" for k in range(len(t.limbs))}
        if all(straight(q) for q in P) and len({q["n"] for q in P}) == 1:
            roles.update({t.limb_between(q["n"], x): "petal" for q in P for x in (q["a"], q["b"])})
        return roles
    roles = {}
    pincers = any(q["front"] and q["forks"] for q in P)
    first = min((q["place"] for q in P if q["big"]), default=1.0)
    for i, k in enumerate(ks):
        head = len(t.adj[spine[0]]) == 1 and i == 0
        last = len(t.adj[spine[-1]]) == 1 and i == len(ks) - 1
        if head:
            roles[k] = "neck" if kind in ("animal", "bird") and long(k) > .42 * axis and turn(k) < 25 and k not in t.rounds else "head"
        elif last:
            roles[k] = ("tail" if pincers and long(k) > .5 * axis else "abdomen") if kind == "insect" else "tail"
        else:
            roles[k] = "head" if kind == "bird" and i == 0 else "neck" if at[i + 1] / axis <= first + 1e-9 and kind in ("animal", "bird") else "body"

    def below(n, a, role):
        """Limbs that branch off a limb: fingers, or smaller branches of the same thing."""
        for v, k in t.adj[a]:
            if v != n:
                roles[k] = "finger" if role in ("leg", "arm", "claw") else role
                below(a, v, role)

    def put(n, a, role):
        roles[t.limb_between(n, a)] = role
        below(n, a, role)
    # Six legs and two feelers: the pair that sits alone in front of the other three is the feelers, however
    # long the legs behind it are drawn.  Not for wings, nor pincers.
    insect6 = (kind == "insect" and not side and len(P) == 4 and not any(q["forks"] or q["up"] for q in P)
               and P[0]["place"] < .3 and P[1]["place"] > P[0]["place"] + .02 and P[0]["on"] > -.3
               and not any(straight(q) and q["long"] > .5 * axis for q in P[1:]))
    flying = kind == "insect" and len(big) == 2 and all(straight(q) for q in big)
    bent = sum(q["turn"] > 25 for q in big)
    for q in P:
        crest = "horn" if q["forks"] or q["turn"] > 25 or kind == "insect" else "ear"
        if q["place"] < .02 and len(t.adj[spine[0]]) > 1 and kind == "animal" and q["long"] >= max((x["long"] for x in P if x["n"] == q["n"]), default=0.0) - 1e-6 and q["long"] < .3 * axis:
            role = "head"                               # jaws
        elif insect6:
            role = "horn" if q is P[0] else "leg"
        elif q["up"]:
            role = crest if q["place"] < .5 else "fin"
        elif kind == "fish":
            role = "fin"
        elif q["front"]:
            role = "arm" if q["forks"] or kind == "person" else crest if not (kind == "animal" and q["long"] >= .6 * most) else "arm"
        elif q["long"] < short:
            role = "horn" if kind == "insect" else "ear" if q["place"] < .15 else "arm" if big and q["place"] < big[-1]["place"] else "horn"
        elif kind == "person":
            role = "leg" if q is big[-1] and q["place"] > .5 else "arm"
        elif kind == "bird":
            role = "wing" if q is top[0] else "leg"
        elif kind == "insect":
            role = "claw" if q["turn"] > 170 and q["on"] > -.2 else "wing" if flying or straight(q) and q["on"] < -.5 and bent >= 2 and len(big) > 3 else "leg"
        else:
            role = "wing" if winged and q is top[0] else "leg"
            if role == "leg" and len(big) > 1 and q is next(x for x in big if not (winged and x is top[0])) and q["long"] < .62 * most:
                role = "arm"
        for x in (q["a"], q["b"]):
            put(q["n"], x, role)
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


# how far a knee or an elbow stands out from the straight line, as a share of the limb
KNEE = {"insect": .2, "animal": .15, "bird": .12, "person": .13}


def joints(figure, t):
    """Give straight legs and arms a knee or an elbow, half way along, as designers do.  Returns how many.

    A joint is folded after the base is finished, so it adds nothing to the crease pattern.
    """
    sym, made = t.symmetry, 0
    if not sym or len(sym.spine) < 2 or t.kind not in KNEE:
        return 0
    side = seen_from_side(t)
    head = next((n for k, r in t.roles.items() if r == "head" for n in (t.limbs[k].u, t.limbs[k].v) if n in sym.spine), sym.spine[0])
    line = list(sym.spine)
    if line.index(head) > len(line) / 2:
        line.reverse()
    ahead = np.subtract(t.pos[line[0]], t.pos[line[-1]])
    ahead = ahead / max(np.linalg.norm(ahead), 1e-9)
    for n, a, b in sym.pairs:
        for v in (a, b):
            k = t.limb_between(n, v)
            if t.roles.get(k) not in ("leg", "arm") or v not in figure.nodes or len(t.adj[v]) != 1 or t.limbs[k].length < .1 * float(t.D.max()):
                continue
            path = [v]
            while len(path) < 2 or len(figure.neighbours(path[-1])) == 2:
                path.append(next(x for x in figure.neighbours(path[-1]) if x not in path))
            P = np.array([figure.nodes[x][:2] for x in path], float)
            d = P[0] - P[-1]
            L = float(np.linalg.norm(d))
            across = np.array([-d[1], d[0]]) / max(L, 1e-9)
            if L < 1 or np.abs((P - P[-1]) @ across).max() > .06 * L:
                continue                                # it has a bend already
            up = np.array([ahead[0], -ahead[1]])        # the drawing counts downwards
            if side:                                    # knees point forwards in front and backwards behind
                want = up if line.index(n) < len(line) / 2 - .5 else -up
            else:                                       # knees stand out from the body
                want = d - up * (d @ up)
                if abs(across @ want) < .2 * np.linalg.norm(want):
                    want = -up if d @ up > 0 else up
            if across @ want < 0:
                across = -across
            bend = KNEE[t.kind] * (1 if side else max(.4, abs(across @ (d - up * (d @ up))) / L))    # sideways legs bend less, or they'd cross
            q = (P[0] + P[-1]) / 2 + across * bend * L
            tag = figure.tags.get(tuple(sorted(path[:2])))
            for x, y in zip(path, path[1:]):
                figure.edges[:] = [e for e in figure.edges if set(e) != {x, y}]
                figure.tags.pop(tuple(sorted((x, y))), None)
            for x in path[1:-1]:
                figure.nodes.pop(x)
            figure._next += 1
            m = figure._next
            figure.nodes[m] = [float(q[0]), float(q[1]), 0.0]
            figure.edges += [[path[-1], m], [m, v]]
            if tag:
                figure.tags[tuple(sorted((path[-1], m)))] = list(tag)
                figure.tags[tuple(sorted((m, v)))] = list(tag)
            made += 1
    return made


def _broad(t):
    """How much wider than a bird's the wings are: a butterfly is nearly all wing, a dragonfly is not."""
    wings = [t.limbs[k].length for k, r in t.roles.items() if r == "wing"]
    rest = [t.limbs[k].length for k, r in t.roles.items() if r in ("abdomen", "tail")]
    if t.kind != "insect" or len(wings) < 4 or "leg" in t.roles.values():
        return 1.0
    return 1.9 if max(rest, default=0) < .7 * max(wings) else 1.0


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
        t.round = {n for n in t.leaves if n in self.figure.nodes and self.figure.nodes[n][2] > 0}
        t.rounds = {t.adj[n][0][1] for n in t.round}
        t.kind = getattr(t, "inherit", (self.figure.kind,))[0]
        said, factor = dict(t.said), dict(t.factor)
        kind, before = getattr(t, "inherit", (self.figure.kind, {}))
        for k in range(len(t.limbs)):                   # twins follow each other
            j = _twin(t, k)
            if j != k and j in t.said and k not in said:
                said[k] = t.said[j]
            if j != k and j in t.factor and k not in factor:
                factor[k] = t.factor[j]
        # A figure with small tips left out is still the same animal: each limb keeps the name it had.
        kept = {k: before[n] for k, e in enumerate(t.limbs) for n in (frozenset((e.u, e.v)), *(x for x in (e.u, e.v) if len(t.adj[x]) == 1)) if n in before}
        t.roles = {**guess(t, kind, said), **kept, **said}
        t.sure, t.factor = set(said), factor
        wide = _broad(t)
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
                w = [_widest(role, e.length, B) * (wide if role == "wing" else 1) * float(np.interp(s, x, y)) for s in share]
                if not leaf:                            # it goes on in fingers or toes
                    w = [max(q, .45 * max(w)) for q in w]
            w = [q * f for q in w]
            rows.append(list(zip(share, w if outer == e.v else w[::-1])))
        return rows
