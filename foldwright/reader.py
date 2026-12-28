"""Reads the fold lines of a crease pattern from a picture: a screenshot or an image saved from the web.

The lines are expected to be straight and drawn flat, the way crease pattern programs draw them: red and
blue for the two directions of fold (or all one dark or light colour), on a square that faces the viewer.
Photographs of paper are not what this is for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .engine import FigureError
from .pattern import Pattern, exact

LARGEST = 1400              # pictures are read at no more than this many pixels a side
RED, BLUE, INK = 0, 1, 2
NAMES = {RED: "M", BLUE: "V", INK: "U"}


@dataclass
class Reading:
    pattern: Pattern
    box: tuple              # the paper in the picture: left, top, right, bottom
    colour: bool            # were there two colours to tell the folds apart?
    notes: str = ""


def _masks(rgb):
    """(red pixels, blue pixels)."""
    c = rgb.astype(np.int16)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    hi, lo = c.max(2), c.min(2)
    strong = (hi - lo > 45) & (hi > 90)
    d = np.maximum(hi - lo, 1).astype(np.float32)
    hue = np.where(hi == r, ((g - b) / d) % 6, np.where(hi == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return strong & ((hue < 18) | (hue > 335)), strong & (hue > 188) & (hue < 265)


def _largest(mask):
    """The biggest drawing among the marked pixels (a page may hold small copies of it too)."""
    wide = ndimage.binary_dilation(mask, iterations=4)
    label, n = ndimage.label(wide)
    if not n:
        return mask
    boxes = ndimage.find_objects(label)
    best = max(range(n), key=lambda k: (boxes[k][0].stop - boxes[k][0].start) * (boxes[k][1].stop - boxes[k][1].start))
    return mask & (label == best + 1)


def _contrast(grey, reach):
    """Pixels that stand out from their surroundings, the way drawn lines do."""
    local = ndimage.median_filter(grey, reach)
    return np.abs(grey - local) > 28


def _square(mask, grey):
    """The paper's edges, from the folds that reach them and the outline drawn round them."""
    ys, xs = np.nonzero(mask)
    box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    w, h = box[2] - box[0], box[3] - box[1]
    size = max(w, h)
    if size < 60:
        raise FigureError("The crease pattern in this picture is too small. Zoom in and take the screenshot again.")
    far = max(8, int(.12 * size))

    def score(side, at):
        """How much of the edge of a square runs along column (or row) `at`."""
        vertical = side in (0, 2)
        n = grey.shape[1] if vertical else grey.shape[0]
        if not 1 <= at < n - 1:
            return 0.0, 0.0
        lo, hi = (box[1], box[3]) if vertical else (box[0], box[2])
        take = lambda q: grey[lo:hi + 1, q] if vertical else grey[q, lo:hi + 1]
        line = take(at)
        out = [q for q in (at - 4, at + 4) if 0 <= q < n]
        differ = np.maximum.reduce([np.abs(line - take(q)) for q in out])
        return float((differ > 22).mean()), float(differ.mean())

    for side in (0, 1, 2, 3):
        sign = -1 if side < 2 else 1
        edge = box[side]
        spots = [(score(side, edge + sign * d), d) for d in range(-7, far)]
        good = [(s[0], s[1], d) for s, d in spots if s[0] > .8]
        if good:
            # the nearest strong line, and of its pixels the clearest one
            near = min(d for _, _, d in good)
            line = [q for q in good if q[2] <= near + 6]
            box[side] = edge + sign * max(line, key=lambda q: (q[0], q[1]))[2]
    w, h = box[2] - box[0], box[3] - box[1]
    if abs(w - h) > .03 * max(w, h):                    # no outline found on one side: the paper is square
        if w < h:
            box[2] = box[0] + h if box[0] + h < grey.shape[1] else box[2]
        else:
            box[3] = box[1] + w if box[1] + w < grey.shape[0] else box[3]
    return tuple(box)


def _without_outline(plain, box):
    """Take out grey that runs the whole length of one side, close to it: the paper's outline, not a fold."""
    x0, y0, x1, y1 = box
    band = max(6, int(.025 * (x1 - x0)))
    out = plain.copy()
    for flip in (False, True):
        see, put = (plain.T, out.T) if flip else (plain, out)
        lo, hi, a, b = (x0, x1, y0, y1) if not flip else (y0, y1, x0, x1)        # across, along
        for edge in (a, b):
            for at in range(max(0, edge - band), min(see.shape[0], edge + band + 1)):
                if see[at, lo + band:hi - band].mean() > .8:
                    put[max(0, at - 2):at + 3] = False
    return out


def _greys(mask, coloured, plain, larger):
    """Add the grey lines that join the coloured ones.  Returns (mask, the pixels that are surely grey).

    Only grey well away from any colour counts: the soft rim of a red or blue line is grey too.
    """
    rim = max(2, int(2 * larger))
    core = plain & ~ndimage.binary_dilation(coloured, iterations=rim)
    label, n = ndimage.label(core, structure=np.ones((3, 3)))
    if not n:
        return mask, core
    ys, xs = np.nonzero(coloured)
    long = max(8.0, .01 * max(np.ptp(xs), np.ptp(ys)))
    near = ndimage.binary_dilation(mask, iterations=rim + 2)
    joined = set(np.unique(label[near & core]).tolist())
    boxes = ndimage.find_objects(label)
    keep = [k + 1 for k, b in enumerate(boxes) if k + 1 in joined and max(b[0].stop - b[0].start, b[1].stop - b[1].start) >= long]
    greys = np.isin(label, keep)
    reach = max(rim + 1, int(round(4 * larger)) + 1)
    return mask | (ndimage.binary_dilation(greys, iterations=reach, mask=plain) & plain), greys


def _thickness(mask):
    d = ndimage.distance_transform_edt(mask)
    ridge = (d > 0) & (d >= ndimage.maximum_filter(d, 3) - 1e-9)
    return ridge, d, (float(np.median(d[ridge])) * 2 - 1 if ridge.any() else 1.0)


def _lines(mask, size):
    """Straight runs of marked pixels: [(start, end)] in pixels (x, y)."""
    ridge, _, thick = _thickness(mask)
    ys, xs = np.nonzero(ridge)
    P = np.c_[xs, ys].astype(float)
    if len(P) < 10:
        return [], thick
    angles = np.radians(np.arange(0, 180, .5))
    N = np.c_[-np.sin(angles), np.cos(angles)]          # normal of a line running at each angle
    reach = int(math.hypot(*mask.shape)) + 2
    rho = np.round(P @ N.T).astype(np.int32) + reach    # pixels x angles
    width = 2 * reach + 1
    votes = np.zeros((len(angles), width), np.float32)
    for k in range(len(angles)):
        votes[k] = np.bincount(rho[:, k], minlength=width)
    left = np.ones(len(P), bool)
    shortest = max(7.0, .018 * size, thick * 2.6)
    tol = max(1.3, thick * .6)
    close = ndimage.binary_dilation(mask)
    out, dead = [], np.zeros_like(votes, bool)
    gap = max(5.0, thick * 2.2 + 2)

    def covered(a, b):
        n = max(3, int(np.linalg.norm(b - a)))
        q = a + (b - a) * np.linspace(0, 1, n)[:, None]
        i = np.clip(np.round(q).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        return float(close[i[:, 1], i[:, 0]].mean())

    for _ in range(3000):
        smooth = votes + .5 * (np.roll(votes, 1, 1) + np.roll(votes, -1, 1))
        smooth[dead] = 0
        k, r = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
        if smooth[k, r] < shortest * .55:
            break
        on = np.flatnonzero(left & (np.abs(P @ N[k] - (r - reach)) <= tol + .5))
        if len(on) < shortest * .45:
            dead[k, r] = True
            continue
        Q = P[on]
        mid = Q.mean(0)
        _, _, Vt = np.linalg.svd(Q - mid, full_matrices=False)
        d, n = Vt[0], Vt[1]
        on = np.flatnonzero(left & (np.abs((P - mid) @ n) <= tol))
        if len(on) < 3:
            dead[k, r] = True
            continue
        Q = P[on]
        mid = Q.mean(0)
        _, _, Vt = np.linalg.svd(Q - mid, full_matrices=False)
        d = Vt[0]
        t = (Q - mid) @ d
        order = np.argsort(t)
        t, on = t[order], on[order]
        cuts = np.r_[0, np.flatnonzero(np.diff(t) > gap) + 1, len(t)]
        used = []
        for a, b in zip(cuts, cuts[1:]):
            if b - a < 2:
                continue
            p, q = mid + d * t[a], mid + d * t[b - 1]
            length = float(np.linalg.norm(q - p))
            if length >= shortest and (b - a) >= .45 * length and covered(p, q) > .9:
                out.append((p, q))
                used.extend(on[a:b].tolist())
        if not used:
            dead[k, r] = True
            continue
        left[used] = False
        gone = rho[used]
        for j in range(len(angles)):
            votes[j] -= np.bincount(gone[:, j], minlength=width)
        dead[k, max(0, r - 1):r + 2] = True
    return out, thick


def _corners(segments, size, thick):
    """Where folds can meet: every place where the straight lines found cross each other or an edge.

    segments: [(a, b)] with the paper running from 0 to 1.  size: pixels per side.
    Returns (points, the lines through each point).
    """
    tol = max(4.0, thick * 1.25 + 1.5) / size
    edge = [(np.array(p, float), np.array(q, float)) for p, q in
            (((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0)))]
    A = np.array([s[0] for s in segments] + [e[0] for e in edge])
    B = np.array([s[1] for s in segments] + [e[1] for e in edge])
    D = B - A
    L = np.linalg.norm(D, axis=1)
    U = D / L[:, None]
    reach = tol * 2.5                                   # a line may stop a little short of where it really ends
    spots, owners = [np.array(c, float) for c in ((0, 0), (1, 0), (1, 1), (0, 1))], [()] * 4
    for k in range(len(A) - 1):
        r, s = U[k], U[k + 1:]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.flatnonzero(np.abs(den) > .12)          # lines that almost run together cross anywhere
        if not len(ok):
            continue
        w = A[k + 1:][ok] - A[k]
        t = (w[:, 0] * s[ok, 1] - w[:, 1] * s[ok, 0]) / den[ok]
        u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / den[ok]
        hit = (t > -reach) & (t < L[k] + reach) & (u > -reach) & (u < L[k + 1:][ok] + reach)
        for j in np.flatnonzero(hit):
            spots.append(A[k] + r * t[j])
            owners.append((k, k + 1 + int(ok[j])))
    spots = np.array(spots)
    inside = ((spots > -tol) & (spots < 1 + tol)).all(1)
    spots, owners = np.clip(spots[inside], 0, 1), [o for o, q in zip(owners, inside) if q]
    groups = []                                         # crossings that lie close together are one point
    for i in range(len(spots)):
        if groups:
            gap = np.linalg.norm(np.array([spots[g[0]] for g in groups]) - spots[i], axis=1)
            j = int(gap.argmin())
            if gap[j] < tol:
                groups[j].append(i)
                continue
        groups.append([i])
    points, lines = [], []
    for members in groups:
        corner = [i for i in members if not owners[i]]
        if corner:
            p = spots[corner[0]]
        else:
            # where two lines meet squarely says more than where they meet at a slant
            weight = np.array([abs(float(U[i][0] * U[j][1] - U[i][1] * U[j][0])) ** 2 for i, j in (owners[m] for m in members)])
            p = (spots[members] * weight[:, None]).sum(0) / weight.sum()
            for axis in (0, 1):
                for v in (0.0, 1.0):
                    if abs(p[axis] - v) < tol:
                        p[axis] = v
        points.append(p)
        lines.append({k for i in members for k in owners[i]})
    return np.array(points), lines, tol


def _folds(points, straight, tol, image, where, mask, size, thick):
    """The folds: every stretch between two neighbouring points that is drawn all the way.

    Along each straight line found, each point is tried with the next one.  Pairs that share no line are
    tried too, if they are far enough apart to leave no doubt: that brings back lines that were missed.
    """
    soft = ndimage.binary_dilation(mask)
    H, W = mask.shape
    n = len(points)
    pairs, common = set(), set()
    for a, b in straight:
        d = b - a
        length = float(np.linalg.norm(d))
        t = (points - a) @ d / (length * length)
        off = np.abs((points - a)[:, 0] * d[1] - (points - a)[:, 1] * d[0]) / length
        on = np.flatnonzero((off < tol * .9) & (t > -2.5 * tol / length) & (t < 1 + 2.5 * tol / length))
        on = on[np.argsort(t[on])]
        for k, i in enumerate(on):
            for j in on[k + 1:k + 3]:                   # the next, and the one after in case the next is astray
                pairs.add((min(i, j), max(i, j)))
                common.add((min(i, j), max(i, j)))
    far = max(10.0, thick * 3.5) / size
    for i in range(n):
        for j in np.flatnonzero(np.linalg.norm(points[i + 1:] - points[i], axis=1) > far) + i + 1:
            pairs.add((i, int(j)))
    out = []
    for i, j in sorted(pairs):
        a, b = points[i], points[j]
        d = b - a
        length = float(np.linalg.norm(d))
        if any(abs(a[k] - v) < 1e-9 and abs(b[k] - v) < 1e-9 for k in (0, 1) for v in (0, 1)):
            continue                                    # the edge of the paper
        m = max(9, int(length * size))
        q = where[i] + (where[j] - where[i]) * np.linspace(0, 1, m)[:, None]
        c = np.clip(np.round(q).astype(int), 0, [W - 1, H - 1])
        cut = min(m // 3, int(thick * .7))                 # lines may fade where many of them meet
        on = soft[c[cut:m - cut, 1], c[cut:m - cut, 0]]
        if on.mean() < (.93 if (i, j) in common else .975):
            continue
        t = (points - a) @ d / (length * length)
        off = np.abs((points - a)[:, 0] * d[1] - (points - a)[:, 1] * d[0]) / length
        if ((off < tol * .7) & (t > tol / length * .8) & (t < 1 - tol / length * .8)).any():
            continue                                    # there is a point on the way: it is two folds
        out += [(tuple(a + d * x), tuple(a + d * y), NAMES[colour]) for x, y, colour in _colours(image, c, thick)]
    return out


def _colours(image, c, thick):
    """[(from, to, colour)] as shares of the way along the pixels c: a fold may change from mountain to valley."""
    m = len(c)
    seen = image[c[:, 1], c[:, 0]].astype(int)
    known = np.flatnonzero(seen >= 0)
    known = known[(known >= .1 * m) & (known <= .9 * m)] if ((known >= .1 * m) & (known <= .9 * m)).any() else known
    if not len(known):
        return [(0.0, 1.0, INK)]
    seen = seen[known]
    most = int(np.bincount(seen, minlength=3).argmax())
    least = int(max(2.5 * thick, .12 * m))
    if len(known) >= 2 * least:                         # the best single place to cut into two colours
        is_red = (seen == RED).astype(int)
        left = np.cumsum(is_red)
        total = left[-1]
        k = np.arange(1, len(seen))
        right_red = total - left[:-1]
        fits = np.maximum(left[:-1] + (len(seen) - k - right_red), k - left[:-1] + right_red)
        k = k[least:-least] if len(k) > 2 * least else k[:0]
        if len(k):
            best = int(k[np.argmax(fits[k - 1])])
            one, two = seen[:best], seen[best:]
            a, b = int(np.bincount(one, minlength=3).argmax()), int(np.bincount(two, minlength=3).argmax())
            if a != b and (one == a).mean() > .9 and (two == b).mean() > .9:
                at = float(known[best - 1] + known[best]) / 2 / (m - 1)
                return [(0.0, at, a), (at, 1.0, b)]
    return [(0.0, 1.0, most)]


def _straighten(pattern):
    """Two pieces of one colour that meet almost in a straight line, with nothing else there, are one fold."""
    while True:
        P = pattern.points
        for v, ds in pattern.at_points().items():
            if len(ds) == 2 and ds[0][1] == ds[1][1] and abs(abs(ds[1][0] - ds[0][0]) - math.pi) < math.radians(7):
                a, b = ds[0][2], ds[1][2]
                keep = [(tuple(P[i]), tuple(P[j]), mv) for i, j, mv in pattern.creases() if v not in (i, j)]
                pattern = Pattern(keep + [(tuple(P[a]), tuple(P[b]), ds[0][1])], pattern.grid)
                break
        else:
            return pattern


def _repair(pattern, drawn, size, thick):
    """Where the pattern can't lie flat for want of a line, look again for one that is faint in the picture.

    drawn(p, q): (share of the line from p to q that is drawn, its fold).
    """
    for _ in range(60):
        lacking = {v: kind for v, kind, _ in pattern.problems() if kind in ("odd", "end")}
        if not lacking:
            break
        P = pattern.points
        have = {(min(a, b), max(a, b)) for a, b, _ in pattern.edges}
        found = []
        for v in lacking:
            ends = [(tuple(P[u]), u in lacking) for u in range(len(P)) if u != v and (min(u, v), max(u, v)) not in have]
            ends += [(end, False) for end, _ in pattern.suggest(v)]
            for end, both in ends:
                d = np.asarray(end) - P[v]
                length = float(np.linalg.norm(d))
                if length * size < thick * 1.2 or length > .45:
                    continue
                turn = math.degrees(math.atan2(d[1], d[0])) / 22.5
                if abs(turn - round(turn)) > .09 and not both:
                    continue
                share, mv = drawn(P[v], np.asarray(end))
                if share >= .9:
                    found.append(((both, share, -length), tuple(P[v]), tuple(end), mv))
        for _, a, b, mv in sorted(found, reverse=True):
            more = Pattern(pattern.segments() + [(a, b, mv)], pattern.grid)
            if len(more) > len(pattern) and len(more.problems()) <= len(pattern.problems()):
                pattern = more
                break
        else:
            break
    return pattern


def _clean(pattern, size, thick):
    """Drop scraps: short lines that stop in the middle of the paper."""
    short = max(12.0, thick * 4) / size
    for _ in range(20):                                 # two points a hair apart are one
        P = pattern.points
        tiny = [(a, b) for a, b, _ in pattern.edges if np.linalg.norm(P[b] - P[a]) < thick * 1.45 / size]
        if not tiny:
            break
        a, b = min(tiny, key=lambda e: np.linalg.norm(P[e[1]] - P[e[0]]))
        onedge = lambda v: int(sum(min(P[v][k], 1 - P[v][k]) < 1e-5 for k in (0, 1)))
        if onedge(a) < onedge(b):
            a, b = b, a
        spot = tuple(P[a])
        move = lambda v: spot if v == b else tuple(P[v])
        pattern = Pattern([(move(i), move(j), mv) for i, j, mv in pattern.creases() if {i, j} != {a, b}], pattern.grid)
    for _ in range(4):
        P, at = pattern.points, pattern.at_points()
        loose = {v for v, ds in at.items() if len(ds) == 1}
        keep = [(tuple(P[a]), tuple(P[b]), mv) for a, b, mv in pattern.creases()
                if not ((a in loose or b in loose) and np.linalg.norm(P[b] - P[a]) < short)]
        if len(keep) == len(pattern):
            return pattern
        pattern = Pattern(keep, pattern.grid)
    return pattern


def _enlarge(rgb, box):
    """A small pattern is read better blown up.  Returns (picture, its left top corner, how much larger, box)."""
    red, blue = _masks(rgb)
    mask = red | blue
    if mask.sum() > 200:
        mask = _largest(mask)
    else:
        grey = rgb.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
        mask = _largest(_contrast(grey, 9))
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return rgb, np.zeros(2), 1.0, box
    side = max(np.ptp(xs), np.ptp(ys))
    if box:
        side = max(box[2] - box[0], box[3] - box[1])
    k = min(3.0, 900 / max(side, 1))
    if k < 1.15:
        return rgb, np.zeros(2), 1.0, box
    m = int(.14 * side) + 8
    lo = np.array([max(0, (box[0] if box else xs.min()) - m), max(0, (box[1] if box else ys.min()) - m)])
    hi = np.array([(box[2] if box else xs.max()) + m, (box[3] if box else ys.max()) + m])
    part = rgb[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1].astype(np.float32)
    big = np.clip(ndimage.zoom(part, (k, k, 1), order=3, grid_mode=True, mode="nearest"), 0, 255).astype(np.uint8)
    if box:
        box = tuple(int(round((v - lo[i % 2] + .5) * k - .5)) for i, v in enumerate(box))
    return big, lo.astype(float), k, box


def read(rgb, box=None):
    """rgb: the picture as an array, height x width x 3.  box: where the paper is, if the person has said."""
    rgb = np.asarray(rgb)[..., :3].astype(np.uint8)
    scale = max(1.0, max(rgb.shape[:2]) / LARGEST)
    if scale > 1:
        rgb = ndimage.zoom(rgb, (1 / scale, 1 / scale, 1), order=1)
        box = box and tuple(int(v / scale) for v in box)
    rgb, corner, larger, box = _enlarge(rgb, box)
    # a little room all round, so that lines on the very edge of the picture still have two sides
    rim = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), axis=0).astype(np.uint8)
    pad = 12
    room = np.full((rgb.shape[0] + 2 * pad, rgb.shape[1] + 2 * pad, 3), rim, np.uint8)
    room[pad:-pad, pad:-pad] = rgb
    rgb = room
    box = box and tuple(v + pad for v in box)
    grey = rgb.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    reach = 9 if larger == 1 else 15
    red, blue = _masks(rgb)
    mask = red | blue
    colour = mask.sum() > 200
    if colour:
        mask = _largest(mask)
        red, blue = red & mask, blue & mask
        # where a red and a blue line cross, the pixels are neither: take whatever is drawn right beside them
        near = ndimage.binary_dilation(mask, iterations=max(2, int(3 * larger)))
        paper = np.median(rgb[near & ~mask].astype(np.float32), axis=0)
        strength = np.abs(rgb.astype(np.float32) - paper).sum(2)
        c = rgb.astype(np.int16)
        other = (c[..., 1] - c[..., 2] > 40) & (10 * c[..., 1] > 7 * c[..., 0])      # yellow and green marks
        mask = mask | (near & (strength > 110) & ~other)
    else:                                               # one colour of line: whatever stands out most
        stand = _contrast(grey, reach)
        if stand.sum() < 200:
            raise FigureError("I can't see any lines in this picture.")
        strength = np.abs(grey - ndimage.median_filter(grey, reach))
        mask = _largest(stand & (strength > .55 * np.percentile(strength[stand], 90)))
        # where many lines cross, ink is most of the surroundings and nothing stands out: fill those in too
        near = ndimage.binary_dilation(mask, iterations=max(2, int(3 * larger)))
        paper = np.median(grey[near & ~mask])
        ink = np.median(grey[mask])
        if abs(ink - paper) > 60:
            mask = mask | (near & ((grey - paper) / (ink - paper) > .55))
    if not mask.any():
        raise FigureError("I can't see any lines in this picture.")
    if box is None:
        box = _square(mask, grey)
    x0, y0, x1, y1 = box
    size = ((x1 - x0) + (y1 - y0)) / 2
    if size < 60:
        raise FigureError("The crease pattern in this picture is too small. Zoom in and take the screenshot again.")
    paper = np.zeros_like(mask)
    paper[max(0, y0 - 3):y1 + 4, max(0, x0 - 3):x1 + 4] = True
    mask = mask & paper
    inner = np.zeros_like(mask)
    inner[y0 + 4:y1 - 3, x0 + 4:x1 - 3] = True
    if colour:
        # grey or black lines: folds that aren't said to be mountain or valley.  They are about as clear as the
        # red and blue ones (a background grid is much fainter), and they join on to them.  The outline is not one.
        plain = (np.ptp(rgb.astype(np.int16), axis=2) < 48) & (strength > .45 * np.median(strength[red | blue]))
        mask, greys = _greys(mask, red | blue, _without_outline(plain, box) & inner, larger)
    else:                                               # the outline of the paper is not a fold
        mask = mask & inner
    found, thick = _lines(mask, size)
    if not found:
        raise FigureError("I can't find straight fold lines in this picture.")
    image = np.full(mask.shape, -1, np.int8)
    if colour:
        image[greys] = INK                              # grey must not borrow a neighbour's colour
        image[red] = RED
        image[blue] = BLUE
    else:
        image[mask] = INK
    unit = lambda p: np.array([(p[0] - x0) / (x1 - x0), (y1 - p[1]) / (y1 - y0)])
    to_px = lambda P: np.c_[x0 + P[:, 0] * (x1 - x0), y1 - P[:, 1] * (y1 - y0)]
    straight = []
    for a, b in found:
        p, q = unit(a), unit(b)
        # a red or blue line lying on the paper's edge is the edge
        if any(abs(p[k] - v) < 4 / size and abs(q[k] - v) < 4 / size for k in (0, 1) for v in (0, 1)):
            continue
        straight.append((p, q))
    if not straight:
        raise FigureError("I can't find fold lines inside a square in this picture.")
    points, lines, tol = _corners(straight, size, thick)
    folds = _folds(points, straight, tol, image, to_px(points), mask, size, thick)
    pattern = Pattern(folds)
    pattern = _straighten(_clean(pattern, size, thick))
    pattern = exact(pattern, slack=max(3.0, thick) / size)
    pattern = _clean(pattern, size, thick)
    soft = ndimage.binary_dilation(mask)

    def drawn(a, b):
        ends = to_px(np.array([a, b]))
        m = max(9, int(np.linalg.norm(ends[1] - ends[0])))
        q = ends[0] + (ends[1] - ends[0]) * np.linspace(0, 1, m)[:, None]
        c = np.clip(np.round(q).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        cut = min(m // 4, int(thick * .7))
        seen = image[c[m // 4:m - m // 4, 1], c[m // 4:m - m // 4, 0]]
        seen = seen[seen >= 0]
        colour = int(np.bincount(seen, minlength=3).argmax()) if len(seen) else INK
        return float(soft[c[cut:m - cut, 1], c[cut:m - cut, 0]].mean()), NAMES[colour]
    pattern = _repair(pattern, drawn, size, thick)
    pattern = exact(pattern, slack=max(3.0, thick) / size)
    back = lambda v, i: int(round(((v - pad) / larger + corner[i % 2]) * scale))
    box = tuple(back(v, i) for i, v in enumerate(box))
    return Reading(pattern, box, bool(colour))
