"""The app must recognise the limbs of its own examples without any hint, also when they are drawn by a shaky hand."""
import copy, math, os, sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from foldwright.app import grow_tree, make_app, read_drawing, tree_levels
from foldwright.figure import Figure
from foldwright.subjects import SUBJECTS
# near enough to look right
SAME = [{"abdomen", "tail"}, {"fin", "leg", "arm"}, {"ear", "horn"}, {"neck", "head"}, {"neck", "body"}, {"branch", "petal"}, {"trunk", "head"}, {"arm", "claw"}]
app, rng = make_app(), np.random.default_rng(7)


def tree(f):
    s = read_drawing(dict(mode="stick", figure=f))
    return grow_tree(s, s[1])


def score(f, model):
    f = copy.deepcopy(f)
    f.tags, f.names, f.kind = {}, {}, "auto"
    t, out = tree(f), []
    for k, e in enumerate(t.limbs):
        try:
            want = model.roles.get(model.limb_between(e.u, e.v))
        except (KeyError, StopIteration, IndexError):
            continue
        got = t.roles.get(k)
        out.append((got == want, got == want or any({got, want} <= s for s in SAME)))
    return out


clean, shaky = [], []
for name, f in SUBJECTS.items():
    model = tree(copy.deepcopy(f))
    clean += score(f, model)
    for _ in range(6):
        g, turn, flip = copy.deepcopy(f), rng.normal(0, .07), rng.choice([-1, 1])
        size = max(abs(v[0]) + abs(v[1]) for v in g.nodes.values())
        for v in g.nodes.values():
            x, y = v[0] * flip + rng.normal(0, .018 * size), v[1] + rng.normal(0, .018 * size)
            v[0], v[1] = x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)
        shaky += score(g, model)
# Two crickets a user drew.  The second has a long abdomen and short walking legs beside long jumping ones.
EDGES = [(1, 2), (2, 3), (3, 4), (4, 5), (2, 6), (2, 7), (3, 8), (3, 9), (3, 10), (3, 11), (4, 12), (12, 13), (13, 14), (4, 15), (15, 16), (16, 17)]
CRICKETS = ("697,263 709,345 711,441 713,575 717,763 572,329 845,296 631,415 789,402 619,491 812,488 586,537 617,675 590,722 854,532 819,715 866,759",
            "704,274 709,344 711,440 712,483 717,762 605,252 789,234 558,391 834,364 556,436 839,418 456,451 617,684 590,721 984,427 815,657 866,758")
WANT = {1: "head", 5: "abdomen", 6: "horn", 7: "horn", 8: "leg", 9: "leg", 10: "leg", 11: "leg", 14: "leg", 17: "leg"}
bad = 0
for k, text in enumerate(CRICKETS):
    f = Figure()
    f.nodes = {i + 1: [float(v) for v in q.split(",")] + [0.0] for i, q in enumerate(text.split())}
    f.edges, f._next = [list(e) for e in EDGES], len(f.nodes)
    s = read_drawing(dict(mode="stick", figure=f))
    for tips in (None, 8):                              # the whole figure, and with small tips left out
        t = next(iter(tree_levels(s, True, 16, tips)[0][1]()))
        got = {n: t.roles.get(j) for j, e in enumerate(t.limbs) for n in (e.u, e.v) if len(t.adj[n]) == 1}
        wrong = {n: (got[n], WANT[n]) for n in got if got[n] != WANT[n]}
        bad += bool(wrong) or t.kind != "insect" or 1 not in got
        print(f"cricket {k + 1}, {len(got)} tips: {t.kind}, wrong: {wrong or 'nothing'}")

a, b = np.mean(clean, 0), np.mean(shaky, 0)
print(f"clean drawings: {a[0]:.0%} exact, {a[1]:.0%} near enough.  shaky drawings: {b[0]:.0%} exact, {b[1]:.0%} near enough")
sys.exit(int(a[1] < .93 or b[1] < .85 or bad > 0))
