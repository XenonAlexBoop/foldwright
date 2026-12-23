"""The app must recognise the limbs of its own examples without any hint, also when they are drawn by a shaky hand."""
import copy, math, os, sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from foldwright.app import grow_tree, make_app, read_drawing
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
a, b = np.mean(clean, 0), np.mean(shaky, 0)
print(f"clean drawings: {a[0]:.0%} exact, {a[1]:.0%} near enough.  shaky drawings: {b[0]:.0%} exact, {b[1]:.0%} near enough")
sys.exit(int(a[1] < .93 or b[1] < .85))
