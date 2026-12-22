"""Drives the real window without a screen and saves pictures.  python tests/shots.py OUTDIR"""
import os, sys, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foldwright.app import make_app, Window
from foldwright import draw
from foldwright.figure import FIGURES, SHAPES
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
app = make_app(); w = Window(); w.show(); app.processEvents()
def snap(n): app.processEvents(); w.grab().save(str(out / f"{n}.png"))
def run(name):
    w.examples.setCurrentText(name); w._example(0); snap(name + "_draw")
    t = time.time(); w.compute()
    while w.worker is not None: app.processEvents(); time.sleep(.01)
    app.processEvents(); snap(name + "_choose")
    print(name, round(time.time() - t, 1), "s", [(p.title, p.axis, *p.stats, len(p.steps)) for p in w.plans])
for m, names in (("stick", FIGURES), ("shape", SHAPES)):
    w.go(0); w.set_mode(m)
    for n in names:
        run(n); w.go(0)
w.set_mode("stick"); w.paper.setCurrentText("A4 sheet"); run("T. rex"); w.cards.button(len(w.plans) - 1).click(); snap("detail"); w.cards.button(0).click(); w.preview(1); snap("cp"); w.preview(2); snap("base"); w.go(2)
for i, s in enumerate(w.plan.steps):
    w.steps.setCurrentRow(i); w.stage.timer.stop()
    if s.kind == "collapse": w.stage.t = s.data["to"]; w.stage.update()
    snap(f"s{i+1:02d}")
draw.save_tutorial(out / "tutorial.pdf", w.plan); draw.save_template(out / "template.pdf", w.plan)
draw.save_fold(out / "cp.fold", w.plan)
