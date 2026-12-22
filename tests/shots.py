"""Drives the real window without a screen and saves pictures.  python tests/shots.py OUTDIR"""
import os, sys, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from foldwright.app import make_app, Window
from foldwright import draw
import math
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
app = make_app(); w = Window(); w.show(); app.processEvents()
def snap(n): app.processEvents(); w.grab().save(str(out / f"{n}.png"))
def wait():
    while w.worker is not None: app.processEvents(); time.sleep(.01)
    app.processEvents()
def stroke(*pts):
    c = w.canvas; o, k = c._view()
    P = [QPoint(int(o.x() + x * k), int(o.y() + y * k)) for x, y in pts]
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, P[0])
    for a, b in zip(P, P[1:]):
        for i in range(1, 9): QTest.mouseMove(c, a + (b - a) * i / 8)
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, P[-1])
snap("0_empty")
# hand-drawn person: head circle first, spine, arms in one stroke across the spine, legs
stroke(*[(34 * math.cos(a / 12 * math.tau), -150 + 34 * math.sin(a / 12 * math.tau)) for a in range(13)])
stroke((2, -112), (0, 60)); stroke((-120, 10), (-70, -60), (70, -60), (125, 5)); stroke((-4, 50), (-60, 190)); stroke((3, 62), (62, 190))
print("tips", len(w.canvas.figure.tips()), "pieces joined", len(w.canvas.figure.component(1)) == len(w.canvas.figure.nodes))
snap("1_drawn")
w.compute(); wait(); snap("2_choose")
w.preview(1); snap("2b_base"); w.preview(0); snap("2c_cp")
w.go(2)
for i, s in enumerate(w.plan.steps):
    w.steps.setCurrentRow(i); w.stage.timer.stop()
    if s.kind == "collapse": w.stage.t = s.data["to"]; w.stage.update()
    snap(f"3_{i+1:02d}")
draw.save_tutorial(out / "tutorial.pdf", w.plan); print("page", draw.save_template(out / "template.pdf", w.plan)); draw.save_fold(out / "cp.fold", w.plan)
w.go(0); w.set_mode("shape"); w.examples.setCurrentText("Dinosaur"); w._example(0); snap("4_shape")
w.compute(); wait(); snap("5_shape_choose")
w.cards.button(len(w.plans)-1).click(); snap("5b_outline"); w.go(2); w.steps.setCurrentRow(3); snap("5c_outline_step")
for m, names in (("stick", ("Person", "Dog", "Bird", "Lizard")), ("shape", ("Starfish", "Gingerbread", "House"))):
    w.go(0); w.set_mode(m)
    for n in names:
        w.examples.setCurrentText(n); w._example(0); t = time.time(); w.compute(); wait()
        print(n, round(time.time() - t, 1), [(p.title, *p.stats, len(p.steps)) for p in w.plans]); snap("6_" + n)
for paper in ("A4 sheet",):
    w.paper.setCurrentText(paper); w.go(0); w.compute(); wait(); snap("7_a4")
