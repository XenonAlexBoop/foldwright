"""Crease patterns: drawing them, reading them from a picture, folding them.  python tests/test_pattern.py"""
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPen  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QInputDialog, QMessageBox  # noqa: E402

from foldwright import engine, patternplan, reader, store  # noqa: E402
from foldwright.app import Window, make_app  # noqa: E402
from foldwright.editor import picture_array  # noqa: E402
from foldwright.pattern import Pattern  # noqa: E402
from foldwright.planner import find_plans  # noqa: E402

app = make_app()
tmp = Path(tempfile.mkdtemp()).resolve()
asked = []
QMessageBox.exec = lambda box: (asked.append(box.text()), QMessageBox.Discard)[1]
QMessageBox.warning = staticmethod(lambda *a: asked.append(a[2]))
QMessageBox.information = staticmethod(lambda *a: asked.append(a[2]))
QInputDialog.getText = staticmethod(lambda *a, **k: ("", True))
QDialog.exec = lambda d: QDialog.Rejected


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        check.bad += 1


check.bad = 0

# -- the sums
waterbomb = [((0, 0), (1, 1), "M"), ((0, 1), (1, 0), "M"), ((0, .5), (.5, .5), "V"), ((.5, .5), (1, .5), "V")]
base = Pattern(waterbomb)
check(not base.problems() and base.fold().error < 1e-9, "a waterbomb base lies flat")
check(Pattern(waterbomb[:3]).problems(), "with a line missing it does not")
solved = patternplan.Solved(Pattern(waterbomb))
check(solved.changed == 0, "its layers can be put in order as drawn")

# -- real patterns, made by the app itself, drawn as pictures and read back
plans = find_plans(dict(mode="stick", figure=__import__("foldwright.figure", fromlist=["FIGURES"]).FIGURES["Bird"], paper=(20, 20)))
gridded = next(p for p in plans if p.model is not None)
G = gridded.G
segments = [((a[0] / G, a[1] / G), (b[0] / G, b[1] / G), mv) for a, b, mv, *_ in gridded.creases]
original = Pattern(segments, G)
check(not original.problems(), f"the Bird's own pattern ({len(original)} folds) lies flat")


def picture(pattern, paper="#ffffff", red="#e03020", blue="#2060d0", side=900, wide=2.4, grid=True, margin=60):
    image = QImage(side + 2 * margin, side + 2 * margin, QImage.Format_RGB888)
    image.fill(QColor("#f2f2f2" if paper == "#ffffff" else "#20242c"))
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)

    def at(q):
        return QPointF(margin + q[0] * side, margin + (1 - q[1]) * side)
    p.fillRect(QRectF(margin, margin, side, side), QColor(paper))
    if grid and pattern.grid:
        p.setPen(QPen(QColor("#dddddd" if paper == "#ffffff" else "#3a404c"), 1))
        for k in range(1, pattern.grid):
            p.drawLine(at((k / pattern.grid, 0)), at((k / pattern.grid, 1)))
            p.drawLine(at((0, k / pattern.grid)), at((1, k / pattern.grid)))
    p.setPen(QPen(QColor("#000000" if paper == "#ffffff" else "#e8e8e8"), 3))
    p.drawRect(QRectF(margin, margin, side, side))
    for a, b, mv in pattern.segments():
        p.setPen(QPen(QColor(red if mv == "M" else blue), wide))
        p.drawLine(at(a), at(b))
    p.end()
    return image


def folds(pattern):
    P = pattern.points
    out = set()
    for a, b, mv in pattern.edges:
        if mv != "B":
            out.add((*sorted([tuple(np.round(P[a], 3)), tuple(np.round(P[b], 3))]), mv))
    return out


for name, style in (("on white with its grid", {}), ("dark background", dict(paper="#14161c", red="#ff6a5a", blue="#5aa0ff")),
                    ("small, thin and without a grid", dict(side=620, wide=1.6, grid=False, margin=14))):
    image = picture(original, **style)
    image.save(str(tmp / "cp.png"))
    try:
        got = reader.read(picture_array(image))
        a, b = folds(original), folds(got.pattern)
        check(len(a & b) >= .97 * len(a) and len(b - a) <= .03 * len(a) and not got.pattern.problems(),
              f"read from a picture {name}: {len(a & b)}/{len(a)} folds, {len(b - a)} extra, {len(got.pattern.problems())} problems")
    except engine.FigureError as e:
        check(False, f"read from a picture {name}: {e}")

from foldwright.editor import flatten  # noqa: E402
clear = QImage(1020, 1020, QImage.Format_ARGB32)                # a downloaded picture with a see-through background
clear.fill(QColor(0, 0, 0, 0))
p = QPainter(clear)
p.setRenderHint(QPainter.Antialiasing)
p.setPen(QPen(QColor("#111111"), 3))
p.drawRect(QRectF(60, 60, 900, 900))
for a, b, mv in original.segments():
    p.setPen(QPen(QColor("#e03020" if mv == "M" else "#2060d0"), 2.4))
    p.drawLine(QPointF(60 + 900 * a[0], 960 - 900 * a[1]), QPointF(60 + 900 * b[0], 960 - 900 * b[1]))
p.end()
for name, image in (("with a see-through background", clear), ("very large", picture(original, side=3600, wide=9, margin=200))):
    got = reader.read(picture_array(flatten(image)))
    check(len(folds(original) & folds(got.pattern)) >= .97 * len(original) and not got.pattern.problems(), f"read from a picture {name}")

blank = QImage(400, 400, QImage.Format_RGB888)
blank.fill(Qt.white)
try:
    reader.read(picture_array(blank))
    check(False, "an empty picture is refused")
except engine.FigureError:
    check(True, "an empty picture is refused")


# -- without a grid: the bases of older origami, with lines at multiples of 22.5 degrees
q = .5 * (math.sqrt(2) - 1)
left, right, low, high, mid = (q, .5), (1 - q, .5), (.5, q), (.5, 1 - q), (.5, .5)
bird = [((0, 0), (1, 1)), ((1, 0), (0, 1)),
        ((0, .5), left), (left, mid), (mid, right), (right, (1, .5)),
        ((.5, 0), low), (low, mid), (mid, high), (high, (.5, 1)),
        ((0, 0), low), ((0, 0), left), ((1, 0), low), ((1, 0), right),
        ((1, 1), right), ((1, 1), high), ((0, 1), high), ((0, 1), left),
        (left, low), (low, right), (right, high), (high, left)]
diamond = [((0, .5), (.5, 1)), ((.5, 1), (1, .5)), ((1, .5), (.5, 0)), ((.5, 0), (0, .5))]


def precreased(grey):
    return Pattern([(a, b, "M" if i % 3 else "V") for i, (a, b) in enumerate(bird)] + [(a, b, "U") for a, b in grey])


def rounded(pattern, colour=True):
    P = pattern.points
    return {(*sorted([tuple(np.round(P[a], 2).tolist()), tuple(np.round(P[b], 2).tolist())]), mv if colour else "")
            for a, b, mv in pattern.edges if mv != "B"}


def lines_picture(pattern, mono=False, side=900):
    image = QImage(side + 100, side + 100, QImage.Format_RGB888)
    image.fill(QColor("#ffffff"))
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#000000"), 3))
    p.drawRect(QRectF(50, 50, side, side))
    for a, b, mv in pattern.segments():
        p.setPen(QPen(QColor("#111111" if mono else {"M": "#e03020", "V": "#2060d0", "U": "#999999"}[mv]), 2.4))
        p.drawLine(QPointF(50 + side * a[0], 50 + side * (1 - a[1])), QPointF(50 + side * b[0], 50 + side * (1 - b[1])))
    p.end()
    return image


for name, pattern, mono in (("with grey precreases", precreased(diamond), False),
                            ("in black only", Pattern([(a, b, "U") for a, b in bird]), True)):
    got = reader.read(picture_array(lines_picture(pattern, mono))).pattern
    a, b = rounded(pattern, not mono), rounded(got, not mono)
    check(a == b and not got.grid, f"a pattern without a grid, {name}: {len(a & b)}/{len(a)} folds, {len(b - a)} extra")


def solve(pattern):
    return find_plans(dict(mode="pattern", pattern=pattern, paper=(20, 20), one_colour=False))


plan = solve(Pattern([(a, b, "M") for a, b in bird]))[0]
check(plan.solved and plan.solved.changed > 0 and "turned" in plan.why,
      f"colours that can't all be right are hints: {plan.solved and plan.solved.changed} folds turned")
seen = reader.read(picture_array(lines_picture(plan.pattern))).pattern
again = solve(seen)[0]
check(again.solved and not again.solved.changed, f"colours that are right stay as read: {again.solved and again.solved.changed} folds turned")
t = math.tan(math.pi / 8)
kite = solve(Pattern([((0, 0), (1, t), "V"), ((0, 0), (t, 1), "V"), ((0, 0), (1, 1), "U")]))
check(kite[0].solved and len(kite[0].pattern) == 2 and any(p.title == "Grey lines folded too" for p in kite),
      "a grey precrease is left unfolded, with the other way offered too")

# -- in the window
def wait(w):
    while w.worker is not None or w.searching:
        app.processEvents()
        time.sleep(.01)


w = Window(store.Store(tmp / "data"))
w.resize(1240, 820)
w.show()
app.processEvents()
w.go(0)
QTest.keyClick(w.canvas, Qt.Key_3)
app.processEvents()
c = w.paint
check(w.mode == "pattern" and c.isVisible() and not w.find.isEnabled(), "3 opens the Pattern sheet")


def click(p):
    q = c.to_px(p).toPoint()
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, q)


def line(a, b):
    click(a)
    click(b)


line((0, 0), (1, 1))
line((0, 1), (1, 0))
check(len(c.pattern) == 4 and c.problems, "two diagonals: the middle is marked")
QTest.keyClick(c, Qt.Key_V)
check(c.tool == "valley", "V picks the valley pencil")
w.mirror_box.setCurrentIndex(1)
w.mirror_box.activated.emit(1)
line((0, .5), (.5, .5))
check(not c.problems and len(c.pattern) == 6 and w.find.isEnabled(), "drawn once, mirrored: now it lies flat")
drawn = c.pattern.data()
QTest.keyClick(c, Qt.Key_E)
click((.25, .5))
check(len(c.pattern) == 4, "the eraser takes a line and its mirror image")
QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)
app.processEvents()
if len(c.pattern) != 6:
    w.undo_btn.click()
check(c.pattern.data() == drawn, "undo brings them back")
QTest.keyClick(c, Qt.Key_X)
click((.25, .5))
check(sum(mv == "M" for _, _, mv in c.pattern.segments()) == 6, "X flips a line and its twin")
c.undo()
c.mirror = None

w.compute()
wait(w)
check(len(w.plans) >= 2 and all(isinstance(p, patternplan.PatternPlan) for p in w.plans), f"{len(w.plans)} ways to fold it")
w.go(1)
for k in range(len(w.plans)):
    w.cards.button(k).setChecked(True)
    w.pick(k)
    for view in range(3):
        w.preview(view)
        app.processEvents()
    w.go(2)
    for i in range(w.steps.count()):
        w.steps.setCurrentRow(i)
        app.processEvents()
    check(w.steps.count() >= 4 and w.save_fold.isEnabled(), f"{w.plans[k].title}: {w.steps.count()} steps")
    w.go(1)
w.export_to = None
for what, ending in (("tutorial", "pdf"), ("template", "pdf"), ("fold", "fold")):
    from PySide6.QtWidgets import QFileDialog
    out = tmp / f"{what}.{ending}"
    QFileDialog.getSaveFileName = staticmethod(lambda *a, out=out: (str(out), ""))
    w.export(what)
    check(out.is_file() and out.stat().st_size > 200, f"saves the {what}")

QFileDialog.getSaveFileName = staticmethod(lambda *a: (str(tmp / "base"), ""))
check(w.save_drawing() and not w.unsaved(), "saves the drawing")
kept = json.loads((tmp / "base.foldwright").read_text("utf-8"))
check(kept["mode"] == "pattern" and len(kept["pattern"]["lines"]) == 6, "with its lines")
w.new_drawing("stick")
check(w.mode == "stick" and w.paint.empty() and w.canvas.isVisibleTo(w), "a new stick figure leaves it behind")
check(w.open_path(str(tmp / "base.foldwright")) and w.mode == "pattern" and c.pattern.data() == drawn, "opening brings it back")

image = picture(original)
image.save(str(tmp / "cp.png"))
QApplication.clipboard().setImage(image)
w.new_drawing("pattern")
w.paste_picture()
check(len(c.pattern) == len(original) and not c.problems and c.picture is not None, "pasting a screenshot reads it")
QTest.keyClick(c, Qt.Key_F)
check(c.tool == "frame", "F marks the paper in the picture")
q = [c.to_px(p).toPoint() for p in ((-.01, 1.01), (1.01, -.01))]
QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, q[0])
QTest.mouseMove(c, q[1])
QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, q[1])
check(abs(len(c.pattern) - len(original)) <= 2, f"and reads it again from there ({len(c.pattern)} folds)")
w.close()

w = Window(store.Store(tmp / "data"))
w.show()
app.processEvents()
w.restore()
check(w.mode == "pattern" and len(w.paint.pattern) > 20, "the next start brings the pattern back")

print("failures:", check.bad)
os._exit(1 if check.bad else 0)
