"""The everyday things: undo and redo, saving, remembering, damaged files.  python tests/test_app.py"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMessageBox  # noqa: E402

from foldwright import views
from foldwright import library, store  # noqa: E402
from foldwright.app import HOME, Window, make_app  # noqa: E402

app = make_app()
tmp = Path(tempfile.mkdtemp()).resolve()         # Windows spells the temporary folder two ways
asked = []                                              # every question the app puts, and the answer to give
answer = [QMessageBox.Discard]
QMessageBox.exec = lambda box: (asked.append(box.text()), answer[0])[1]
QMessageBox.warning = staticmethod(lambda *a: asked.append(a[2]))
QMessageBox.information = staticmethod(lambda *a: asked.append(a[2]))
QInputDialog.getText = staticmethod(lambda *a, **k: ("", True))         # nothing here may wait for a person
QDialog.exec = lambda d: QDialog.Rejected


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        check.bad += 1


check.bad = 0


def window(folder="data"):
    w = Window(store.Store(tmp / folder))
    w.show()
    app.processEvents()
    return w


def wait(w):
    while w.worker is not None or w.searching:
        app.processEvents()
        time.sleep(.01)


w = window()
w.go(HOME)
check(not w.unsaved() and w.canvas.empty(), "starts empty")
w._from_gallery("Cat")
check(len(w.canvas.figure.nodes) > 5 and not w.unsaved() and not asked, "an example loads without a question")
cat = w.drawing_text()

w.canvas.snapshot()
w.canvas.figure.add_stroke([(-200, 100), (-160, 140), (-150, 160)])
w._drawing_changed()
longer = w.drawing_text()
check(w.unsaved() and longer != cat, "a change counts as unsaved")
w.canvas.undo()
check(w.drawing_text() == cat, "undo takes it back")
w.canvas.redo()
check(w.drawing_text() == longer, "redo puts it back")
w.canvas.clear()
w.canvas.undo()
check(w.drawing_text() == longer and w.redo_btn.isEnabled(), "clear can be undone")

name = str(tmp / "my cat")
QFileDialog.getSaveFileName = staticmethod(lambda *a: (name, ""))
w.stout.setValue(70)
check(w.save_drawing() and Path(name + ".foldwright").is_file() and not w.unsaved(), "saves to a file")
check("my cat" in w.windowTitle() and "•" not in w.windowTitle(), "the title names the file")
w.stout.setValue(30)
check(w.unsaved() and "•" in w.windowTitle(), "the title marks unsaved changes")
answer[0] = QMessageBox.Cancel
w.new_drawing()
check(not w.canvas.empty() and len(asked) == 1, "Cancel keeps the drawing")
answer[0] = QMessageBox.Discard
w.new_drawing()
check(w.canvas.empty() and not w.canvas.history, "Discard starts a new one")
check(w.open_path(name + ".foldwright") and w.stout.value() == 70, "opening brings back the drawing and its thickness")
check(w.keep.recent() == [str(Path(name + ".foldwright").resolve())], "it is listed under recent files")

(tmp / "bad.json").write_text('{"mode": "stick", "figure": 5', "utf-8")
before, n = w.drawing_text(), len(asked)
check(not w.open_path(str(tmp / "bad.json")) and w.drawing_text() == before and len(asked) == n + 1, "a damaged file is refused and changes nothing")

w.set_mode("stick")
w.compute()
wait(w)
app.processEvents()
check(len(w.plans) >= 1, "finds ways to fold it")
w.go(2)
w.steps.setCurrentRow(7)
w.paper.setCurrentText("Square, 30 cm")
w.apply_theme("dark")
w.close()

w = window()
w.restore()
check(w.paper.currentText() == "Square, 30 cm" and w.theme_mode == "dark", "paper and appearance are remembered")
check(w.stout.value() == 70 and w.path and not w.unsaved(), "the drawing is back, as saved")
check(len(w.plans) >= 1 and w.index == 7, "the options and the step are back without searching again")
w.go(HOME)
check("Step 8 of" in w.resume_text.text(), "the start page offers to go on")
w._continue()
check(w.pages.currentIndex() == 2, "Continue opens the step")
pdf = str(tmp / "t.pdf")
QFileDialog.getSaveFileName = staticmethod(lambda *a: (pdf, ""))
answer[0] = QMessageBox.Close
w.export("tutorial")
check(Path(pdf).stat().st_size > 10000, "the tutorial saves as PDF")
w.close()

for f in ("session.json", "settings.json", "options.cache"):
    (tmp / "data" / f).write_bytes(b"\x00 not what it should be")
w = window()
w.restore()
check(w.canvas.empty() and not w.plans, "damaged memory files are ignored")
w.close()
(tmp / "data" / "session.json").write_text(json.dumps({"drawing": "[1, 2]", "progress": 4}), "utf-8")
w = window()
w.restore()
check(w.canvas.empty(), "a nonsense session is ignored")
w.close()

w = window("shape")
w.set_mode("shape")
w.examples.setCurrentIndex(1)
w._example(0)
w.compute()
wait(w)
app.processEvents()
check(len(w.plans) >= 1, "shape mode works")
w.close()
w = window("shape")
w.restore()
check(w.canvas.mode == "shape" and w.canvas.outlines and w.plans, "a shape comes back too")
w.close()
# keys, and a second window beside the first
w = window("keys")
w.go(0)
w.activateWindow()
app.processEvents()
w._from_gallery("Dog")
w.canvas.clear()
w.canvas.setFocus()
QTest.keyClick(w.canvas, Qt.Key_Z, Qt.ControlModifier)
check(not w.canvas.empty(), "Ctrl+Z undoes")
QTest.keyClick(w.canvas, Qt.Key_Y, Qt.ControlModifier)
check(w.canvas.empty(), "Ctrl+Y redoes")
QTest.keyClick(w.canvas, Qt.Key_E)
check(w.canvas.tool == "erase", "E picks the eraser")
w.canvas.undo()
w.save_state()
second = window("keys")
second.restore()
second.save_state()
check(not second.keep.first and second.canvas.empty() and w.keep.session["drawing"] == w.drawing_text(), "a second window leaves the first one's work alone")
second.close()
w.close()
w = window("keys")
check(w.keep.first, "the next start keeps the work again")
w.close()

# a named model, saved as a folder of its own
asked.clear()
QInputDialog.getText = staticmethod(lambda *a, **k: ("Rex: the 1st?", True))
QMessageBox.question = staticmethod(lambda *a: (asked.append(a[2]), QMessageBox.Yes)[1])
QDialog.exec = lambda d: QDialog.Accepted
w = window("model")
w.new_drawing("stick")
check(w.name == "Rex: the 1st?" and w.name_edit.text() == w.name, "a new drawing is asked its name")
QInputDialog.getText = staticmethod(lambda *a, **k: ("", False))
w._from_gallery("Fish")
check(w.name == "Fish", "an example brings its name")
w.name_edit.clear()
QTest.keyClicks(w.name_edit, "Melc mare")
check(w.name == "Melc mare" and w.canvas.tool == "draw", "typing a name does not pick tools")
w.new_drawing()
check(w.name == "Melc mare" and not w.canvas.empty(), "cancelling the name keeps the drawing")
w.set_name("Rex: the 1st?")
check(not w.save_model() and not w.model_action.isEnabled(), "nothing to save before there are folds")
w.compute()
wait(w)
app.processEvents()
library_folder = tmp / "Origami"
library_folder.mkdir()
w.keep.settings["library"] = str(library_folder)
w.go(2)
w.steps.setCurrentRow(w.steps.count() - 1)
check(w.next.text() == "Save model…", "the last step offers to save the model")
answer[0] = QMessageBox.Close
w._next()
folder = library_folder / "Rex the 1st"
made = sorted(p.name for p in folder.iterdir())
check(made == sorted(["Rex the 1st.foldwright", "Rex the 1st.fold", "Rex the 1st template.pdf",
                      "Rex the 1st template by steps.pdf", "Rex the 1st tutorial.pdf"]), f"writes the five files {made}")
check(not w.unsaved() and w.path == str(folder / "Rex the 1st.foldwright") and w.keep.settings["library"] == str(library_folder),
      "remembers where it went")
asked.clear()
check(w.save_model() and any("Replace" in q for q in asked), "asks before replacing")
w.paper.setCurrentText("Square, 30 cm")
w.finest.setCurrentIndex(3)
text = w.drawing_text()
w.paper.setCurrentText("Square, 15 cm")
w.finest.setCurrentIndex(1)
w.read_text(text)
check(w.paper.currentText() == "Square, 30 cm" and w.finest.currentIndex() == 3, "a saved model brings back its sheet and grid")
w.paper.setCurrentText("Square, 20 cm")
w.finest.setCurrentIndex(0)
w.keep.settings["library"] = str(tmp)
check(w._place() == library_folder, "a saved model goes back to its own place")
w.path = None
w.keep.settings.pop("library")
check(w._place() == library_folder, "with nothing remembered, models saved before show the place")
w.path = str(folder / "Rex the 1st.foldwright")
w.save_state()
w.close()
w = window("model")
w.restore()
check(w.name == "Rex the 1st" and w.planned == w._content(), "the name comes back")
w.stout.setValue(90)
asked.clear()
QMessageBox.question = staticmethod(lambda *a: (asked.append(a[2]), QMessageBox.No)[1])
check(not w.save_model() and "changed the drawing" in asked[0], "warns when the folds are for an older drawing")
w.stout.setValue(45)
old = json.loads(w.drawing_text())
del old["name"]
(tmp / "Caine.foldwright").write_text(json.dumps(old), "utf-8")
answer[0] = QMessageBox.Discard
check(w.open_path(str(tmp / "Caine.foldwright")) and w.name == "Caine", "an older file is named after itself")
check([library.file_name(n) for n in ("CON", "a/b\\c", "  ..  ", "Șarpe. ")] == ["CON_", "abc", "", "Șarpe"], "names become safe file names")
w.close()

# animations: the option being waited for is made first, even if another one was already being worked on
class Slow:
    def __init__(self):
        self.moving = False

    def frames(self, stop, on_part=None):
        if not stop():
            made.append(self)
            self.moving = True


made, a, b, c = [], Slow(), Slow(), Slow()
worker = views.Worker(None, plans=[a, b, c])
worker.wanted = b
a.model = b.model = c.model = True
worker._animate([a, b, c])
check(made == [b, a, c], "the chosen option is animated first")
made, a.moving, b.moving, c.moving = [], False, False, False


def once(stop, on_part=None):                                       # the reader moves on to c while a is being made
    a.frames = lambda s, on_part=None: Slow.frames(a, s)
    worker.wanted, worker.waiting = c, True
    Slow.frames(a, stop)


worker.wanted, worker.waiting = a, False
a.frames = once
worker._animate([a, b, c])
check(made == [c, a, b], "an option that is waited for goes ahead of one in the making")

print("failures:", check.bad)
sys.exit(1 if check.bad else 0)
