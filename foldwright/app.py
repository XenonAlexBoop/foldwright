"""The desktop window: start, draw, choose, fold."""
from __future__ import annotations

import base64
import copy
import json
import math
import os
import sys
from html import escape
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QImageReader, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QInputDialog, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar, QScrollArea, QSlider,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import background, draw, engine, library, roles, store, theme, update
from . import reader
from .canvas import Canvas
from .editor import PatternCanvas, picture_array
from .figure import FIGURES, SHAPES, Figure
from .follow import Follow
from .pattern import Pattern
from .planner import (GRIDS, SMALLEST, beginner_plan, find_plans, fitting_grid, grow_tree, ladder, read_drawing, suggested,   # noqa: F401
                      tree_levels)
from .subjects import SUBJECTS
from .patternplan import PatternPlan, broken
from .tutorial import OutlinePlan, Step
from .views import Card, Gallery, Improver, Viewer, Worker, figure_picture
from .widgets import Bubble, button, card, label, readable, restyle, tool

PAPERS = {"Square, 15 cm": (15, 15), "Square, 20 cm": (20, 20), "Square, 30 cm": (30, 30), "Square, 50 cm": (50, 50),
          "A4 sheet": (21, 29.7), "Custom size": None}
TOOLS = (("Pencil", "draw", "pencil", "P", "Draw a stroke"),
         ("Move", "move", "move", "M", "Drag a joint, or draw a box round several and move them together"),
         ("Eraser", "erase", "eraser", "E", "Click a limb or shape to remove it"),
         ("Label", "label", "label", "L", "Say what each limb is, or drag it thicker"),
         ("Symmetry", "symmetry", "symmetry", "S", "Click one limb end, then its twin. Drag along the body to set the middle"))
PATTERN_TOOLS = (("Mountain", "mountain", "mountain", "M", "Draw mountain folds (red)"),
                 ("Valley", "valley", "valley", "V", "Draw valley folds (blue)"),
                 ("Flip", "swap", "swap", "X", "Click a line to turn mountain into valley, or back"),
                 ("Eraser", "erase", "eraser", "E", "Click a line to remove it"),
                 ("Paper", "frame", "frame", "F", "Read the picture again: drag from one corner of the paper to the other"))
PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
SPEEDS = (("Very slow", .15), ("Slow", .45), ("Normal speed", 1.0), ("Fast", 2.0))
SIDE = 320                      # width of the text beside the picture
HOME = 3                        # the start page; 0 is Draw, 1 Choose, 2 Fold
FILES = "Foldwright drawing (*.foldwright *.json)"
IMAGES = "Pictures (*.png *.jpg *.jpeg *.webp *.bmp *.gif)"
SITE = "https://github.com/XenonAlexBoop/foldwright"


class SaveModel(QDialog):
    """Name the finished model and say where its folder goes."""

    def __init__(self, parent, name, place, plan):
        super().__init__(parent)
        self.setWindowTitle("Save model")
        self.setMinimumWidth(520)
        self.plan, self.place = plan, Path(place)
        col = QVBoxLayout(self)
        col.setContentsMargins(20, 18, 20, 16)
        col.setSpacing(8)
        col.addWidget(label("Name of your model", "h2"))
        self.name = QLineEdit(name)
        self.name.setMaxLength(60)
        self.name.setPlaceholderText("For example: Shark")
        self.name.setAccessibleName("Name of your model")
        self.name.textChanged.connect(self._show)
        col.addWidget(self.name)
        col.addSpacing(6)
        col.addWidget(label("Save in", "h2"))
        row = QHBoxLayout()
        self.where = label("")
        row.addWidget(self.where, 1)
        row.addWidget(button("Change…", self._change))
        col.addLayout(row)
        col.addSpacing(6)
        self.what = label("", "soft")
        col.addWidget(self.what)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        restyle(self.buttons.button(QDialogButtonBox.Save), "go")
        col.addWidget(self.buttons)
        self._show()

    def _change(self):
        start = self.place
        while not start.is_dir() and start != start.parent:
            start = start.parent
        chosen = QFileDialog.getExistingDirectory(self, "Where to keep your models", str(start))
        if chosen:
            self.place = Path(chosen)
            self._show()

    def model_name(self):
        return library.file_name(self.name.text())

    def folder(self):
        return library.target(self.place, self.model_name())

    def _show(self, *_):
        name = self.model_name()
        self.where.setText(str(self.place))
        self.buttons.button(QDialogButtonBox.Save).setEnabled(bool(name))
        if name:
            made = library.files(self.folder(), name, self.plan)
            self.what.setText(f"Creates the folder <b>{self.folder().name}</b> with:<br>" + "<br>".join(p.name for p in made.values()))
        else:
            self.what.setText("Give your model a name.")


class Window(QMainWindow):
    def __init__(self, keep=None):
        """keep: the Store that remembers the work between runs.  Without one (the tests) nothing is read or written."""
        super().__init__()
        self.keep = keep
        self.setWindowTitle("Foldwright")
        self.setAcceptDrops(True)
        self.resize(1240, 820)
        self.plans, self.plan, self.worker, self.index, self.fresh = [], None, None, 0, True
        self.searching, self.retired, self.tree, self.improver, self.job = False, [], None, None, None
        self.path, self.saved = None, None              # the file of this drawing, and what was last written to it
        self.name, self.planned = "", None              # what the model is called; the drawing the options are for
        self.plans_key, self.progress, self.plans_unsaved = None, {}, False
        self.theme_mode = self._setting("theme", "auto")
        self.tools = []                                 # buttons with icons, redrawn when the look changes
        self.keys = {}                                  # key -> the buttons it presses; the one on screen gets it
        Bubble.wanted = self._setting("bubbles", True)
        theme.use(self.theme_mode)
        self.autosave = QTimer(self)
        self.autosave.setSingleShot(True)
        self.autosave.setInterval(700)
        self.autosave.timeout.connect(self.save_state)

        root = QWidget(objectName="page")
        self.setCentralWidget(root)
        col = QVBoxLayout(root)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self._top_bar())
        self.pages = QStackedWidget()
        col.addWidget(self.pages)
        for make in (self._draw_page, self._choose_page, self._fold_page, self._home_page):
            self.pages.addWidget(make())
        self.along = None                               # the full-screen window, while it is open
        self._actions()
        self._restore_settings()
        self.apply_theme()
        self.go(0)
        self._refresh()
        self.canvas.setFocus()

    def _setting(self, name, default):
        value = self.keep.settings.get(name, default) if self.keep else default
        return value if isinstance(value, type(default)) else default

    # -- the frame around every page
    def _top_bar(self):
        bar = QWidget(objectName="bar")
        bar.setAttribute(Qt.WA_StyledBackground)
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 8, 14, 8)
        row.setSpacing(6)
        brand = button("Foldwright", lambda: self.go(HOME), "brand", tip="Start page")
        brand.setIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
        brand.setIconSize(QSize(24, 24))
        row.addWidget(brand)
        Bubble(brand, "Ctrl+H", on_bar=True)
        row.addSpacing(30)
        self.tabs = QButtonGroup(self)
        for k, t in enumerate(("1  Draw", "2  Choose", "3  Fold")):
            b = button(t, lambda _=0, k=k: self.go(k), check=True)
            self.tabs.addButton(b, k)
            row.addWidget(b)
            self._key(b, f"Ctrl+{k + 1}", on_bar=True)
        row.addStretch()
        self.update_btn = button(f"Version {update.VERSION}", self._update_click, tip="Look for a newer version")
        row.addWidget(self.update_btn)
        self._key(self.update_btn, "Ctrl+U", on_bar=True)
        self.theme_btn = button("", self._toggle_theme, tip="Light or dark")
        self.theme_btn.setAccessibleName("Switch between light and dark")
        row.addWidget(self.theme_btn)
        self._key(self.theme_btn, "Ctrl+D", on_bar=True)
        self.menu_btn = button("Menu", tip="Files, settings and help")
        self.menu = QMenu(self.menu_btn)
        self.menu_btn.clicked.connect(lambda: self.menu.popup(self.menu_btn.mapToGlobal(self.menu_btn.rect().bottomLeft())))
        row.addWidget(self.menu_btn)
        self._key(self.menu_btn, "F10", on_bar=True)
        return bar

    # -- keys, and the bubbles that name them
    def _key(self, widget, key, shown=None, do=None, on_bar=False):
        """`key` presses `widget` while it is on screen, and a bubble on its corner says so."""
        Bubble(widget, shown or key, on_bar)
        for k in (key, "Enter") if key == "Return" else (key,):
            if k not in self.keys:
                self.keys[k] = []
                QShortcut(QKeySequence(k), self, activated=lambda k=k: self._pressed(k))
            self.keys[k].append((widget, do or widget.click))

    def _pressed(self, key):
        for widget, do in self.keys[key]:
            if widget.isVisible() and widget.isEnabled():
                return do()

    def _bubbles(self, on):
        Bubble.show_all(on)
        if self.keep:
            self.keep.settings["bubbles"] = on
            self.keep.save_settings()

    def _action(self, text, slot, keys=(), menu=None):
        a = QAction(text, self)
        if keys:
            a.setShortcuts([QKeySequence(k) for k in keys])
        a.triggered.connect(lambda _=False: slot())
        self.addAction(a)
        if menu is not None:
            menu.addAction(a)
        return a

    def _actions(self):
        m = self.menu
        self._action("Start page", lambda: self.go(HOME), ["Ctrl+H"], m)
        self._action("New drawing", lambda: self.new_drawing("stick" if self.pages.currentIndex() == HOME else None), ["Ctrl+N"], m)
        self._action("Open…", self.open_drawing, ["Ctrl+O"], m)
        self.recent_menu = m.addMenu("Open recent")
        self._action("Save", self.save_drawing, ["Ctrl+S"], m)
        self._action("Save as…", lambda: self.save_drawing(new=True), ["Ctrl+Shift+S"], m)
        m.addSeparator()
        self.model_action = self._action("Save model…", self.save_model, ["Ctrl+M"], m)
        self.export_action = self._action("Save the tutorial as PDF…", lambda: self.export("tutorial"), ["Ctrl+E"], m)
        m.addSeparator()
        self.undo_action = self._action("Undo", lambda: self.board.undo(), ["Ctrl+Z"], m)
        self.redo_action = self._action("Redo", lambda: self.board.redo(), ["Ctrl+Y", "Ctrl+Shift+Z"], m)
        m.addSeparator()
        looks = m.addMenu("Appearance")
        self.looks = {}
        for mode, text in (("auto", "Same as the computer"), ("light", "Light"), ("dark", "Dark")):
            a = self.looks[mode] = looks.addAction(text, lambda mode=mode: self.apply_theme(mode))
            a.setCheckable(True)
        self.bubble_action = m.addAction("Key bubbles on the buttons")
        self.bubble_action.setCheckable(True)
        self.bubble_action.setChecked(Bubble.wanted)
        self.bubble_action.toggled.connect(self._bubbles)
        self._action("Keyboard shortcuts", self.show_shortcuts, ["F1"], m)
        self._action("About Foldwright", self.show_about, menu=m)
        m.addSeparator()
        self._action("Quit", self.close, ["Ctrl+Q"], m)
        self._action("Find ways to fold it", self.compute, ["Ctrl+Return"])
        fold = self.pages.widget(2)
        for key, slot in ((Qt.Key_Home, lambda: self.steps.setCurrentRow(0)), (Qt.Key_End, lambda: self.steps.setCurrentRow(self.steps.count() - 1))):
            QShortcut(QKeySequence(key), fold, slot, context=Qt.WidgetWithChildrenShortcut)
        self.menu.aboutToShow.connect(self._fill_recent)

    def _fill_recent(self):
        self.recent_menu.clear()
        files = self.keep.recent() if self.keep else []
        for p in files:
            self.recent_menu.addAction(Path(p).name, lambda p=p: self.open_path(p))
        if not files:
            self.recent_menu.addAction("Nothing yet").setEnabled(False)

    def show_shortcuts(self):
        rows = [("New, open, save", "Ctrl+N, Ctrl+O, Ctrl+S"), ("Draw, Choose, Fold", "Ctrl+1, Ctrl+2, Ctrl+3"), ("Undo, redo, clear", "Ctrl+Z, Ctrl+Y, Ctrl+Del"),
                ("Stick figure, shape, crease pattern", "1, 2, 3"),
                ("Crease pattern: mountain, valley, flip, eraser", "M, V, X, E"), ("Open or paste a picture", "Ctrl+I, Ctrl+V"), ("Pencil, move, eraser, label, symmetry", "P, M, E, L, S"), ("Find ways to fold", "Ctrl+Enter"),
                ("Choose a way to fold it", "↑ and ↓, then Enter"), ("Next and previous step", "→ and ←"), ("Play, pause, play again", "Space"),
                ("Speed, dashed lines, fingers", "V, L, F"), ("First and last step", "Home and End"), ("Fold along on the whole screen", "F11"),
                ("Save model (all its files)", "Ctrl+M"), ("Save the tutorial", "Ctrl+E"), ("Zoom a diagram", "Mouse wheel; double-click to reset")]
        QMessageBox.information(self, "Keyboard shortcuts", "<table cellpadding='4'>" + "".join(f"<tr><td>{a}</td><td><b>{b}</b></td></tr>" for a, b in rows) + "</table>")

    def show_about(self):
        box = QMessageBox(self)
        box.setWindowTitle("About Foldwright")
        box.setIconPixmap(QPixmap(str(Path(__file__).with_name("icon.png"))).scaledToWidth(64, Qt.SmoothTransformation))
        box.setText(f"<b>Foldwright {update.VERSION}</b><br>Draw anything. Fold it from one square of paper.<br><br>"
                    f"Free. <a href='{SITE}'>Source code and new versions</a><br><br>"
                    "Built with Qt for Python (LGPL), NumPy and SciPy (BSD) and PySAT (MIT).<br>"
                    "Your drawings stay on this computer.")
        log = box.addButton("Open the log folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is log:
            self.open_folder(store.home())

    @staticmethod
    def open_folder(path):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        Path(path).mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    # -- looks
    def _toggle_theme(self):
        self.apply_theme("light" if theme.dark else "dark")

    def apply_theme(self, mode=None):
        if mode:
            self.theme_mode = mode
        theme.use(self.theme_mode)
        app = QApplication.instance()
        app.setPalette(theme.palette())
        app.setStyleSheet(theme.style())
        for b in self.tools:
            b.setIcon(theme.icon(b.icon_name))
        self.theme_btn.setIcon(theme.icon("sun" if theme.dark else "moon", "#C9D1E6"))
        for k, a in self.looks.items():
            a.setChecked(k == self.theme_mode)
        for b in self.cards.buttons():
            b.pic = None
            b.update()
        self.gallery.redraw()
        self._colours()
        self._fill_home()
        self._touch()

    # -- what is remembered between runs
    def _restore_settings(self):
        if not self.keep:
            return
        s = self.keep.settings
        for side in ("front", "back"):
            c = QColor(str(s.get(side, "")))
            if c.isValid():
                draw.PAPER[side] = c
                if side == "back":
                    self.back_colour = c
        self.one_colour.setChecked(bool(s.get("one_colour")))
        for box, v in ((self.w_cm, s.get("w_cm")), (self.h_cm, s.get("h_cm"))):
            if isinstance(v, (int, float)):
                box.setValue(v)
        if s.get("paper") in PAPERS:
            self.paper.setCurrentText(s["paper"])
        self.finest.setCurrentIndex(self._setting("finest", 0) % self.finest.count())
        self.speed.setCurrentIndex(self._setting("pace", 2) % self.speed.count())
        if isinstance(s.get("geometry"), str):
            self.restoreGeometry(QByteArray(base64.b64decode(s["geometry"])))

    def _settings_now(self):
        return dict(theme=self.theme_mode, front=draw.PAPER["front"].name(), back=self.back_colour.name(), one_colour=self.one_colour.isChecked(),
                    w_cm=self.w_cm.value(), h_cm=self.h_cm.value(), paper=self.paper.currentText(), finest=self.finest.currentIndex(),
                    pace=self.speed.currentIndex(), geometry=base64.b64encode(bytes(self.saveGeometry())).decode())

    def _touch(self):
        """Something worth keeping changed: write it down in a moment."""
        self._retitle()
        if self.keep and hasattr(self, "autosave"):
            self.autosave.start()

    def save_state(self):
        if not self.keep:
            return
        self.autosave.stop()
        self.keep.settings.update(self._settings_now())
        self.keep.save_settings()
        if self.plans and self.plans_unsaved and not self.searching and self.worker is None:
            self.plans_unsaved = not self.keep.save_plans(self.plans_key, self.plans)
        chosen = self.plans.index(self.plan) if self.plan in self.plans else 0
        self.keep.save_session(dict(drawing=self.drawing_text(), path=self.path, saved=self.saved, plans_key=self.plans_key,
                                    planned=self.planned, chosen=chosen, progress={str(k): v for k, v in self.progress.items()}))

    def restore(self):
        """Bring back the last session: the drawing, its options and the step that was reached."""
        s = self.keep.session if self.keep and self.keep.first else {}
        if not s.get("drawing"):
            return
        try:
            self.read_text(s["drawing"])
        except (ValueError, KeyError, TypeError, AttributeError):
            store.log("the last session could not be read")
            return
        self.canvas.forget()
        self.paint.forget()
        self.path = s.get("path") if isinstance(s.get("path"), str) else None
        self.saved = s.get("saved")
        self.planned = s.get("planned")
        if not self.name and self.path:
            self.set_name(Path(self.path).stem)
        plans = self.keep.load_plans(s.get("plans_key"))
        if plans:
            self.plans_key = s.get("plans_key")
            self.job = self._job()
            self.fresh = True
            for plan in plans:
                self._found(plan, show=False)
            self.progress = {int(k): list(v) for k, v in (s.get("progress") or {}).items() if str(k).isdigit()}
            k = s.get("chosen", 0)
            k = k if isinstance(k, int) and 0 <= k < len(self.plans) else 0
            self.cards.button(k).setChecked(True)
            self.pick(k)
            self.plans_unsaved = False
            self._animate()
        self._retitle()
        self._refresh()
        self._fill_home()

    # -- updates
    def watch_updates(self, feed=update.FEED):
        """Ask GitHub quietly for a newer version; only say something if there is one."""
        self.updater, self.asked, self.offer = update.Updater(self, feed), False, None
        u = self.updater
        u.found.connect(self._update_found)
        u.current.connect(lambda: self._update_say("You have the newest version."))
        u.failed.connect(self._update_say)
        u.progress.connect(lambda p: self.update_btn.setText(f"Downloading… {p}%"))
        u.ready.connect(self._update_ready)
        u.check()

    def _offer(self, text, on):
        b = self.update_btn
        b.setText(text)
        b.setProperty("offer", "true" if on else "false")
        b.style().unpolish(b)
        b.style().polish(b)

    def _update_found(self, version):
        self.offer = version
        self._offer(f"Update to {version}", True)
        self.update_btn.setToolTip("Downloads the new version, installs it and opens your drawing again")
        self.update_btn.setEnabled(True)

    def _update_say(self, text):
        self.update_btn.setEnabled(True)
        self._offer(f"Update to {self.offer}" if self.offer else f"Version {update.VERSION}", bool(self.offer))
        if self.asked:                                  # stay silent unless the person asked
            QMessageBox.information(self, "Updates", text)
        self.asked = False

    def _update_click(self):
        if not hasattr(self, "updater"):
            self.watch_updates()
        self.asked = True
        if self.offer is None:
            self.update_btn.setEnabled(False)
            self.update_btn.setText("Looking…")
            self.updater.check()
        elif self.updater.start():
            self.update_btn.setEnabled(False)
            self._offer("Downloading… 0%", False)

    def _update_ready(self, path):
        try:
            self.keep_drawing()
            self.save_state()
        except OSError:
            self._update_say("I couldn't keep your drawing, so I didn't update. Save it yourself and try again.")
            return
        if self.updater.install(path):
            self.close()
        else:
            self._update_say("The installer didn't start. Nothing was changed.")

    @staticmethod
    def _kept():
        return Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)) / "drawing-before-update.json"

    def keep_drawing(self):
        p = self._kept()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.drawing_text(), "utf-8")

    def bring_back(self):
        """Open the drawing that was on screen before an update."""
        p = self._kept()
        try:
            text = p.read_text("utf-8")
            p.unlink()
        except OSError:
            return False
        try:
            if self.keep is None or not self.keep.session.get("drawing"):
                self.read_text(text)
        except (ValueError, KeyError, TypeError):
            return False
        return True

    # -- start page
    def _home_page(self):
        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(36, 30, 36, 28)
        row.setSpacing(32)
        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(label("Draw anything.\nFold it from one square.", "h0"))
        left.addWidget(label("Sketch a stick figure or a shape and Foldwright works out the folds, then teaches you each one.", "soft"))
        left.addSpacing(8)
        starts = []
        for text, slot, name in (("New stick figure", lambda: self.new_drawing("stick"), "go"), ("New shape", lambda: self.new_drawing("shape"), None),
                                 ("Open a drawing…", self.open_drawing, None), ("Fold a crease pattern…", lambda: self.new_drawing("pattern"), None)):
            starts.append(button(text, slot, name))
            left.addWidget(starts[-1])
        Bubble(starts[0], "Ctrl+N")
        self._key(starts[1], "Ctrl+Shift+N")
        Bubble(starts[2], "Ctrl+O")
        left.addSpacing(10)
        self.resume, col = card("WHERE YOU LEFT OFF")
        top = QHBoxLayout()
        self.resume_pic = label("", wrap=False)
        self.resume_pic.setFixedSize(84, 84)
        top.addWidget(self.resume_pic)
        self.resume_text = label("")
        top.addWidget(self.resume_text, 1)
        col.addLayout(top)
        self.resume_btn = button("Continue", self._continue)
        col.addWidget(self.resume_btn)
        self._key(self.resume_btn, "Return", "Enter")
        left.addWidget(self.resume)
        self.recent_card, col = card("RECENT FILES", spacing=2)
        self.recent_box = QVBoxLayout()
        col.addLayout(self.recent_box)
        left.addWidget(self.recent_card)
        left.addStretch()
        holder = QWidget(objectName="page")
        holder.setLayout(left)
        left.setContentsMargins(0, 0, 0, 0)
        holder.setFixedWidth(360)
        row.addWidget(holder)
        right = QVBoxLayout()
        right.addWidget(label("Or start from an example", "h1"))
        self.gallery = Gallery(SUBJECTS)
        self.gallery.chosen.connect(self._from_gallery)
        right.addWidget(self.gallery, 1)
        row.addLayout(right, 1)
        return page

    def _fill_home(self):
        if not hasattr(self, "resume"):
            return
        c = self.board
        self.resume.setVisible(not c.empty())
        if not c.empty():
            name = self.name or (Path(self.path).stem if self.path else "Your drawing")
            if self.plan is not None and self.plans:
                at = self.progress.get(self.plans.index(self.plan) if self.plan in self.plans else 0, [0, 0])[0]
                where = f"Step {at + 1} of {len(self.plan.steps)}" if at else "Ready to fold"
                self.resume_text.setText(f"<b>{escape(name)}</b><br>{where}")
                self.resume_btn.setText("Continue folding" if at else "See the ways to fold it")
            else:
                self.resume_text.setText(f"<b>{escape(name)}</b><br>{dict(stick='Stick figure', shape='Shape', pattern='Crease pattern')[self.mode]}")
                self.resume_btn.setText("Continue drawing")
            if self.mode == "stick":
                self.resume_pic.setPixmap(figure_picture(c.figure, 84))
            else:
                self.resume_pic.setPixmap(theme.icon(self.mode, size=64).pixmap(64, 64))
        while self.recent_box.count():
            w = self.recent_box.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        files = self.keep.recent()[:4] if self.keep else []
        for p in files:
            self.recent_box.addWidget(button(Path(p).stem, lambda _=0, p=p: self.open_path(p), "flat", tip=p))
        self.recent_card.setVisible(bool(files))

    def _continue(self):
        if self.plan is not None and self.plans:
            at = self.progress.get(self.plans.index(self.plan), [0, 0])[0]
            self.go(2 if at else 1)
        else:
            self.go(0)

    def _from_gallery(self, name):
        if not self._let_go():
            return
        self.go(0)
        self.set_mode("stick")
        self.path = None
        self.set_name(name)
        self.examples.setCurrentText(name)
        self._example(0)

    # -- page 1
    def _draw_page(self):
        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(14, 14, 14, 14)
        row.setSpacing(14)
        self.mode = "stick"
        self.canvas = Canvas()
        self.paint = PatternCanvas()
        self.paint.changed.connect(self._drawing_changed)
        self.paint.told.connect(self._hint)
        self.canvas.changed.connect(self._drawing_changed)
        self.canvas.switched.connect(lambda m: self.set_mode(m))

        rail_box, rail = card(spacing=4)
        rail.setContentsMargins(6, 8, 6, 8)
        self.tool_group = QButtonGroup(self)

        rail.setSpacing(6)

        def add(b):
            b.setFixedWidth(68)
            b.setProperty("keyed", True)                 # room above the icon for the bubble
            rail.addWidget(b)
            self.tools.append(b)
            return b
        for k, (t, m, icon, key, tip) in enumerate(TOOLS):
            b = add(tool(t, icon, lambda _=0, m=m: self.set_tool(m), check=True, tip=f"{tip}  ({key})"))
            self.tool_group.addButton(b, k)
            self._key(b, key)
        self.paint_group = QButtonGroup(self)
        for k, (t, m, icon, key, tip) in enumerate(PATTERN_TOOLS):
            b = add(tool(t, icon, lambda _=0, m=m: self.set_tool(m), check=True, tip=f"{tip}  ({key})"))
            self.paint_group.addButton(b, k)
            self._key(b, key)
        self.paint_group.button(0).setChecked(True)
        rail.addStretch()
        self.undo_btn = add(tool("Undo", "undo", lambda: self.board.undo(), tip="Undo  (Ctrl+Z)"))
        self.redo_btn = add(tool("Redo", "redo", lambda: self.board.redo(), tip="Redo  (Ctrl+Y)"))
        self.clear_btn = add(tool("Clear", "trash", lambda: self.board.clear(), tip="Remove everything. Undo brings it back."))
        Bubble(self.undo_btn, "Ctrl+Z")
        Bubble(self.redo_btn, "Ctrl+Y")
        self._key(self.clear_btn, "Ctrl+Del")
        row.addWidget(rail_box)

        left = QVBoxLayout()
        left.setSpacing(8)
        modes = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        for k, (t, m, icon, tip) in enumerate((("Stick figure", "stick", "stick", "Each stroke is a limb"), ("Shape", "shape", "shape", "Draw outlines"),
                                            ("Pattern", "pattern", "pattern", "Fold lines: draw them, or read them from a picture"))):
            b = tool(t, icon, lambda _=0, m=m: self.set_mode(m), check=True, tip=tip, under=False)
            self.mode_group.addButton(b, k)
            self.tools.append(b)
            modes.addWidget(b)
            self._key(b, str(k + 1))
        modes.addSpacing(10)
        self.examples = QComboBox()
        self.examples.setAccessibleName("Start from an example")
        self.examples.activated.connect(self._example)
        modes.addWidget(self.examples)
        modes.addStretch()
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(60)
        self.name_edit.setFixedWidth(230)
        self.name_edit.setPlaceholderText("Name your model")
        self.name_edit.setAccessibleName("Name of your model")
        self.name_edit.textEdited.connect(self._renamed)
        modes.addWidget(self.name_edit)
        left.addLayout(modes)
        self.canvas.told.connect(self._hint)
        self.sheets = QStackedWidget()
        self.sheets.addWidget(self.canvas)
        self.sheets.addWidget(self.paint)
        left.addWidget(self.sheets, 1)
        below = QWidget(objectName="page")                 # a fixed height: the sheet must not move under the pencil
        below.setFixedHeight(56)
        words = QVBoxLayout(below)
        words.setContentsMargins(2, 0, 0, 0)
        words.setSpacing(1)
        self.hint = label("")
        self.hint.hide()
        words.addWidget(self.hint)
        self.status = label("", "soft")
        self.status.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        words.addWidget(self.status, 1)
        left.addWidget(below)
        row.addLayout(left, 1)

        side = QWidget(objectName="page")
        s = QVBoxLayout(side)
        s.setContentsMargins(0, 6, 6, 0)
        s.setSpacing(10)

        box, d = card("CREASE PATTERN")
        self.cp_card = box
        d.addWidget(button("Open a picture…", self.open_picture, "go", tip="A screenshot or a saved image of a crease pattern"))
        self._key(d.itemAt(d.count() - 1).widget(), "Ctrl+I")
        d.addWidget(button("Paste a screenshot", self.paste_picture, tip="Reads the picture on the clipboard"))
        self._key(d.itemAt(d.count() - 1).widget(), "Ctrl+V")
        self.underlay = QCheckBox("Show the picture underneath")
        self.underlay.setChecked(True)
        self.underlay.toggled.connect(lambda on: (setattr(self.paint, "show_picture", on), self.paint.update()))
        d.addWidget(self.underlay)
        d.addWidget(label("Points snap to a grid of", "small"))
        self.snap_box = QComboBox()
        self.snap_box.addItems(["No grid (22.5° steps)", "8 × 8", "16 × 16", "32 × 32", "64 × 64"])
        self.snap_box.setAccessibleName("Grid that points snap to")
        self.snap_box.setCurrentIndex(2)
        self.snap_box.activated.connect(lambda k: (setattr(self.paint, "grid", (0, 8, 16, 32, 64)[k]), self.paint.update()))
        d.addWidget(self.snap_box)
        d.addWidget(label("Draw both halves at once", "small"))
        self.mirror_box = QComboBox()
        self.mirror_box.addItems(["No", "Mirrored left to right", "Mirrored across the diagonal"])
        self.mirror_box.setAccessibleName("Mirror what you draw")
        self.mirror_box.activated.connect(lambda k: setattr(self.paint, "mirror", (None, "book", "diagonal")[k]))
        d.addWidget(self.mirror_box)
        self.suggest_btn = button("Add the suggested lines", self._suggest, tip="Adds the missing line at marked points, where there is only one sensible choice")
        d.addWidget(self.suggest_btn)
        self.swap_btn = button("Swap all red and blue", self.paint.swap_all, tip="If your picture uses the colours the other way round")
        d.addWidget(self.swap_btn)
        s.addWidget(box)

        box, d = card("YOUR FIGURE")
        self.figure_card = box
        self.kind_box = QWidget()
        k = QVBoxLayout(self.kind_box)
        k.setContentsMargins(0, 0, 0, 0)
        k.setSpacing(8)
        k.addWidget(label("What are you drawing?", "small"))
        self.kind = QComboBox()
        self.kind.addItems(list(roles.KINDS.values()))
        self.kind.setAccessibleName("What are you drawing?")
        self.kind.activated.connect(self._kind_chosen)
        k.addWidget(self.kind)
        self.tidy_btn = button("Tidy up my drawing", self._tidy, tip="Straightens the body, makes both halves match and gives straight legs a knee")
        k.addWidget(self.tidy_btn)
        self._key(self.tidy_btn, "T")
        d.addWidget(self.kind_box)

        def slider(box, title, name, low, high, value):
            col = QVBoxLayout(box)
            col.setContentsMargins(0, 4, 0, 0)
            col.setSpacing(2)
            col.addWidget(label(title, "small"))
            w = QSlider(Qt.Horizontal)
            w.setRange(0, 100)
            w.setValue(value)
            w.setAccessibleName(name)
            w.valueChanged.connect(self._drawing_changed)
            ends = QHBoxLayout()
            ends.addWidget(label(low, "small", wrap=False))
            ends.addWidget(w, 1)
            ends.addWidget(label(high, "small", wrap=False))
            col.addLayout(ends)
            return w
        self.detail_box = QWidget()
        self.detail = slider(self.detail_box, "Small bumps", "How many small bumps become limbs", "Ignore", "Make limbs", 80)
        d.addWidget(self.detail_box)
        self.stout_box = QWidget()
        self.stout = slider(self.stout_box, "Body thickness", "Body thickness", "Slim", "Chunky", 45)
        d.addWidget(self.stout_box)
        s.addWidget(box)

        box, d = card("PAPER")
        self.paper = QComboBox()
        self.paper.addItems(PAPERS)
        self.paper.setCurrentIndex(1)
        self.paper.setAccessibleName("Your paper")
        self.paper.currentTextChanged.connect(lambda t: (self.custom.setVisible(PAPERS[t] is None), self._drawing_changed()))
        d.addWidget(self.paper)
        self.custom = QWidget()
        c = QHBoxLayout(self.custom)
        c.setContentsMargins(0, 0, 0, 0)
        self.w_cm, self.h_cm = QDoubleSpinBox(), QDoubleSpinBox()
        for b, t in ((self.w_cm, "Width"), (self.h_cm, "Height")):
            b.setRange(5, 200)
            b.setDecimals(1)
            b.setValue(25)
            b.setSuffix(" cm")
            b.setAccessibleName(t)
            b.valueChanged.connect(self._drawing_changed)
            c.addWidget(b)
        self.custom.hide()
        d.addWidget(self.custom)
        colours = QHBoxLayout()
        colours.setSpacing(10)
        self.front_btn = button("Front", lambda: self.pick_colour("front"), tip="Colour of the front of your paper")
        self.back_btn = button("Back", lambda: self.pick_colour("back"), tip="Colour of the back of your paper")
        colours.addWidget(self.front_btn)
        colours.addWidget(self.back_btn)
        self._key(self.front_btn, "C")
        self._key(self.back_btn, "B")
        self.one_colour = QCheckBox("One colour")
        self.one_colour.setToolTip("The same colour on both sides of the paper")
        self.one_colour.toggled.connect(lambda _: (self._colours(), self._touch()))
        colours.addWidget(self.one_colour)
        d.addLayout(colours)
        self.back_colour = QColor(draw.PAPER["back"])
        s.addWidget(box)

        box, d = card("HOW HARD")
        self.hard_card = box
        self.finest = QComboBox()
        self.finest.addItems(["", *(f"{G} × {G} squares, {w}" for G, w in zip(GRIDS, ("easy", "medium", "hard")))])
        self.finest.setAccessibleName("Grid")
        self.finest.currentIndexChanged.connect(self._drawing_changed)
        d.addWidget(self.finest)
        self.tips_text = label("", "small")
        d.addWidget(self.tips_text)
        self.tips = QSlider(Qt.Horizontal)
        self.tips.setAccessibleName("How many limb ends to fold")
        self.tips.setPageStep(1)
        self.tips.valueChanged.connect(self._tips_moved)
        d.addWidget(self.tips)
        self.wanted, self.rungs = None, []
        self.cost = label("", "small")
        d.addWidget(self.cost)
        s.addWidget(box)

        box, d = card()
        self.sym_card = box
        self.sym_head = tool("Symmetry", "expand", check=True, tip="Show or hide the symmetry settings", under=False)
        self.sym_head.setIconSize(QSize(16, 16))
        self.tools.append(self.sym_head)
        d.addWidget(self.sym_head)
        self._key(self.sym_head, "Y")
        self.sym_box = QWidget()
        y = QVBoxLayout(self.sym_box)
        y.setContentsMargins(0, 0, 0, 0)
        self.symmetric = QCheckBox("Match left and right limbs")
        self.symmetric.setChecked(True)
        self.symmetric.setToolTip("Finds the body's axis and makes each pair of limbs equal, which halves the work.")
        self.symmetric.toggled.connect(self._drawing_changed)
        y.addWidget(self.symmetric)
        y.addWidget(label("Axis on the paper", "small"))
        self.axis = QComboBox()
        self.axis.addItems(["Compare both", "Corner to corner", "Edge to edge"])
        self.axis.setAccessibleName("Axis of symmetry on the paper")
        self.axis.activated.connect(lambda _: self._touch())
        y.addWidget(self.axis)
        self.axis_btn = button("Draw the axis yourself", self._axis_click)
        y.addWidget(self.axis_btn)
        self._key(self.axis_btn, "A")
        self.sym_box.hide()
        self.sym_head.toggled.connect(self.sym_box.setVisible)
        d.addWidget(self.sym_box)
        self.marks_btn = button("Clear my symmetry marks", self._clear_marks,
                                tip="Forgets the pairs and the limbs you kept in the middle, and lets the app decide again")
        self.marks_btn.hide()
        d.addWidget(self.marks_btn)
        s.addWidget(box)
        s.addStretch()

        panel = QVBoxLayout()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setFixedWidth(310)
        area.setWidget(side)
        panel.addWidget(area, 1)
        self.busy = QProgressBar()
        self.busy.setTextVisible(False)
        self.busy.setRange(0, 100)
        self.busy.hide()
        panel.addWidget(self.busy)
        self.find = button("Find ways to fold it", self.compute, "go", tip="Ctrl+Enter")
        panel.addWidget(self.find)
        Bubble(self.find, "Ctrl+Enter")
        row.addLayout(panel)
        self.mode_group.button(0).setChecked(True)
        self.tool_group.button(0).setChecked(True)
        self.set_mode("stick")
        return page

    def _renamed(self, text):
        self.name = text.strip()
        self._touch()

    def set_name(self, name):
        self.name = str(name).strip()[:60]
        self.name_edit.setText(self.name)
        self._retitle()

    def _kind_chosen(self, k):
        self.canvas.snapshot()
        self.canvas.figure.kind = list(roles.KINDS)[k]
        self._drawing_changed()

    def _tidy(self):
        """Straighten the body, make both halves equal, and give straight legs a knee."""
        c = self.canvas
        if self.tree is None or c.mode != "stick":
            return
        if not self.symmetric.isChecked():
            self.symmetric.setChecked(True)             # tidying means making both halves match
        if self.tree is None:
            return
        if not self.tree.symmetry:
            self._hint("I can't see two matching sides yet. Press S, drag along the middle of the body, then press Tidy up again.")
            return
        new = roles.tidy(c.figure, self.tree)
        fig, t = new or copy.deepcopy(c.figure), self.tree
        if new:
            try:
                source = read_drawing(dict(mode="stick", figure=new, stout=self.stout.value() / 100))
                t = grow_tree(source, source[1])
            except engine.FigureError:
                t = None
        knees = roles.joints(fig, t) if t is not None else 0
        if new is None and not knees:
            self._hint("This drawing is seen from the side and its legs already have knees, so there is nothing to tidy.")
            return
        c.snapshot()
        c.figure = fig
        c.lines.pop("stick", None)
        self._drawing_changed()
        self._hint("Done." + (" Straight legs and arms now have a joint." if knees else "") + " Undo brings your drawing back.")

    def _match_again(self):
        """A new drawing starts with left and right matched, whatever the last one had."""
        self.symmetric.blockSignals(True)
        self.symmetric.setChecked(True)
        self.symmetric.blockSignals(False)

    def _marks(self):
        """What the person said about symmetry: (limbs kept on the axis, pairs)."""
        c = self.canvas
        if c.mode == "stick":
            tips = set(c.figure.tips())
            return len(c.figure.alone & tips), sum(a in tips and b in tips for a, b in c.figure.twins)
        return len(c.marks.get("single", ())), len(c.marks.get("pairs", ())) + len(c.marks.get("double", ()))

    def _clear_marks(self):
        c = self.canvas
        c.snapshot()
        if c.mode == "stick":
            c.figure.alone, c.figure.twins = set(), []
        else:
            for key in ("single", "pairs", "double"):
                c.marks[key] = []
        self._drawing_changed()
        self._hint("Cleared. The app decides again which limbs are pairs. Undo brings your marks back.")

    def _tips_moved(self, k):
        if self.rungs and not self.tips.signalsBlocked():
            self.wanted = self.rungs[len(self.rungs) - 1 - k][0]
            self._drawing_changed()

    def _axis_click(self):
        """Pick the tool that draws the axis, or forget the drawn one."""
        c = self.canvas
        if c.mode in c.lines:
            c.snapshot()
            del c.lines[c.mode]
            self._drawing_changed()
        else:
            self.symmetric.setChecked(True)
            self.set_tool("symmetry")

    def line(self):
        """The axis drawn by hand, in the coordinates of the maths (y up)."""
        got = self.canvas.lines.get(self.canvas.mode)
        return [(x, -y) for x, y in got] if got and self.symmetric.isChecked() else None

    def _show_cost(self):
        """Say what the chosen grid means on the chosen paper."""
        side = min(self.paper_size())
        auto = fitting_grid((side,))
        self.finest.setItemText(0, f"Suits my paper ({auto} × {auto})")
        G = GRIDS[self.finest.currentIndex() - 1] if self.finest.currentIndex() else auto
        cell = side / G
        text = f"Squares of {cell:.1f} cm on a {side:g} cm sheet."
        small = cell < SMALLEST
        if small:
            text += f" That is very small. Use paper of {5 * math.ceil(G * SMALLEST / 5 - 1e-9)} cm or more, or a coarser grid."
        self.cost.setText(text)
        restyle(self.cost, "error" if small else "small")
        return G

    def pick_colour(self, side):
        c = QColorDialog.getColor(draw.PAPER[side], self, f"{side.capitalize()} of the paper")
        if c.isValid():
            draw.PAPER[side] = c
            if side == "back":
                self.back_colour = c
            self._colours()
            self._touch()

    def _colours(self, *_):
        same = self.one_colour.isChecked()
        draw.PAPER["back"] = draw.PAPER["front"] if same else self.back_colour
        self.back_btn.setEnabled(not same)
        for b, side in ((self.front_btn, "front"), (self.back_btn, "back")):
            c = draw.PAPER[side]
            b.setStyleSheet(f"background: {c.name()}; color: {'#171C2E' if c.lightness() > 125 else 'white'};")
        self.canvas.update()

    @property
    def board(self):
        """The sheet in front: the drawing of a figure, or the crease pattern."""
        return self.paint if self.mode == "pattern" else self.canvas

    def set_mode(self, m):
        self.mode = m
        pattern = m == "pattern"
        self.mode_group.button(("stick", "shape", "pattern").index(m)).setChecked(True)
        self.sheets.setCurrentIndex(int(pattern))
        for k in range(len(TOOLS)):
            self.tool_group.button(k).setVisible(not pattern)
        for k in range(len(PATTERN_TOOLS)):
            self.paint_group.button(k).setVisible(pattern)
        self.cp_card.setVisible(pattern)
        for w in (self.figure_card, self.hard_card, self.sym_card, self.examples):
            w.setVisible(not pattern)
        if pattern:
            self.canvas.waiting = None
            self._hint("")
            self._drawing_changed()
            return
        self.canvas.mode = m
        self.tool_group.button(1).setEnabled(m == "stick")
        self.tool_group.button(3).setEnabled(m == "stick")
        if m == "shape" and self.canvas.tool in ("move", "label"):
            self.set_tool("draw")
        self.examples.clear()
        self.examples.addItems(["Start from an example…", *(sorted(SUBJECTS) if m == "stick" else SHAPES)])
        self.detail_box.setVisible(m == "shape")
        self.stout_box.setVisible(m == "stick")
        self.kind_box.setVisible(m == "stick")
        self.canvas.waiting = None
        self._drawing_changed()

    def set_tool(self, t):
        names = [q[1] for q in PATTERN_TOOLS]
        if self.mode == "pattern" and (t in names or t == "draw"):
            t = "mountain" if t == "draw" else t
            self.paint.tool, self.paint.start = t, None
            self.paint_group.button(names.index(t)).setChecked(True)
            self.paint.setCursor(Qt.CrossCursor if t in ("mountain", "valley", "frame") else Qt.PointingHandCursor)
            self.paint.update()
            self._hint("")
            return
        k = [q[1] for q in TOOLS].index(t)
        if not self.tool_group.button(k).isEnabled():
            return
        if t == "symmetry" and self.mode == "stick" and not self.symmetric.isChecked():
            self.symmetric.setChecked(True)             # picking the tool means wanting pairs
        self.canvas.tool = t
        self.tool_group.button(k).setChecked(True)
        self.canvas.setCursor({"draw": Qt.CrossCursor, "move": Qt.OpenHandCursor}.get(t, Qt.PointingHandCursor))
        self.canvas.waiting = None
        self.canvas.choose(())
        self._status_shown(self.status.objectName())
        self._hint("")

    def _status_shown(self, name):
        """With the symmetry tool in hand the sheet explains itself; only a problem is said below too."""
        self.status.setVisible(self.mode != "stick" or self.canvas.tool != "symmetry" or self.canvas.empty() or name == "error")

    def _hint(self, text):
        if self.mode == "pattern":
            text = text or {"swap": "Click a line to turn mountain into valley, or back.", "erase": "Click a line to remove it.",
                            "frame": "Drag from one corner of the paper in the picture to the opposite one."}.get(self.paint.tool, "")
            self.hint.setText(text)
            self.hint.setVisible(bool(text))
            return
        self.hint.setText(text or {
            "symmetry": "Click one limb end, then its twin. Drag along the body to move the middle. Press P to draw again.",
            "label": "Click a limb to say what it is. Drag outwards from it to make it thicker, inwards to make it thinner.",
            "move": "Drag a joint. To move several, drag a box around them first; Shift+click adds or removes one.",
            "erase": "Click a limb or shape to remove it."}.get(self.canvas.tool, ""))
        self.hint.setVisible(bool(self.hint.text()))

    def _example(self, _):
        t = self.examples.currentText()
        if t not in SUBJECTS and t not in SHAPES:
            return
        if not self._let_go():
            return
        self.path = None
        if not self.name or self.name in SUBJECTS or self.name in SHAPES:     # keep a name the person chose
            self.set_name(t)
        self.canvas.snapshot()
        if self.canvas.mode == "stick":
            self.canvas.figure = copy.deepcopy(SUBJECTS[t])
            self.stout.blockSignals(True)
            self.stout.setValue(45)
            self.stout.blockSignals(False)
        else:
            self.canvas.outlines, self.canvas.marks = copy.deepcopy(SHAPES[t] if isinstance(SHAPES[t][0], list) else [SHAPES[t]]), {}
        self.canvas.lines.pop(self.canvas.mode, None)
        self.wanted = None
        self._match_again()
        self._drawing_changed()
        self.saved = self._content()                    # an untouched example is nothing to lose

    def _pattern_changed(self):
        c = self.paint
        n, bad = len(c.pattern), len(c.problems) if len(c.pattern) else 0
        if not n:
            text, name = "Nothing here yet. Draw folds, or open a picture of a crease pattern.", "soft"
        elif bad and not broken(c.pattern):
            text, name = (f"{n} folds. At {bad} point{'s' * (bad != 1)} (orange) the red and blue don't add up. That happens in many "
                          "pictures: when you continue, the app turns as few folds as it needs."), "soft"
        elif bad:
            text, name = (f"{n} folds. {bad} point{'s' * (bad != 1)} can't lie flat yet, marked in orange: hover one to see why. "
                          "If it was read from a picture, a larger screenshot often reads better."), "error"
        else:
            text, name = f"{n} folds, and every point can lie flat. Ready.", "soft"
        self.status.setText(text)
        restyle(self.status, name)
        self._status_shown(name)
        self.suggest_btn.setEnabled(any(kind in ("odd", "end") for _, kind, _ in c.problems))
        self.swap_btn.setEnabled(bool(n))
        self.underlay.setEnabled(c.picture is not None)
        self.paint_group.button(4).setEnabled(c.picture is not None)
        self.snap_box.setCurrentIndex((0, 8, 16, 32, 64).index(c.grid) if c.grid in (0, 8, 16, 32, 64) else 0)
        c.update()
        self._refresh()
        self._touch()

    def _suggest(self):
        if not self.paint.add_suggested():
            self._hint("There is no single obvious line to add. Hover a marked point to see what could go there.")

    # -- pictures of crease patterns
    def open_picture(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open a picture of a crease pattern", str(self._folder()), IMAGES)
        if path:
            self.read_picture(QImage(path), Path(path).stem)

    def paste_picture(self):
        clip = QApplication.clipboard()
        image = clip.image()
        if image.isNull():
            urls = clip.mimeData().urls()
            if urls and urls[0].toLocalFile().lower().endswith(PICTURES):
                image = QImage(urls[0].toLocalFile())
        if image.isNull():
            QMessageBox.information(self, "Nothing to paste", "There is no picture on the clipboard. Take a screenshot of the crease "
                                    "pattern first (Windows: Win+Shift+S), then paste it here.")
            return
        self.read_picture(image)

    def read_picture(self, image, name=""):
        if image.isNull():
            QMessageBox.warning(self, "Can't open this picture", "The file isn't a picture that can be read.")
            return False
        self.go(0)
        if self.mode != "pattern":
            self.set_mode("pattern")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.paint.read(image)
            problem = ""
        except engine.FigureError as e:
            problem = str(e)
        finally:
            QApplication.restoreOverrideCursor()
        if problem:
            QMessageBox.information(self, "No crease pattern found", problem)
            return False
        self.set_tool("mountain")
        if name and not self.name:
            self.set_name(name)
        return True

    def _drawing_changed(self, *_):
        if not hasattr(self, "status"):
            return
        if self.mode == "pattern":
            return self._pattern_changed()
        c = self.canvas
        c.skeleton = c.symmetry = c.parts = c.twin = None
        c.limbs, c.owner = [], {}
        c.skipped, self.rungs = set(), []
        G, self.tree = self._show_cost(), None
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex(list(roles.KINDS).index(c.figure.kind) if c.figure.kind in roles.KINDS else 0)
        self.kind.blockSignals(False)
        text, name = "", "soft"
        try:
            if c.empty():
                text = "Nothing drawn yet. Draw on the sheet, or start from an example."
            else:
                job = dict(mode=c.mode, figure=c.figure, outlines=c.outlines, marks=c.marks, detail=self.detail.value() / 100, stout=self.stout.value() / 100)
                nodes, edges, names, pair, single, _ = read_drawing(job)
                if c.mode == "shape":
                    c.skeleton, c.parts = (nodes, edges), job["parts"]
                source = (nodes, edges, names, pair, single, _)
                tree = grow_tree(source, edges, (), self.symmetric.isChecked(), self.line())
                self.tree = tree
                if self.symmetric.isChecked():
                    mirror = tree.symmetry.twin if tree.symmetry else {}
                    c.twin = {n: mirror.get(n) for n in tree.leaves}
                if c.mode == "stick":
                    self._show_limbs(tree)
                self.rungs = ladder(tree, edges)
                drawn = len(tree.leaves)
                rung = suggested(self.rungs, G) if self.wanted is None else min(self.rungs, key=lambda r: abs(r[0] - self.wanted))
                if rung[3]:
                    tree = grow_tree(source, rung[2], rung[3], self.symmetric.isChecked(), self.line(), tree)
                    c.skipped = {frozenset(e) for e in edges} - {frozenset(e) for e in rung[2]}
                sym, n = tree.symmetry, rung[0]
                self.tips.blockSignals(True)
                self.tips.setRange(0, len(self.rungs) - 1)
                self.tips.setValue(len(self.rungs) - 1 - self.rungs.index(rung))
                self.tips.blockSignals(False)
                self.tips_text.setText(f"Fold {n} of {drawn} limb ends" + (", the rest are pale in your drawing" if n < drawn else "")
                                       if len(self.rungs) > 1 or n < drawn else f"{n} limb ends")
                if sym:
                    axis = [k for k in tree.leaves if sym.twin[k] == k]
                    pairs = (n - len(axis)) // 2
                    band = "red line" if c.mode == "shape" else "gold band"
                    text = (f"The {band} is the axis of symmetry. {pairs} pair{'s' * (pairs != 1)} of limbs, marked with numbers"
                            + (f", and {len(axis)} on the axis." if axis else "."))
                    self._show_symmetry(tree, sym)
                elif self.symmetric.isChecked():
                    text = "No left and right pairs found. To show me the middle, press S and drag along the body."
                else:
                    text = "Left and right are not being matched, so there is no axis. Press Tidy up my drawing, or tick it under Symmetry."
                if c.mode == "shape" and len(c.outlines) == 1:
                    text += " Tip: draw the body, each leg and each fin as separate outlines. They may overlap."
                if c.mode == "stick":
                    kind = roles.KINDS.get(tree.kind, "")
                    about = ((f"It looks like {kind[0].lower() + kind[1:]}. " if c.figure.kind == "auto" and tree.kind != "auto" and tree.roles else "")
                             + "Right-click a limb to say what it is (dark labels are yours, grey ones are guesses). ")
                    text = (about if sym else "") + text         # something to fix comes first, on its own
                kept = self._marks()[0]
                if sym and kept > 1:
                    text = text.replace("Right-click a limb to say what it is (dark labels are yours, grey ones are guesses). ", "")
                    text += f" You kept {kept} limb ends in the middle, so they get no twin (Clear my symmetry marks undoes that)."
                if drawn > engine.MAX_TIPS:
                    text = (f"{drawn} limb ends drawn, and one sheet takes at most {engine.MAX_TIPS}: the smallest are left out (pale). "
                            + text.replace("Right-click a limb to say what it is (dark labels are yours, grey ones are guesses). ", ""))
        except engine.FigureError as e:
            text, name = str(e), "error"
            if c.mode == "shape":
                text, name = "This shape has no separate limbs, so it will use the outline fold.", "soft"
        self.tidy_btn.setEnabled(self.tree is not None and c.mode == "stick")
        self.marks_btn.setVisible(any(self._marks()))
        self.tips.setVisible(len(self.rungs) > 1)
        self.tips_text.setVisible(bool(self.rungs))
        self.axis_btn.setText("Find the axis automatically" if c.mode in c.lines else "Draw the axis yourself")
        self.axis_btn.setEnabled(not c.empty())
        self.axis.setEnabled(self.symmetric.isChecked())
        self.status.setText(text)
        restyle(self.status, name)
        self._status_shown(name)
        c.update()
        self._refresh()
        self._touch()

    def _show_limbs(self, tree):
        """Tell the canvas what every limb is and how thick it will be."""
        c, f = self.canvas, self.canvas.figure
        tips = set(f.tips())
        for k, e in enumerate(tree.limbs):
            size = tree.factor.get(k, 1.0)
            c.limbs.append(dict(line=e.points * [1, -1], width=[(a, w / size) for a, w in tree.girth[k]], factor=size, role=tree.roles.get(k),
                                sure=k in tree.sure, twin=roles._twin(tree, k), tip=next((n for n in (e.u, e.v) if n in tips and len(tree.adj[n]) == 1), None)))
        c.owner = roles.owners(tree, {tuple(sorted(e)): tuple((f.nodes[n][0], -f.nodes[n][1]) for n in e) for e in f.edges})

    def _show_symmetry(self, tree, sym):
        """Give the canvas the axis limbs and matching numbers for each pair of tips."""
        lines = []
        for a, b in zip(sym.spine, sym.spine[1:]):
            P = tree.limbs[tree.limb_between(a, b)].points
            lines += [((p[0], -p[1]), (q[0], -q[1])) for p, q in zip(P, P[1:])]
        marks, k = {}, 0
        for n in tree.leaves:
            m = sym.twin[n]
            if m != n and n not in marks:
                k += 1
                marks[n] = marks[m] = str(k)
        self.canvas.symmetry = lines, marks

    def _refresh(self):
        if not hasattr(self, "undo_action"):            # the window is still being built
            return
        c, working = self.board, self.searching
        self.find.setEnabled(not c.empty() and not working)
        self.find.setText("Working it out…" if working else "Find ways to fold it")
        for b in (self.undo_btn, self.undo_action):
            b.setEnabled(bool(c.history))
        for b in (self.redo_btn, self.redo_action):
            b.setEnabled(bool(c.future))
        self.clear_btn.setEnabled(not c.empty())
        self.tabs.button(1).setEnabled(bool(self.plans))
        self.tabs.button(2).setEnabled(self.plan is not None)
        self.export_action.setEnabled(self.plan is not None)
        self.model_action.setEnabled(self.plan is not None)
        self.easier_btn.setEnabled(not working and any(p.model for p in self.plans))
        self.beginner_btn.setEnabled(not working and any(p.model for p in self.plans))

    def paper_size(self):
        return PAPERS[self.paper.currentText()] or (self.w_cm.value(), self.h_cm.value())

    # -- finding the folds
    def _job(self):
        if self.mode == "pattern":
            return dict(mode="pattern", pattern=copy.deepcopy(self.paint.pattern), paper=self.paper_size(), finest=None,
                        one_colour=self.one_colour.isChecked())
        c = self.canvas
        return dict(mode=c.mode, figure=copy.deepcopy(c.figure), outlines=copy.deepcopy(c.outlines), paper=self.paper_size(),
                    detail=self.detail.value() / 100,
                    marks=copy.deepcopy(c.marks), stout=self.stout.value() / 100, symmetric=self.symmetric.isChecked(), line=self.line(), tips=self.wanted,
                    finest=self._show_cost(), axis=(None, "diagonal", "book")[self.axis.currentIndex()], one_colour=self.one_colour.isChecked())

    def compute(self):
        if self.board.empty() or self.searching:
            return
        job = self._job()
        self.plans_key = store.key_of(self.drawing_text(), job["paper"], job["finest"], job["one_colour"])
        self.fresh, self.job, self.planned = True, job, self._content()
        self._stop_easier()
        if self.worker is not None:                     # only animations of earlier options are left to make
            old = self.worker
            old.halt = True
            for signal in (old.ready, old.moved, old.settled, old.failed, old.finished):
                signal.disconnect()
            self.retired = [w for w in self.retired if w.isRunning()] + [old]
        self.busy.setValue(0)
        self.busy.show()
        self.note.show()
        self.worker = self._worker(job)
        self.searching = True
        self.worker.start()
        self._refresh()

    def _worker(self, job, plans=None):
        w = Worker(job, self, plans)
        w.progress.connect(lambda f: self.busy.setValue(int(f * 100)))
        w.ready.connect(self._found)
        w.failed.connect(self._failed)
        w.settled.connect(self._settled)
        w.moved.connect(self._moved)
        w.finished.connect(self._finished)
        return w

    def _beginner(self):
        """Add, or go to, a version of the figure that somebody new to this can fold."""
        if self.searching or not any(p.model for p in self.plans):
            return
        self._stop_easier()
        plan = next((p for p in self.plans if p.title == "For beginners"), None)
        if plan is None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                plan = beginner_plan(self.job)
            except engine.FigureError:
                plan = None
            finally:
                QApplication.restoreOverrideCursor()
            if plan is None:
                self.easier_note.setText("This figure won't fit on big squares. Try it with fewer limbs.")
                self.easier_note.show()
                return
            same = next((p for p in self.plans if p.model and p.G <= plan.G and len(p.tree.leaves) >= len(plan.tree.leaves)
                         and len(p.creases) <= len(plan.creases)), None)
            if same is not None:
                plan = same
                self.easier_note.setText(f"“{same.title}” is already the easiest version of this figure.")
                self.easier_note.show()
            else:
                self._found(plan)
                if self.worker is not None:             # so that the new one is animated first
                    self.worker.halt = True
                else:
                    self._animate()
        k = self.plans.index(plan)
        self.cards.button(k).setChecked(True)
        self.pick(k)
        QTimer.singleShot(50, lambda: self.card_area.ensureWidgetVisible(self.cards.button(k)))

    def _easier(self):
        """Start looking for a version that folds more easily, or stop looking."""
        if self.improver is not None:
            self._stop_easier()
            return
        if self.worker is not None:                     # the computer's time is better spent on this
            self.worker.halt = True
        straight = [p for p in self.plans if p.model and not p.turned]      # that is what it compares
        G = max(p.G for p in straight)
        w = self.improver = Improver(self.job, min(len(p.creases) for p in straight if p.G == G), self)
        w.said.connect(self.easier_note.setText)
        w.ready.connect(self._easier_found)
        w.nothing.connect(lambda: self._stop_easier("I compared dozens of versions, and none is easier than what you already have."))
        self.easier_note.setText("Comparing versions. This takes two or three minutes; you can look around meanwhile.")
        self.easier_note.show()
        self.easier_btn.setText("Stop looking")
        w.start()

    def _stop_easier(self, text=""):
        w, self.improver = self.improver, None
        if w is not None:
            w.halt = True
            for signal in (w.said, w.ready, w.nothing):
                signal.disconnect()
            self.retired = [q for q in self.retired if q.isRunning()] + [w]
        self.easier_btn.setText("Look for an easier version")
        self.easier_note.setText(text)
        self.easier_note.setVisible(bool(text))
        if w is not None and not self.searching:
            self._animate()

    def _easier_found(self, plan):
        self._stop_easier()
        self._found(plan)
        k = len(self.plans) - 1
        self.cards.button(k).setChecked(True)
        self.pick(k)
        QTimer.singleShot(50, lambda: self.card_area.verticalScrollBar().setValue(self.card_area.verticalScrollBar().maximum()))

    def _settled(self):
        """All options are there; animations may still follow."""
        self.searching = False
        self.busy.hide()
        self.note.hide()
        self._refresh()
        self._touch()

    def _moved(self, plan):
        """More of an option's animation is ready: show it if it is being waited for."""
        self.plans_unsaved = True
        for view, here in ((self.big, 1), (self.stage, 2)):
            if view.plan is plan:
                view.arrived(here == 2 and self.pages.currentIndex() == 2)
        if self.along is not None and self.along.plan is plan:
            self.along.arrived()
        if plan is self.plan and self.stage.step is not None and self.stage.step.kind == "collapse":
            self._step_text(self.stage.step)

    def _finished(self):
        self.worker = None
        self._settled()
        self._animate()

    def _attend(self):
        """Tell whoever makes the animations which one is being looked at, or waited for."""
        plan, waiting = self.plan, self.pages.currentIndex() == 2
        if self.worker is None and waiting and plan is not None and plan.animated and not plan.moving:
            self.worker = self._worker(None, [plan])    # even while an easier version is being looked for
            self.worker.start()
        if self.worker is not None:
            self.worker.wanted, self.worker.waiting = plan, waiting

    def _animate(self):
        """Make the animations that are still missing, the chosen option first."""
        left = sorted((p for p in self.plans if p.animated and not p.moving), key=lambda p: p is not self.plan)
        if left and self.worker is None and self.improver is None:
            self.worker = self._worker(None, left)
            self.worker.start()

    def _failed(self, msg):
        QMessageBox.information(self, "No fold found", msg)

    def _found(self, plan, show=True):
        """One more option is ready.  The first one opens the Choose page."""
        first = self.fresh
        if first:
            self.fresh = False
            self.plans, self.progress = [], {}
            for b in self.cards.buttons():
                self.cards.removeButton(b)
                self.card_box.removeWidget(b)
                b.hide()
                b.deleteLater()
        k = len(self.plans)
        self.plans.append(plan)
        self.plans_unsaved = True
        b = Card(plan)
        b.opened.connect(lambda: self.go(2))
        self.cards.addButton(b, k)
        self.card_box.insertWidget(k, b)
        if first:
            b.setChecked(True)
            self.pick(0)
            if show:
                self.go(1)

    # -- page 2
    def _choose_page(self):
        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(14, 14, 14, 14)
        row.setSpacing(14)
        left = QVBoxLayout()
        head = QHBoxLayout()
        head.addWidget(label("Ways to fold it", "h1", wrap=False))
        head.addStretch()
        head.addWidget(label("↑ ↓ to choose", "small", wrap=False))
        left.addLayout(head)
        left.addWidget(label("The little square on each picture shows the grid, straight or diagonal. Its thick line is the axis "
                             "of symmetry: edge to edge or corner to corner.", "small"))
        self.note = label("Still working out more detailed options. This can take a minute; you can look around meanwhile.", "soft")
        self.note.hide()
        left.addWidget(self.note)
        inner = QWidget(objectName="page")
        self.card_box = QVBoxLayout(inner)
        self.card_box.setContentsMargins(0, 0, 6, 0)
        self.card_box.setSpacing(10)
        self.card_box.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(inner)
        area.setFixedWidth(420)
        self.card_area = area
        left.addWidget(area, 1)
        self.easier_note = label("", "soft")
        self.easier_note.setFixedWidth(410)
        self.easier_note.hide()
        left.addWidget(self.easier_note)
        both = QHBoxLayout()
        both.setContentsMargins(0, 6, 6, 0)
        both.setSpacing(12)
        self.easier_btn = button("Look for an easier version", self._easier,
                                 tip="Compares dozens of slightly different versions and keeps the one that folds best. Takes two or three minutes.")
        both.addWidget(self.easier_btn)
        self._key(self.easier_btn, "E")
        self.beginner_btn = button("Make a beginner version", self._beginner,
                                   tip="Big squares and fewer limbs, for a first try")
        both.addWidget(self.beginner_btn)
        self._key(self.beginner_btn, "B")
        left.addLayout(both)
        self.cards = QButtonGroup(self)
        self.cards.idClicked.connect(self.pick)
        row.addLayout(left)
        right = QVBoxLayout()
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 6, 6, 0)
        self.view_group = QButtonGroup(self)
        for k, t in enumerate(("Finished figure", "Crease pattern", "Folded base")):
            b = button(t, lambda _=0, k=k: self.preview(k), check=True)
            self.view_group.addButton(b, k)
            bar.addWidget(b)
            bar.addSpacing(6)
            self._key(b, str(k + 1))
        bar.addStretch()
        reset = button("Reset view", lambda: self.big.reset(), tip="Back to the angle of your drawing")
        bar.addWidget(reset)
        self._key(reset, "R")
        right.addLayout(bar)
        self.big = Viewer()
        right.addWidget(self.big, 1)
        self.caption = label("", "soft")
        end = QHBoxLayout()
        end.addWidget(self.caption, 1)
        start = button("Start folding", lambda: self.go(2), "go")
        end.addWidget(start)
        self._key(start, "Return", "Enter")
        for key, way in (("Up", -1), ("Down", 1)):
            QShortcut(QKeySequence(key), page, lambda way=way: self._choose(way), context=Qt.WidgetWithChildrenShortcut)
        right.addLayout(end)
        row.addLayout(right, 1)
        return page

    def _choose(self, way):
        """The option above or below."""
        k = self.cards.checkedId() + way
        if 0 <= k < len(self.plans):
            self.cards.button(k).setChecked(True)
            self.pick(k)
            self.card_area.ensureWidgetVisible(self.cards.button(k))

    def pick(self, k):
        self.plan = self.plans[k]
        self._attend()
        drawn = isinstance(self.plan, PatternPlan)
        base = self.plan.model is not None or self.plan.printable
        for i, t in enumerate(("Front", "Crease pattern", "Back") if drawn else ("Finished figure", "Crease pattern", "Folded base")):
            self.view_group.button(i).setText(t)
        for i in (1, 2):
            self.view_group.button(i).setVisible(base and (i == 1 or not drawn or self.plan.solved is not None))
        for b in (self.easier_btn, self.beginner_btn):
            b.setVisible(not drawn)
        self.preview(0)
        at = self.progress.get(k, [0, 0])[0]
        self.steps.blockSignals(True)
        self.steps.clear()
        for i, s in enumerate(self.plan.steps):
            self.steps.addItem(QListWidgetItem(f"{i + 1}.  {s.title}"))
        self.index = min(at, len(self.plan.steps) - 1)
        self.steps.setCurrentRow(self.index)
        self.steps.blockSignals(False)
        self.save_template.setEnabled(base)
        self.save_numbered.setEnabled(base)
        self.save_fold.setEnabled(base)
        self.show_step(self.index)
        self._refresh()
        self._touch()

    def preview(self, k):
        self.view_group.button(k).setChecked(True)
        plan = self.plan
        if isinstance(plan, PatternPlan):
            if plan.solved is None:
                k = 1
                self.view_group.button(1).setChecked(True)
            s = Step("", "", "cp", {"colour": True, "grid": True, "bad": [v for v, _, _ in plan.problems]}) if k == 1 else \
                Step("", "", "flat", {"below": k == 2})
            self.big.show_step(plan, s, False)
            self.caption.setText(("Every fold closed and pressed flat, seen from the front.", "Red is mountain, blue is valley.",
                                  "The same, seen from the other side.")[k])
            return
        if isinstance(plan, OutlinePlan):
            self.big.show_step(plan, plan.steps[-1])
            self.caption.setText("The front of the sheet when every edge is folded behind.")
            return
        s = Step("", "", "finish", {"done": 0, "slim": 0.0}) if k == 2 else \
            next(s for s in reversed(plan.steps) if s.kind == ("finish", "sheet")[k])
        if k == 1:
            s = Step(s.title, s.text, s.kind, {**s.data, "axis": True})
        self.big.show_step(plan, s, False)
        self.caption.setText(("The folded paper in the pose from your drawing. Drag to turn it.",
                              (f"Every crease is a line of a grid that runs corner to corner, or a straight line through its crossings. Red is mountain, blue is valley."
                               if plan.turned else
                               f"Every crease is a line of the {plan.G} × {plan.G} grid or a diagonal through its corners. Red is mountain, blue is valley.")
                              + (" The wide grey line is the axis of symmetry." if plan.axis else ""),
                              "The folded base, straight after closing. Then each limb is bent into place. Drag to turn it.")[k])

    # -- page 3
    def _fold_page(self):
        page = QWidget(objectName="page")
        row = QHBoxLayout(page)
        row.setContentsMargins(14, 14, 14, 14)
        row.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.where = label("", "h2", wrap=False)
        left.addWidget(self.where)
        self.done = QProgressBar()
        self.done.setTextVisible(False)
        left.addWidget(self.done)
        self.steps = QListWidget()
        self.steps.setFixedWidth(290)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.steps.setTextElideMode(Qt.ElideRight)
        self.steps.currentRowChanged.connect(self.show_step)
        left.addWidget(self.steps, 1)
        along = button("Fold along (full screen)", self.fold_along, tip="One step at a time over the whole screen; the space bar moves on")
        left.addSpacing(4)
        left.addWidget(along)
        self._key(along, "F11")
        saves = QHBoxLayout()
        saves.setSpacing(12)
        saves.setContentsMargins(0, 4, 0, 0)
        model = button("Save model…", self.save_model, tip="The tutorial, the templates and the drawing, in one folder")
        saves.addWidget(model)
        Bubble(model, "Ctrl+M")
        save = button("One file…", tip="Just the tutorial, or just a template")
        menu = QMenu(save)
        menu.addAction("Tutorial (PDF)", lambda: self.export("tutorial"))
        self.save_template = menu.addAction("Full-size template to fold on (PDF)", lambda: self.export("template"))
        self.save_numbered = menu.addAction("Template coloured and numbered by step (PDF)", lambda: self.export("numbered"))
        self.save_fold = menu.addAction("Crease pattern for Origami Simulator (FOLD)", lambda: self.export("fold"))
        save.setMenu(menu)
        saves.addWidget(save)
        self._key(save, "O", do=save.showMenu)
        left.addLayout(saves)
        row.addLayout(left)
        self.step_title = label("", "h1")
        self.stage = Viewer()
        self.step_text = label("")
        self.step_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.step_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.step_text.setContentsMargins(2, 2, 8, 2)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget(objectName="page")
        h = QVBoxLayout(holder)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.step_text)
        scroll.setWidget(holder)
        self.text_scroll = scroll
        self.nav = QWidget(objectName="page")
        nav = QVBoxLayout(self.nav)
        nav.setContentsMargins(0, 0, 0, 0)
        play = QHBoxLayout()
        self.replay = button("Play again", lambda: self.stage.toggle(), tip="Play, pause, or start again")
        self.replay.setMinimumWidth(112)
        self.scrub = QSlider(Qt.Horizontal)
        self.scrub.setRange(0, 1000)
        self.scrub.setSingleStep(10)
        self.scrub.setAccessibleName("Position in the animation")
        self.scrub.setToolTip("Drag to go through the animation yourself")
        self.scrub.valueChanged.connect(lambda v: self.stage.seek(v / 1000))
        self.stage.ticked.connect(self._ticked)
        self.speed = QComboBox()
        self.speed.addItems([t for t, _ in SPEEDS])
        self.speed.setCurrentIndex(2)
        self.speed.setAccessibleName("Animation speed")
        self.speed.currentIndexChanged.connect(self._speed_chosen)
        play.setSpacing(12)
        play.setContentsMargins(0, 6, 5, 0)
        play.addWidget(self.replay)
        play.addWidget(self.scrub, 1)
        play.addWidget(self.speed)
        nav.addLayout(play)
        self._key(self.replay, "Space")
        self._key(self.speed, "V", do=lambda: self.speed.setCurrentIndex((self.speed.currentIndex() + 1) % self.speed.count()))
        self.shown = QWidget(objectName="page")           # what to draw on the moving paper
        shown = QHBoxLayout(self.shown)
        shown.setContentsMargins(2, 8, 0, 0)
        shown.setSpacing(30)
        for name, text, default, tip in (("lines", "Dashed fold lines", True, "The red and blue lines on the moving paper (L)"),
                                         ("fingers", "Fingers", False, "Two fingers showing where to pinch (F)")):
            box = QCheckBox(text)
            box.setToolTip(tip)
            box.setChecked(self._setting(name, default))
            box.setCursor(Qt.PointingHandCursor)
            setattr(self.stage, name, box.isChecked())
            box.toggled.connect(lambda on, name=name: self._show_on_paper(name, on))
            shown.addWidget(box)
            self._key(box, name[0].upper())
        shown.addStretch(1)
        nav.addWidget(self.shown)
        for w in (self.shown,):                           # keeps its place, so the picture doesn't jump between steps
            keep = w.sizePolicy()
            keep.setRetainSizeWhenHidden(True)
            w.setSizePolicy(keep)
        self.turn_bar = QWidget(objectName="page")
        go = QHBoxLayout(self.turn_bar)
        go.setContentsMargins(0, 6, 5, 0)
        go.setSpacing(12)
        self.back = button("Back", lambda: self.move(-1), tip="Left arrow")
        self.next = button("Next step", self._next, "go", tip="Right arrow")
        go.addWidget(self.back)
        go.addWidget(self.next, 1)
        self._key(self.back, "Left", "←")
        self._key(self.next, "Right", "→")
        self.fold_grid = QGridLayout()
        self.fold_grid.setHorizontalSpacing(14)
        row.addLayout(self.fold_grid, 1)
        self.wide = None
        self._arrange(True)
        return page

    def _ticked(self):
        """The buttons under the picture follow the animation."""
        v = self.stage
        moves = v.plan is not None and v.step is not None and draw.length(v.plan, v.step) > 0
        self.replay.setEnabled(moves)
        self.replay.setText("Pause" if v.playing() else "Play" if moves and v.t < 1 else "Play again")
        self.scrub.setEnabled(moves)
        self.shown.setVisible(v.step is not None and v.step.kind == "collapse")
        self.scrub.blockSignals(True)
        self.scrub.setValue(round(v.t * 1000) if moves else 0)
        self.scrub.blockSignals(False)

    def _show_on_paper(self, name, on):
        setattr(self.stage, name, on)
        if self.keep:
            self.keep.settings[name] = on
            self.keep.save_settings()
        self.stage.update()

    def fold_along(self):
        """The steps over the whole screen, for folding with the paper in both hands."""
        if self.plan is None or self.along is not None:
            return
        self.stage.timer.stop()
        self.along = w = Follow(self.plan, self.index, self.stage.lines, self.stage.fingers, self)
        w.moved.connect(self._followed)
        w.closed.connect(self._unfollowed)
        w.showFullScreen()
        w.activateWindow()

    def _followed(self, k):
        """Keep the place, so that closing the big picture leaves you where you were."""
        self.steps.setCurrentRow(k)
        self.stage.timer.stop()

    def _unfollowed(self):
        w, self.along = self.along, None
        w.deleteLater()

    def _speed_chosen(self, k):
        self.stage.speed = SPEEDS[k][1]
        self.stage.replay()
        self._touch()

    def show_step(self, k):
        if self.plan is None or not 0 <= k < len(self.plan.steps):
            return
        self.index = k
        s = self.plan.steps[k]
        n = len(self.plan.steps)
        chosen = self.plans.index(self.plan) if self.plan in self.plans else 0
        furthest = max(k, self.progress.get(chosen, [0, 0])[1])
        if self.pages.currentIndex() == 2:
            self.progress[chosen] = [k, furthest]
            self._touch()
        self.where.setText(f"STEP {k + 1} OF {n}" + self._phase(k))
        self.done.setRange(0, max(1, n - 1))
        self.done.setValue(k)
        self.step_title.setText(s.title)
        self._step_text(s)
        self.text_scroll.verticalScrollBar().setValue(0)
        self.back.setEnabled(k > 0)
        self.next.setText("Next step" if k < n - 1 else "Save model…")
        self.stage.show_step(self.plan, s, self.pages.currentIndex() == 2)

    def _phase(self, k):
        """Which part of the work a step belongs to."""
        closing = [i for i, s in enumerate(self.plan.steps) if s.kind == "collapse"]
        if not closing:
            return ""
        return "  ·  " + ("THE GOAL" if k == 0 else "CREASING" if k < closing[0] else "CLOSING THE BASE" if k <= closing[-1] else "SHAPING")

    def _next(self):
        if self.index < self.steps.count() - 1:
            self.move(1)
        else:
            self.save_model()

    def _arrange(self, wide):
        """Fold page: text beside the picture, or under it, whichever leaves the bigger picture.
        The controls of the animation stay right under the picture either way."""
        if wide == self.wide:
            return
        self.wide, g = wide, self.fold_grid
        for w in (self.step_title, self.stage, self.text_scroll, self.nav, self.turn_bar):
            g.removeWidget(w)
        for k in range(5):
            g.setRowStretch(k, 0)
        self.text_scroll.setFixedHeight(120) if not wide else (self.text_scroll.setMinimumHeight(80), self.text_scroll.setMaximumHeight(16777215))
        for w in (self.step_title, self.text_scroll, self.turn_bar):
            w.setMinimumWidth(SIDE if wide else 0)
            w.setMaximumWidth(SIDE if wide else 16777215)
        if wide:
            g.addWidget(self.stage, 0, 0, 2, 1)
            g.addWidget(self.nav, 2, 0)
            for k, w in enumerate((self.step_title, self.text_scroll, self.turn_bar)):
                g.addWidget(w, k, 1, Qt.AlignBottom if w is self.turn_bar else Qt.Alignment())
            g.setRowStretch(1, 1)
        else:
            for k, w in enumerate((self.step_title, self.stage, self.nav, self.text_scroll, self.turn_bar)):
                g.addWidget(w, k, 0)
            g.setRowStretch(1, 1)
        g.setColumnStretch(0, 1)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        w, h = self.width() - 28 - 290 - 14, self.height() - 90
        self._arrange(min(w - SIDE - 14, h - 90) > min(w, h - 340))

    def _step_text(self, s):
        flat = s.kind == "sheet" or s.kind == "collapse" and not self.stage.turns()
        turn = ("\n\nScroll on the picture to zoom in, drag to move it, double-click to go back." if flat else
                "\n\nDrag the picture to look around it." if s.kind in ("collapse", "finish") else "")
        if s.kind == "collapse" and not flat:
            turn += " To follow it closely, choose Very slow, or drag the bar under the picture."
        self.step_text.setText(readable(s.text + turn))

    def move(self, d):
        k = self.index + d
        if 0 <= k < self.steps.count():
            self.steps.setCurrentRow(k)

    def go(self, k):
        if (k == 1 and not self.plans) or (k == 2 and self.plan is None):
            k = 0
        if k == HOME:
            self._fill_home()
            self.tabs.setExclusive(False)
            for b in self.tabs.buttons():
                b.setChecked(False)
            self.tabs.setExclusive(True)
        else:
            self.tabs.button(k).setChecked(True)
        self.pages.setCurrentIndex(k)
        self._attend()
        if k == 2:
            self.show_step(self.index)
        elif k == 0:
            self.board.setFocus()
        elif k == 1:
            self.big.setFocus()

    # -- files
    def export(self, what):
        if self.plan is None:
            return
        ext = "fold" if what == "fold" else "pdf"
        name = self._stem()
        start = f"{name}.fold" if what == "fold" else f"{name} {'template by steps' if what == 'numbered' else what}.pdf"
        path, _ = QFileDialog.getSaveFileName(self, "Save", str(self._folder() / start), f"*.{ext}")
        if not path:
            return
        if not path.lower().endswith("." + ext):
            path += "." + ext
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if what == "tutorial":
                draw.save_tutorial(path, self.plan, self.name)
            elif what in ("template", "numbered"):
                draw.save_template(path, self.plan, what == "numbered")
            else:
                draw.save_fold(path, self.plan)
            problem = None
        except OSError as e:
            problem = str(e)
        finally:
            QApplication.restoreOverrideCursor()
        if problem:
            QMessageBox.warning(self, "Not saved", problem)
        else:
            box = QMessageBox(QMessageBox.Information, "Saved", f"Saved {Path(path).name}", QMessageBox.Close, self)
            show = box.addButton("Show the folder", QMessageBox.ActionRole)
            box.exec()
            if box.clickedButton() is show:
                self.open_folder(Path(path).parent)

    def _stem(self):
        return library.file_name(self.name) or (Path(self.path).stem if self.path else "origami")

    def _place(self):
        """Where models are kept: where this one was saved, else where the last one went."""
        if self.path:
            folder = Path(self.path).parent
            if folder.name.casefold() == Path(self.path).stem.casefold() and folder.is_dir():
                return folder.parent
        kept = self._setting("library", "")
        if kept and Path(kept).is_dir():
            return Path(kept)
        for recent in (self.keep.recent() if self.keep else []):        # models saved by hand, a folder each
            folder = Path(recent).parent
            if folder.name.casefold() == Path(recent).stem.casefold() and folder.is_dir():
                return folder.parent
        return Path(self.path).parent if self.path else self._folder() / "Origami"

    def save_model(self):
        """One folder with everything about this model.  True if all of it was written."""
        if self.plan is None:
            return False
        if self.planned and self.planned != self._content():
            answer = QMessageBox.question(self, "The drawing changed", "You changed the drawing after these folds were worked out, so the "
                                          "tutorial would not match it.\nSave anyway?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return False
        name, place = self.name or (Path(self.path).stem if self.path else ""), self._place()
        while True:
            d = SaveModel(self, name, place, self.plan)
            if d.exec() != QDialog.Accepted or not d.model_name():
                return False
            name, place, folder = d.model_name(), d.place, d.folder()
            there = [p for p in library.files(folder, name, self.plan).values() if p.exists()]
            if not there or QMessageBox.question(self, "Replace?", f"{folder.name} already has these files. Replace them?",
                                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                break
        self.set_name(name)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            failed, problem = library.save(folder, name, self.plan, self.drawing_text()), ""
        except OSError as e:
            failed, problem = None, str(e)
        finally:
            QApplication.restoreOverrideCursor()
        if failed is None:
            QMessageBox.warning(self, "Not saved", problem)
            return False
        drawing = library.files(folder, name, self.plan)["drawing"]
        if drawing not in failed:
            self.path, self.saved = str(drawing), self._content()
        if self.keep:
            self.keep.settings["library"] = str(folder.parent)
            if drawing not in failed:
                self.keep.remember(drawing)
        self._touch()
        self._fill_home()
        if failed:
            QMessageBox.warning(self, "Not everything was saved",
                                "These could not be written. Is one of them open in another program?\n" + "\n".join(p.name for p in failed))
            return False
        box = QMessageBox(QMessageBox.Information, "Saved", f"{name} is saved in\n{folder}", QMessageBox.Close, self)
        show = box.addButton("Show the folder", QMessageBox.ActionRole)
        box.exec()
        if box.clickedButton() is show:
            self.open_folder(folder)
        return True

    def _folder(self):
        if self.path:
            return Path(self.path).parent
        return Path(QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation) or Path.home())

    def drawing_text(self):
        c = self.canvas
        extra = {"pattern": self.paint.pattern.data()} if self.mode == "pattern" else {}
        return json.dumps({"name": self.name, "mode": self.mode, **extra, "figure": c.figure.to_json(), "outlines": c.outlines, "marks": c.marks, "lines": c.lines,
                           "options": {"stout": self.stout.value(), "detail": self.detail.value(), "symmetric": self.symmetric.isChecked(),
                                       "axis": self.axis.currentIndex(), "tips": self.wanted},
                           "paper": {"name": self.paper.currentText(), "width": self.w_cm.value(), "height": self.h_cm.value(),
                                     "grid": self.finest.currentIndex()}})

    def _content(self):
        """What would be lost: the drawing itself, not the tab it is seen in."""
        c = self.canvas
        if self.mode == "pattern":
            return store.key_of(self.paint.pattern.data()["lines"])
        return store.key_of(c.figure.to_json(), c.outlines, c.marks, c.lines, self.stout.value(), self.detail.value())

    def unsaved(self):
        return not self.board.empty() and self._content() != self.saved

    def _retitle(self):
        if not hasattr(self, "examples"):
            return
        name = self.name or (Path(self.path).stem if self.path else None)
        mark = " •" if self.path and self.unsaved() else ""
        self.setWindowTitle(f"{name}{mark} - Foldwright" if name else "Foldwright")

    def _let_go(self):
        """Before the drawing is replaced: offer to save it.  False: the person changed their mind."""
        if self.keep is None or not self.unsaved():
            return True
        name = Path(self.path).name if self.path else self.name or "this drawing"
        box = QMessageBox(QMessageBox.Question, "Save first?", f"Save the changes to {name}?",
                          QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, self)
        box.setDefaultButton(QMessageBox.Save)
        got = box.exec()
        return got == QMessageBox.Discard or got == QMessageBox.Save and self.save_drawing()

    def read_text(self, text):
        """Show a saved drawing.  Raises ValueError, KeyError or TypeError if it isn't one."""
        d = json.loads(text)
        fig = Figure.from_json(d["figure"])
        outs = [[(float(x), float(y)) for x, y in o] for o in d["outlines"]]
        mode = d["mode"] if d["mode"] in ("shape", "pattern") else "stick"
        drawn = Pattern.from_data(d["pattern"]).data() if mode == "pattern" else None     # a damaged one raises here
        lines = {m: [[float(x), float(y)] for x, y in q] for m, q in (d.get("lines") or {}).items() if m in ("stick", "shape") and len(q) == 2}
        o = d.get("options") if isinstance(d.get("options"), dict) else {}
        self.canvas.snapshot()
        self.canvas.figure, self.canvas.outlines = fig, outs
        self.canvas.marks = d["marks"] if isinstance(d.get("marks"), dict) else {}
        self.canvas.lines = lines
        for w, key, default in ((self.stout, "stout", 45), (self.detail, "detail", 80)):
            w.blockSignals(True)
            w.setValue(o[key] if isinstance(o.get(key), int) else default)
            w.blockSignals(False)
        self.symmetric.blockSignals(True)
        self.symmetric.setChecked(o.get("symmetric", True) is not False)
        self.symmetric.blockSignals(False)
        self.axis.setCurrentIndex(o["axis"] if o.get("axis") in (0, 1, 2) else 0)
        self.wanted = o["tips"] if isinstance(o.get("tips"), int) else None
        self.set_name(d["name"] if isinstance(d.get("name"), str) else "")
        if drawn:
            self.paint.snapshot()
            self.paint.load(drawn)
        self.set_mode(mode)
        paper = d.get("paper") if isinstance(d.get("paper"), dict) else {}    # the sheet and grid it was folded with
        for box, v in ((self.w_cm, paper.get("width")), (self.h_cm, paper.get("height"))):
            if isinstance(v, (int, float)):
                box.setValue(v)
        if paper.get("name") in PAPERS:
            self.paper.setCurrentText(paper["name"])
        if paper.get("grid") in range(self.finest.count()):
            self.finest.setCurrentIndex(paper["grid"])

    def new_drawing(self, mode=None):
        if not self._let_go():
            return
        name = ""
        if self.keep:
            name, ok = QInputDialog.getText(self, "New model", "What is your model called?")
            if not ok:
                return
        self.set_name(name)
        c = self.canvas
        c.figure, c.outlines, c.marks, c.lines = Figure(), [], {}, {}
        c.forget()
        self.paint.clear()
        self.paint.forget()
        self.path, self.saved, self.wanted = None, None, None
        self._match_again()
        self.go(0)
        self.set_mode(mode or self.mode)
        self.set_tool("draw")

    def save_drawing(self, new=False):
        """True if the drawing is now in a file."""
        path = None if new else self.path
        if not path:
            start = self.path or str(self._folder() / f"{library.file_name(self.name) or 'figure'}.foldwright")
            path, _ = QFileDialog.getSaveFileName(self, "Save drawing", start, FILES)
            if not path:
                return False
            if not path.lower().endswith((".foldwright", ".json")):
                path += ".foldwright"
        if not self.name or self.name in SUBJECTS or self.name in SHAPES:     # no name of its own yet: the file's
            self.set_name(Path(path).stem)
        try:
            store.write_safely(path, self.drawing_text())
        except OSError as e:
            QMessageBox.warning(self, "Not saved", str(e))
            return False
        self.path, self.saved = str(Path(path)), self._content()
        if self.keep:
            self.keep.remember(path)
        self._touch()
        self._fill_home()
        return True

    def open_drawing(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open drawing", str(self._folder()), FILES)
        if path:
            self.open_path(path)

    def open_path(self, path):
        if not self._let_go():
            return False
        try:
            if Path(path).stat().st_size > 5_000_000:
                raise ValueError("too big")
            self.read_text(Path(path).read_text("utf-8"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
            QMessageBox.warning(self, "Can't open this file", "This isn't a drawing saved from Foldwright, or it is damaged.")
            return False
        self.canvas.forget()
        self.paint.forget()
        if not self.name:                               # saved before models had names
            self.set_name(Path(path).stem)
        self.path, self.saved = str(Path(path)), self._content()
        if self.keep:
            self.keep.remember(path)
        self.go(0)
        self._refresh()
        self._touch()
        return True

    def dragEnterEvent(self, e):
        urls = e.mimeData().urls()
        if len(urls) == 1 and urls[0].toLocalFile().lower().endswith((".foldwright", ".json", *PICTURES)):
            e.acceptProposedAction()

    def dropEvent(self, e):
        path = e.mimeData().urls()[0].toLocalFile()
        if path.lower().endswith(PICTURES):
            self.read_picture(QImage(path), Path(path).stem)
        else:
            self.open_path(path)

    def closeEvent(self, e):
        busy = self.worker is not None or self.improver is not None or any(w.isRunning() for w in self.retired)
        if self.worker is not None and not self.searching:
            self.worker = None                          # only animations are missing: the options can be kept
        self.save_state()                               # no questions on the way out: everything is kept
        if self.keep:
            self.keep.close()
        e.accept()
        if busy:                                        # a long search must not keep the program alive
            self.hide()
            leave()


def leave(code=0):
    """End this process at once.

    On Windows an ordinary exit lets every library clean up first, and that can wait forever for
    a lock held by the search that was just cut off.  The program would stay behind, unseen.
    """
    background.stop(True)                               # nothing else will: ending at once skips that
    if sys.platform == "win32":
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k.TerminateProcess(k.GetCurrentProcess(), code)
    os._exit(code)


def make_app():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Foldwright")
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
    theme.use("light")
    app.setPalette(theme.palette())
    app.setStyleSheet(theme.style())
    return app


def self_test(app, w, folder):
    """Used by the build: run an example end to end and save what the window shows."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w.canvas.figure = copy.deepcopy(FIGURES["Bird"])
    w._drawing_changed()
    app.processEvents()
    w.grab().save(str(folder / "draw.png"))
    for plan in find_plans(dict(mode="stick", figure=w.canvas.figure, paper=(20, 20))):
        w._found(plan)
    app.processEvents()
    w.grab().save(str(folder / "choose.png"))
    draw.save_tutorial(folder / "tutorial.pdf", w.plan)
    _test_pattern(folder)
    if not background.REMOTE:                           # it fell back: the packaged program can't start its helper
        raise SystemExit("the simulation process didn't work")
    (folder / "ok.txt").write_text(f"{len(w.plans)} options, {len(w.plan.steps)} steps", "utf-8")


def _test_pattern(folder):
    """Used by the build: read a picture of a crease pattern and fold it."""
    if b"webp" not in [bytes(f) for f in QImageReader.supportedImageFormats()]:
        raise SystemExit("the packaged program can't read webp pictures")
    image = QImage(720, 720, QImage.Format_RGB888)
    image.fill(Qt.white)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(Qt.black, 3))
    p.drawRect(60, 60, 600, 600)
    for colour, a, b in (("#e03020", (60, 60), (660, 660)), ("#e03020", (60, 660), (660, 60)), ("#2060d0", (60, 360), (660, 360))):
        p.setPen(QPen(QColor(colour), 2.6))
        p.drawLine(*a, *b)
    p.end()
    pattern = reader.read(picture_array(image)).pattern
    plans = find_plans(dict(mode="pattern", pattern=pattern, paper=(20, 20)))
    if pattern.problems() or not plans or plans[0].solved is None:
        raise SystemExit("the packaged program can't fold a crease pattern from a picture")
    draw.save_tutorial(folder / "pattern.pdf", plans[0])


def _tell_crash(window, details):
    try:
        window.save_state()
    except Exception:
        store.log("could not save after an error")
    box = QMessageBox(QMessageBox.Warning, "Something went wrong",
                      "Foldwright hit a problem. Your drawing is kept.\nIf something looks stuck, close the app and open it again.",
                      QMessageBox.Close, window)
    box.setDetailedText(details)
    box.exec()


def main():
    if sys.platform == "win32":                         # lets the uninstaller see that the program is open
        import ctypes
        main.mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "FoldwrightIsRunning")
    app = make_app()
    background.REMOTE = True                            # the window stays quick while sheets are folded
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        w = Window()
        w.show()
        self_test(app, w, sys.argv[2])
        return
    testing = "--busy" in sys.argv or "--test-update" in sys.argv
    w = Window(None if testing else store.Store())
    if w.keep is not None:
        background.CACHE = w.keep.folder / "folds"
    w.show()
    update.tidy()
    if not testing:
        store.catch_crashes(lambda details: _tell_crash(w, details))
        w.restore()
        w.go(HOME)
    updated = w.bring_back()
    if updated:
        w.go(0)
    if len(sys.argv) == 2 and Path(sys.argv[1]).is_file():   # a drawing was opened with the program
        w.open_path(sys.argv[1])
    if len(sys.argv) == 3 and sys.argv[1] == "--test-update":   # used by the build: take the offered update
        w.canvas.figure = copy.deepcopy(FIGURES["Bird"])
        w._drawing_changed()
        w.watch_updates(sys.argv[2])
        w.updater.found.connect(lambda _: QTimer.singleShot(300, w._update_click))
    else:
        QTimer.singleShot(1500, w.watch_updates)
    if "--busy" in sys.argv:                            # used by the build: be closed in the middle of a search
        w.canvas.figure = copy.deepcopy(FIGURES["T. rex"])
        w._drawing_changed()
        QTimer.singleShot(200, w.compute)
    leave(app.exec())
