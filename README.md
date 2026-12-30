# Foldwright

**Draw anything. Fold it from one square of paper.**

Sketch a stick figure or a shape, or bring a picture of a crease pattern. Foldwright finds how to fold it from a single uncut sheet, then teaches you every fold. It is free and works offline.

![A mantis goes from a sketch to creases, folds up from a flat sheet and stands on its legs](docs/img/mantis.gif)

*This mantis started as a stick figure with twelve limb ends. The app found the 94 creases and folded the sheet in simulation, without paper ever passing through paper. It is in the app: pick **Mantis** on the start page. Every picture on this page was made by Foldwright 6.6.7.*

![Twelve stick figures and the origami the app makes from them](docs/img/gallery.png)

*Twelve of the 28 drawings you can start from. Each one is folded from a 20 cm square.*

[![Download for Windows](docs/download-button.svg)](https://github.com/XenonAlexBoop/foldwright/releases/latest/download/Foldwright-Setup.exe)

**Mac:** [M1 or newer](https://github.com/XenonAlexBoop/foldwright/releases) (if the AppleSilicon file is missing, the Intel one works too) · [Intel](https://github.com/XenonAlexBoop/foldwright/releases/latest/download/Foldwright-Mac-Intel.zip)  **Linux:** [64-bit PC](https://github.com/XenonAlexBoop/foldwright/releases/latest/download/Foldwright-Linux.tar.gz)

Python is not needed. Everything is inside the download.

**[Start it](#start-it)** · **[Use it](#use-it)** · **[Crease patterns](#fold-a-crease-pattern)** · **[How it works](#the-idea-behind-it)** · **[Limits](#limits)** · **[Example tutorial: the mantis (PDF)](docs/example-tutorial.pdf)** · **[All versions](https://github.com/XenonAlexBoop/foldwright/releases)**

![The options page](docs/img/step-choose.png)

| Your drawing | Crease pattern | Finished figure |
|---|---|---|
| ![Stick figure of a mantis](docs/img/mantis-draw.png) | ![Crease pattern of the mantis](docs/img/mantis-pattern.png) | ![Folded mantis](docs/img/mantis-pose.png) |
| ![Outline of a shark](docs/img/shark-draw.png) | ![Crease pattern of the shark](docs/img/shark-pattern.png) | ![Folded shark](docs/img/shark-pose.png) |
| ![Stick figure of a T. rex](docs/img/t-rex-draw.png) | ![Crease pattern of the T. rex](docs/img/t-rex-pattern.png) | ![Folded T. rex](docs/img/t-rex-pose.png) |

## Fold a crease pattern

Found a crease pattern and don't know how to fold it? Open the picture, or paste a screenshot. Foldwright reads the lines, marks what can't lie flat, and takes you through the folding step by step.

| 1. A picture | 2. The app reads it | 3. It teaches the folds |
|---|---|---|
| ![A crease pattern as a picture: red and blue lines on a square](docs/img/pattern-picture.png) | ![The same lines read into the Pattern sheet](docs/img/pattern-draw.png) | ![The sheet closing, step by step](docs/img/pattern-fold.png) |

*Here the picture is the app's own T. rex pattern, saved as an image and read back: 158 folds.*

It works with patterns on a grid and with 22.5° patterns that have none. Lines can be red and blue, grey or all black; dashed lines are not read. You can also draw a pattern yourself.

## Start it

### Windows

For 64-bit Windows 10 or 11. Download `Foldwright-Setup.exe` with the button above and run it. It needs no administrator, adds Foldwright to the Start menu and the desktop, and can be removed from *Settings > Apps* like any other program. When a new version is out, a yellow *Update* button appears at the top right of the app: one click installs it and opens your drawing again.

To find out about new versions, the app asks GitHub for the latest version number when it starts. It sends nothing about you or your drawings, and works fine offline.

Windows may warn you because the app has no paid signature. If you trust the source, choose *More info*, then *Run anyway*.

Had version 4.0 or older, a single `Foldwright.exe`? Close it and delete that file; the installed one replaces it.

### Mac

Unzip the download and open Foldwright. The Mac will block it the first time, because the app has no paid signature. If you trust the source, go to *System Settings > Privacy & Security* and choose *Open Anyway*.

### Linux

For 64-bit Intel/AMD PCs with Ubuntu 22.04 or a system of similar age or newer. Unpack it and run `./Foldwright`. If it reports a missing `xcb` library, install `libxcb-cursor0`.

### From source

With [Python 3.10 or newer](https://www.python.org/downloads/), [download the source](https://github.com/XenonAlexBoop/foldwright/archive/refs/heads/main.zip) and run `start-windows.bat`, or `sh start-mac-linux.sh`.

## Use it

![The start page: new drawing, the drawing you left off, and 28 examples](docs/img/start.png)

| Draw | Choose | Fold |
|---|---|---|
| ![Draw screen](docs/img/step-draw.png) | ![Choose screen](docs/img/step-choose.png) | ![Fold screen](docs/img/step-fold.png) |

1. **Draw.** A new drawing starts with the name of your model; you can change it at any time in the box on the right. Then draw it, in one of three ways:
   - *Stick figure:* each stroke is a limb and a circle is a head. The *Body thickness* slider sets how chunky it gets. The app guesses what every limb is (head, leg, wing, abdomen, branch...) and shows on your drawing how thick each one will be. Right-click a limb to correct it, or use the *Label* tool and drag its edge.
   - *Shape:* draw the body, each leg, each fin and the tail as separate outlines. They may overlap. The app uses their real thickness.
   - *Pattern:* for a crease pattern you already have. Open a screenshot or a saved picture of one (Ctrl+I, Ctrl+V, or drop the file on the window) and the app reads its fold lines; red is mountain, blue is valley. It works with or without a grid, such as the 22.5° patterns of older designs, and reads grey or all-black lines too (dashed lines are not read). If the colours can't all be right, the app turns as few folds as it needs. Or draw the lines yourself on a grid, mirrored if you like. Points that can't lie flat are marked in orange, with a missing line suggested where there is one. Then choose how to get the creases onto the paper (a folded grid, a printed pattern, or ruler and pencil) and follow the steps.

   The app marks the axis of symmetry and gives both limbs of a pair the same number. If it guessed wrong, pick the *Symmetry* tool: every pair gets its own colour. Drag along the body to move the axis, click one limb end and then its twin to pair them, or right-click an end to keep it in the middle. You can also choose the front and back colour of your paper.
   *Tidy up my drawing* straightens the body, makes both halves match and gives straight legs a knee.

   Not sure how to begin? The start page has 28 drawings, from a cat to a scorpion. Change any of them as you like.

   Under *How hard* you decide how difficult it gets. The app starts from what your paper allows (16 × 16 squares on a 20 cm sheet) and you can pick a coarser or finer grid. A slider sets how many limb ends to fold; the ones left out turn pale in your drawing.
2. **Choose.** Compare the options: the axis of symmetry corner to corner or edge to edge, a coarser grid with fewer folds when the figure fits on one, and a *diagonal grid* that runs corner to corner (it often needs far fewer creases for figures with limbs sticking out every way; for long figures with few limbs the straight grid is usually better). A little square on each picture shows which is which. *Look for an easier version* compares dozens of slightly different versions in two or three minutes and keeps the one that folds best. *Make a beginner version* uses big squares and only the longest limbs. Each option says how hard it is and roughly how long a first try takes.
3. **Fold.** Every folding step is animated: pause it, drag through it, or watch it very slowly. Fold the grid, add the diagonals, close the base as one movement of one sheet, seen from above with the paper lying on a table: first gather the whole sheet loosely in three steps, then press it shut a part at a time, without ever opening it again (the creases to make now are red and blue; a small map shows where on the sheet you are), then bend the limbs into the pose one at a time. Two switches under the picture turn the dashed lines on the paper and a pair of pinching fingers on and off, and *Fold along* (F11) puts one step on the whole screen, moved on with the space bar. Insects and other figures seen from above end up standing on their legs. Scroll on a diagram to zoom in. At the last step, *Save model* asks where to keep it and makes a folder with your model's name holding the drawing, a PDF tutorial, a full-size template to fold directly on (and a second one coloured and numbered by the step that folds each area), and a FOLD file for https://origamisimulator.org (a *Shape* that only fits an outline fold has no template or FOLD file). The next model is offered the same place. *One file* saves one of them on its own.

### Your work is kept

Close the app whenever you like. The next time, your drawing, the ways to fold it and the step you had reached are still there. Undo and redo cover every change to a drawing. Save drawings as `.foldwright` files (on Windows a double-click opens them). Nothing leaves your computer.

Every button carries a small bubble with its key. The bubbles can be switched off in the menu.

| Keys | |
|---|---|
| Ctrl+N, Ctrl+O, Ctrl+S | new, open, save |
| Ctrl+1, Ctrl+2, Ctrl+3 | Draw, Choose, Fold |
| Ctrl+Z, Ctrl+Y, Ctrl+Del | undo, redo, clear |
| 1, 2, 3 | stick figure, shape, crease pattern |
| P, M, E, L, S | pencil, move, eraser, label, symmetry |
| M, V, X, E, F | on a pattern: mountain, valley, flip, eraser, mark the paper in the picture |
| Ctrl+I, Ctrl+V | open or paste a picture of a crease pattern |
| Ctrl+Enter | find ways to fold it |
| ↑, ↓, then Enter | choose a way to fold it and start |
| →, ←, Space | next step, previous step, pause or play the animation |
| V, L, F | speed, dashed lines, fingers |
| Home, End | first and last step |
| F11 | fold along on the whole screen |
| Ctrl+H, Ctrl+D | start page, light or dark |
| Ctrl+M | save the model with all its files |
| F1 | all shortcuts |

There is a light and a dark look; it follows your computer unless you choose.

![The drawing page in the dark look](docs/img/dark.png)

New to origami? Start with the **Bird** example and its 8 × 8 grid.

## The idea behind it

- A stick figure is a tree: limbs that meet at joints and end in tips.
- The sheet is folded into a grid of 8, 16 or 32 squares. Every fold of the grid brings an edge onto a crease that is already there, so nothing is measured.
- Every limb becomes a whole number of squares long. The app compares several placements of the tips on grid points and keeps the one with the least folding for a large, faithful figure. Two tips must be at least as far apart on the sheet as along the figure.
- Which rules make a design good? The app follows what published origami designs have in common. [What it learned, and from where](LEARNED.md).
- That placement decides every other crease, and all of them are grid lines or 45° diagonals through grid points. Origami designers call this *box pleating*. The grid may also be turned 45° to the sheet; its diagonals are then lines parallel to the sheet's edges.
- The paper is pleated as deep as the drawn body is thick, so a whale gets a belly and a snake doesn't. Deeper pleats also mean fewer creases.
- It looks for a body axis and left/right pairs, even in a side view. The axis of symmetry can run from corner to corner or from edge to edge, and you get both.
- Before you see a pattern, a solver finds an actual stacking of its layers in which no paper passes through other paper. The mountains and valleys come from that stacking.

For drawn shapes it first finds the centre lines of the shape and treats those as the stick figure. It also offers an *outline fold*, which only folds edges behind, along lines through grid points.

## Limits

- You get the *base* in the pose you drew: the right limbs in about the right lengths. Rounding and expression are up to you.
- Closing the base is the hardest part. The tutorial simulates it: layers can't pass through each other, though the paper may stretch a little, so your own paper will not look exactly like the picture. In real paper some neighbouring creases want to move together. On dense patterns the simulated base can end up looser than yours should: press it flat as far as your paper goes.
- A limb can't be shorter than two grid squares. Smaller tips come out too long, and a step of the tutorial folds the extra inside. The card shows how close the lengths and the thickness are to your drawing.
- A crease pattern gives only the flat base: the shaping afterwards comes from a photo of the model. Reading a picture works best on a sharp screenshot, seen straight on, with solid lines; a small picture reads with mistakes, which the app marks for you to fix. Please respect the designer's rights in patterns that aren't yours.
- The maths ignores paper thickness. A 32 × 32 grid needs thin paper of about 35 cm or more. The maximum is 24 limb ends.

## Files

`foldwright/engine.py` reading the drawing · `grid.py` placement and creases · `layers.py` stacking check · `shapes.py` outlines · `pattern.py` crease patterns · `reader.py` reading one from a picture · `stacking.py` its layers · `patternplan.py` its steps · `editor.py` its drawing sheet · `symmetry.py` axis and pairs · `parts.py` separate outlines and thickness · `roles.py` what each limb is · `subjects.py` drawings to start from · `model.py` finished figure · `simulate.py` folding animation · `figure.py` drawing · `tutorial.py` steps · `draw.py` pictures and PDFs · `table.py` the folding pictures · `follow.py` the full-screen steps · `background.py` the simulation's own process and what it keeps · `update.py` updates · `planner.py` choosing how to fold · `app.py` window · `canvas.py` the drawing sheet · `views.py` pictures and cards · `theme.py` light and dark · `store.py` what is remembered · `library.py` saving a finished model · `tests/` checks

## Credits

Idea, direction and testing by [XenonAlexBoop](https://github.com/XenonAlexBoop). Built with [Claude](https://claude.ai), an AI model by Anthropic.
