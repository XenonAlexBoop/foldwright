# Foldwright

Draw a stick figure or a shape. Foldwright works out how to fold a sheet of paper into those proportions and teaches you the folds.

[![Download for Windows](docs/download-button.svg)](https://github.com/XenonAlexBoop/foldwright/releases/latest/download/Foldwright.exe)

**[Start it](#start-it)** · **[Use it](#use-it)** · **[How it works](#the-idea-behind-it)** · **[Limits](#limits)** · **[Example tutorial (PDF)](docs/example-tutorial.pdf)** · **[All versions](https://github.com/XenonAlexBoop/foldwright/releases)**

![The options page](docs/img/step-choose.png)

| Your drawing | Crease pattern | Finished pose |
|---|---|---|
| ![Stick figure of a person](docs/img/person-draw.png) | ![Crease pattern](docs/img/person-pattern.png) | ![Folded figure](docs/img/person-pose.png) |

## Start it

### Windows

Download `Foldwright.exe` with the button above and double-click it (about 80 MB, nothing to install). Windows may warn you because the app has no paid signature. If you trust the source, choose *More info*, then *Run anyway*.

### Mac, Linux, or from source

You need [Python 3.10 or newer](https://www.python.org/downloads/). [Download the source](https://github.com/XenonAlexBoop/foldwright/archive/refs/heads/main.zip) and unzip it.

- **Mac / Linux:** run `sh start-mac-linux.sh` in the folder
- **Windows:** double-click `start-windows.bat` (tick "Add python.exe to PATH" when installing Python)

The first start downloads what it needs. After that it works offline.

## Use it

| Draw | Choose | Fold |
|---|---|---|
| ![Draw screen](docs/img/step-draw.png) | ![Choose screen](docs/img/step-choose.png) | ![Fold screen](docs/img/step-fold.png) |

1. **Draw.** Each stroke is a limb. A circle is a head. Double-click the end of a limb to name it. Or switch to *Shape* and draw an outline.
2. **Choose.** Compare the options: crease pattern, folded base, finished pose.
3. **Fold.** Follow the steps. *Save or print* gives you a PDF tutorial, a full-size template to fold directly on, and a FOLD file for https://origamisimulator.org

Start with the **Bird** example on the biggest thin paper you have. The full-size template makes it much easier.

## The idea behind it

- A stick figure is a tree: limbs that meet at joints.
- Each limb needs its own patch of paper around its tip. Two tips must be at least as far apart on the paper as they are when you walk along the figure.
- The app places the tips as corners of a polygon and searches for the arrangement that makes the figure largest on your sheet.
- It then shrinks that polygon inwards. The tracks its corners leave are the creases. This is Robert Lang's "universal molecule", from the tree method of origami design.
- Every option is folded in the computer and measured before you see it. A pattern in which paper would have to stretch is thrown away.

For drawn shapes it first finds the centre lines of the shape and treats those as the stick figure. It also offers an *outline fold*, which only folds edges behind.

## Limits

- You get the *base*: the right limbs in the right lengths. Faces, feet and rounding are up to you.
- The collapse is one move in which many creases close together. The animation of it is approximate; the crease pattern and the finished base are exact.
- The maths ignores paper thickness. More than about 8 limb ends needs large, thin paper. The maximum is 16.
- Shape mode matches limb lengths, not the exact width of each part. Holes are ignored.

## Files

`foldwright/engine.py` maths · `shapes.py` outlines · `figure.py` drawing · `tutorial.py` steps · `draw.py` pictures and PDFs · `app.py` window · `tests/` checks
