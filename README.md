# Foldwright

Draw a stick figure or a shape. Foldwright works out how to fold a sheet of paper into those proportions and teaches you the folds.

[![Download for Windows](docs/download-button.svg)](https://github.com/XenonAlexBoop/foldwright/releases/latest/download/Foldwright.exe)

**Mac:** [M1 or newer](https://github.com/XenonAlexBoop/foldwright/releases/latest/download/Foldwright-Mac-AppleSilicon.zip) · [Intel](https://github.com/XenonAlexBoop/foldwright/releases/latest/download/Foldwright-Mac-Intel.zip)  **Linux:** [64-bit PC](https://github.com/XenonAlexBoop/foldwright/releases/latest/download/Foldwright-Linux.tar.gz)

Python is not needed. Everything is inside the download.

**[Start it](#start-it)** · **[Use it](#use-it)** · **[How it works](#the-idea-behind-it)** · **[Limits](#limits)** · **[Example tutorial (PDF)](docs/example-tutorial.pdf)** · **[All versions](https://github.com/XenonAlexBoop/foldwright/releases)**

![The options page](docs/img/step-choose.png)

| Your drawing | Crease pattern | Finished pose |
|---|---|---|
| ![Stick figure of a T. rex](docs/img/t-rex-draw.png) | ![Crease pattern](docs/img/t-rex-pattern.png) | ![Folded figure](docs/img/t-rex-pose.png) |

## Start it

### Windows

For 64-bit Windows 10 or 11. Download `Foldwright.exe` with the button above and double-click it. The first start can take a few seconds. Windows may warn you because the app has no paid signature. If you trust the source, choose *More info*, then *Run anyway*.

### Mac

Unzip the download and open Foldwright. The Mac will block it the first time, because the app has no paid signature. If you trust the source, go to *System Settings > Privacy & Security* and choose *Open Anyway*.

### Linux

For 64-bit Intel/AMD PCs with Ubuntu 22.04 or a system of similar age or newer. Unpack it and run `./Foldwright`. If it reports a missing `xcb` library, install `libxcb-cursor0`.

### From source

With [Python 3.10 or newer](https://www.python.org/downloads/), [download the source](https://github.com/XenonAlexBoop/foldwright/archive/refs/heads/main.zip) and run `start-windows.bat`, or `sh start-mac-linux.sh`.

## Use it

| Draw | Choose | Fold |
|---|---|---|
| ![Draw screen](docs/img/step-draw.png) | ![Choose screen](docs/img/step-choose.png) | ![Fold screen](docs/img/step-fold.png) |

1. **Draw.** Each stroke is a limb. A circle is a head. Double-click the end of a limb to name it. Or switch to *Shape* and draw an outline. A gold band shows the axis of symmetry the app found, and matching numbers show the left/right pairs. Pick the front and back colour of your paper; double-click a tip if it should show the back colour.
2. **Choose.** Compare the options: finished figure in 3D, crease pattern, folded base. Figures with many small parts also get a simpler option.
3. **Fold.** Follow the steps. *Save or print* gives you a PDF tutorial, a full-size template to fold directly on, and a FOLD file for https://origamisimulator.org

Start with the **Bird** example on the biggest thin paper you have. The full-size template makes it much easier.

## The idea behind it

- A stick figure is a tree: limbs that meet at joints.
- Each limb needs its own patch of paper around its tip. Two tips must be at least as far apart on the paper as they are when you walk along the figure.
- The app places the tips as corners of a polygon and searches for the arrangement that makes the figure largest on your sheet.
- It looks for a body axis and left/right pairs, even in a side view, and puts twins on opposite sides of the sheet's centre line.
- It then shrinks that polygon inwards. The tracks its corners leave are the creases. This is Robert Lang's "universal molecule", from the tree method of origami design.
- Every option is folded in the computer and measured before you see it. A pattern in which paper would have to stretch is thrown away.

For drawn shapes it first finds the centre lines of the shape and treats those as the stick figure. It also offers an *outline fold*, which only folds edges behind.

## Limits

- The *finished figure* picture shows what to aim for. Lengths are exact; how slim each limb gets depends on your paper and patience.
- Small details need big paper. The app tells you the size of the smallest tip and suggests a sheet.
- The collapse is one move in which many creases close together. The animation of it is approximate; the crease pattern and the finished base are exact.
- The maths ignores paper thickness. More than about 8 limb ends needs large, thin paper. The maximum is 24.
- Shape mode matches limb lengths, not the exact width of each part. Holes are ignored.

## Files

`foldwright/engine.py` maths · `shapes.py` outlines · `symmetry.py` axis and pairs · `model.py` finished figure · `figure.py` drawing · `tutorial.py` steps · `draw.py` pictures and PDFs · `app.py` window · `tests/` checks
