# Foldwright

Draw a stick figure or a shape. Foldwright works out how to fold a sheet of paper into those proportions and teaches you the folds.

![The options page](docs/screenshot.png)

See an [example tutorial](docs/example-tutorial.pdf) it generated from a hand-drawn person.

## Start it

You need Python 3.10 or newer from https://www.python.org/downloads/ (on Windows, tick "Add python.exe to PATH" while installing).

- **Windows:** download and unzip the project, then double-click `start-windows.bat`
- **Mac / Linux:** open a terminal in the folder and run `sh start-mac-linux.sh`

The first start downloads what it needs, so it takes a few minutes and an internet connection. After that it works offline.

## Use it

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
