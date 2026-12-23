# What Foldwright learned from real origami

Version 5 was made by studying how origami designers work, and then measuring the app against them. The app uses the principles below. It contains no crease pattern, diagram or drawing by anyone else: every example in it was drawn for Foldwright.

## What was studied

| Source | What it gave |
|---|---|
| [Flat-Folder](https://github.com/origamimagiro/flat-folder) by Jason S. Ku: 366 published crease patterns by Komatsu, Kamiya, Lang, Imai, Shuki and many others | Measurements of real designs: axis of symmetry, size of the folded figure, layers |
| [COrigami](https://arxiv.org/abs/2606.26299) (Zahavy et al., 2026, with Robert J. Lang among the authors) and its [open design guide](https://github.com/TomZahavy/origami-design) | How designers plan a stick figure: proportions, joints, room for each limb |
| [Geography of Origami](https://origami.abstreamace.com/2021/12/12/geography-of-origami-a-brief-introduction-to-the-edge-river-method/) by Mu-Tsun Tsai, and the [guide to box pleated patterns](http://www.origami.at/diagrams/boxpleating_guide_1.pdf) | Rules for box pleating |

## What real designs have in common

Counted by folding the published patterns in software. Subjects were sorted by title.

| Subject | Patterns | Diagonal axis | Middle axis | Other or none | Folded length, share of the sheet's side (median) |
|---|---|---|---|---|---|
| Four-legged animals | 41 | **34** | 4 | 3 | 0.58 |
| Birds | 13 | **9** | 3 | 1 | 0.67 |
| Insects, crabs, spiders | 40 | 3 | **27** | 10 | 0.45 |
| Butterflies | 5 | 0 | **5** | 0 | 0.50 |
| People | 29 | 7 | **14** | 8 | 0.56 |

The folded lengths were measured on a slightly wider sorting that still held about ten patterns of other subjects.

## What changed in the app

1. **Proportions come first.** Designers give a limb any whole number of squares. The app only used even numbers, which made legs unequal and tails short. On 16 × 16 and coarser grids it now uses every length.
2. **Four legs are four equal legs.** Legs drawn nearly alike get the same length.
3. **The usual axis goes first.** Both axes are still tried; between two equally good ones, the table above decides.
4. **Room for every joint.** A limb with a knee gets enough squares to bend it.
5. **Knees and elbows.** *Tidy up my drawing* bends straight legs half way along. A joint is folded at the end, so it adds nothing to the base.
6. **Limbs are recognised by where they are.** Ears point up, legs point down, antennae point forward, a fork at the bottom is a pair of legs. The rules used to suit a mantis and little else.

## Before and after

Measured on the 28 examples, on a 20 cm sheet:

| | Version 4.6 | Version 5 |
|---|---|---|
| Limbs named correctly, example drawings without labels | 56% | 93% |
| Limbs named correctly, the same drawings redrawn 168 times by a shaky hand | 54% | 88% |
| Error in limb lengths, first option | 23% | 13% |
| Creases, first option, average | 64 | 71 |
| Mantis on a 32 × 32 grid | 138 creases | 99 creases |

These examples were also used to tune the rules, so expect a little less on drawings that look very different.

## Not learned yet

- Real designs often use folds at 22.5° and finer shaping. Foldwright only uses grid lines and 45° diagonals.
- Eyes, open wings with colour changes and rounded bodies are still up to you.
- Nothing here was folded in real paper by the app's makers. The folding is simulated.
