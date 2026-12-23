"""Draw a figure, get the folds."""
import os

# The matrices here are small: sharing them between processor cores costs far more than it saves.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
