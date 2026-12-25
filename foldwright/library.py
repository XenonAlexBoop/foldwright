"""A finished model as a folder of its own: the drawing, the tutorial, the template and the crease pattern."""
from __future__ import annotations

from pathlib import Path

from . import draw, store

RESERVED = {"con", "prn", "aux", "nul", *(f"{d}{k}" for d in ("com", "lpt") for k in range(10))}


def file_name(name):
    """The model's name as every system accepts it for a file, or '' if nothing is left."""
    name = "".join(c for c in str(name) if c >= " " and c not in '<>:"/\\|?*')
    name = name.strip()[:60].strip(" .")
    return name + "_" if name.split(".")[0].lower() in RESERVED else name


def target(place, name):
    """Where the model goes: its own folder inside `place`, unless `place` already is that folder."""
    place = Path(place)
    return place if place.name.casefold() == name.casefold() else place / name


def files(folder, name, plan):
    """{kind: path} of what will be written.  An outline fold has no crease pattern to print or export."""
    folder = Path(folder)
    out = {"drawing": folder / f"{name}.foldwright", "tutorial": folder / f"{name} tutorial.pdf"}
    if plan.model is not None:
        out["template"] = folder / f"{name} template.pdf"
        out["numbered"] = folder / f"{name} template by steps.pdf"
        out["fold"] = folder / f"{name}.fold"
    return out


def save(folder, name, plan, drawing):
    """Write them all.  Returns the paths that could not be written."""
    todo = files(folder, name, plan)
    Path(folder).mkdir(parents=True, exist_ok=True)
    write = dict(drawing=lambda p: store.write_safely(p, drawing), tutorial=lambda p: draw.save_tutorial(p, plan, name),
                 template=lambda p: draw.save_template(p, plan),
                 numbered=lambda p: draw.save_template(p, plan, True), fold=lambda p: draw.save_fold(p, plan))
    failed = []
    for kind, path in todo.items():
        try:
            write[kind](path)
        except OSError:
            store.log(f"could not write {path.name}")
            failed.append(path)
    return failed
