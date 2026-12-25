"""Where the folding is simulated, and what is kept of it.

The simulation is heavy work.  Done inside the window's own process it makes the picture move in slow motion,
so the app hands it to a second process.  What comes out is also written down, so that a pattern which has
been folded once opens at once the next time.

Both are switched on by the app; without them (tests, scripts) everything happens right here.
"""
from __future__ import annotations

import atexit
import hashlib
import multiprocessing
import os
import pickle
import threading
import time
import traceback
from pathlib import Path

import numpy as np

REMOTE = False              # simulate in a second process
CACHE = None                # the folder to keep results in
LIMIT = 150_000_000         # bytes kept there; the oldest go first

_child = None               # (process, pipe)
_asked = None               # the job the child is busy with
_answers = {}
_gate = threading.Lock()
_closing = False            # the program is on its way out: start nothing more


def name_of(mesh, parts):
    """One name for one crease pattern folded in one way by one version of the simulation."""
    from . import simulate, update
    h = hashlib.sha256(f"{update.VERSION} {simulate.ONWARD} {simulate.CLOSING}".encode())
    for a in (np.round(mesh.flat, 6), np.array(mesh.hinges), np.array(mesh.sign), *(p["creases"] for p in parts)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:32]


def load(name, i):
    if CACHE is None:
        return None
    try:
        path = Path(CACHE) / f"{name}-{i}.fold"
        entry, *state = pickle.loads(path.read_bytes())         # only this program writes those files
        entry["shapes"] = [s.astype(float) for s in entry["shapes"]]
        os.utime(path)
        return (entry, *state)
    except Exception:
        return None


def save(name, i, got):
    if CACHE is None:
        return
    try:
        entry, *state = got
        small = dict(entry, shapes=[s.astype(np.float32) for s in entry["shapes"]])
        folder = Path(CACHE)
        folder.mkdir(parents=True, exist_ok=True)
        spare = folder / f"{name}-{i}.new"
        spare.write_bytes(pickle.dumps((small, *state), protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(spare, folder / f"{name}-{i}.fold")
        kept = sorted(folder.glob("*.fold"), key=lambda p: p.stat().st_mtime, reverse=True)
        total = 0
        for path in kept:
            total += path.stat().st_size
            if total > LIMIT:
                path.unlink()
    except OSError:
        pass                                                    # a full disk only means folding it again


def _serve(pipe):
    """The second process.  It must never outlive the window, nor put up a window of its own to complain:
    whatever goes wrong here, it just ends, and the window carries on without it."""
    try:
        parent = multiprocessing.parent_process()
        if parent is not None:                  # the window was closed, or killed, in the middle of a part
            threading.Thread(target=lambda: (parent.join(), os._exit(0)), daemon=True).start()
        _fold(pipe)
    finally:
        os._exit(0)


def _fold(pipe):
    """Fold one part, send it back, wait for the next."""
    from . import simulate
    if hasattr(os, "nice"):
        os.nice(5)                                              # the window comes first
    else:
        import ctypes
        below_normal = 0x4000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), below_normal)
    contacts = {}
    while True:
        name, mesh, parts, state = pipe.recv()
        try:
            sheet = simulate.Parts.resume(mesh, parts, state)
            sheet.contact = contacts.get(name)
            got = sheet.work()
            contacts = {name: sheet.contact}
            pipe.send(("ok", got))
        except Exception:
            pipe.send(("failed", traceback.format_exc()))


def stop(for_good=False):
    """End the second process.  for_good: the program is closing."""
    global _child, _asked, _closing
    with _gate:
        _closing = _closing or for_good
        if _child is not None:
            process, pipe = _child
            _child, _asked = None, None
            process.kill()
            process.join(2)
            pipe.close()


def work(name, sheet, halt):
    """sheet.work(), done in the second process.  None if `halt` said so first; the work goes on, and is
    picked up the next time it is asked for."""
    global _child, _asked, REMOTE
    job = name, len(sheet.done)
    since = time.monotonic()
    try:
        while job not in _answers:
            with _gate:
                if _closing:
                    return None
                if _child is None:
                    context = multiprocessing.get_context("spawn")
                    ours, theirs = context.Pipe()
                    process = context.Process(target=_serve, args=(theirs,), daemon=True)
                    process.start()
                    theirs.close()
                    _child = process, ours
                    atexit.register(stop, True)
                process, pipe = _child
            if _asked is None:
                pipe.send((name, sheet.mesh, sheet.parts, sheet.state()))
                _asked = job
            if pipe.poll(.05):
                how, got = pipe.recv()
                if how != "ok":
                    raise RuntimeError(got)
                _answers[_asked] = got
                _asked = None
            elif halt():
                return None
            elif not process.is_alive():
                raise RuntimeError("the simulation process stopped")
            elif time.monotonic() - since > 400:        # far longer than the slowest part of the densest sheet
                raise RuntimeError("the simulation process doesn't answer")
        return _answers.pop(job)
    except Exception:
        if _closing:
            return None
        from . import store
        store.log("simulating inside the window instead:\n" + traceback.format_exc())
        stop()
        REMOTE = False
        return sheet.work(halt)
