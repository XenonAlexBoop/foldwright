"""What Foldwright remembers between runs: settings, the work in progress, recent files and a log."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QLockFile, QStandardPaths

from . import update


def home():
    return Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation))


def write_safely(path, data):
    """Write a whole file or nothing: a crash half way leaves the old one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    spare = path.with_name(path.name + ".new")
    with open(spare, "wb") as f:
        f.write(data.encode("utf-8") if isinstance(data, str) else data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(spare, path)


def _read_json(path):
    try:
        d = json.loads(Path(path).read_text("utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def key_of(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class Store:
    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else home()
        self.settings = _read_json(self.folder / "settings.json")
        self.session = _read_json(self.folder / "session.json")
        try:                                            # a second window must not write over the first one's work
            self.folder.mkdir(parents=True, exist_ok=True)
            self.lock = QLockFile(str(self.folder / "lock"))
            self.lock.setStaleLockTime(0)               # only a lock whose program is gone is taken over
            self.first = self.lock.tryLock(0)
        except OSError:
            self.first = True

    # -- settings and the work in progress.  A full disk must never stop the program.
    def _save(self, name, data):
        try:
            write_safely(self.folder / name, data)
            return True
        except OSError:
            log("could not write " + name, self.folder)
            return False

    def save_settings(self):
        return self._save("settings.json", json.dumps(self.settings, indent=1))

    def save_session(self, session):
        if not self.first:
            return False
        self.session = session
        return self._save("session.json", json.dumps(session))

    def save_plans(self, key, plans):
        """Keep the finished options, so that folding goes on where it stopped."""
        if not self.first:
            return False
        try:
            data = pickle.dumps((update.VERSION, key, plans), protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            log(traceback.format_exc(), self.folder)
            return False
        return len(data) < 60_000_000 and self._save("options.cache", data)

    def load_plans(self, key):
        """The options kept for this drawing by this version, or None.  Only this program writes that file."""
        try:
            version, kept, plans = pickle.loads((self.folder / "options.cache").read_bytes())
            return plans if version == update.VERSION and kept == key else None
        except Exception:
            return None

    # -- recent files
    def close(self):
        if getattr(self, "lock", None) is not None:
            self.lock.unlock()

    def recent(self):
        return [p for p in self.settings.get("recent", []) if isinstance(p, str) and Path(p).is_file()]

    def remember(self, path):
        path = str(Path(path).resolve())
        self.settings["recent"] = [path, *[p for p in self.settings.get("recent", []) if p != path]][:8]
        self.save_settings()


def log(text, folder=None):
    """Add to the log file, which stays small.  Nothing is ever sent anywhere."""
    try:
        path = Path(folder or home()) / "log.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 400_000:
            path.write_bytes(path.read_bytes()[-200_000:])
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {update.VERSION}  {text.rstrip()}\n")
    except OSError:
        pass


def catch_crashes(tell):
    """Log every unexpected error and let `tell(details)` say so to the person, once at a time."""
    busy = [False]

    def hook(kind, value, tb):
        details = "".join(traceback.format_exception(kind, value, tb))
        log(details)
        if sys.stderr:
            sys.stderr.write(details)
        if not busy[0]:
            busy[0] = True
            try:
                tell(details)
            finally:
                busy[0] = False
    sys.excepthook = hook
