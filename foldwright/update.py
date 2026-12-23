"""Looks for a newer version on GitHub and installs it when the person asks.

At start the app asks GitHub for the latest release, nothing else is sent.  On Windows the
update button downloads the installer, checks it against the SHA-256 that GitHub lists for
it, saves the open drawing, and hands over.  Elsewhere the button opens the download page.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

REPO = "XenonAlexBoop/foldwright"
FEED = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"
FILE = "Foldwright-Setup.exe"


def _version():
    here = Path(__file__).resolve().parent
    for p in (here / "VERSION", here.parent / "VERSION"):
        try:
            return p.read_text("utf-8").strip()
        except OSError:
            pass
    return "0"


VERSION = _version()


def number(text):
    """'v4.10.1' -> (4, 10, 1); anything unreadable counts as old."""
    try:
        return tuple(int(q) for q in str(text).lstrip("v").split("."))
    except ValueError:
        return (0,)


class Updater(QObject):
    found = Signal(str)                 # a newer version
    current = Signal()                  # nothing newer
    failed = Signal(str)
    progress = Signal(int)              # percent
    ready = Signal(str)                 # path of the checked installer

    def __init__(self, parent=None, feed=FEED):
        super().__init__(parent)
        self.net = QNetworkAccessManager(self)
        self.net.setTransferTimeout(30000)
        self.feed, self.asset, self.reply = feed, None, None
        self.trusted = f"https://github.com/{REPO}/releases/download/" if feed == FEED else feed.rsplit("/", 1)[0] + "/"

    def _get(self, url):
        r = QNetworkRequest(QUrl(url))
        r.setRawHeader(b"User-Agent", b"Foldwright/" + VERSION.encode())
        return self.net.get(r)

    def check(self):
        reply = self._get(self.feed)
        reply.finished.connect(lambda: self._read(reply))

    def _read(self, reply):
        reply.deleteLater()
        if reply.error() != QNetworkReply.NoError:
            self.failed.emit("I couldn't reach GitHub. Check your internet connection and try again.")
            return
        try:
            d = json.loads(bytes(reply.readAll()))
            tag = str(d["tag_name"])
            self.asset = next((a for a in d["assets"] if a["name"] == FILE), None)
        except (ValueError, KeyError, TypeError):
            self.failed.emit("GitHub sent an answer I couldn't read. Try again later.")
            return
        if number(tag) > number(VERSION):
            self.found.emit(tag.lstrip("v"))
        else:
            self.current.emit()

    @staticmethod
    def can_install():
        """Only an installed Windows copy can replace itself."""
        return sys.platform == "win32" and getattr(sys, "frozen", False)

    def start(self):
        a = self.asset or {}
        url, digest = str(a.get("browser_download_url", "")), str(a.get("digest") or "")
        if not self.can_install() or not url.startswith(self.trusted) or not digest.startswith("sha256:"):
            QDesktopServices.openUrl(QUrl(PAGE))
            return False
        self.reply = self._get(url)
        self.reply.downloadProgress.connect(lambda got, all_: self.progress.emit(int(100 * got / all_) if all_ > 0 else 0))
        self.reply.finished.connect(lambda: self._save(digest[7:].lower()))
        return True

    def _save(self, digest):
        reply, self.reply = self.reply, None
        reply.deleteLater()
        data = bytes(reply.readAll())
        if reply.error() != QNetworkReply.NoError:
            self.failed.emit("The download was interrupted. Nothing was changed. Try again.")
        elif hashlib.sha256(data).hexdigest() != digest:
            self.failed.emit("The downloaded file was damaged, so I didn't install it. Try again.")
        else:
            try:
                path = Path(tempfile.mkdtemp(prefix="foldwright-update-")) / FILE
                path.write_bytes(data)
            except OSError:
                self.failed.emit("I couldn't save the update. Is the disk full?")
                return
            self.ready.emit(str(path))

    @staticmethod
    def install(path):
        """Start the installer; it waits for the app to close and opens it again afterwards.

        If something goes wrong it says so, and the old version stays."""
        ok = QProcess.startDetached(path, ["/SILENT", "/NORESTART", "/CURRENTUSER", "/RELAUNCH=1"])
        return ok[0] if isinstance(ok, tuple) else bool(ok)


def tidy():
    """Remove installers left by earlier updates."""
    for d in Path(tempfile.gettempdir()).glob("foldwright-update-*"):
        try:
            (d / FILE).unlink(missing_ok=True)
            d.rmdir()
        except OSError:
            pass
