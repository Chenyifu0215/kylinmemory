"""Atomic text file replacement and change detection."""
from __future__ import annotations

import os
import tempfile
import weakref
from pathlib import Path


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to a unique temp file in the same directory and atomically replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = stream.name
            stream.write(text)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class FileWatch:
    """Detect Linux writes sharing the same filesystem timestamp tick."""

    def __init__(self, path: Path):
        import ctypes

        libc = ctypes.CDLL(None)
        self.fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError("cannot allocate file watch")
        self.close = weakref.finalize(self, os.close, self.fd)
        # IN_MODIFY | IN_ATTRIB | IN_DELETE_SELF | IN_MOVE_SELF
        if libc.inotify_add_watch(self.fd, os.fsencode(path), 0x002 | 0x004 | 0x400 | 0x800) < 0:
            self.close()
            raise OSError("cannot watch path")

    def changed(self) -> bool:
        # Writes during a refresh remain queued for the next check.
        try:
            os.read(self.fd, 4096)
        except BlockingIOError:
            return False
        return True
