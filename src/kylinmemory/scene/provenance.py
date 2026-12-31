"""Incremental index of L2 generation logs, serialized by the pipeline's provenance lock."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class _Revision:
    scope: str
    filename: str
    digest: str
    inputs: frozenset[str]
    source_digest: str


def _parse(payload: object) -> _Revision | None:
    if not isinstance(payload, Mapping):
        return None
    scope = payload.get("scope")
    digest = payload.get("scene_digest")
    inputs = payload.get("input_refs")
    outputs = payload.get("output_refs")
    if (not isinstance(scope, str) or not isinstance(digest, str) or len(digest) != 64
            or not isinstance(inputs, list) or not all(isinstance(x, str) and x for x in inputs)
            or not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], str)):
        return None
    return _Revision(scope, outputs[0], digest, frozenset(inputs), str(payload.get("source_digest") or ""))


def _signature(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino


def _recent(stat: os.stat_result, now: int) -> bool:
    # A filesystem can assign the same timestamp to multiple operations in
    # one clock tick. Include coarse (one or two second) timestamp formats.
    return now - max(stat.st_mtime_ns, stat.st_ctime_ns) < 2_000_000_000


@dataclass
class _CachedFile:
    signature: tuple[int, ...]
    revision: _Revision | None
    checksum: bytes | None


class ProvenanceCache:
    def __init__(self, root: Path):
        self.root = root
        self.version = 0
        self._dirs: dict[Path, tuple[tuple[int, ...], list[Path], list[Path]]] = {}
        self._files: dict[Path, _CachedFile] = {}
        # Keep all logs so conflicting source sets cannot shadow one another.
        self._index: dict[str, dict[tuple[str, str], dict[Path, frozenset[str]]]] = {}

    def _remove(self, path: Path) -> None:
        prior = self._files.pop(path, None)
        if not prior or not prior.revision:
            return
        self.version += 1
        entry = prior.revision
        revisions = self._index[entry.scope]
        key = (entry.filename, entry.digest)
        del revisions[key][path]
        if not revisions[key]:
            del revisions[key]
        if not revisions:
            del self._index[entry.scope]

    def _update(self, path: Path, signature: tuple[int, ...], payload: object, checksum: bytes | None) -> None:
        self._remove(path)
        entry = _parse(payload)
        self._files[path] = _CachedFile(signature, entry, checksum)
        if entry:
            self.version += 1
            revisions = self._index.setdefault(entry.scope, {})
            revisions.setdefault((entry.filename, entry.digest), {})[path] = entry.inputs

    def record(self, path: Path, payload: Mapping, text: str) -> None:
        # Invalidate membership instead of marking the directory clean: another
        # writer may have added a sibling since our last scan.
        for parent in (path.parent, path.parent.parent, self.root):
            self._dirs.pop(parent, None)
        self._update(path, _signature(path.stat()), payload, hashlib.sha256(text.encode()).digest())

    def _refresh_file(self, path: Path, now: int) -> None:
        stat = path.stat(follow_symlinks=False)
        signature = _signature(stat)
        cached = self._files.get(path)
        unchanged = cached and cached.signature == signature
        if unchanged and cached.checksum is None:
            return
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).digest()
        # Verify once more as the timestamp settles, then only stat the file.
        pending = checksum if _recent(stat, now) else None
        if cached and cached.checksum == checksum:
            cached.signature = signature
            cached.checksum = pending
            return
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError:
            payload = None
        self._update(path, signature, payload, pending)

    def _sync(self) -> None:
        now = time.time_ns()
        directories = [self.root]
        visited = set()
        seen = set()
        while directories:
            directory = directories.pop()
            try:
                stat = directory.stat()
                stamp = _signature(stat)
                cached = self._dirs.get(directory)
                if cached is None or cached[0] != stamp:
                    children, files = [], []
                    with os.scandir(directory) as entries:
                        for item in entries:
                            if item.is_dir(follow_symlinks=False):
                                children.append(Path(item.path))
                            elif item.name.endswith(".json") and item.is_file(follow_symlinks=False):
                                files.append(Path(item.path))
                    if _recent(stat, now):
                        self._dirs.pop(directory, None)
                    else:
                        self._dirs[directory] = stamp, children, files
                else:
                    _, children, files = cached
            except OSError:
                continue
            visited.add(directory)
            directories.extend(children)
            # In-place writes do not touch directory mtime. Check metadata
            # even in unchanged directories, but only decode changed files.
            for path in files:
                try:
                    self._refresh_file(path, now)
                    seen.add(path)
                except OSError:
                    continue
        for path in self._files.keys() - seen:
            self._remove(path)
        for directory in self._dirs.keys() - visited:
            del self._dirs[directory]

    def source_digest(self, scope, filename, digest):
        """Read from the same index as lookup. Old logs have no content fingerprint."""
        logs = self._index.get(scope, {}).get((filename, digest), {})
        signatures = {self._files[path].revision.source_digest for path in logs}
        signatures.discard("")
        return next(iter(signatures), "") if len(signatures) <= 1 else "ambiguous"

    def lookup(self, scope: str) -> dict[tuple[str, str], set[str]]:
        self._sync()
        result = {}
        for key, logs in self._index.get(scope, {}).items():
            sources = next(iter(logs.values()))
            # An ambiguous document must never inherit either set of permissions.
            result[key] = set(sources) if all(ids == sources for ids in logs.values()) else set()
        return result
