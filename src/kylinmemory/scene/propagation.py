"""Rebuild individual L2 documents from their surviving L1 sources."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from kylinmemory.common.files import atomic_write_text
from kylinmemory.common.timestamps import utc_iso

from .storage import _scene_iso


def _facts(atom):
    return atom.content, atom.scene_name, atom.type, atom.event_start, atom.event_end


def source_digest(atoms):
    # Confirmation changes updatedAt only. It cannot invalidate a document.
    values = sorted((a.id, *_facts(a)) for a in atoms)
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def identity(a):
    return a.teamId, a.agentId, a.userId, a.taskId


class RebuildView:
    """Expose only a target name, never withdrawn text or unrelated documents."""
    max_scenes = 1

    def __init__(self, entry):
        self.target = replace(entry, summary="")

    def index(self):
        return [self.target]

    def read(self, filename):
        if filename != self.target.filename:
            raise ValueError("unexpected scene target")
        return ""


class ScenePropagationMixin:
    def _matches_revision(self, scope, filename, content, atoms):
        with self._provenance_lock:
            signature = self._provenance.source_digest(scope, Path(filename).name, self._scene_digest(content))
        return not signature or signature == source_digest(atoms)

    def _scene_changes(self, store, *, user_id="", task_id=None):
        """Resolve replacement chains from the recorded revision, even after restart."""
        provenance = self._scene_atom_provenance(store.scope)
        if not provenance:
            return
        now = utc_iso()
        for entry in (*store.index(), *store.archived()):
            text = store.read_listed(entry.filename)
            ids = self._scene_source_ids(provenance, entry.filename, text)
            if not ids:
                continue
            rows = self.atoms.get_many(ids, require_open=True)
            scopes = {identity(a) for a in rows}
            if len(scopes) > 1 or any((user_id and a.userId != user_id) or
                                      (task_id is not None and a.taskId != task_id) for a in rows):
                continue
            equivalent = len(rows) == len(ids) and self._matches_revision(store.scope, entry.filename, text, rows)
            live = {}
            for original in rows:
                current = original
                seen = set()
                while current and current.superseded_by:
                    if current.id in seen:
                        raise ValueError("cyclic L1 replacement")
                    seen.add(current.id)
                    current = self.atoms.get(current.superseded_by)
                    if current and identity(current) != identity(original):
                        current = None
                if current and current.active_at(now):
                    live[current.id] = current
                    equivalent &= _facts(current) == _facts(original)
                else:
                    equivalent = False
            yield entry, text, ids, sorted(live.values(), key=lambda a: (a.updatedAt, a.id)), equivalent

    def _check_inputs(self, inputs):
        current = self.atoms.get_many([a.id for a in inputs], require_open=True)
        now = utc_iso()
        if (source_digest(current) != source_digest(inputs)
                or any(a.superseded_by or not a.active_at(now) for a in current)
                or {identity(a) for a in current} != {identity(a) for a in inputs}):
            raise RuntimeError("L1 changed during scene generation")

    def _refresh_scenes(self, store, session_id, user_id, task_id, scene_name, body, summary):
        covered, changed = set(), []
        for entry, text, ids, live, equivalent in self._scene_changes(store, user_id=user_id, task_id=task_id):
            current_ids = {a.id for a in live}
            covered.update(current_ids)
            if equivalent and ids == current_ids:
                continue
            filename = entry.filename
            if live:
                if equivalent:
                    new_text = text.split("-----META-END-----", 1)[1].strip()
                    title = entry.summary
                elif body is not None and scene_name in (filename, Path(filename).stem):
                    new_text, title = body, summary
                else:
                    if not callable(self.consolidator):
                        return covered, changed, True
                    # One source set, one existing file. Do not regroup by former L1 scene names.
                    name = Path(filename).stem
                    inputs = [replace(atom, scene_name=name) for atom in live]
                    result = self._generate_scene(inputs, RebuildView(entry), name, "", session_id)
                    if isinstance(result, list) and len(result) == 1:
                        result = result[0]
                    if (not isinstance(result, dict) or result.get("action", "update") not in ("create", "update")
                            or result.get("delete_files") or result.get("target_files", []) not in ([], [filename])
                            or not isinstance(result.get("body"), str) or not result["body"].strip()):
                        raise ValueError("invalid scene rebuild")
                    new_text, title = result["body"], result.get("summary") or name
                document = store._scene_document(updated=_scene_iso(), summary=title, heat=entry.heat, body=new_text)
                if document == text:
                    # A new source set needs a distinct revision even on a coarse clock.
                    document += "\n"
                self._check_inputs(live)
            with store._lock:
                if store.read_listed(filename) != text:
                    raise RuntimeError("scene changed during rebuild")
                path = store.scene_dir / filename
                if live:
                    self._record_scene(store.scope, filename, self._scene_digest(document), live)
                    atomic_write_text(path, document)
                else:
                    path.unlink()
                if not filename.startswith("archive/"):
                    try:
                        store.rebuild_index()
                    except Exception:
                        atomic_write_text(path, text)
                        raise
            changed.append(filename)
        return covered, changed, False

    def _record_scene(self, scope, filename, digest, atoms):
        name = Path(filename).name
        ids = sorted(a.id for a in atoms)
        prior = self._scene_atom_provenance(scope).get((name, digest))
        with self._provenance_lock:
            expected = self._provenance.source_digest(scope, name, digest)
        if prior is not None and (prior != set(ids) or (expected and expected != source_digest(atoms))):
            raise ValueError("conflicting sources for identical scene document")
        self._generation_log("l2", ids, [name], scope=scope, scene_digest=digest,
                             source_digest=source_digest(atoms))
