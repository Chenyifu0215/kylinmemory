"""Verify scene revisions and project sources into user profiles."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from kylinmemory.atom.models import Atom
from kylinmemory.common.files import atomic_write_text
from kylinmemory.common.scope import normalize_scope
from kylinmemory.common.timestamps import utc_iso


class SceneSourcesMixin:
    """Verify scene revisions and project sources into user profiles."""

    @staticmethod
    def _profile_key(user_id: str) -> str:
        return hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _scene_digest(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _scene_atom_provenance(self, scope: str) -> dict[tuple[str, str], set[str]]:
        """Bind evidence to one document revision, not to a reusable filename.

        Archived files keep their bytes and basename. Legacy batch-level logs
        cannot distinguish a rewrite from a move and do not grant access.
        """
        with self._provenance_lock:
            return self._provenance.lookup(scope)

    def _scene_source_ids(self, provenance, filename: str, content: str) -> set[str]:
        return provenance.get((Path(filename).name, self._scene_digest(content)), set())

    def prepare_profile_sources(
        self,
        *,
        team_id: str = "",
        agent_id: str = "",
        user_id: str = "",
    ) -> dict[str, Any]:
        """Build an incremental, evidence-safe L1/L2 batch for L3 extraction.

        L3 remains a per-user encrypted profile while L2 is shared at
        ``team+agent`` scope.  A scene is therefore included only when its full
        durable provenance resolves to current L1 Atoms for this user.  L2 is
        context; the returned L1 messages remain the only evidence surface.
        """
        scope = normalize_scope(team_id, agent_id, user_id)
        profile_key = self._profile_key(user_id)
        with self._locks[scope]:
            store = self.scene_store(
                team_id=team_id, agent_id=agent_id, user_id=user_id
            )
            checkpoint_path = self._checkpoint_path(scope)
            try:
                checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            except Exception:
                checkpoint = {}
            state = (
                checkpoint.get("l3_profiles", {}).get(profile_key, {})
                if isinstance(checkpoint, Mapping)
                else {}
            )
            if not isinstance(state, Mapping):
                state = {}
            atom_cursor = state.get("atom_cursor") or {}
            if not isinstance(atom_cursor, Mapping):
                atom_cursor = {}
            incremental = self.atoms.list_after_cursor(
                updated_after=str(atom_cursor.get("updated_at") or ""),
                id_after=str(atom_cursor.get("id") or ""),
                team_id=team_id,
                user_id=user_id,
                agent_id=agent_id,
            )

            now = utc_iso()
            incremental = [atom for atom in incremental if not atom.is_ephemeral and atom.active_at(now)]
            index = store.index()
            previous_scenes = state.get("scenes") or {}
            if not isinstance(previous_scenes, Mapping):
                previous_scenes = {}
            current_scenes = {entry.filename: entry.updated for entry in index}
            candidate_scenes = {
                entry.filename
                for entry in index
                if str(previous_scenes.get(entry.filename) or "") != entry.updated
            }

            provenance = self._scene_atom_provenance(scope)
            incremental_ids = {atom.id for atom in incremental}
            for (filename, _digest), atom_ids in provenance.items():
                if atom_ids & incremental_ids:
                    candidate_scenes.add(filename)

            supporting_atoms: dict[str, Atom] = {}
            scene_contents: list[tuple[str, str]] = []
            indexed_names = {entry.filename for entry in index}
            for filename in sorted(candidate_scenes & indexed_names):
                try:
                    content = store.read_listed(filename)
                except (OSError, ValueError):
                    continue
                atom_ids = self._scene_source_ids(provenance, filename, content)
                if not atom_ids:
                    continue
                atoms = self.atoms.get_many(sorted(atom_ids))
                # Missing/deleted provenance or a mixed-user scene cannot be
                # safely projected into this user's encrypted L3 profile.
                if len(atoms) != len(atom_ids) or any(
                    atom.is_ephemeral or not atom.active_at(now)
                    or atom.teamId != team_id
                    or atom.agentId != agent_id
                    or atom.userId != user_id
                    for atom in atoms
                ):
                    continue
                scene_contents.append((filename, content))
                supporting_atoms.update((atom.id, atom) for atom in atoms)

            evidence_atoms = {
                atom.id: atom for atom in (*incremental, *supporting_atoms.values())
            }
            ordered_atoms = sorted(
                evidence_atoms.values(), key=lambda atom: (atom.updatedAt, atom.id)
            )
            messages = [
                {
                    "role": "assistant",
                    "content": content,
                    "memory_layer": "l2",
                    "source_ref": filename,
                }
                for filename, content in scene_contents
            ]
            messages.extend(
                {
                    "role": "user",
                    "content": atom.content,
                    "memory_layer": "l1",
                    "source_ref": atom.id,
                }
                for atom in ordered_atoms
            )

            if incremental:
                last_atom = incremental[-1]
                next_atom_cursor = {
                    "updated_at": last_atom.updatedAt,
                    "id": last_atom.id,
                }
            else:
                next_atom_cursor = {
                    "updated_at": str(atom_cursor.get("updated_at") or ""),
                    "id": str(atom_cursor.get("id") or ""),
                }
            fingerprint_payload = {
                "l1": [
                    [atom.id, atom.version, atom.updatedAt, atom.content]
                    for atom in ordered_atoms
                ],
                "l2": [
                    [filename, current_scenes.get(filename, ""), content]
                    for filename, content in scene_contents
                ],
            }
            fingerprint = hashlib.sha256(
                json.dumps(
                    fingerprint_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            input_refs = [f"l2:{filename}" for filename, _ in scene_contents]
            input_refs.extend(f"l1:{atom.id}" for atom in ordered_atoms)
            return {
                "scope": scope,
                "profile_key": profile_key,
                "messages": messages,
                "fingerprint": fingerprint,
                "input_refs": input_refs,
                "checkpoint": {
                    "atom_cursor": next_atom_cursor,
                    "scenes": current_scenes,
                },
            }

    def acknowledge_profile_sources(
        self,
        batch: Mapping[str, Any],
        *,
        changed: bool = False,
        output_refs: Sequence[str] = (),
    ) -> None:
        """Advance the L3 checkpoint after a successful or no-change run."""
        scope = str(batch.get("scope") or "")
        profile_key = str(batch.get("profile_key") or "")
        next_state = batch.get("checkpoint")
        if not scope or not profile_key or not isinstance(next_state, Mapping):
            raise ValueError("invalid L3 source checkpoint")
        with self._locks[scope]:
            path = self._checkpoint_path(scope)
            try:
                data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            except Exception:
                data = {}
            data.setdefault("schema_version", 1)
            data.setdefault("l3_profiles", {})
            data["l3_profiles"][profile_key] = {
                "atom_cursor": dict(next_state.get("atom_cursor") or {}),
                "scenes": dict(next_state.get("scenes") or {}),
                "last_profile_time": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "last_fingerprint": str(batch.get("fingerprint") or ""),
            }
            atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))
        if changed and output_refs:
            self._generation_log(
                "l3",
                [str(ref) for ref in batch.get("input_refs", ())],
                output_refs,
                scope=scope,
            )

    def recall_scene_summaries(self, query: str, *, team_id: str, agent_id: str,
                               user_id: str, task_id: str, **_scope: Any) -> list[str]:
        """Rank only scenes backed entirely by current, in-scope atoms."""
        from kylinmemory.memory.tools import safe_text

        scope = normalize_scope(team_id, agent_id, user_id)
        with self._locks[scope]:
            provenance = self._scene_atom_provenance(scope)
            if not provenance:
                return []
            store = self.scene_store(team_id=team_id, agent_id=agent_id, user_id=user_id)
            expected = (team_id, agent_id, user_id, task_id)
            now = utc_iso()

            def allowed(entry):
                try:
                    content = store.read_listed(entry.filename)
                except (OSError, ValueError):
                    return False
                if store._parse_meta_text(entry.filename, content) != entry:
                    return False
                ids = self._scene_source_ids(provenance, entry.filename, content)
                atoms = self.atoms.get_many(sorted(ids))
                return (bool(ids) and len(atoms) == len(ids) and all(
                    (a.teamId, a.agentId, a.userId, a.taskId) == expected and a.active_at(now)
                    for a in atoms
                ))

            return [safe_text(f"{e.filename}: {e.summary}", 350)
                    for e in store.search_summaries(query, limit=2, allowed=allowed)]

    def read_scoped_scene(self, filename: str, *, team_id: str, agent_id: str,
                          user_id: str, task_id: str, **_scope: Any) -> str:
        """Read a revision backed by evidence within the requested scope."""
        content, _ = self.scoped_scene_sources(filename, team_id=team_id, agent_id=agent_id,
                                                user_id=user_id, task_id=task_id)
        return content

    def scoped_scene_sources(self, filename: str, *, team_id: str, agent_id: str,
                             user_id: str, task_id: str) -> tuple[str, list[Atom]]:
        """Return the exact document used to resolve its source Atoms."""
        if not isinstance(filename, str):
            raise ValueError("invalid scene filename")
        scope = normalize_scope(team_id, agent_id, user_id)
        with self._locks[scope]:
            store = self.scene_store(team_id=team_id, agent_id=agent_id, user_id=user_id)
            content = store.read_listed(filename)
            ids = self._scene_source_ids(self._scene_atom_provenance(scope), filename, content)
            atoms = self.atoms.get_many(sorted(ids))
            if not ids or len(atoms) != len(ids) or any(
                (a.teamId, a.agentId, a.userId, a.taskId) != (team_id, agent_id, user_id, task_id)
                for a in atoms
            ):
                raise ValueError("scene provenance does not match the current scope")
            return content, atoms
