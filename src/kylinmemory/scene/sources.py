"""Verify scene revisions and project sources into user profiles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from kylinmemory.atom.models import Atom
from kylinmemory.common.scope import normalize_scope
from kylinmemory.common.timestamps import utc_iso
from kylinmemory.user_profile.schema import PROFILE_GROUPS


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

    def prepare_profile_sources(self, *, team_id="", agent_id="", user_id="", task_id=""):
        """Project only pending L1 evidence. Scene changes never trigger profile work."""
        rows = self.atoms.pending_profile(team_id=team_id, agent_id=agent_id, user_id=user_id, task_id=task_id)
        messages, snapshot, expired = [], [], []
        for row in rows:
            token = (row["id"], row["profile_group"], row["updated_time"])
            if row["expired"] or not set(row["profile_group"].split(",")) <= PROFILE_GROUPS:
                expired.append(token)
                continue
            snapshot.append(token)
            messages.append(dict(role="user", content=row["content"], memory_layer="l1",
                                 source_ref=row["id"], profile_group=row["profile_group"]))
        self.atoms.acknowledge_profile(expired)
        return {
            "scope": normalize_scope(team_id, agent_id, user_id),
            "profile_key": self._profile_key(user_id),
            "messages": messages, "checkpoint": snapshot,
            "failures": {row["id"]: row["failures"] for row in rows},
            "input_refs": [f"l1:{mid}" for mid, _, _ in snapshot],
            "fingerprint": hashlib.sha256(json.dumps(snapshot).encode()).hexdigest(),
        }

    def acknowledge_profile_sources(
        self, batch: Mapping[str, Any], *, changed: bool = False, output_refs: Sequence[str] = (),
    ) -> None:
        failed = set(batch.get("failed_refs", ()))
        self.atoms.acknowledge_profile(batch.get("checkpoint", ()), failed=failed,
                                       protected=set(batch.get("protected_refs", ())), attempts=batch.get("failures"))
        if changed and output_refs:
            inputs = [ref for ref in batch["input_refs"] if ref.removeprefix("l1:") not in failed]
            self._generation_log("l3", inputs, output_refs, scope=batch["scope"])

    def current_scenes(self, *, team_id, agent_id, user_id, task_id, query=None):
        """Use the same revision checks for navigation, listings and ranked recall."""
        scope = normalize_scope(team_id, agent_id, user_id)
        with self._locks[scope]:
            provenance = self._scene_atom_provenance(scope)
            if not provenance:
                return []
            store = self.scene_store(team_id=team_id, agent_id=agent_id, user_id=user_id)

            def allowed(entry):
                try:
                    content, _ = self.scoped_scene_sources(
                        entry.filename, team_id=team_id, agent_id=agent_id, user_id=user_id, task_id=task_id,
                        provenance=provenance)
                    return store._parse_meta_text(entry.filename, content) == entry
                except (OSError, ValueError):
                    return False

            if query is None:
                return [entry for entry in store.index() if allowed(entry)]
            return store.search_summaries(query, limit=2, allowed=allowed)

    def recall_scene_summaries(self, query: str, *, team_id: str, agent_id: str,
                               user_id: str, task_id: str, **_scope: Any) -> list[str]:
        from kylinmemory.memory.tools import safe_text

        entries = self.current_scenes(query=query, team_id=team_id, agent_id=agent_id,
                                      user_id=user_id, task_id=task_id)
        return [safe_text(f"{e.filename}: {e.summary}", 350) for e in entries]

    def read_scoped_scene(self, filename: str, *, team_id: str, agent_id: str,
                          user_id: str, task_id: str, **_scope: Any) -> str:
        """Read a revision backed by evidence within the requested scope."""
        content, _ = self.scoped_scene_sources(filename, team_id=team_id, agent_id=agent_id,
                                                user_id=user_id, task_id=task_id)
        return content

    def scoped_scene_sources(self, filename: str, *, team_id: str, agent_id: str,
                             user_id: str, task_id: str, provenance=None) -> tuple[str, list[Atom]]:
        """Return the exact document used to resolve its source Atoms."""
        if not isinstance(filename, str):
            raise ValueError("invalid scene filename")
        scope = normalize_scope(team_id, agent_id, user_id)
        with self._locks[scope]:
            store = self.scene_store(team_id=team_id, agent_id=agent_id, user_id=user_id)
            content = store.read_listed(filename)
            if provenance is None:
                provenance = self._scene_atom_provenance(scope)
            ids = self._scene_source_ids(provenance, filename, content)
            now = utc_iso()
            atoms = self.atoms.get_many(sorted(ids))
            if not ids or len(atoms) != len(ids) or not self._matches_revision(scope, filename, content, atoms) or any(
                a.superseded_by or not a.active_at(now) or
                (a.teamId, a.agentId, a.userId, a.taskId) != (team_id, agent_id, user_id, task_id)
                for a in atoms
            ):
                raise ValueError("scene provenance does not match the current scope")
            return content, atoms
