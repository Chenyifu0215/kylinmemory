"""Resolve conflicts between incoming and persisted atoms."""
from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any, Mapping, Sequence

from kylinmemory.atom.models import ALLOWED_METADATA, ATOM_TYPES, Atom
from kylinmemory.atom.conflict_policy import allows, comparable

logger = logging.getLogger(__name__)

_L1_CONFLICT_TOOL_NAME = "l1_conflict_decisions"
_MERGED_TYPE_RULE = "Reclassify by final content."
_MERGED_PRIORITY_RULE = (
    "Min: persona 50, fact 60, others 70. -1 only for absolute instructions. "
    "Consider raising priority on merge."
)


def _l1_conflict_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": _L1_CONFLICT_TOOL_NAME,
            "description": "Resolve new memories.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "decisions": {
                        "type": "array",
                        "description": "One per new record.",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "record_id": {
                                    "type": "integer",
                                    "description": "New record ID.",
                                },
                                "action": {
                                    "type": "string",
                                    "enum": ["store", "skip", "update", "merge"],
                                    "description": "Decision for this record.",
                                },
                                "target_ids": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                    "maxItems": 1,
                                    "description": "store: none. skip: zero or one. update/merge: one matching ID.",
                                },
                                "merged_content": {
                                    "type": "string",
                                    "description": "Complete replacement text.",
                                },
                                "merged_type": {
                                    "type": "string",
                                    "enum": sorted(ATOM_TYPES),
                                    "description": _MERGED_TYPE_RULE,
                                },
                                "merged_priority": {
                                    "type": "integer",
                                    "minimum": -1,
                                    "maximum": 100,
                                    "description": _MERGED_PRIORITY_RULE,
                                },
                                "valid_from": {"type": "string", "description": "Effective, zoned ISO 8601."},
                                "valid_until": {"type": "string", "description": "Expiry, zoned ISO 8601."},
                                "is_ephemeral": {"type": "boolean"},
                                "relations": {
                                    "type": "array", "maxItems": 20,
                                    "description": "Links to candidates independent of replacement.",
                                    "items": {"type": "object", "required": ["target_id", "relation"],
                                              "properties": {"target_id": {"type": "integer"},
                                                             "relation": {"type": "string", "enum": ["RELATES_TO", "CAUSES", "PART_OF"]}}},
                                },
                            },
                            "required": ["record_id", "action", "target_ids"],
                        },
                    },
                },
                "required": ["decisions"],
            },
        },
    }


_L1_CONFLICT_TOOL = _l1_conflict_tool()


def _same_memory(new: Atom, old: Atom) -> bool:
    # Compare all semantic fields, including validity, scope, metadata and event time.
    if set(new.entities) != set(old.entities):
        return False
    return replace(new, id=old.id, source_message_ids=old.source_message_ids,
                   entities=old.entities, createdAt=old.createdAt, updatedAt=old.updatedAt) == old


def _restore_ids(items, aliases):
    """Reject invalid references before applying any replacement or graph edges."""
    ids = {number: uid for uid, number in aliases.items()}

    def resolve(number):
        return ids.get(number) if type(number) is int else None

    for item in items:
        if not isinstance(item, Mapping):
            continue
        record = resolve(item.get("record_id"))
        targets = item.get("target_ids")
        if not record or not isinstance(targets, list):
            continue
        targets = [resolve(number) for number in targets]
        if None in targets:
            continue
        decision = dict(item, record_id=record, target_ids=targets)
        if isinstance(item.get("relations"), list):
            decision["relations"] = [
                dict(edge, target_id=target) for edge in item["relations"]
                if isinstance(edge, Mapping) and (target := resolve(edge.get("target_id")))
            ]
        yield decision


class ConflictResolutionMixin:
    """Resolve conflicts between incoming and persisted atoms."""

    @staticmethod
    def _conflict_prompt(matches: Sequence[tuple[Atom, Sequence[Atom]]], aliases=None) -> str:
        """Send each old memory once and bind each new record to its candidates."""
        if aliases is None:
            aliases = {}
        for atom, _ in matches:
            aliases.setdefault(atom.id, len(aliases) + 1)

        def fields(atom):
            return {
                "record_id": aliases[atom.id],
                "content": atom.content,
                "type": atom.type,
                "priority": atom.priority,
                "scene_name": atom.scene_name,
                **atom.event_fields(),
            }

        pool: dict[str, Atom] = {}
        records = []
        for atom, candidates in matches:
            for candidate in candidates:
                aliases.setdefault(candidate.id, len(aliases) + 1)
                pool.setdefault(candidate.id, candidate)
            records.append({**fields(atom), "candidate_ids": [aliases[item.id] for item in candidates]})
        return json.dumps({
            "candidates": [{**fields(old), "updated_at": old.updatedAt} for old in pool.values()],
            "new": records,
        }, ensure_ascii=False, separators=(",", ":"))

    def _conflict_candidates(self, atom: Atom, *, session_id: str = "") -> list[Atom]:
        scope = dict(
            team_id=atom.teamId, user_id=atom.userId, agent_id=atom.agentId, task_id=atom.taskId,
            session_id=None if self.cross_session_conflict_detection else session_id,
        )
        hits, _ = self.atoms.engine.search_local(
            atom.content, limit=self.conflict_recall_top_k, **scope,
            exact_scope=True, l0_limit=0, _supplement=False,
        )
        candidates = [item for item, _ in hits]
        scene = atom.scene_name.strip()
        if self.conflict_scene_recent_k and scene and scene.casefold() not in {"general", "未知情境"}:
            recent = self.atoms.list_recent_by_scene(
                scene_name=scene, limit=self.conflict_scene_recent_k, **scope,
            )
            candidates.extend(recent)

        # Preserve lexical rank and recheck empty scope fields before sending to the model.
        unique = {}
        for item in candidates:
            if (item.id != atom.id and item.id not in unique
                    and (item.teamId, item.userId, item.agentId, item.taskId)
                    == (atom.teamId, atom.userId, atom.agentId, atom.taskId)
                    and comparable(atom, item, same_scene=bool(scene and scene == item.scene_name))):
                unique[item.id] = item
                if len(unique) >= self.conflict_recall_top_k:
                    break
        return list(unique.values())

    def _resolve_conflicts(
        self,
        matches: Sequence[tuple[Atom, Sequence[Atom]]],
        *,
        session_id: str = "",
    ) -> list[dict[str, Any]]:
        """Keep local decisions even if the remaining model request fails."""
        defaults = {atom.id: dict(record_id=atom.id, action="store", target_ids=[])
                    for atom, _ in matches}
        if not any(candidates for _, candidates in matches):
            return list(defaults.values())
        if not callable(self.deduper):
            pending = []
            for atom, candidates in matches:
                if not candidates:
                    continue
                duplicates = [old.id for old in candidates if _same_memory(atom, old)]
                if duplicates:
                    # An ambiguous duplicate cannot prove which occurrence was confirmed.
                    defaults[atom.id].update(action="skip", target_ids=duplicates if len(duplicates) == 1 else [])
                else:
                    pending.append((atom, candidates))
            matches = pending
        if matches:
            for decision in self._request_conflicts(matches, session_id):
                defaults[decision["record_id"]] = decision
        return list(defaults.values())

    def _request_conflicts(self, matches, session_id):
        aliases = {}
        try:
            if callable(self.deduper):
                raw = self.deduper(matches)
            else:
                from kylinmemory.atom.prompts import (
                    get_conflict_detection_system_prompt,
                )
                from kylinmemory.llm.client import call_llm, extract_tool_call_arguments
                aux = self.config.get("dedup") if isinstance(self.config.get("dedup"), Mapping) else {}
                if not aux:
                    # atom_memory is the canonical auxiliary task for the
                    # built-in provider; callers may override it with dedup.
                    try:
                        from kylinmemory.common.config import load_config
                        aux = (((load_config() or {}).get("auxiliary") or {}).get("atom_memory") or {})
                    except Exception:
                        aux = {}
                from kylinmemory.common.diagnostics import (
                    log_memory_llm_input,
                    log_memory_llm_output,
                )
                conflict_messages = [
                    {
                        "role": "system",
                        "content": get_conflict_detection_system_prompt(),
                    },
                    {"role": "user", "content": self._conflict_prompt(matches, aliases)},
                ]
                conflict_tools = [_l1_conflict_tool()]
                conflict_tool_choice = {
                    "type": "function",
                    "function": {"name": _L1_CONFLICT_TOOL_NAME},
                }
                log_memory_llm_input(
                    "L1",
                    task="atom_memory_conflict_detection",
                    model=aux.get("model") or None,
                    api_mode=aux.get("api_mode") or None,
                    session_id=session_id,
                    messages=conflict_messages,
                    tools=conflict_tools,
                    tool_choice=conflict_tool_choice,
                )
                response = call_llm(
                    task="atom_memory",
                    provider=aux.get("provider") or None,
                    model=aux.get("model") or None,
                    base_url=aux.get("base_url") or None,
                    api_key=aux.get("api_key") or None,
                    api_mode=aux.get("api_mode") or None,
                    messages=conflict_messages,
                    main_runtime=self.main_runtime() if callable(self.main_runtime) else self.main_runtime,
                    temperature=0,
                    max_tokens=3000,
                    timeout=float(aux.get("timeout", 120) or 120),
                    extra_body=aux.get("extra_body") if isinstance(aux.get("extra_body"), Mapping) else {},
                    tools=conflict_tools,
                    tool_choice=conflict_tool_choice,
                )
                log_memory_llm_output(
                    "L1",
                    task="atom_memory_conflict_detection",
                    model=aux.get("model") or None,
                    api_mode=aux.get("api_mode") or None,
                    session_id=session_id,
                    response=response,
                )
                tool_args = extract_tool_call_arguments(response, _L1_CONFLICT_TOOL_NAME)
                if tool_args is None:
                    raise ValueError("L1 conflict model returned no valid tool call")
                raw = tool_args
            if isinstance(raw, Mapping):
                raw = raw.get("decisions", [])
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                return []
            if aliases:
                raw = _restore_ids(raw, aliases)
            allowed = {atom.id: {candidate.id for candidate in candidates} for atom, candidates in matches}
            valid_actions = {"store", "skip", "update", "merge"}
            decisions: list[dict[str, Any]] = []
            seen: set[str] = set()
            for item in raw:
                if not isinstance(item, Mapping):
                    continue
                record_id = str(item.get("record_id") or "")
                if record_id not in allowed or record_id in seen:
                    continue
                action = str(item.get("action") or "store").lower()
                if action not in valid_actions:
                    action = "store"
                targets = item.get("target_ids", [])
                if not isinstance(targets, list) or len(targets) > 1 or any(
                        not isinstance(x, str) or x not in allowed[record_id] for x in targets):
                    continue
                if action in {"update", "merge"} and not targets:
                    action = "store"
                decision = {"record_id": record_id, "action": action, "target_ids": targets}
                if isinstance(item.get("relations"), list):
                    decision["relations"] = [
                        edge for edge in item["relations"] if isinstance(edge, Mapping)
                        and isinstance(edge.get("target_id"), str) and edge["target_id"] in allowed[record_id]
                    ]
                content = item.get("merged_content")
                if isinstance(content, str) and content.strip():
                    decision["merged_content"] = content.strip()
                merged_type = str(item.get("merged_type") or "").strip().lower()
                if merged_type in ATOM_TYPES:
                    decision["merged_type"] = merged_type
                priority = item.get("merged_priority")
                if isinstance(priority, (int, float)) and not isinstance(priority, bool):
                    priority = int(priority)
                    if -1 <= priority <= 100:
                        decision["merged_priority"] = priority
                for field in ("valid_from", "valid_until", "is_ephemeral"):
                    if field in item:
                        decision[field] = item[field]
                decisions.append(decision)
                seen.add(record_id)
            return decisions
        except Exception:
            logger.warning("L1 conflict detection failed for unresolved records", exc_info=True)
            return []

    @staticmethod
    def _candidate_relations(raw: Any, candidates: Mapping[str, Atom]) -> list[tuple[str, str]]:
        from kylinmemory.retrieval.graph import RELATIONS

        if not isinstance(raw, list):
            return []
        result = []
        for item in raw[:20]:
            if not isinstance(item, Mapping):
                continue
            target, relation = item.get("target_id"), item.get("relation")
            if isinstance(target, str) and target in candidates and isinstance(relation, str) and relation in RELATIONS:
                result.append((target, relation))
        return result

    def _apply_decisions(
        self,
        matches: Sequence[tuple[Atom, Sequence[Atom]]],
        decisions: Sequence[Mapping[str, Any]],
        profile_groups=None,
        *,
        batch_links: Sequence[tuple[str, str, str]] = (),
    ) -> list[Atom]:
        from kylinmemory.atom.storage import StaleCandidate
        from kylinmemory.common.timestamps import utc_iso
        from kylinmemory.user_profile.schema import PROFILE_GROUPS
        by_id = {atom.id: atom for atom, _ in matches}
        candidates_by_new = {
            atom.id: {candidate.id: candidate for candidate in candidates}
            for atom, candidates in matches
        }
        written: list[Atom] = []
        resolved: dict[str, Atom] = {}
        for decision in decisions:
            atom = by_id.get(str(decision.get("record_id") or ""))
            if atom is None:
                continue
            group = (profile_groups or {}).get(atom.id)
            group = group if isinstance(group, str) and group in PROFILE_GROUPS else ""
            action = str(decision.get("action") or "store")
            candidates = candidates_by_new[atom.id]
            targets = decision.get("target_ids", [])
            if not isinstance(targets, list):
                targets = []
            prior = (candidates.get(targets[0]) if len(targets) == 1
                     and isinstance(targets[0], str) else None)
            content = decision.get("merged_content") or atom.content
            # A bad target must not discard the incoming evidence or copy an
            # untrusted merged text into an independent store.
            if action == "skip" and not targets:
                duplicates = [old for old in candidates.values()
                              if allows("skip", atom, old) and self.atoms.matches_active(old, utc_iso())]
                if duplicates:
                    if len(duplicates) == 1:
                        resolved[atom.id] = duplicates[0]
                    continue
                action = "store"
            if action in {"update", "merge", "skip"}:
                if (prior is None or not isinstance(content, str)
                        or not allows(action, atom, prior, content)):
                    action = "store"
            if action == "skip":
                if self.atoms.confirm(prior, profile_group=group, source_message_ids=atom.source_message_ids):
                    resolved[atom.id] = prior
                    continue
                action = "store"
            final_value = atom.as_dict()
            if action in {"update", "merge"}:
                if action == "update":
                    for field in ("valid_from", "valid_until", "is_ephemeral"):
                        if field in decision:
                            final_value[field] = decision[field]
                final_value["content"] = content
                merged_type = decision.get("merged_type", atom.type)
                final_value["type"] = merged_type
                final_value["priority"] = decision.get("merged_priority", atom.priority)
                metadata = {**prior.metadata, **atom.metadata} if action == "merge" else atom.metadata
                permitted = ALLOWED_METADATA.get(merged_type, set())
                final_value["metadata"] = {k: v for k, v in metadata.items() if k in permitted}
            # Re-run the complete Atom protocol validation after applying an
            # LLM decision.  A malformed merged field must never delete the
            # candidate targets; fail this one record closed and continue the
            # rest of the independent batch, matching writeMemory isolation.
            final_value.pop("createdAt", None)
            final_value.pop("updatedAt", None)
            try:
                final_atom = Atom.from_mapping(final_value, new_id=False)
            except (TypeError, ValueError):
                logger.warning("Rejected invalid L1 %s decision for %s", action, atom.id)
                if action not in {"update", "merge"}:
                    continue
                action, final_atom = "store", atom
            replacing = action in {"update", "merge"}
            relations = self._candidate_relations(decision.get("relations"), candidates)
            try:
                final_atom = self.atoms.upsert(
                    final_atom, profile_group=group,
                    replace_ids=targets if replacing else (),
                    expected=prior if replacing else None, merge=action == "merge",
                    relations=[edge for edge in relations if not replacing or edge[0] != prior.id],
                )
            except StaleCandidate:
                final_atom = self.atoms.upsert(atom, profile_group=group)
            else:
                if batch_links and action == "merge":
                    # A prior duplicate in this batch may already point at the
                    # predecessor. Only a genuine merge preserves its meaning.
                    for key, endpoint in resolved.items():
                        if endpoint.id == prior.id:
                            resolved[key] = final_atom
            resolved[atom.id] = final_atom
            written.append(final_atom)
        if batch_links:
            self.atoms.link_batch([(resolved[src], resolved[dst], kind)
                                   for src, dst, kind in batch_links if src in resolved and dst in resolved])
        return written
