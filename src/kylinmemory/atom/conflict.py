"""Resolve conflicts between incoming and persisted atoms."""
from __future__ import annotations

import json
import logging
from typing import Any, Mapping, Sequence

from kylinmemory.atom.models import ALLOWED_METADATA, CHAT_TYPES, CODE_TYPES, Atom
from kylinmemory.common.timestamps import utc_iso

logger = logging.getLogger(__name__)




_L1_CONFLICT_TOOL_NAME = "l1_conflict_decisions"
_CHAT_MERGED_TYPE_RULE = (
    "Type the merged memory belongs to, judged from the merged content; it "
    "need not match the new memory's original type. Required for "
    "update/merge, omitted for store/skip."
)
_WORK_MERGED_TYPE_RULE = _CHAT_MERGED_TYPE_RULE
_CHAT_MERGED_PRIORITY_RULE = (
    "Priority of the merged memory. A merge usually justifies raising it. "
    "Must not fall below the floor for merged_type: persona 50, episodic 60, "
    "instruction 70; maximum 100. -1 is reserved for an absolute, "
    "never-violable instruction. Required for update/merge."
)
_WORK_MERGED_PRIORITY_RULE = (
    "Priority of the merged memory, 70-100. A merge usually justifies raising "
    "it. Values below 70 are rejected. Required for update/merge."
)


def _l1_conflict_tool(mode: str) -> dict[str, Any]:
    """Build the conflict schema with only the types valid for this mode."""
    is_code = str(mode).lower() == "code"
    merged_types = (
        ["work_fact", "work_task", "work_method", "work_artifact"]
        if is_code
        else ["persona", "episodic", "instruction"]
    )
    return {
        "type": "function",
        "function": {
            "name": _L1_CONFLICT_TOOL_NAME,
            "description": (
                "Submit exactly one decision for every new memory record. "
                "Call once."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "decisions": {
                        "type": "array",
                        "description": (
                            "One entry per new memory record, no omissions "
                            "and no duplicates."
                        ),
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "record_id": {
                                    "type": "string",
                                    "description": (
                                        "record_id of the new memory this "
                                        "decision applies to."
                                    ),
                                },
                                "action": {
                                    "type": "string",
                                    "enum": ["store", "skip", "update", "merge"],
                                    "description": (
                                        "store: keep as new. skip: an existing "
                                        "memory already covers it. update: "
                                        "same fact, the new memory supersedes "
                                        "the targets. merge: complementary "
                                        "information combined into one record."
                                    ),
                                },
                                "target_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Existing record_ids this decision "
                                        "replaces, taken only from this "
                                        "record's own candidate list. One or "
                                        "more for update/merge; empty for "
                                        "store/skip. An update/merge with no "
                                        "valid target is downgraded to store."
                                    ),
                                },
                                "merged_content": {
                                    "type": "string",
                                    "description": (
                                        "Final text of the merged memory, in "
                                        "the existing memories' language. "
                                        "Required for update/merge, omitted "
                                        "for store/skip."
                                    ),
                                },
                                "merged_type": {
                                    "type": "string",
                                    "enum": merged_types,
                                    "description": (
                                        _WORK_MERGED_TYPE_RULE
                                        if is_code
                                        else _CHAT_MERGED_TYPE_RULE
                                    ),
                                },
                                "merged_priority": {
                                    "type": "integer",
                                    "minimum": -1,
                                    "maximum": 100,
                                    "description": (
                                        _WORK_MERGED_PRIORITY_RULE
                                        if is_code
                                        else _CHAT_MERGED_PRIORITY_RULE
                                    ),
                                },
                                "valid_from": {"type": "string", "description": "ISO 8601 with timezone, when effective."},
                                "valid_until": {"type": "string", "description": "ISO 8601 with timezone, when temporary state expires."},
                                "is_ephemeral": {"type": "boolean"},
                                "relations": {
                                    "type": "array", "maxItems": 20,
                                    "description": "Optional links from the new Atom to its existing candidates, independent of replacement.",
                                    "items": {"type": "object", "required": ["target_id", "relation"],
                                              "properties": {"target_id": {"type": "string"},
                                                             "relation": {"type": "string", "enum": ["RELATES_TO", "CAUSES", "PART_OF"]}}},
                                },
                                "merged_timestamps": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Union of the new memory's and every "
                                        "target's timestamps, deduplicated and "
                                        "sorted ascending, preserving the full "
                                        "timeline. Required for update/merge."
                                    ),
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


_L1_CONFLICT_TOOL = _l1_conflict_tool("chat")


class ConflictResolutionMixin:
    """Resolve conflicts between incoming and persisted atoms."""

    @staticmethod
    def _conflict_prompt(matches: Sequence[tuple[Atom, Sequence[Atom]]]) -> str:
        """Build the MemoryCore batch conflict prompt in Python.

        The TypeScript implementation sends one unified candidate pool and a
        list of candidate IDs for each new memory.  Keeping this shape stable
        makes custom resolvers interchangeable with MemoryCore.
        """
        pool: dict[str, Atom] = {}
        parts: list[str] = []
        for index, (atom, candidates) in enumerate(matches):
            ids: list[str] = []
            for candidate in candidates:
                pool.setdefault(candidate.id, candidate)
                ids.append(candidate.id)
            payload = {
                "record_id": atom.id,
                "content": atom.content,
                "type": atom.type,
                "priority": atom.priority,
                "scene_name": atom.scene_name,
            }
            parts.append(
                f"### 第 {index + 1} 条新记忆 (record_id: {atom.id})\n"
                f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
                "【关联候选 ID】"
                + (
                    json.dumps(ids, ensure_ascii=False)
                    if ids
                    else "[]（无相似候选，直接 store）"
                )
            )
        pool_payload = [
            {
                "record_id": atom.id,
                "content": atom.content,
                "type": atom.type,
                "priority": atom.priority,
                "scene_name": atom.scene_name,
                "timestamps": atom.timestamps,
            }
            for atom in pool.values()
        ]
        if pool_payload:
            pool_section = (
                f"## 统一候选记忆池（共 {len(pool_payload)} 条已有记忆）\n\n"
                f"{json.dumps(pool_payload, ensure_ascii=False, indent=2)}"
            )
        else:
            pool_section = "## 统一候选记忆池\n\n（空，没有已有记忆，所有新记忆直接 store）"
        return (
            "**输出语言**：`merged_content` 使用与候选池中已有记忆相同的语言。\n\n"
            f"{pool_section}\n\n"
            f"{'═' * 50}\n\n"
            f"## 待判断的新记忆（共 {len(matches)} 条）\n\n"
            + "\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n".join(parts)
            + "\n\n请逐条判断并调用 l1_conflict_decisions 工具提交决策。"
            "当某条新记忆的候选列表为空时，该条直接输出 action=store。"
        )

    def _conflict_candidates(self, atom: Atom) -> list[Atom]:
        scope = dict(
            team_id=atom.teamId, user_id=atom.userId, agent_id=atom.agentId, task_id=atom.taskId,
            session_id=None if self.cross_session_conflict_detection else atom.sessionId,
        )
        candidates = self.atoms.search(
            atom.content, limit=self.conflict_recall_top_k, **scope,
            exact_scope=True, mode="fts", include_l0=False, allow_assist=False,
        )
        scene = atom.scene_name.strip()
        if self.enable_dedup and self.conflict_scene_recent_k and scene and scene.casefold() not in {"general", "未知情境"}:
            candidates = [*candidates, *self.atoms.list_recent_by_scene(
                scene_name=scene, limit=self.conflict_scene_recent_k, **scope,
            )]

        # Preserve lexical rank and recheck empty scope fields before sending to the model.
        unique = {}
        for item in candidates:
            if (item.id != atom.id
                    and (item.teamId, item.userId, item.agentId, item.taskId)
                    == (atom.teamId, atom.userId, atom.agentId, atom.taskId)
                    and (self.cross_session_conflict_detection or item.sessionId == atom.sessionId)):
                unique.setdefault(item.id, item)
        return list(unique.values())

    def _resolve_conflicts(
        self,
        matches: Sequence[tuple[Atom, Sequence[Atom]]],
        *,
        mode: str,
        session_id: str = "",
    ) -> list[dict[str, Any]]:
        """Run batch conflict detection, degrading to ``store all``.

        ``deduper`` is intentionally injectable for deployments that already
        own an LLM client.  The default path uses the same auxiliary route as
        atom extraction; any transport, parsing, or validation failure is
        non-fatal and stores every new memory, exactly as MemoryCore does.
        """
        memories = [atom for atom, _ in matches]
        store_all = [{"record_id": atom.id, "action": "store", "target_ids": []} for atom in memories]
        if (
            not self.enable_dedup
            or not matches
            or not any(candidates for _, candidates in matches)
        ):
            return store_all
        try:
            if callable(self.deduper):
                raw = self.deduper(matches, mode=mode)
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
                        "content": get_conflict_detection_system_prompt(mode),
                    },
                    {"role": "user", "content": self._conflict_prompt(matches)},
                ]
                conflict_tools = [_l1_conflict_tool(mode)]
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
                    mode=mode,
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
                    mode=mode,
                )
                tool_args = extract_tool_call_arguments(response, _L1_CONFLICT_TOOL_NAME)
                if tool_args is None:
                    raise ValueError("L1 conflict model returned no valid tool call")
                raw = tool_args
            if isinstance(raw, Mapping):
                raw = raw.get("decisions") or raw.get("results") or []
            if isinstance(raw, str):
                text = raw.strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
                start, end = text.find("["), text.rfind("]")
                raw = json.loads(text[start:end + 1]) if start >= 0 and end > start else []
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                return store_all
            allowed = {atom.id: {candidate.id for candidate in candidates} for atom, candidates in matches}
            allowed_types = CODE_TYPES if str(mode).lower() == "code" else CHAT_TYPES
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
                targets = [str(x) for x in (item.get("target_ids") or []) if str(x) in allowed[record_id]]
                if action in {"update", "merge"} and not targets:
                    action = "store"
                decision = {"record_id": record_id, "action": action, "target_ids": targets}
                if isinstance(item.get("relations"), list):
                    decision["relations"] = item["relations"]
                content = item.get("merged_content")
                if isinstance(content, str) and content.strip():
                    decision["merged_content"] = content.strip()
                merged_type = str(item.get("merged_type") or "").strip().lower()
                if merged_type in allowed_types:
                    decision["merged_type"] = merged_type
                priority = item.get("merged_priority")
                if isinstance(priority, (int, float)) and not isinstance(priority, bool):
                    priority = int(priority)
                    if -1 <= priority <= 100:
                        decision["merged_priority"] = priority
                timestamps = item.get("merged_timestamps")
                if isinstance(timestamps, list) and all(isinstance(x, str) for x in timestamps):
                    decision["merged_timestamps"] = timestamps
                for field in ("valid_from", "valid_until", "is_ephemeral"):
                    if field in item:
                        decision[field] = item[field]
                decisions.append(decision)
                seen.add(record_id)
            decisions.extend(item for item in store_all if item["record_id"] not in seen)
            return decisions
        except Exception:
            logger.warning("L1 batch conflict detection failed; storing all", exc_info=True)
            return store_all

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
        *,
        mode: str,
    ) -> list[Atom]:
        by_id = {atom.id: atom for atom, _ in matches}
        candidates_by_new = {
            atom.id: {candidate.id: candidate for candidate in candidates}
            for atom, candidates in matches
        }
        written: list[Atom] = []
        for decision in decisions:
            atom = by_id.get(str(decision.get("record_id") or ""))
            if atom is None or str(decision.get("action") or "store") == "skip":
                continue
            action = str(decision.get("action") or "store")
            targets = [
                str(x) for x in (decision.get("target_ids") or [])
                if str(x) in candidates_by_new.get(atom.id, {})
            ]
            final_value = atom.as_dict()
            for field in ("valid_from", "valid_until", "is_ephemeral"):
                if field in decision:
                    final_value[field] = decision[field]
            # MemoryCore anchors every newly persisted record at writer time;
            # extractor-side timestamp suggestions are not copied verbatim.
            final_value["timestamps"] = [utc_iso()]
            if action in {"update", "merge"} and targets:
                existing = [self.atoms.get(target) for target in targets]
                existing = [item for item in existing if item is not None]
                # Keep the freshly generated record ID and evidence, and
                # only carries forward the target version number.  createdAt
                # is the time this replacement record itself was created.
                final_value["keywords"] = list(dict.fromkeys(
                    tag for item in [atom, *existing] for tag in item.keywords))
                final_value["version"] = max((item.version for item in existing), default=0) + 1
                final_value["content"] = decision.get("merged_content", atom.content)
                merged_type = decision.get("merged_type", atom.type)
                final_value["type"] = merged_type
                final_value["priority"] = decision.get("merged_priority", atom.priority)
                final_value["timestamps"] = decision.get("merged_timestamps") or [utc_iso()]
                # The conflict tool intentionally has no metadata argument, so
                # the new record's metadata carries over.  A cross-type merge
                # (which the prompt encourages) would then fail the per-type
                # metadata allowlist and silently drop the whole decision, so
                # narrow it to the keys the merged type actually permits.
                if merged_type != atom.type:
                    permitted = ALLOWED_METADATA.get(merged_type, set())
                    final_value["metadata"] = {
                        key: value
                        for key, value in (final_value.get("metadata") or {}).items()
                        if key in permitted
                    }
                sessions = {item.sessionId for item in existing if item.sessionId and item.sessionId != atom.sessionId}
                for item in existing:
                    sessions.update(item.metadata.get("merged_session_ids") or ())
                if sessions:
                    final_value["metadata"] = {**final_value["metadata"], "merged_session_ids": sorted(sessions)}
            # Re-run the complete Atom protocol validation after applying an
            # LLM decision.  A malformed merged field must never delete the
            # candidate targets; fail this one record closed and continue the
            # rest of the independent batch, matching writeMemory isolation.
            final_value.pop("createdAt", None)
            final_value.pop("updatedAt", None)
            try:
                final_atom = Atom.from_mapping(final_value, mode=mode, new_id=False)
            except (TypeError, ValueError):
                logger.warning("Rejected invalid L1 %s decision for %s", action, atom.id)
                continue
            self.atoms.upsert(
                final_atom,
                replace_ids=targets if action in {"update", "merge"} else (),
                relations=self._candidate_relations(decision.get("relations"), candidates_by_new[atom.id]),
            )
            written.append(final_atom)
        return written
