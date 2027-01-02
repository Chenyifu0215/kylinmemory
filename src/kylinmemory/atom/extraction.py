"""Session transcript preprocessing and structured L1 memory extraction."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import unicodedata
from datetime import timezone
from collections import OrderedDict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, Sequence

from kylinmemory.common.files import atomic_write_text
from kylinmemory.common.timestamps import calendar_zone, message_utc, normalize_event_span
from kylinmemory.atom.event_dates import fill_event_dates
from kylinmemory.atom.models import ATOM_TYPES, PRIORITY_MIN, distinct_keywords, keyword_key, validate_classification
from kylinmemory.atom.preprocessing import adjacent_sources
from kylinmemory.pipeline.retry import request_with_retry
from kylinmemory.retrieval.graph import RELATIONS
from kylinmemory.retrieval.tokenizer import search_terms, span_terms
from kylinmemory.user_profile.schema import PROFILE_GROUPS

try:
    from pydantic import BaseModel, ConfigDict, Field, field_validator
except Exception:  # pragma: no cover - pydantic is a core dependency
    BaseModel = None


_KEYWORD_LIMIT = 6
_SCENE_LINK_LIMIT = 8
_INCLUDES = re.compile(r"\bincludes?\b|包含|包括", re.I)
_LINK_CUE = {
    "CAUSES": re.compile(r"因为|所以|因此|导致|引起|致使|迫使|使得|由此|源于|由于|"
                         r"\b(?:because|caused?|causes|led to|forced|due to|resulted in|as a result|"
                         r"that's why|made (?:me|us|him|her|them))\b", re.I),
    "PART_OF": re.compile(r"属于|包含|包括|组成|的一部分|子项目|"
                          r"\b(?:includes?|included|comprises?|belongs? to|component of|"
                          r"(?:as|is|was|are|were) (?:a )?part of)\b", re.I),
    "RELATES_TO": re.compile(r"提到的|说的那个|有关联|指的是|对应的|"
                             r"\b(?:refers? to|related to|mentioned earlier|speaking of|that same)\b", re.I),
}
_GENERIC_KEYWORDS = frozenset(
    "生活 日常 偏好 喜好 信息 记录 记忆 用户 其他 其它 一般 通用 general other info information note notes memory".split()
)


def _clean_keywords(raw: Any, entities: list[str]) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    terms = (value.strip() for value in raw if isinstance(value, str)
             and 0 < len(value.strip()) <= 32 and keyword_key(value) not in _GENERIC_KEYWORDS)
    return distinct_keywords(terms, entities, limit=_KEYWORD_LIMIT)


if BaseModel is not None:
    class _AtomModel(BaseModel):
        # The LLM-facing schema is the same contract that is persisted by
        # AtomStore. Rejecting unknown keys keeps the boundary exact.
        model_config = ConfigDict(extra="forbid")

    class AtomCandidate(_AtomModel):
        content: str
        type: str
        priority: int
        scene_name: str
        source_message_ids: list[int]
        metadata: dict[str, Any] = Field(default_factory=dict)
        event_start: str | None = None
        event_end: str | None = None
        valid_from: str | None = None
        valid_until: str | None = None
        profile_group: str = ""
        is_ephemeral: bool = False
        entities: list[str] = Field(default_factory=list)
        keywords: list[str] = Field(default_factory=list)
        # Transient request-local references. They survive a batch retry and
        # deduplication but are never fields of a stored Atom.
        batch_refs: tuple[str, ...] = ()
        batch_links: tuple[tuple[str, str], ...] = ()

        @field_validator("keywords", mode="before")
        @classmethod
        def normalize_keywords(cls, value: Any, info) -> list[str]:
            return _clean_keywords(value, info.data.get("entities", []))

    class ExtractionBatch(_AtomModel):
        memories: list[AtomCandidate] = Field(default_factory=list)
        # Internal accounting only, never part of the model-facing schema.
        _request_count: int = 1
else:  # pragma: no cover
    class AtomCandidate: pass
    class ExtractionBatch: pass

logger = logging.getLogger(__name__)

L1_EXTRACTION_TOOL_NAME = "l1_memory_extraction"

# Per-type ``metadata`` keys and ``priority`` floors are enforced by
# ``Atom.from_mapping``; a memory that violates either is dropped entirely.
# JSON Schema cannot express "keys allowed depend on the sibling type value",
# so the rules are restated in the property descriptions, which is where a
# tool-calling model reads them most reliably.
_METADATA_RULE = (
    "Known keys only (allowlist). task: deadline (ISO 8601), status "
    "(todo|doing|done|blocked|deferred|cancelled). artifact: artifact_ref "
    "(explicit path/URL). Otherwise omit."
)
_PRIORITY_RULE = (
    "Min: persona 50, fact 60, instruction 70. Minimum 70 for task, method and artifact. "
    "80+ health, taboos, core traits or major events. 90+ critical rules, decisions, "
    "constraints, blockers, reusable methods or assets. -1 only for absolute instructions."
)
_L1_MEMORY_PROPERTIES = {
    "profile_group": {
        "type": "string", "enum": sorted(PROFILE_GROUPS),
    },
    "content": {
        "type": "string",
        "description": "One self-contained fact. Keep original object names, quantities, units, ranges and frequency.",
    },
    "type": {
        "type": "string",
        "enum": sorted(ATOM_TYPES),
        "description": "Repeated habits and durable personal restrictions are persona, even without explicit preference words.",
    },
    "priority": {"type": "integer", "minimum": -1, "maximum": 100},
    "source_message_ids": {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 1,
        "description": "All supporting new IDs, at least one user message ID. If a later reply names the object or gives a number, cite that ID too. Assistant IDs for context only.",
    },
    "metadata": {"type": "object"},
    "keywords": {"type": "array", "items": {"type": "string"}, "maxItems": _KEYWORD_LIMIT,
                 "description": "Keep distinctive original terms and, when useful, 2-4 grounded colloquial "
                                "aliases or search categories. No filler, entities or inferred facts."},
    "entities": {"type": "array", "maxItems": 5, "items": {"type": "string"},
                 "description": "Explicit subjects, objects, places and projects in the source language. [] if none."},
    "event_start": {"type": "string", "description": "Dated event only. YYYY, YYYY-MM, YYYY-MM-DD or zoned ISO. Omit for habits or ambiguous dates."},
    "event_end": {"type": "string", "description": "Inclusive end of continuous event only, same precision options."},
    "valid_from": {"type": "string", "description": "Effective time, zoned ISO 8601."},
    "valid_until": {"type": "string", "description": "Expiration, zoned ISO 8601."},
    "is_ephemeral": {"type": "boolean", "description": "Temporary with known expiry."},
}
_L1_MEMORY_REQUIRED = [
    "content", "type", "priority", "source_message_ids", "entities",
]


_SCENE_RELATIONS = {
    "type": "array", "maxItems": _SCENE_LINK_LIMIT,
    "description": "Explicit edges within this scene. from/to are 1-based positions in this memories array, "
                   "never message IDs. Cause to effect, part to whole. [] if none.",
    "items": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "from": {"type": "integer", "minimum": 1},
            "to": {"type": "integer", "minimum": 1},
            "type": {"type": "string", "enum": sorted(RELATIONS)},
        },
        "required": ["from", "to", "type"],
    },
}


def _l1_extraction_tool() -> dict[str, Any]:
    memory_properties = dict(_L1_MEMORY_PROPERTIES)
    memory_properties["priority"] = {
        **_L1_MEMORY_PROPERTIES["priority"],
        "description": _PRIORITY_RULE,
    }
    memory_properties["metadata"] = {
        "type": "object",
        "description": _METADATA_RULE,
    }
    return {
        "type": "function",
        "function": {
            "name": L1_EXTRACTION_TOOL_NAME,
            "description": "Submit scenes and memories.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "scenes": {
                        "type": "array",
                        "description": "Scenes in message order.",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "scene_name": {
                                    "type": "string",
                                    "minLength": 1,
                                    "description": "Specific scene title.",
                                },
                                "message_ids": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                    "minItems": 1,
                                    "description": "New message IDs in this scene.",
                                },
                                "memories": {
                                    "type": "array",
                                    "description": "Empty if nothing to retain.",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": False,
                                        "properties": memory_properties,
                                        "required": _L1_MEMORY_REQUIRED,
                                    },
                                },
                                "relations": _SCENE_RELATIONS,
                            },
                            "required": ["scene_name", "message_ids", "memories", "relations"],
                        },
                    },
                },
                "required": ["scenes"],
            },
        },
    }


L1_EXTRACTION_TOOL = _l1_extraction_tool()

_MEMORY_CONTEXT_RE = re.compile(
    r"<\s*memory-context\s*>.*?</\s*memory-context\s*>", re.IGNORECASE | re.DOTALL
)
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/=\s]{256,}$")
_EXTRACTION_BATCH_LIMIT = 12
_DIAGNOSTIC_SCHEMA_FIELDS = {
    "memories",
    "content",
    "type",
    "priority",
    "scene_name",
    "source_message_ids",
    "metadata",
}


class SemanticExtractionResponseError(ValueError):
    """Structured-output failure with a payload-free diagnostic code."""

    persistent_error_code = "ValueError"

    def __init__(self, diagnostic_code: str):
        super().__init__("semantic extractor returned invalid structured output")
        self.diagnostic_code = diagnostic_code


def _validation_diagnostic(exc: Exception) -> str:
    """Summarize Pydantic failures without retaining model output or messages."""
    errors_method = getattr(exc, "errors", None)
    if not callable(errors_method):
        return "structured_output_invalid"
    try:
        errors = errors_method(
            include_url=False,
            include_context=False,
            include_input=False,
        )
    except TypeError:
        # Older Pydantic releases do not support all redaction arguments. Do
        # not fall back to ``errors()`` because that can include the rejected
        # model payload.
        return "structured_output_invalid"
    except Exception:
        return "structured_output_invalid"
    if not isinstance(errors, list) or not errors:
        return "structured_output_invalid"

    parts: list[str] = []
    for error in errors[:4]:
        if not isinstance(error, dict):
            continue
        error_type = re.sub(
            r"[^a-zA-Z0-9_.-]",
            "_",
            str(error.get("type") or "invalid"),
        )[:80]
        location = error.get("loc")
        path_parts: list[str] = []
        if isinstance(location, (list, tuple)):
            for item in location[:6]:
                if isinstance(item, int):
                    path_parts.append("[]")
                else:
                    field = str(item)
                    path_parts.append(
                        field if field in _DIAGNOSTIC_SCHEMA_FIELDS else "field"
                    )
        path = ".".join(part for part in path_parts if part)
        parts.append(f"{error_type}@{path}" if path else error_type)
    if not parts:
        return "structured_output_invalid"
    suffix = "+more" if len(errors) > len(parts) else ""
    return "schema:" + ",".join(parts) + suffix


def _whole_points_to_part(source, target):
    """Veto a reversed 'X includes Y' edge when the target identifies only Y."""
    parts = _INCLUDES.split(source)
    if len(parts) != 2:
        return False
    whole, part, other = (span_terms(search_terms(t)) for t in (*parts, target))
    return bool((part - whole) & other) and not (whole - part) & other


def _link_scene(edges, by_position, *, request_index, scene_index):
    """Number raw positions before filtering so invalid items leave holes."""
    if not isinstance(edges, list):
        return
    # A zero anywhere makes even in-range positions ambiguous. Never guess
    # whether the model counted this scene from zero or from one.
    if any(isinstance(e, dict) and any(type(e.get(k)) is int and e[k] == 0 for k in ("from", "to"))
           for e in edges):
        return
    for edge in edges[:_SCENE_LINK_LIMIT]:
        if not isinstance(edge, dict):
            continue
        src, dst, kind = edge.get("from"), edge.get("to"), edge.get("type")
        if (type(src) is not int or type(dst) is not int or src == dst
                or src not in by_position or dst not in by_position
                or not isinstance(kind, str) or kind not in RELATIONS):
            continue
        source = by_position[src]
        target = by_position[dst]
        if kind == "PART_OF" and _whole_points_to_part(source.content, target.content):
            continue
        ref = f"{request_index}:{scene_index}:{dst}"
        target.batch_refs = (ref,)
        if (ref, kind) not in source.batch_links:
            source.batch_links += ((ref, kind),)


def _ground_links(items, batch):
    """Separate user turns need an explicit link in their original evidence."""
    targets = {ref: item for item in items for ref in item.batch_refs}
    if not targets:
        return
    users = {m["message_id"]: m["content"] for m in batch if m["role"] == "user"}
    for source in items:
        valid = []
        for ref, kind in source.batch_links:
            if ref not in targets or kind not in _LINK_CUE:
                continue
            a = users.keys() & source.source_message_ids
            b = users.keys() & targets[ref].source_message_ids
            if a & b or any(_LINK_CUE[kind].search(users[mid]) for mid in a | b):
                valid.append((ref, kind))
        source.batch_links = tuple(valid)


def _parse_scene_extraction(scenes: list[Any], *, request_index: int = 0) -> list[AtomCandidate]:
    """Normalize decoded tool results and isolate malformed memories."""
    if not isinstance(scenes, list):
        raise SemanticExtractionResponseError("tool_arguments_invalid")
    candidates: list[AtomCandidate] = []
    for scene_index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            continue

        # The scene-level ``message_ids`` field is the only evidence some
        # compatible models return for each nested memory.  Use it as a
        # conservative fallback; the extractor/pipeline still validates that
        # the IDs belong to this batch and that at least one is a user row.
        scene_message_ids: list[int] = []
        for value in scene.get("message_ids") or ():
            try:
                scene_message_ids.append(int(value))
            except (TypeError, ValueError):
                continue

        # A few OpenAI-compatible models flatten the requested scene array to
        # ``[{"content": ..., "source_message_ids": [...]}]``. Treat those
        # entries as memories in an implicit scene rather than dropping the
        # entire valid response. The strict AtomCandidate validation below is
        # still applied to every item.
        if "content" in scene and "memories" not in scene:
            scene_name = str(scene.get("scene_name") or "未知情境").strip()
            memories = [scene]
        else:
            scene_name = str(scene.get("scene_name") or "未知情境").strip()
            memories = scene.get("memories")
            if not isinstance(memories, list):
                continue

        by_position = {}
        for position, raw in enumerate(memories, 1):
            if not isinstance(raw, dict):
                continue
            if not str(raw.get("content") or "").strip():
                continue
            source_ids: list[int] = []
            source_values = (
                raw.get("source_message_ids")
                or raw.get("message_ids")
                or scene_message_ids
            )
            for value in source_values:
                try:
                    source_ids.append(int(value))
                except (TypeError, ValueError):
                    continue
            metadata = raw.get("metadata") or {}
            if not isinstance(metadata, dict):
                metadata = {}
            # Some compatible tools omit the priority even on well-sourced
            # facts. Never promote an explicit low score or infer a directive.
            default = 50
            if (raw.get("type") == "fact" and raw.get("source_message_ids")
                    and isinstance(raw["source_message_ids"], list)
                    and any(mid > 0 for mid in source_ids)):
                default = PRIORITY_MIN["fact"]
            try:
                priority = int(raw.get("priority", default))
            except (TypeError, ValueError):
                priority = 50
            try:
                start, end = normalize_event_span(raw.get("event_start"), raw.get("event_end"))
                candidates.append(AtomCandidate(
                    content=str(raw.get("content")).strip(),
                    type=str(raw.get("type") or "fact").strip().lower(),
                    priority=priority,
                    scene_name=scene_name,
                    source_message_ids=sorted(set(source_ids)),
                    metadata=metadata,
                    event_start=start, event_end=end,
                    valid_from=raw.get("valid_from"), valid_until=raw.get("valid_until"),
                    profile_group=raw.get("profile_group") if isinstance(raw.get("profile_group"), str)
                    and raw["profile_group"] in PROFILE_GROUPS else "",
                    is_ephemeral=raw.get("is_ephemeral", False),
                    keywords=raw.get("keywords") or [],
                    entities=raw.get("entities") or [],
                ))
                by_position[position] = candidates[-1]
            except Exception as exc:
                logger.debug("Skipping malformed scene memory: %s", type(exc).__name__)
        _link_scene(scene.get("relations"), by_position, request_index=request_index, scene_index=scene_index)
    return candidates


class SemanticExtractor(Protocol):
    def extract(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        user_key: str = "",
        scope_key: str = "personal",
        session_id: str = "",
    ) -> ExtractionBatch: ...


def _content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        chunks = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
            elif isinstance(item, str):
                chunks.append(item)
        return "\n".join(chunks)
    if value is None:
        return ""
    return str(value)


def _looks_like_base64_payload(text: str) -> bool:
    if not _BASE64_RE.fullmatch(text):
        return False
    compact = "".join(text.split())
    return (
        len(compact) >= 256
        and len(compact) % 4 == 0
        and len(set(compact)) >= 16
        and any(char.isdigit() or char in "+/=" for char in compact)
    )


def preprocess_messages(
    messages: Sequence[dict[str, Any]], *, max_chars: int = 24000
) -> list[dict[str, Any]]:
    """Keep auditable conversational text while excluding internal prompt data.

    Keep all turns here. The extractor applies the character budget after
    rendering the headers and the scene context for each request.
    """
    result = []
    for raw in messages:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role", "")).lower()
        if role not in {"user", "assistant", "tool"}:
            continue
        text = _content(raw.get("content"))
        text = _MEMORY_CONTEXT_RE.sub("", text).strip()
        if not text or _looks_like_base64_payload(text):
            continue
        try:
            from kylinmemory.security.redact import redact_sensitive_text

            redacted = redact_sensitive_text(text, force=True)
        except Exception:
            # L1 extraction may call a remote auxiliary model. If the central
            # redactor is unavailable, dropping this optional evidence is the
            # only safe fallback; sending the original text would turn a
            # redaction failure into a credential/privacy leak.
            logger.warning("Atom redaction failed; skipping one L0 message")
            continue
        if not redacted.strip():
            continue
        message_id = raw.get("id", raw.get("message_id"))
        try:
            message_id = int(message_id) if message_id is not None else None
        except (TypeError, ValueError):
            message_id = None
        if message_id is None:
            continue
        timestamp = raw.get("timestamp", raw.get("time", ""))
        item = {
            "message_id": message_id,
            "role": role,
            "time": timestamp,
            "content": redacted,
        }
        result.append(item)
    return result


def chunk_messages(
    messages: Sequence[dict[str, Any]],
    *,
    max_chars: int = 24000,
    overlap_chars: int = 1500,
) -> list[list[dict[str, Any]]]:
    chunks = []
    current = []
    size = 0
    for msg in messages:
        header = f"[message_id={msg['message_id']}][role={msg['role']}][time={msg.get('time', '')}]\n"
        encoded = header + msg["content"]
        if len(encoded) > max_chars:
            if current:
                chunks.append(current)
                current = []
                size = 0
            content_budget = max(1, max_chars - len(header))
            fragment_overlap = min(
                max(0, overlap_chars),
                max(0, content_budget // 4),
            )
            step = max(1, content_budget - fragment_overlap)
            content = str(msg.get("content") or "")
            start = 0
            while start < len(content):
                fragment = dict(msg)
                fragment["content"] = content[start : start + content_budget]
                chunks.append([fragment])
                if start + content_budget >= len(content):
                    break
                start += step
            continue
        if current and size + len(encoded) > max_chars:
            chunks.append(current)
            overlap = []
            overlap_size = 0
            for old in reversed(current):
                old_len = len(old.get("content", ""))
                if overlap_size + old_len > overlap_chars:
                    break
                overlap.insert(0, old)
                overlap_size += old_len
            current = overlap
            size = overlap_size
        current.append(msg)
        size += len(encoded)
    if current:
        chunks.append(current)
    return chunks


def _normalized_candidate_content(value: str) -> str:
    """Return a conservative, deterministic key for exact-memory deduping."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _candidate_quality_key(candidate: AtomCandidate) -> tuple[float, ...]:
    """Sort candidates by the normative priority and newest L0 evidence."""
    latest_message_id = max(candidate.source_message_ids or [0])
    return (
        -float(101 if candidate.priority == -1 else candidate.priority),
        -float(latest_message_id),
    )


def _deduplicate_and_select_candidates(
    candidates: Sequence[AtomCandidate], *, limit: int
) -> list[AtomCandidate]:
    """Deduplicate overlapping chunks, then select a stable bounded result.

    Chunk overlap commonly causes the same memory to be emitted more than
    once, sometimes with different types. Keep distinct event and validity
    windows separate. Only validated candidates can win a duplicate group.
    The strongest occurrence represents each duplicate group.  Stable input
    order is the final tie-breaker, making retries reproducible.
    """
    if limit <= 0:
        return []

    # key -> (best candidate, first occurrence).  Dict insertion order also
    # remains deterministic, but the explicit index documents the tie-break.
    deduplicated: dict[
        tuple[str | None, ...], tuple[AtomCandidate, int]
    ] = {}
    for position, candidate in enumerate(candidates):
        try:
            validate_classification(candidate.type, candidate.priority, candidate.metadata)
        except ValueError:
            continue
        key = (_normalized_candidate_content(candidate.content), candidate.scene_name,
               candidate.event_start, candidate.event_end, candidate.valid_from, candidate.valid_until)
        existing = deduplicated.get(key)
        if existing is None:
            deduplicated[key] = (candidate, position)
            continue
        best, other = sorted((existing[0], candidate), key=_candidate_quality_key)
        # The winning classification must not erase evidence from a second
        # extraction of the very same statement within this session.
        entities = list(dict.fromkeys([*best.entities, *other.entities]))[:5]
        deduplicated[key] = (best.model_copy(update={
            "profile_group": best.profile_group or other.profile_group,
            "source_message_ids": sorted(set(best.source_message_ids) | set(other.source_message_ids)),
            "entities": entities,
            "keywords": distinct_keywords([*best.keywords, *other.keywords], entities),
            "batch_refs": best.batch_refs + other.batch_refs,
            "batch_links": best.batch_links + other.batch_links,
        }), existing[1])

    ranked = sorted(
        deduplicated.values(),
        key=lambda item: (*_candidate_quality_key(item[0]), item[1]),
    )
    return [candidate for candidate, _ in ranked[:limit]]


def _user_anchored_messages(
    messages: Sequence[dict[str, Any]],
    *,
    max_user_turns: int = 10,
) -> list[dict[str, Any]]:
    """Keep each user message with only its nearest assistant context."""
    selected = _anchored_turns(messages)[-max(1, int(max_user_turns)):]
    return [message for turn in selected for message in turn]


def _anchored_turns(messages):
    turns: list[list[dict[str, Any]]] = []
    pending_assistant: dict[str, Any] | None = None
    for message in messages:
        role = str(message.get("role") or "").lower()
        if role == "assistant":
            pending_assistant = message
            continue
        if role != "user":
            continue
        turn = []
        if pending_assistant is not None:
            turn.append(pending_assistant)
        turn.append(message)
        turns.append(turn)
        pending_assistant = None
    return turns


def _batch_user_anchored_messages(messages, *, max_user_turns=10, max_input_chars=24000,
                                  previous_scene=lambda: "无"):
    """Recompute the budget after each response changes the previous scene."""
    turns = deque(_anchored_turns(messages))
    while turns:
        batch = _next_request(turns, max_input_chars, previous_scene(), max_user_turns)
        yield batch, bool(turns)


def _next_request(turns, budget, previous, max_user_turns):
    """Consume whole turns, counting the exact rendered system and user text."""
    from kylinmemory.atom.prompts import (
        _render_message, format_extraction_prompt, get_extract_memories_system_prompt,
    )

    remaining = budget - len(get_extract_memories_system_prompt())
    remaining -= len(format_extraction_prompt([], [], previous))
    batch = []
    for _ in range(min(max(1, max_user_turns), len(turns))):
        turn = turns[0]
        length = sum(len(_render_message({**m, "content": ""})) + len(m["content"]) + 2 for m in turn)
        if not batch:
            length -= 2  # No separator before the first message.
        if length <= remaining:
            remaining -= length
            batch.extend(turns.popleft())
            continue
        if batch:
            break
        # Keep user evidence intact before spending space on optional context.
        user = turn[-1]
        room = remaining - len(_render_message({**user, "content": ""}))
        if room <= 0:
            raise ValueError("max_input_chars cannot fit the L1 prompt and message header")
        content = user["content"]
        if len(content) > room:
            turns[0] = [{**user, "content": content[room:]}]
            return [{**user, "content": content[:room]}]
        turns.popleft()
        context = turn[0]
        tail = room - len(content) - 2 - len(_render_message({**context, "content": ""}))
        if len(turn) == 2 and tail > 0:
            return [{**context, "content": context["content"][-tail:]}, user]
        return [user]
    return batch


def _digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


class _BatchProgress:
    """Replay only a contiguous prefix of validated responses for this job."""

    def __init__(self, root: Path, scope, job):
        self.directory = Path(root) / _digest(scope)
        self.signature = _digest((scope, job))
        self.replaying = True

    def read(self, index: int, batch, previous: str) -> list[AtomCandidate] | None:
        self.signature = _digest((self.signature, index, batch, previous))
        if not self.replaying:
            return None
        try:
            raw = (self.directory / f"{index}.json").read_text(encoding="utf-8")
            payload = json.loads(raw)
            if payload["signature"] == _digest((self.signature, payload["result"])):
                return ExtractionBatch.model_validate(payload["result"]).memories
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self.replaying = False
        self.clear(start=index)
        return None

    def save(self, index: int, accepted: list[AtomCandidate]) -> None:
        try:
            result = ExtractionBatch(memories=accepted).model_dump(mode="json")
            for memory in result["memories"]:
                for field in ("metadata", "keywords", "batch_refs", "batch_links"):
                    if not memory.get(field):
                        memory.pop(field, None)
            payload = {"signature": _digest((self.signature, result)), "result": result}
            atomic_write_text(self.directory / f"{index}.json", json.dumps(payload, ensure_ascii=False))
        except (OSError, TypeError, ValueError):
            logger.warning("Could not save L1 extraction progress; retry may repeat requests")

    def clear(self, start: int = 0) -> None:
        # A second failure must not discard the prefix recovered on this run.
        try:
            for path in self.directory.glob("*.json"):
                if path.stem.isdecimal() and int(path.stem) >= start:
                    path.unlink(missing_ok=True)
            if not start:
                self.directory.rmdir()
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove temporary L1 extraction progress")


class OpenAICompatibleAtomExtractor:
    """MemoryCore-compatible scene segmentation + L1 extractor."""

    # Bump when the model-facing JSON contract changes. This version is part
    # of durable-job idempotency, so settled sessions can be reprocessed.
    version = "l1-v17-scene-relations"

    def __init__(
        self,
        *,
        model: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_mode: str | None = None,
        timeout: float | None = None,
        extra_body: dict[str, Any] | None = None,
        main_runtime: dict[str, Any] | Callable[[], dict[str, Any]] | None = None,
        max_input_chars: int = 24000,
        max_memories: int = 10,
        max_attempts: int = 2,
        retry_base_delay_seconds: float = 0.5,
        max_tracked_sessions: int = 256,
        previous_scene_name: str = "",
        checkpoint_dir: Path | None = None,
        timezone_name: str | None = None,
    ):
        self.calendar_zone = calendar_zone(timezone_name)
        self.checkpoint_dir = checkpoint_dir
        self.model = model
        self.provider = provider
        self.base_url = base_url
        self.api_key = api_key
        self.api_mode = api_mode
        self.timeout = timeout
        self.extra_body = dict(extra_body or {})
        self.main_runtime = main_runtime
        self.max_input_chars = max_input_chars
        self.max_memories = max_memories
        self.max_attempts = max(1, int(max_attempts))
        self.previous_scene_name = str(previous_scene_name or "")
        self.retry_base_delay_seconds = max(0.0, float(retry_base_delay_seconds))
        self._scene_lock = threading.Lock()
        self._max_tracked_sessions = max(1, int(max_tracked_sessions))
        self._previous_scenes: OrderedDict[str, str] = OrderedDict()

    def _previous_scene(self, session_id: str) -> str:
        with self._scene_lock:
            if not session_id:
                return self.previous_scene_name or "无"
            if session_id not in self._previous_scenes:
                return "无"
            self._previous_scenes.move_to_end(session_id)
            return self._previous_scenes[session_id]

    def _remember_scene(self, session_id: str, name: str) -> None:
        with self._scene_lock:
            if not session_id:
                self.previous_scene_name = name
                return
            self._previous_scenes[session_id] = name
            self._previous_scenes.move_to_end(session_id)
            if len(self._previous_scenes) > self._max_tracked_sessions:
                self._previous_scenes.popitem(last=False)

    def _current_main_runtime(self) -> dict[str, Any] | None:
        """Return the live main runtime used for automatic auxiliary routing.

        The semantic provider may outlive the first request that created it,
        and the primary agent can rotate credentials after a 401/402.  A
        startup-time ``main_runtime`` dictionary would therefore keep sending
        queued L1 jobs with the exhausted key.  Runtime construction passes a
        zero-argument callback; retain support for a dictionary for standalone
        callers and older integrations.
        """
        runtime = self.main_runtime
        if callable(runtime):
            try:
                value = runtime()
            except Exception:
                logger.debug(
                    "Could not read live main runtime for semantic extraction",
                    exc_info=True,
                )
                return None
            return value if isinstance(value, dict) else None
        return runtime if isinstance(runtime, dict) else None

    def _progress(self, messages, prepared, user_key, scope_key, session_id):
        if self.checkpoint_dir is None or not session_id:
            return None
        # Store only validated candidates and digests, never the full prompt
        # or connection settings. Credential rotation alone can reuse results.
        runtime = self._current_main_runtime() or {}
        route = tuple(runtime.get(k) for k in ("provider", "model", "base_url", "api_mode"))
        first = next(m for m in messages if isinstance(m, dict))
        identity = tuple(first.get(k) for k in ("team_id", "user_id", "agent_id", "task_id"))
        job = (self.version, self.max_input_chars, self.max_memories, self.model,
               self.provider, self.base_url, self.api_mode, self.extra_body, route, prepared)
        try:
            return _BatchProgress(self.checkpoint_dir, (scope_key, user_key, session_id, identity), job)
        except (TypeError, ValueError):
            logger.warning("Skipping L1 checkpoints for an unserializable job")
            return None

    def extract(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        user_key: str = "",
        scope_key: str = "personal",
        session_id: str = "",
        previous_scene_name: str = "",
    ) -> ExtractionBatch:
        prepared = preprocess_messages(messages, max_chars=self.max_input_chars)
        # Use the same local instant in the prompt, batch budget, checkpoint
        # digest and deterministic fallback. Never rewrite the original L0 time.
        if self.calendar_zone is not timezone.utc:
            for message in prepared:
                stamp = message_utc(message["time"])
                if stamp:
                    message["calendar_time"] = stamp.astimezone(self.calendar_zone).isoformat(timespec="milliseconds")
        if not any(m["role"] == "user" for m in prepared):
            logger.info("L1 semantic extraction skipped: no_user_messages")
            return ExtractionBatch()
        previous = previous_scene_name or self._previous_scene(session_id)
        adjacent = adjacent_sources(messages) if len(prepared) >= 3 else set()
        candidates = []
        batches = 0
        progress = None
        for batch, more in _batch_user_anchored_messages(
            prepared, max_input_chars=self.max_input_chars, previous_scene=lambda: previous
        ):
            if more and batches == 0:
                progress = self._progress(messages, prepared, user_key, scope_key, session_id)
            found = progress.read(batches, batch, previous) if progress and more else None
            cached = found is not None
            if not cached:
                found = request_with_retry(
                    "L1",
                    lambda: self._request(batch, background_messages=[], previous_scene_name=previous,
                                          session_id=session_id, request_index=batches),
                    self.max_attempts, self.retry_base_delay_seconds,
                )
            valid = {m["message_id"] for m in batch}
            users = {m["message_id"] for m in batch if m["role"] == "user"}
            accepted = [item for item in found
                        if item.source_message_ids and set(item.source_message_ids) <= valid
                        and users.intersection(item.source_message_ids)]
            if progress and more and not cached:
                progress.save(batches, accepted)
            if accepted:
                from kylinmemory.atom.source_terms import link_answer_sources, preserve_source_terms

                # The reply grounds the fact and its event date. Do not
                # import additional keyword candidates from the follow-up.
                preserve_source_terms(accepted, batch)
                link_answer_sources(accepted, batch, adjacent)
                _ground_links(accepted, batch)
                fill_event_dates(accepted, batch)
                previous = accepted[-1].scene_name
                candidates.extend(accepted)
            batches += 1

        if candidates:
            self._remember_scene(session_id, previous)
        per_batch = min(max(0, int(self.max_memories)), _EXTRACTION_BATCH_LIMIT)
        selected = _deduplicate_and_select_candidates(candidates, limit=batches * per_batch)
        logger.info(
            "L1 semantic extraction total candidates: raw=%d selected=%d",
            len(candidates),
            len(selected),
        )
        result = ExtractionBatch(memories=selected)
        result._request_count = batches
        if progress:
            progress.clear()
        return result

    def _request(
        self,
        new_messages: Sequence[dict[str, Any]],
        *,
        request_index: int = 0,
        background_messages: Sequence[dict[str, Any]] = (),
        previous_scene_name: str = "无",
        session_id: str = "",
    ) -> list[AtomCandidate]:
        from kylinmemory.atom.prompts import (
            format_extraction_prompt,
            get_extract_memories_system_prompt,
        )
        from kylinmemory.common.diagnostics import (
            log_memory_llm_input,
            log_memory_llm_output,
        )
        from kylinmemory.llm.client import call_llm, extract_tool_call_arguments

        instructions = get_extract_memories_system_prompt()
        user_prompt = format_extraction_prompt(
            new_messages, background_messages, previous_scene_name
        )
        extraction_tool = _l1_extraction_tool()
        tool_choice = {
            "type": "function",
            "function": {"name": L1_EXTRACTION_TOOL_NAME},
        }
        request_messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": user_prompt},
        ]
        log_memory_llm_input(
            "L1",
            task="atom_memory",
            model=self.model,
            api_mode=self.api_mode,
            session_id=session_id,
            messages=request_messages,
            tools=[extraction_tool],
            tool_choice=tool_choice,
        )
        response = call_llm(
            task="atom_memory",
            provider=self.provider,
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            api_mode=self.api_mode,
            main_runtime=self._current_main_runtime(),
            messages=request_messages,
            temperature=0,
            max_tokens=3000,
            timeout=self.timeout,
            extra_body=self.extra_body,
            tools=[extraction_tool],
            tool_choice=tool_choice,
        )
        log_memory_llm_output(
            "L1",
            task="atom_memory",
            model=self.model,
            api_mode=self.api_mode,
            session_id=session_id,
            response=response,
        )
        tool_args = extract_tool_call_arguments(response, L1_EXTRACTION_TOOL_NAME)
        if tool_args is None:
            raise SemanticExtractionResponseError("tool_call_missing_or_invalid")
        scenes = tool_args.get("scenes")
        try:
            return _parse_scene_extraction(scenes, request_index=request_index)
        except SemanticExtractionResponseError:
            raise
        except Exception as exc:
            raise SemanticExtractionResponseError(
                _validation_diagnostic(exc)
            ) from exc
