"""L1 atom types, metadata and validity."""
from __future__ import annotations

import secrets
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from kylinmemory.atom.preprocessing import sanitize_l0_text
from kylinmemory.common.timestamps import normalize_event_span, normalize_validity_time, utc_iso

PRIORITY_MIN = {"persona": 50, "fact": 60, "instruction": 70, "task": 70, "method": 70, "artifact": 70}
ATOM_TYPES = frozenset(PRIORITY_MIN)
ALLOWED_METADATA = {
    "persona": set(), "instruction": set(),
    "fact": set(),
    "task": {"deadline", "status"},
    "method": set(),
    "artifact": {"artifact_ref"},
}


def keyword_key(text: str) -> str:
    """Compare whole phrases without changing the spelling stored for display."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def distinct_keywords(terms: Iterable[str], entities: Iterable[str], *, limit: int = 24) -> list[str]:
    seen = {keyword_key(entity) for entity in entities}
    result = []
    for term in terms:
        key = keyword_key(term)
        if key and key not in seen:
            seen.add(key)
            result.append(term.strip())
            if len(result) >= limit:
                break
    return result


def validate_classification(atom_type: str, priority: int, metadata: dict[str, Any]) -> None:
    """Apply the same six type rules before candidate ranking and persistence."""
    if atom_type not in ATOM_TYPES:
        raise ValueError(f"unsupported atom type: {atom_type}")
    if not (priority == -1 and atom_type == "instruction" or 0 <= priority <= 100):
        raise ValueError("priority outside 0..100")
    if priority != -1 and priority < PRIORITY_MIN[atom_type]:
        raise ValueError("priority below type threshold")
    if not isinstance(metadata, dict) or set(metadata) - ALLOWED_METADATA[atom_type]:
        raise ValueError("unknown atom metadata")


def _now_ms() -> int:
    return int(time.time() * 1000)


def new_atom_id() -> str:
    return f"m_{_now_ms()}_{secrets.token_hex(4)}"


@dataclass(slots=True)
class Atom:
    id: str
    content: str
    type: str
    priority: int
    scene_name: str = ""
    source_message_ids: list[int] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    event_start: str | None = None
    event_end: str | None = None
    createdAt: str = ""
    updatedAt: str = ""
    taskId: str = ""
    teamId: str = ""
    userId: str = ""
    agentId: str = ""
    valid_from: str | None = None
    valid_until: str | None = None
    superseded_by: str | None = None
    is_ephemeral: bool = False
    keywords: list[str] = field(default_factory=list)
    # Storage-only provenance. Never accepted from a tool or emitted in as_dict.
    _source_links: tuple[tuple[int, str], ...] = field(default=(), compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.keywords:
            self.keywords = distinct_keywords(self.keywords, self.entities)

    def active_at(self, at: str) -> bool:
        point = datetime.fromisoformat(at.replace("Z", "+00:00"))
        start = datetime.fromisoformat((self.valid_from or self.createdAt or at).replace("Z", "+00:00"))
        end = datetime.fromisoformat(self.valid_until.replace("Z", "+00:00")) if self.valid_until else None
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        return start <= point and (end is None or point < end)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], *, new_id: bool = True) -> "Atom":
        atom_type = str(value.get("type", "")).strip().lower()
        content = sanitize_l0_text(value.get("content"))
        if not content:
            raise ValueError("atom content is empty")
        try:
            priority = int(value.get("priority", 50))
        except (TypeError, ValueError) as exc:
            raise ValueError("priority must be an integer") from exc
        metadata = value.get("metadata") or {}
        validate_classification(atom_type, priority, metadata)
        event_start, event_end = normalize_event_span(value.get("event_start"), value.get("event_end"))
        now = utc_iso()
        start = normalize_validity_time(value.get("valid_from"))
        end = normalize_validity_time(value.get("valid_until"))
        ephemeral = value.get("is_ephemeral", False)
        if not isinstance(ephemeral, bool) or (ephemeral and not end):
            raise ValueError("ephemeral atoms require an expiration")
        if start and end and datetime.fromisoformat(start) >= datetime.fromisoformat(end):
            raise ValueError("invalid validity interval")
        return cls(
            id=str(value.get("id") or new_atom_id()) if new_id else str(value["id"]),
            content=content, type=atom_type, priority=priority,
            scene_name=sanitize_l0_text(value.get("scene_name")),
            source_message_ids=[int(x) for x in (value.get("source_message_ids") or [])],
            metadata=metadata, event_start=event_start, event_end=event_end,
            entities=list(dict.fromkeys(sanitize_l0_text(entity).casefold()[:100]
                          for entity in (value.get("entities") or [])[:5]
                          if isinstance(entity, str) and sanitize_l0_text(entity)))
            if isinstance(value.get("entities"), list) else [],
            keywords=[sanitize_l0_text(tag)[:80] for name in ("keywords", "tags", "aliases")
                      if isinstance(value.get(name), list) for tag in value[name][:24]
                      if isinstance(tag, str)],
            createdAt=str(value.get("createdAt") or now), updatedAt=now,
            taskId=str(value.get("taskId") or ""), teamId=str(value.get("teamId") or ""),
            userId=str(value.get("userId") or ""), agentId=str(value.get("agentId") or ""),
            valid_from=start, valid_until=end, is_ephemeral=ephemeral,
            superseded_by=value.get("superseded_by"),
        )

    def event_fields(self) -> dict[str, str]:
        return {k: v for k, v in (("event_start", self.event_start), ("event_end", self.event_end)) if v}

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "content": self.content, "type": self.type, "priority": self.priority, "scene_name": self.scene_name,
                "source_message_ids": list(self.source_message_ids), "entities": list(self.entities),
                **({"keywords": list(self.keywords)} if self.keywords else {}),
                **({"metadata": dict(self.metadata)} if self.metadata else {}),
                **self.event_fields(),
                "createdAt": self.createdAt, "updatedAt": self.updatedAt,
                "taskId": self.taskId, "teamId": self.teamId, "userId": self.userId, "agentId": self.agentId,
                "valid_from": self.valid_from, "valid_until": self.valid_until,
                "superseded_by": self.superseded_by, "is_ephemeral": self.is_ephemeral}
