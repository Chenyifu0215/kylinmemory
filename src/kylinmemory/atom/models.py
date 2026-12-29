"""L1 atom types, metadata and validity."""
from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from kylinmemory.atom.preprocessing import sanitize_l0_text
from kylinmemory.common.timestamps import normalize_validity_time, utc_iso

ATOM_TYPES = frozenset({"persona", "episodic", "instruction", "work_fact", "work_task", "work_method", "work_artifact"})
CHAT_TYPES = frozenset({"persona", "episodic", "instruction"})
CODE_TYPES = frozenset({"work_fact", "work_task", "work_method", "work_artifact"})
TYPE_ALIASES = {"episode": "episodic", "instruct": "instruction", "preference": "persona"}
PRIORITY_MIN = {"persona": 50, "episodic": 60, "instruction": 70, "work_fact": 70, "work_task": 70, "work_method": 70, "work_artifact": 70}
ALLOWED_METADATA = {
    "persona": set(), "episodic": {"activity_start_time", "activity_end_time"},
    "instruction": set(), "work_fact": {"work_object", "status", "activity_start_time", "activity_end_time"},
    "work_task": {"owner", "deadline", "status"}, "work_method": {"scope", "method_type"},
    "work_artifact": {"artifact_type", "artifact_ref"},
}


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
    timestamps: list[str] = field(default_factory=list)
    createdAt: str = ""
    updatedAt: str = ""
    version: int = 0
    sessionKey: str = ""
    sessionId: str = ""
    taskId: str = ""
    teamId: str = ""
    userId: str = ""
    agentId: str = ""
    valid_from: str | None = None
    valid_until: str | None = None
    ingested_at: str | None = None
    superseded_by: str | None = None
    is_ephemeral: bool = False
    keywords: list[str] = field(default_factory=list)

    def active_at(self, at: str) -> bool:
        point = datetime.fromisoformat(at.replace("Z", "+00:00"))
        start = datetime.fromisoformat((self.valid_from or self.createdAt or at).replace("Z", "+00:00"))
        end = datetime.fromisoformat(self.valid_until.replace("Z", "+00:00")) if self.valid_until else None
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        return start <= point and (end is None or point < end)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], *, mode: str = "chat", new_id: bool = True) -> "Atom":
        mode = str(mode or "chat").strip().lower()
        if mode not in {"chat", "code"}:
            raise ValueError("mode must be chat or code")
        raw_type = str(value.get("type", "")).strip().lower()
        atom_type = TYPE_ALIASES.get(raw_type, raw_type)
        allowed = CHAT_TYPES if mode == "chat" else CODE_TYPES
        if atom_type not in allowed:
            raise ValueError(f"unsupported atom type: {raw_type}")
        content = sanitize_l0_text(value.get("content"))
        if not content:
            raise ValueError("atom content is empty")
        try:
            priority = int(value.get("priority", 50))
        except (TypeError, ValueError) as exc:
            raise ValueError("priority must be an integer") from exc
        if not (priority == -1 and atom_type == "instruction" or 0 <= priority <= 100):
            raise ValueError("priority outside 0..100")
        if priority != -1 and priority < PRIORITY_MIN[atom_type]:
            raise ValueError("priority below type threshold")
        metadata = value.get("metadata") or {}
        if not isinstance(metadata, dict) or set(metadata) - (ALLOWED_METADATA[atom_type] | {"merged_session_ids"}):
            raise ValueError("unknown atom metadata")
        # A newly stored Atom always has at least one related timestamp.  An
        # empty LLM timestamp array means "not specified", so anchor it at
        # persistence time rather than creating an untraceable empty record.
        timestamps = value.get("timestamps")
        if timestamps in (None, []):
            timestamps = [utc_iso()]
        if not isinstance(timestamps, list) or any(not isinstance(x, str) for x in timestamps):
            raise ValueError("timestamps must be a string array")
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
            metadata=metadata, timestamps=sorted(set(timestamps)),
            entities=list(dict.fromkeys(sanitize_l0_text(entity).casefold()[:100]
                          for entity in (value.get("entities") or [])[:5]
                          if isinstance(entity, str) and sanitize_l0_text(entity)))
            if isinstance(value.get("entities"), list) else [],
            keywords=list(dict.fromkeys(
                sanitize_l0_text(tag)[:80] for name in ("keywords", "tags", "aliases")
                if isinstance(value.get(name), list) for tag in value[name][:24]
                if isinstance(tag, str) and sanitize_l0_text(tag)))[:24],
            createdAt=str(value.get("createdAt") or now), updatedAt=now,
            version=int(value.get("version", 0)),
            sessionKey=str(value.get("sessionKey") or ""), sessionId=str(value.get("sessionId") or ""),
            taskId=str(value.get("taskId") or ""), teamId=str(value.get("teamId") or ""),
            userId=str(value.get("userId") or ""), agentId=str(value.get("agentId") or ""),
            valid_from=start, valid_until=end, is_ephemeral=ephemeral,
            ingested_at=value.get("ingested_at"), superseded_by=value.get("superseded_by"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "content": self.content, "type": self.type, "priority": self.priority, "scene_name": self.scene_name,
                "source_message_ids": list(self.source_message_ids), "entities": list(self.entities), "keywords": list(self.keywords), "metadata": dict(self.metadata), "timestamps": list(self.timestamps),
                "createdAt": self.createdAt, "updatedAt": self.updatedAt, "version": self.version, "sessionKey": self.sessionKey,
                "sessionId": self.sessionId, "taskId": self.taskId, "teamId": self.teamId, "userId": self.userId, "agentId": self.agentId,
                "valid_from": self.valid_from, "valid_until": self.valid_until, "ingested_at": self.ingested_at,
                "superseded_by": self.superseded_by, "is_ephemeral": self.is_ephemeral}
