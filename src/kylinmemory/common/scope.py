"""Canonical team and agent memory scopes."""
from __future__ import annotations

import hashlib
from urllib.parse import quote


def normalize_scope(team_id: str | None = None, agent_id: str | None = None, user_id: str | None = None) -> str:
    team = str(team_id or user_id or "default")
    agent = str(agent_id or "default")
    return f"team:{team}|agent:{agent}"


def safe_scope(scope: str) -> str:
    encoded = quote(str(scope), safe="-_.!~*'()")
    if len(encoded) <= 180:
        return encoded
    return encoded[:140] + "-" + hashlib.sha256(str(scope).encode("utf-8")).hexdigest()[:24]
