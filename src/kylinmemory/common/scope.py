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


SCOPE_SQL = """
CREATE TABLE IF NOT EXISTS l1_scopes (
    scope_id INTEGER PRIMARY KEY,
    team_id TEXT NOT NULL, user_id TEXT NOT NULL, agent_id TEXT NOT NULL, task_id TEXT NOT NULL,
    UNIQUE(team_id,user_id,agent_id,task_id)
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id INTEGER NOT NULL REFERENCES l1_scopes(scope_id),
    session_id TEXT NOT NULL, source TEXT NOT NULL, started_at REAL NOT NULL,
    parent_session_id TEXT, title TEXT, model TEXT, model_config TEXT, system_prompt TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0, cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    UNIQUE(scope_id,session_id), UNIQUE(scope_id,title)
);
"""


def ensure_scope(conn, values):
    """Called under BEGIN IMMEDIATE."""
    row = conn.execute(
        "SELECT scope_id FROM l1_scopes WHERE team_id=? AND user_id=? AND agent_id=? AND task_id=?",
        values,
    ).fetchone()
    if row:
        return row[0]
    return conn.execute(
        "INSERT INTO l1_scopes(team_id,user_id,agent_id,task_id) VALUES (?,?,?,?)", values
    ).lastrowid
