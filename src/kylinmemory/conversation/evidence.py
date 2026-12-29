"""SQLite L0 evidence, capture checkpoints and scoped queries for L1."""

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from kylinmemory.common.config import get_hermes_home

from kylinmemory.retrieval.channels import L0Hit
from kylinmemory.retrieval.tokenizer import build_fts_match, index_text, needs_reindex, query_terms
from .storage import SessionDB

DEFAULT_MEMORY_DB_PATH = get_hermes_home() / "l0_memory.db"

L0_MEMORY_SQL = """
CREATE TABLE IF NOT EXISTS l0_conversations (
    record_id TEXT PRIMARY KEY,
    message_id INTEGER NOT NULL,
    session_key TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT 'default',
    team_id TEXT NOT NULL DEFAULT 'default',
    task_id TEXT NOT NULL DEFAULT '',
    user_id TEXT NOT NULL DEFAULT 'default',
    agent_id TEXT NOT NULL DEFAULT 'default',
    role TEXT NOT NULL DEFAULT '',
    message_text TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    recorded_at_ms INTEGER NOT NULL,
    timestamp INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS l0_capture_checkpoints (
    session_key TEXT PRIMARY KEY,
    last_captured_timestamp INTEGER NOT NULL DEFAULT 0,
    last_captured_message_id INTEGER NOT NULL DEFAULT 0,
    capture_floor INTEGER,
    last_recorded_at_ms INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_l0_session_recorded
    ON l0_conversations(session_key, recorded_at_ms, timestamp, message_id);
CREATE INDEX IF NOT EXISTS idx_l0_session_id
    ON l0_conversations(session_id);
CREATE INDEX IF NOT EXISTS idx_l0_task
    ON l0_conversations(task_id);
CREATE INDEX IF NOT EXISTS idx_l0_team_agent
    ON l0_conversations(team_id, agent_id);
CREATE INDEX IF NOT EXISTS idx_l0_user_agent_session
    ON l0_conversations(user_id, agent_id, session_id);
"""


class MemoryDB(SessionDB):
    """Plain-SQLite L0 message store used as L1 extraction evidence.

    This class reuses :class:`SessionDB`'s connection, locking, and transaction
    helpers, but initializes only the current L0 message/cursor schema.
    """

    _RECORD_SESSION_INIT_ERROR = False

    def _init_schema(self):
        self._conn.executescript(L0_MEMORY_SQL)

        def migrate(conn):
            columns = {row[1] for row in conn.execute("PRAGMA table_info(l0_capture_checkpoints)")}
            if "last_captured_message_id" not in columns:
                conn.execute("ALTER TABLE l0_capture_checkpoints ADD COLUMN last_captured_message_id INTEGER NOT NULL DEFAULT 0")
                conn.execute("""UPDATE l0_capture_checkpoints AS c SET last_captured_message_id =
                    COALESCE((SELECT MAX(message_id) FROM l0_conversations WHERE session_key=c.session_key), 0)""")
            if "capture_floor" not in columns:
                conn.execute("ALTER TABLE l0_capture_checkpoints ADD COLUMN capture_floor INTEGER")

            if needs_reindex(conn, 'l0'):
                conn.execute("DROP TABLE IF EXISTS l0_fts")
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='l0_fts'").fetchone():
                conn.execute("CREATE VIRTUAL TABLE l0_fts USING fts5(body, content='')")
                rows = conn.execute("SELECT rowid, message_text FROM l0_conversations")
                conn.executemany("INSERT INTO l0_fts(rowid,body) VALUES (?,?)",
                                 ((i, index_text(text)) for i, text in rows))

        self._execute_write(migrate)

    def __init__(self, db_path: Path = None):
        super().__init__(db_path=db_path or DEFAULT_MEMORY_DB_PATH)

    def count_l0_conversations(self, *, team_id: str, agent_id: str, user_id: str, task_id: str | None = None) -> int:
        """Count captured messages across all sessions in this scope."""
        with self._lock:
            if self._conn is None:
                return 0
            return self._conn.execute(
                "SELECT COUNT(*) FROM l0_conversations WHERE team_id=? AND agent_id=? AND user_id=?"
                + (" AND task_id=?" if task_id is not None else ""),
                (team_id, agent_id, user_id) if task_id is None else (team_id, agent_id, user_id, task_id),
            ).fetchone()[0]

    def capture_l0_records(
        self,
        session_key: str,
        records: List[Dict[str, Any]],
        *,
        initial_cursor: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Atomically persist incremental L0 messages and advance its cursor."""

        key = str(session_key or "default")

        def _do(conn):
            checkpoint = conn.execute(
                "SELECT last_captured_timestamp, last_recorded_at_ms, last_captured_message_id, capture_floor "
                "FROM l0_capture_checkpoints WHERE session_key = ?",
                (key,),
            ).fetchone()
            cursor = (
                int(checkpoint["last_captured_timestamp"] or 0)
                if checkpoint is not None
                else int(initial_cursor or 0)
            )
            # A restart changes plugin_start_ms. Keep the original cutoff for
            # late arrivals, and use record_id to distinguish them from replay.
            floor = checkpoint["capture_floor"] if checkpoint else cursor
            last_id = checkpoint["last_captured_message_id"] if checkpoint else 0
            eligible = []
            for record in records:
                ts = int(record.get("timestamp") or 0)
                if floor is None:
                    # Legacy checkpoints never stored their startup cutoff.
                    if ts < cursor and int(record["id"]) <= last_id:
                        continue
                elif ts <= floor:
                    continue
                eligible.append(record)
            if not eligible:
                return [], cursor

            previous_recorded_at_ms = (
                int(checkpoint["last_recorded_at_ms"] or 0)
                if checkpoint is not None
                else 0
            )
            recorded_at_ms = max(
                int(time.time() * 1000), previous_recorded_at_ms + 1
            )
            recorded_at = datetime.fromtimestamp(
                recorded_at_ms / 1000, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z")

            stored: List[Dict[str, Any]] = []
            for record in eligible:
                inserted = conn.execute(
                    """INSERT INTO l0_conversations (
                           record_id, message_id, session_key, session_id,
                           team_id, task_id, user_id, agent_id, role,
                           message_text, recorded_at, recorded_at_ms, timestamp
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(record_id) DO NOTHING""",
                    (
                        str(record["record_id"]),
                        int(record["id"]),
                        key,
                        str(record.get("session_id") or "default"),
                        str(record.get("team_id") or "default"),
                        str(record.get("task_id") or ""),
                        str(record.get("user_id") or "default"),
                        str(record.get("agent_id") or "default"),
                        str(record.get("role") or ""),
                        str(record.get("content") or ""),
                        recorded_at,
                        recorded_at_ms,
                        int(record.get("timestamp") or 0),
                    ),
                )
                if not inserted.rowcount:
                    continue
                conn.execute("INSERT INTO l0_fts(rowid,body) VALUES (?,?)",
                             (inserted.lastrowid, index_text(str(record.get("content") or ""))))
                stored.append(
                    {
                        **record,
                        "recorded_at": recorded_at,
                        "recorded_at_ms": recorded_at_ms,
                    }
                )

            if not stored:
                return [], cursor
            newest = max(cursor, max(int(row["timestamp"]) for row in stored))
            last_id = max(last_id, max(int(row["id"]) for row in stored))
            conn.execute(
                """INSERT INTO l0_capture_checkpoints (
                       session_key, last_captured_timestamp, last_recorded_at_ms, last_captured_message_id, capture_floor
                   ) VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_key) DO UPDATE SET
                       last_captured_timestamp = excluded.last_captured_timestamp,
                       last_captured_message_id = excluded.last_captured_message_id,
                       last_recorded_at_ms = excluded.last_recorded_at_ms""",
                (key, newest, recorded_at_ms, last_id, floor),
            )
            return stored, newest

        return self._execute_write(_do)

    def read_user_evidence(self, atom, *, limit: int = 50) -> list[dict]:
        ids = sorted(set(atom.source_message_ids))[:limit]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT message_id AS id, role, message_text AS content, timestamp,
                           session_id, team_id, task_id, user_id, agent_id
                    FROM l0_conversations WHERE session_key=? AND session_id=?
                    AND team_id=? AND task_id=? AND user_id=? AND agent_id=?
                    AND role='user' AND message_id IN ({placeholders})
                    ORDER BY timestamp,message_id""",
                (atom.sessionKey, atom.sessionId, atom.teamId, atom.taskId, atom.userId, atom.agentId, *ids),
            ).fetchall()
        return [dict(row) for row in rows]

    def read_skill_confirmations(self, atom, refs: list[dict]) -> list[dict]:
        """Resolve explicit confirmation references only inside the Atom's scope."""
        pairs = set()
        for ref in refs:
            if (not isinstance(ref, dict) or not isinstance(ref.get('session_id'), str)
                    or not ref['session_id'] or type(ref.get('message_id')) is not int
                    or not 0 < ref['message_id'] < 2**63):
                raise ValueError('Each confirmation needs a session_id and a positive message_id')
            pairs.add((ref['session_id'], ref['message_id']))
        values = sorted(pairs)
        placeholders = ','.join('(?,?)' for _ in values)
        with self._lock:
            rows = self._conn.execute(
                f"""WITH refs(sid, mid) AS (VALUES {placeholders})
                    SELECT l.message_id AS id, l.session_id, l.message_text AS content
                    FROM refs JOIN l0_conversations l ON l.session_id=refs.sid AND l.message_id=refs.mid
                    WHERE l.team_id=? AND l.user_id=? AND l.agent_id=? AND l.task_id=? AND l.role='user'
                    ORDER BY l.timestamp,l.session_id,l.message_id""",
                (*[value for pair in values for value in pair], atom.teamId, atom.userId, atom.agentId, atom.taskId),
            ).fetchall()
        return [dict(row) for row in rows]

    def query_l0_for_l1(
        self,
        session_key: str,
        *,
        after_recorded_at_ms: int = 0,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Return the oldest L0 user turns strictly after the L1 cursor.

        ``limit`` counts user messages rather than raw SQLite rows.  Assistant
        messages remain available as conversational context, while tool rows
        (including rows left by an older database) never enter L1 extraction.
        Rows following the final selected user are included until the next
        user message so callers receive a complete conversational boundary.
        """

        with self._lock:
            rows = self._conn.execute(
                """WITH eligible AS (
                       SELECT record_id, message_id, session_key, session_id,
                              team_id, task_id, user_id, agent_id, role,
                              message_text, recorded_at, recorded_at_ms,
                              timestamp
                       FROM l0_conversations
                       WHERE session_key = ?
                         AND recorded_at_ms > ?
                         AND role IN ('user', 'assistant')
                   ), cutoff AS (
                       SELECT recorded_at_ms
                       FROM eligible
                       WHERE role = 'user'
                       ORDER BY recorded_at_ms ASC,
                                timestamp ASC,
                                message_id ASC
                       LIMIT 1 OFFSET ?
                   )
                   SELECT record_id, message_id, session_key, session_id,
                          team_id, task_id, user_id, agent_id, role,
                          message_text, recorded_at, recorded_at_ms, timestamp
                   FROM eligible
                   WHERE NOT EXISTS (SELECT 1 FROM cutoff)
                      OR recorded_at_ms <= (SELECT recorded_at_ms FROM cutoff)
                   ORDER BY recorded_at_ms ASC, timestamp ASC, message_id ASC""",
                (
                    str(session_key),
                    int(after_recorded_at_ms or 0),
                    max(0, int(limit) - 1),
                ),
            ).fetchall()
        return [
            {
                "record_id": str(row["record_id"]),
                "id": int(row["message_id"]),
                "role": str(row["role"]),
                "content": str(row["message_text"]),
                "timestamp": int(row["timestamp"] or 0),
                "recorded_at": str(row["recorded_at"]),
                "recorded_at_ms": int(row["recorded_at_ms"]),
                "session_key": str(row["session_key"]),
                "session_id": str(row["session_id"]),
                "team_id": str(row["team_id"]),
                "task_id": str(row["task_id"]),
                "user_id": str(row["user_id"]),
                "agent_id": str(row["agent_id"]),
            }
            for row in rows
        ]

    def query_l0_grouped_by_session_id(
        self,
        session_key: str,
        *,
        after_recorded_at_ms: int = 0,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Return L0 rows grouped by the full isolation tuple and session."""

        groups: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}
        for row in self.query_l0_for_l1(
            session_key,
            after_recorded_at_ms=after_recorded_at_ms,
            limit=limit,
        ):
            group_key = (
                row["team_id"],
                row["user_id"],
                row["agent_id"],
                row["session_id"],
                row["task_id"],
            )
            group = groups.setdefault(
                group_key,
                {
                    "session_id": row["session_id"],
                    "team_id": row["team_id"],
                    "user_id": row["user_id"],
                    "agent_id": row["agent_id"],
                    "task_id": row["task_id"],
                    "messages": [],
                },
            )
            group["messages"].append(row)
        return sorted(
            groups.values(),
            key=lambda group: min(
                message["recorded_at_ms"] for message in group["messages"]
            ),
        )

    def cache_version(self):
        with self._lock:
            if self._conn is not None:
                return self._conn.total_changes, self._conn.execute("PRAGMA data_version").fetchone()[0]

    def search_l0_scoped(self, query, *, team_id="", user_id="", agent_id="", task_id="",
                         session_id=None, limit=3, as_of=None):
        terms = query_terms(query)
        if not terms or not all((team_id, user_id, agent_id)) or limit <= 0:
            return []
        sql = """SELECT c.*,rank FROM l0_fts JOIN l0_conversations c ON c.rowid=l0_fts.rowid
                 WHERE l0_fts MATCH ? AND team_id=? AND user_id=? AND agent_id=? AND task_id=?"""
        args = [team_id, user_id, agent_id, task_id]
        if session_id is not None:
            sql += " AND session_id=?"
            args.append(session_id)
        if as_of:
            sql += " AND timestamp<=?"
            args.append(int(datetime.fromisoformat(as_of.replace('Z','+00:00')).timestamp()*1000))
        sql += " ORDER BY rank, timestamp DESC, c.rowid LIMIT ?"
        args.append(min(50, limit))
        with self._lock:
            if self._conn is None:
                return []
            # A partial match is a fallback, never padding for an exact hit.
            if 2 <= len(terms) <= 6:
                match = build_fts_match(terms, require_all=True)
                rows = self._conn.execute(sql, (match, *args)).fetchall()
            else:
                rows = []
            if not rows:
                rows = self._conn.execute(sql, (build_fts_match(terms), *args)).fetchall()
        return [L0Hit(r["record_id"], r["message_id"], r["session_id"], r["role"],
                      r["message_text"], r["timestamp"], -r["rank"]) for r in rows]
