"""SQLite L0 evidence, capture checkpoints and scoped queries for L1."""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from kylinmemory.common.config import get_hermes_home

from kylinmemory.retrieval.channels import L0Hit
from kylinmemory.retrieval.tokenizer import build_fts_match, index_text, needs_reindex, query_terms
from .storage import SessionDB

DEFAULT_MEMORY_DB_PATH = get_hermes_home() / "memory.db"
_MAX_INDEPENDENT_MATCHES = 256


class MemoryDB(SessionDB):
    """Session history with a scoped, sanitized projection for memory."""

    def _init_schema(self):
        super()._init_schema()

        def initialize(conn):
            if needs_reindex(conn, "l0"):
                conn.execute("DROP TABLE IF EXISTS l0_fts")
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='l0_fts'").fetchone():
                conn.execute("CREATE VIRTUAL TABLE l0_fts USING fts5(body, content='')")
                rows = conn.execute("SELECT message_id, message_text FROM l0_conversations")
                conn.executemany("INSERT INTO l0_fts(rowid,body) VALUES (?,?)",
                                 ((i, index_text(text)) for i, text in rows))

            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS remove_l0_fts AFTER DELETE ON messages
                WHEN old.recorded_at_ms IS NOT NULL BEGIN
                    INSERT INTO l0_fts(l0_fts,rowid,body)
                    VALUES('delete',old.id,l0_index_text(coalesce(old.memory_content,old.content)));
                END
            """)

        self._execute_write(initialize)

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

    def imported_ids(self, ref, external_ids):
        """Translate host IDs to the IDs used in source references."""
        with self._lock:
            rows = [self._conn.execute(
                "SELECT message_id FROM message_imports WHERE session_ref=? AND external_id=?",
                (ref, str(external)),
            ).fetchone() for external in external_ids]
        return [row[0] if row else None for row in rows]

    def _import_message(self, conn, ref, record):
        external = record.get("id")
        preferred = None
        if external is not None:
            found = conn.execute("SELECT message_id FROM message_imports WHERE session_ref=? AND external_id=?",
                                 (ref, str(external))).fetchone()
            if found:
                return found[0]
            # Preserve numeric host IDs only if they cannot reuse an earlier source.
            high = conn.execute("SELECT seq FROM sqlite_sequence WHERE name='messages'").fetchone()
            if type(external) is int and (high[0] if high else 0) < external < 2**62:
                preferred = external
        raw = dict(record.get("_raw", record), timestamp=record["timestamp"] / 1000)
        mid = self._insert_message(conn, ref, self._prepare_message(raw), preferred)
        if external is not None:
            conn.execute("INSERT INTO message_imports VALUES(?,?,?)", (ref, str(external), mid))
        return mid

    def capture_l0_records(self, session_ref, records, *, initial_cursor=0, local=False):
        """Commit one scoped batch, its search entries and its cursor together."""
        if not records:
            return [], initial_cursor

        def identity(record):
            scope = tuple(str(record.get(k) or "default") for k in ("team_id", "user_id", "agent_id"))
            sid = record.get("session_id") or session_ref
            return (*scope, str(record.get("task_id") or "")), str(sid)

        scope, sid = identity(records[0])

        def capture(conn):
            ref = self._ensure_ref(conn, scope, sid)
            if isinstance(session_ref, int) and ref != session_ref:
                raise ValueError("Session reference does not match capture scope")
            checkpoint = conn.execute("SELECT * FROM l0_capture_checkpoints WHERE session_ref=?", (ref,)).fetchone()
            floor = checkpoint["capture_floor"] if checkpoint else initial_cursor
            cursor = checkpoint["last_captured_timestamp"] if checkpoint else floor
            previous = checkpoint["last_recorded_at_ms"] if checkpoint else 0
            boundary = max(int(time.time() * 1000), previous + 1)
            stored = []
            for record in records:
                if identity(record) != (scope, sid):
                    raise ValueError("Mixed session capture batch")
                ts = int(record["timestamp"])
                if ts <= floor:
                    continue
                # A plugin may receive a committed host snapshot without sharing
                # the host connection. Only reuse an actual matching local row.
                mid = record.get("id")
                existing = None
                if local and type(mid) is int and 0 < mid < 2**63:
                    raw = record["_raw"]
                    existing = conn.execute("""
                        SELECT recorded_at_ms FROM messages WHERE id=? AND session_ref=?
                        AND role=? AND timestamp=? AND content IS ?
                    """, (mid, ref, record["role"], raw.get("timestamp"),
                          self._encode_content(raw.get("content")))).fetchone()
                if existing is None:
                    mid = self._import_message(conn, ref, record)
                elif existing[0] is not None:
                    continue
                if record.get("_filtered"):
                    continue
                content = str(record["content"])
                changed = conn.execute("""
                    UPDATE messages SET memory_content=nullif(?,content),recorded_at_ms=?
                    WHERE id=? AND session_ref=? AND recorded_at_ms IS NULL
                """, (content, boundary, mid, ref))
                if not changed.rowcount:
                    continue
                conn.execute("INSERT INTO l0_fts(rowid,body) VALUES(?,?)", (mid, index_text(content)))
                stored.append(dict(id=mid, role=record["role"], content=content, timestamp=ts,
                                   recorded_at_ms=boundary))
                cursor = max(cursor, ts)
            if stored or not checkpoint:
                conn.execute("""
                    INSERT INTO l0_capture_checkpoints VALUES(?,?,?,?)
                    ON CONFLICT(session_ref) DO UPDATE SET
                        last_captured_timestamp=excluded.last_captured_timestamp,
                        last_recorded_at_ms=excluded.last_recorded_at_ms
                """, (ref, cursor, floor, boundary if stored else previous))
            return stored, cursor

        return self._execute_write(capture)

    def source_times(self, references) -> dict[str, float]:
        """Resolve scoped user timestamps for an L1 store in a separate file."""
        with self._lock:
            if not references or self._conn is None:
                return {}
            return dict(self._conn.execute("""
                SELECT json_extract(j.value,'$[0]'), min(m.timestamp)
                FROM json_each(?) j CROSS JOIN messages m ON m.id=json_extract(j.value,'$[1]')
                CROSS JOIN sessions c ON c.id=m.session_ref
                CROSS JOIN l1_scopes s ON s.scope_id=c.scope_id
                WHERE m.role='user' AND m.recorded_at_ms IS NOT NULL
                  AND (s.team_id,s.user_id,s.agent_id,s.task_id)=
                      (json_extract(j.value,'$[2]'),json_extract(j.value,'$[3]'),
                       json_extract(j.value,'$[4]'),json_extract(j.value,'$[5]'))
                GROUP BY 1
            """, (json.dumps(references),)))

    def session_sources(self, session_id: str) -> list[tuple]:
        with self._lock:
            if self._conn is None:
                return []
            rows = self._conn.execute("""
                SELECT message_id,team_id,user_id,agent_id,task_id FROM l0_conversations WHERE session_id=?
            """, (session_id,))
            return [tuple(row) for row in rows]

    def unique_source_ids(self, ids, *, team_id, user_id, agent_id, task_id) -> set[int]:
        """Only link a raw search result to L1 if its ID has a single owner."""
        if not ids:
            return set()
        marks = ",".join("?" for _ in ids)
        with self._lock:
            if self._conn is None:
                return set()
            rows = self._conn.execute(f"""
                SELECT message_id FROM l0_conversations
                WHERE team_id=? AND user_id=? AND agent_id=? AND task_id=?
                  AND message_id IN ({marks})
            """, (team_id, user_id, agent_id, task_id, *ids))
            return {row[0] for row in rows}

    def valid_source_group(self, atom, message_ids) -> bool:
        """A new provenance group must be one scoped turn batch with a user source."""
        ids = set(message_ids)
        if not ids:
            return True
        with self._lock:
            if self._conn is None:
                return False
            row = self._conn.execute("""
                SELECT count(*),count(DISTINCT session_ref),max(role='user')
                FROM l0_conversations WHERE team_id=? AND task_id=? AND user_id=? AND agent_id=?
                  AND message_id IN (SELECT value FROM json_each(?))
            """, (atom.teamId, atom.taskId, atom.userId, atom.agentId, json.dumps(sorted(ids)))).fetchone()
        return tuple(row) == (len(ids), 1, 1)

    def read_user_evidence(self, atom, *, limit: int = 50) -> list[dict]:
        return self.read_user_evidence_batch(
            [atom], team_id=atom.teamId, user_id=atom.userId, agent_id=atom.agentId,
            task_id=atom.taskId, limit=limit)[0]

    def read_user_evidence_batch(self, atoms, *, team_id, user_id, agent_id, task_id,
                                 limit: int = 50) -> list[list[dict]]:
        """One scoped query, one result list per atom, including empty groups."""
        scope = (team_id, user_id, agent_id, task_id)
        groups, requested = [], set()
        for atom in atoms:
            if limit <= 0 or (atom.teamId, atom.userId, atom.agentId, atom.taskId) != scope:
                groups.append(([], set()))
                continue
            ids = set(atom.source_message_ids)
            extra = {mid for mid, kind in getattr(atom, "_source_links", ()) if kind in ("merge", "confirm")}
            # Keep direct proof before the most recent verified confirmations.
            selected = sorted(ids - extra)[:limit]
            selected.extend(sorted(ids & extra, reverse=True)[:limit - len(selected)])
            requested.update(selected)
            groups.append((selected, extra))
        with self._lock:
            if not requested or self._conn is None:
                return [[] for _ in groups]
            rows = self._conn.execute(
                """SELECT message_id AS id, role, message_text AS content, timestamp,
                          session_id, team_id, task_id, user_id, agent_id
                   FROM l0_conversations WHERE team_id=? AND user_id=? AND agent_id=? AND task_id=?
                     AND message_id IN (SELECT value FROM json_each(?)) AND role='user'""",
                (*scope, json.dumps(sorted(requested))),
            ).fetchall()
        by_id = {row["id"]: dict(row) for row in rows}
        results = []
        for ids, extra in groups:
            sources = [by_id[mid] for mid in ids if mid in by_id]
            # Check each atom separately. Verified merges and confirmations
            # must never grant cross-session access to a different atom.
            if len({row["session_id"] for row in sources if row["id"] not in extra}) > 1:
                results.append([])
            else:
                results.append(sorted(sources, key=lambda row: (row["timestamp"], row["id"])))
        return results

    def read_adjacent_user_evidence(self, anchors, *, team_id, user_id, agent_id, task_id,
                                    cutoff_ms=None, questions=()):
        """Prefer immediate follow-ups, then the captured user rows beside each anchor."""
        requests = [(mid, "reply") for mid in list(dict.fromkeys(questions))[:10]]
        requests.extend((mid, side) for mid in dict.fromkeys(anchors) for side in ("before", "after"))
        with self._lock:
            if self._conn is None or not requests:
                return []
            # Resolve replies against the complete history. An intervening
            # assistant or uncaptured row must not turn the next user into a reply.
            rows = self._conn.execute("""
                SELECT n.message_id,n.session_id,n.message_text,n.timestamp
                FROM json_each(?) q
                CROSS JOIN l0_conversations a ON a.message_id=json_extract(q.value,'$[0]')
                CROSS JOIN messages m ON m.id=a.message_id
                CROSS JOIN l0_conversations n ON n.message_id=CASE json_extract(q.value,'$[1]')
                  WHEN 'reply' THEN (
                    SELECT id FROM messages WHERE session_ref=m.session_ref
                      AND (timestamp,id)>(m.timestamp,m.id)
                    ORDER BY timestamp,id LIMIT 1)
                  WHEN 'before' THEN (
                    SELECT id FROM messages WHERE session_ref=m.session_ref
                      AND role='user' AND recorded_at_ms IS NOT NULL AND (timestamp,id)<(m.timestamp,m.id)
                    ORDER BY timestamp DESC,id DESC LIMIT 1)
                  ELSE (
                    SELECT id FROM messages WHERE session_ref=m.session_ref
                      AND role='user' AND recorded_at_ms IS NOT NULL AND (timestamp,id)>(m.timestamp,m.id)
                    ORDER BY timestamp,id LIMIT 1)
                END
                WHERE a.team_id=? AND a.user_id=? AND a.agent_id=? AND a.task_id=?
                  AND a.role='user' AND n.role='user' AND n.session_ref=a.session_ref
                ORDER BY q.key
            """, (json.dumps(requests), team_id, user_id, agent_id, task_id)).fetchall()
        return [L0Hit(mid, sid, "user", text, stamp, 0.) for mid, sid, text, stamp in rows
                if cutoff_ms is None or stamp <= cutoff_ms]

    def read_qa_turns(self, anchors, *, team_id, user_id, agent_id, task_id,
                      session_id=None, cutoff_ms=None, latest=False):
        """Pair direct L0 hits with the other side of their captured Q&A turn."""
        # Resolve the boundary against the complete history, including uncaptured
        # user turns. Only the final, memory-safe projection may supply text.
        tenant = (team_id, user_id, agent_id, task_id)
        if not all(tenant[:3]) or task_id is None:
            return {}
        with self._lock:
            if self._conn is None:
                return {}
            if latest:
                row = self._conn.execute("""
                    SELECT message_id FROM l0_conversations
                    WHERE team_id=? AND user_id=? AND agent_id=? AND task_id=? AND role='assistant'
                      AND (? IS NULL OR session_id=?) AND (? IS NULL OR timestamp<=?)
                    ORDER BY timestamp DESC,message_id DESC LIMIT 1
                """, (*tenant, session_id, session_id, cutoff_ms, cutoff_ms)).fetchone()
                anchors = [row[0]] if row else []
            ids = list(dict.fromkeys(anchors))[:15]
            if not ids:
                return {}
            marks = ",".join("?" for _ in ids)
            rows = self._conn.execute(f"""
                SELECT a.message_id,a.session_id,a.role,a.message_text,a.timestamp,
                       b.message_id,b.role,b.message_text,b.timestamp
                FROM l0_conversations a JOIN messages m ON m.id=a.message_id
                JOIN l0_conversations b ON b.session_ref=a.session_ref AND b.message_id=CASE a.role
                  WHEN 'assistant' THEN (
                    SELECT u.id FROM messages u WHERE u.session_ref=m.session_ref AND u.role='user'
                    AND (u.timestamp,u.id)<(m.timestamp,m.id)
                    ORDER BY u.timestamp DESC,u.id DESC LIMIT 1)
                  WHEN 'user' THEN (
                    SELECT r.id FROM messages r WHERE r.session_ref=m.session_ref
                    AND (r.timestamp,r.id)>(m.timestamp,m.id)
                    AND (r.role='user' OR (r.role='assistant' AND r.recorded_at_ms IS NOT NULL))
                    ORDER BY r.timestamp,r.id LIMIT 1)
                END
                WHERE a.message_id IN ({marks}) AND a.team_id=? AND a.user_id=?
                  AND a.agent_id=? AND a.task_id=? AND (? IS NULL OR a.session_id=?)
                  AND a.role<>b.role AND (? IS NULL OR max(a.timestamp,b.timestamp)<=?)
            """, (*ids, *tenant, session_id, session_id, cutoff_ms, cutoff_ms)).fetchall()
        turns = {}
        for mid, sid, role, text, stamp, other_id, other_role, other_text, other_stamp in rows:
            anchor = L0Hit(mid, sid, role, text, stamp, 0.)
            other = L0Hit(other_id, sid, other_role, other_text, other_stamp, 0.)
            turns[mid] = (anchor, other) if role == "user" else (other, anchor)
        return turns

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
        session_ref: int | str,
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
            if isinstance(session_ref, str):
                row = self._conn.execute("SELECT session_ref FROM history_sessions WHERE id=?", (session_ref,)).fetchone()
                if row is None:
                    return []
                session_ref = row[0]
            rows = self._conn.execute(
                """WITH eligible AS (
                       SELECT message_id, session_ref, session_id,
                              team_id, task_id, user_id, agent_id, role,
                              message_text, recorded_at_ms,
                              timestamp
                       FROM l0_conversations
                       WHERE session_ref = ?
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
                   SELECT message_id, session_ref, session_id,
                          team_id, task_id, user_id, agent_id, role,
                          message_text, recorded_at_ms, timestamp
                   FROM eligible
                   WHERE NOT EXISTS (SELECT 1 FROM cutoff)
                      OR recorded_at_ms <= (SELECT recorded_at_ms FROM cutoff)
                   ORDER BY recorded_at_ms ASC, timestamp ASC, message_id ASC""",
                (
                    session_ref,
                    int(after_recorded_at_ms or 0),
                    max(0, int(limit) - 1),
                ),
            ).fetchall()
        return [
            {
                "id": int(row["message_id"]),
                "role": str(row["role"]),
                "content": str(row["message_text"]),
                "timestamp": int(row["timestamp"] or 0),
                "recorded_at_ms": int(row["recorded_at_ms"]),
                "session_ref": row["session_ref"],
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
        session_ref: int | str,
        *,
        after_recorded_at_ms: int = 0,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Return L0 rows grouped by the full isolation tuple and session."""

        groups: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}
        for row in self.query_l0_for_l1(
            session_ref,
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
                         session_id=None, limit=3, as_of=None, topics=None):
        terms = query_terms(query) if topics is None else sorted(topics)[:24]
        if not terms or not all((team_id, user_id, agent_id)) or limit <= 0:
            return []
        sql = """FROM l0_fts JOIN l0_conversations c ON c.message_id=l0_fts.rowid
                 WHERE l0_fts MATCH ? AND team_id=? AND user_id=? AND agent_id=? AND task_id=?"""
        args = [team_id, user_id, agent_id, task_id]
        if session_id is not None:
            sql += " AND session_id=?"
            args.append(session_id)
        if as_of:
            sql += " AND timestamp<=?"
            args.append(int(datetime.fromisoformat(as_of.replace('Z','+00:00')).timestamp()*1000))
        if topics is None:
            sql = "SELECT c.*,rank " + sql
        else:
            # A saturated L1 result needs only a selective user-side supplement.
            # Stop before sorting a common term's entire posting list. Discard
            # an oversized set rather than ranking an arbitrary prefix.
            sql = f"""WITH matches AS MATERIALIZED (
                SELECT c.message_id,rank {sql} AND c.role='user' LIMIT ?
            ) SELECT c.*,m.rank FROM matches m JOIN l0_conversations c USING(message_id)
              WHERE (SELECT count(*) FROM matches)<=?"""
            args.extend((_MAX_INDEPENDENT_MATCHES + 1, _MAX_INDEPENDENT_MATCHES))
        sql += " ORDER BY rank, c.timestamp DESC, c.message_id LIMIT ?"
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
        return [L0Hit(r["message_id"], r["session_id"], r["role"],
                      r["message_text"], r["timestamp"], -r["rank"]) for r in rows]
