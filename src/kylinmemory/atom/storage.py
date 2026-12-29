"""L1 SQLite index and JSON Lines audit history."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from kylinmemory.atom.models import Atom
from kylinmemory.common.config import get_hermes_home
from kylinmemory.common.sqlite import apply_wal_with_fallback
from kylinmemory.common.timestamps import utc_iso
from kylinmemory.retrieval import graph as memory_graph
from kylinmemory.retrieval.engine import RetrievalEngine
from kylinmemory.retrieval.tokenizer import bigrams, index_text, jaccard_similarity, extract_local_keywords, needs_reindex

logger = logging.getLogger(__name__)


_SQLITE_IN_CHUNK = 500


def _validity_clause(table: str, at: str) -> tuple[str, tuple[str, str]]:
    return (f"(julianday(COALESCE({table}.valid_from,{table}.created_time)) <= julianday(?) "
            f"AND ({table}.valid_until IS NULL OR julianday({table}.valid_until) > julianday(?)))", (at, at))


class AtomStore:
    """Durable L1 store.  SQLite contains current versions; JSONL keeps history."""

    def __init__(self, root: str | Path | None = None, *, db_name: str = "vectors.db",
                 embedding: Mapping[str, Any] | None = None,
                 l0_db=None, extra_channels=(), assist_fn=None, main_runtime=None,
                 retrieval: Mapping[str, Any] | None = None):
        self.retrieval = retrieval if retrieval is not None else {}
        self.root = Path(root or get_hermes_home())
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / db_name
        self.records_dir = self.root / "records"
        self.records_dir.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._jsonl_lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        apply_wal_with_fallback(self._conn, db_label=self.db_path.name)
        self._conn.executescript("""
        CREATE TABLE IF NOT EXISTS l1_records (
          id TEXT PRIMARY KEY, content TEXT NOT NULL, type TEXT NOT NULL,
          priority INTEGER NOT NULL, scene_name TEXT, session_key TEXT,
          session_id TEXT, task_id TEXT, team_id TEXT, user_id TEXT, agent_id TEXT,
          version INTEGER NOT NULL, timestamp_str TEXT, timestamp_start TEXT,
          timestamp_end TEXT, created_time TEXT NOT NULL, updated_time TEXT NOT NULL,
          metadata_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_l1_scene_recent
          ON l1_records(scene_name,team_id,agent_id,user_id,task_id,updated_time DESC,id);
        CREATE INDEX IF NOT EXISTS idx_l1_updated ON l1_records(updated_time, id);
        CREATE INDEX IF NOT EXISTS idx_l1_scope ON l1_records(team_id,agent_id,user_id,session_id,updated_time);
        """)
        self._conn.executescript(memory_graph.SCHEMA)
        self._conn.commit()
        # NULL distinguishes unmigrated rows from newly written empty evidence.
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(l1_records)")}
            for column, declaration in {
                "keywords_json": "TEXT",
                "source_message_ids_json": "TEXT", "timestamps_json": "TEXT",
                "valid_from": "TEXT", "valid_until": "TEXT", "ingested_at": "TEXT",
                "superseded_by": "TEXT", "is_ephemeral": "INTEGER NOT NULL DEFAULT 0",
            }.items():
                if column not in columns:
                    self._conn.execute(f"ALTER TABLE l1_records ADD COLUMN {column} {declaration}")
            self._migrate_search()
        self.l0_db = l0_db
        self.engine = RetrievalEngine(self, extra_channels, assist_fn, main_runtime)

    def _migrate_search(self):
        """Rebuild projections in the same transaction as the schema change."""
        db = self._conn
        fields = [row[1] for row in db.execute("PRAGMA table_info(l1_fts)")]
        if (not needs_reindex(db, 'l1') and self._table_exists('l1_sources')
                and fields == ['entities', 'keywords', 'scene_name', 'content']):
            return
        db.execute("DROP TABLE IF EXISTS l1_fts_trigram")
        db.execute("DROP TABLE IF EXISTS l1_fts")
        # Newer SQLite can discard the redundant text while supporting normal DELETE.
        options = ", content='', contentless_delete=1" if sqlite3.sqlite_version_info >= (3, 43) else ""
        db.execute(f"CREATE VIRTUAL TABLE l1_fts USING fts5(entities, keywords, scene_name, content{options})")
        db.execute("CREATE TABLE IF NOT EXISTS l1_sources(atom_id TEXT, message_id INTEGER, PRIMARY KEY(atom_id,message_id)) WITHOUT ROWID")
        db.execute("CREATE INDEX IF NOT EXISTS idx_l1_sources_msg ON l1_sources(message_id)")
        db.execute("DELETE FROM l1_sources")
        cursor = db.execute("SELECT rowid,* FROM l1_records")
        while rows := cursor.fetchmany(256):
            for row, atom in zip(rows, self._rows(rows)):
                self._project(row['rowid'], atom)

    def _project(self, rowid, atom):
        tags = atom.keywords or extract_local_keywords(atom.content)
        fields = (' '.join(atom.entities), ' '.join(tags), atom.scene_name, atom.content)
        self._conn.execute("INSERT INTO l1_fts(rowid, entities, keywords, scene_name, content) VALUES (?,?,?,?,?)",
                           (rowid, *map(index_text, fields)))
        self._conn.executemany("INSERT OR IGNORE INTO l1_sources VALUES (?,?)",
                               ((atom.id, mid) for mid in atom.source_message_ids))

    def _remove_indexes(self, record_id):
        row = self._conn.execute("SELECT rowid FROM l1_records WHERE id=?", (record_id,)).fetchone()
        if row is None:
            return False
        self._conn.execute("DELETE FROM l1_fts WHERE rowid=?", (row[0],))
        self._conn.execute("DELETE FROM l1_sources WHERE atom_id=?", (record_id,))
        return True

    def cache_version(self):
        with self._lock:
            if self._closed:
                return None
            return self._conn.total_changes, self._conn.execute("PRAGMA data_version").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("AtomStore is closed")

    def _table_exists(self, name: str) -> bool:
        return self._conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None

    def _write_jsonl_many(self, atoms: Sequence[Atom], *, event: dict | None = None) -> None:
        path = self.records_dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        try:
            with self._jsonl_lock, path.open("a", encoding="utf-8") as stream:
                for atom in atoms:
                    record = atom.as_dict()
                    if event:
                        record["audit"] = event
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("L1 JSONL audit append failed", exc_info=True)

    def _write_jsonl(self, atom: Atom, *, event: dict | None = None) -> None:
        self._write_jsonl_many([atom], event=event)

    def _write_record(self, atom: Atom) -> int:
        inserted = self._conn.execute("""INSERT OR REPLACE INTO l1_records (
            id,content,type,priority,scene_name,session_key,session_id,task_id,team_id,user_id,agent_id,
            version,timestamp_str,timestamp_start,timestamp_end,created_time,updated_time,metadata_json,
            source_message_ids_json,timestamps_json,valid_from,valid_until,ingested_at,superseded_by,is_ephemeral,keywords_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            atom.id, atom.content, atom.type, atom.priority, atom.scene_name, atom.sessionKey, atom.sessionId,
            atom.taskId, atom.teamId, atom.userId, atom.agentId, atom.version,
            atom.timestamps[0] if atom.timestamps else None, min(atom.timestamps, default=None),
            max(atom.timestamps, default=None), atom.createdAt, atom.updatedAt,
            json.dumps(atom.metadata, ensure_ascii=False), json.dumps(atom.source_message_ids), json.dumps(atom.timestamps),
            atom.valid_from, atom.valid_until, atom.ingested_at or atom.createdAt, atom.superseded_by, int(atom.is_ephemeral), json.dumps(atom.keywords, ensure_ascii=False),
        ))
        return inserted.lastrowid

    def _expire(self, record_id: str, at: str, replacement: str | None) -> Atom | None:
        changed = self._conn.execute(
            """UPDATE l1_records SET valid_until=?,superseded_by=? WHERE id=?
               AND (valid_until IS NULL OR julianday(valid_until)>julianday(?))""",
            (at, replacement, record_id, at),
        ).rowcount
        return self.get(record_id) if changed else None

    def expire(self, record_id: str, *, reason: str = "") -> bool:
        with self._lock:
            if self._closed:
                return False
            with self._conn:
                expired = self._expire(record_id, utc_iso(), None)
            if expired:
                self._write_jsonl(expired, event={"action": "forget", "reason": reason})
            return expired is not None

    def upsert(self, atom: Atom, *, replace_ids: Sequence[str] = (), relations: Sequence[tuple[str, str]] = (), reason: str = "") -> Atom:
        with self._lock:
            self._require_open()
            expired = []
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                for old_id in replace_ids:
                    if old_id != atom.id:
                        old = self._expire(old_id, utc_iso(), atom.id)
                        if old:
                            expired.append(old)
                self._index_atom(atom, relations)
            self._write_jsonl(atom)
            if expired:
                self._write_jsonl_many(expired, event={"action": "supersede", "reason": reason})
        return atom

    def _index_atom(self, atom: Atom, relations=()):
        self._remove_indexes(atom.id)
        rowid = self._write_record(atom)
        memory_graph.associate(self._conn, atom, relations)
        self._project(rowid, atom)

    def upsert_many(self, atoms: Sequence[Atom]) -> list[Atom]:
        """Append and index a batch, within one transaction."""
        values = list(atoms)
        if not values:
            return []
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                for atom in values:
                    self._index_atom(atom)
            self._write_jsonl_many(values)
        return values

    def count_atoms(self, *, team_id: str, agent_id: str, user_id: str) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self._conn.execute(
                "SELECT COUNT(*) FROM l1_records WHERE team_id=? AND agent_id=? AND user_id=?",
                (team_id, agent_id, user_id),
            ).fetchone()
            return int(row[0]) if row else 0

    def count_expired_ephemeral(
        self,
        *,
        team_id: str,
        agent_id: str,
        user_id: str,
        task_id: str,
        cutoff_iso: str,
    ) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self._conn.execute(
                "SELECT COUNT(*) FROM l1_records "
                "WHERE team_id=? AND agent_id=? AND user_id=? AND task_id=? "
                "AND is_ephemeral=1 AND julianday(valid_until)<julianday(?)",
                (team_id, agent_id, user_id, task_id, cutoff_iso),
            ).fetchone()
            return int(row[0]) if row else 0

    def get(self, record_id: str) -> Atom | None:
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute("SELECT * FROM l1_records WHERE id=?", (record_id,)).fetchone()
            return self._row(row) if row else None

    def get_many(self, record_ids: Sequence[str]) -> list[Atom]:
        """Return current Atom rows for the requested IDs in stable ID order."""
        ids = sorted({str(record_id) for record_id in record_ids if record_id})
        if not ids:
            return []
        with self._lock:
            if self._closed:
                return []
            result: list[Atom] = []
            for start in range(0, len(ids), _SQLITE_IN_CHUNK):
                batch = ids[start : start + _SQLITE_IN_CHUNK]
                rows = self._conn.execute(
                    "SELECT * FROM l1_records WHERE id IN (%s) ORDER BY id"
                    % ",".join("?" for _ in batch),
                    batch,
                ).fetchall()
                result.extend(self._rows(rows))
            return result

    def list_after_cursor(
        self,
        *,
        updated_after: str = "",
        id_after: str = "",
        team_id: str = "",
        user_id: str = "",
        agent_id: str = "",
        limit: int = 5000,
    ) -> list[Atom]:
        """List scoped current Atoms after a stable ``(updatedAt, id)`` cursor."""
        clauses = ["1=1"]
        params: list[Any] = []
        if updated_after:
            clauses.append("(updated_time > ? OR (updated_time = ? AND id > ?))")
            params.extend((updated_after, updated_after, id_after))
        for column, value in (
            ("team_id", team_id),
            ("user_id", user_id),
            ("agent_id", agent_id),
        ):
            if value:
                clauses.append(f"{column}=?")
                params.append(value)
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                "SELECT * FROM l1_records WHERE "
                + " AND ".join(clauses)
                + " ORDER BY updated_time,id LIMIT ?",
                (*params, max(1, min(int(limit), 20_000))),
            ).fetchall()
            return self._rows(rows)

    def _load_entities_map(self, atom_ids: Sequence[str]) -> dict[str, list[str]]:
        """Batch-load entity mentions for a list of Atom IDs. Caller holds self._lock."""
        unique_ids = list(dict.fromkeys(str(aid) for aid in atom_ids if aid))
        if not unique_ids:
            return {}
        entities_by_id: dict[str, list[str]] = {}
        for start in range(0, len(unique_ids), _SQLITE_IN_CHUNK):
            chunk = unique_ids[start : start + _SQLITE_IN_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            for atom_id, entity in self._conn.execute(
                f"SELECT atom_id, entity FROM l1_entities "
                f"WHERE atom_id IN ({placeholders}) ORDER BY atom_id, entity",
                chunk,
            ):
                entities_by_id.setdefault(atom_id, []).append(entity)
        return entities_by_id

    def _rows(self, rows: Sequence[sqlite3.Row]) -> list[Atom]:
        """Batch-convert SQLite rows with a single grouped entity lookup."""
        if not rows:
            return []
        entities_map = self._load_entities_map([row["id"] for row in rows])
        return [self._row(row, entities=entities_map.get(row["id"], [])) for row in rows]

    def _row(self, row: sqlite3.Row, *, entities: list[str] | None = None) -> Atom:
        source_json, timestamps_json = row["source_message_ids_json"], row["timestamps_json"]
        source_ids = json.loads(source_json or "[]")
        timestamps = json.loads(timestamps_json) if timestamps_json is not None else [x for x in (row["timestamp_str"],) if x]
        if entities is None:
            entities = self._load_entities_map([row["id"]]).get(row["id"], [])
        return Atom(id=row["id"], entities=entities, content=row["content"], type=row["type"], priority=row["priority"], scene_name=row["scene_name"] or "",
                    keywords=json.loads(row["keywords_json"] or "[]"), source_message_ids=source_ids, metadata=json.loads(row["metadata_json"] or "{}"), timestamps=timestamps,
                    createdAt=row["created_time"], updatedAt=row["updated_time"], version=row["version"], sessionKey=row["session_key"] or "",
                    sessionId=row["session_id"] or "", taskId=row["task_id"] or "", teamId=row["team_id"] or "", userId=row["user_id"] or "", agentId=row["agent_id"] or "",
                    valid_from=row["valid_from"], valid_until=row["valid_until"],
                    ingested_at=row["ingested_at"] or row["created_time"],
                    superseded_by=row["superseded_by"], is_ephemeral=bool(row["is_ephemeral"]))

    def list_recent_by_scene(
        self, *, scene_name: str, team_id: str, agent_id: str, user_id: str,
        task_id: str, session_id: str | None, limit: int,
    ) -> list[Atom]:
        """Only a None session may widen the write scope."""
        if limit <= 0 or not scene_name:
            return []
        active, bounds = _validity_clause("r", utc_iso())
        sql = f"""SELECT r.* FROM l1_records r
                  WHERE team_id=? AND agent_id=? AND user_id=? AND task_id=? AND scene_name=?
                  AND superseded_by IS NULL AND {active}"""
        params = [team_id, agent_id, user_id, task_id, scene_name, *bounds]
        if session_id is not None:
            sql += " AND session_id=?"
            params.append(session_id)
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(sql + " ORDER BY updated_time DESC, id LIMIT ?", (*params, limit))
            return self._rows(rows.fetchall())

    def duplicate_candidates(self, *, team_id: str, agent_id: str, user_id: str,
                             task_id: str) -> dict[str, Any]:
        from itertools import combinations
        active, bounds = _validity_clause("r", utc_iso())
        with self._lock:
            rows = self._conn.execute(f"""
                SELECT id,type,content FROM l1_records r WHERE team_id=? AND agent_id=?
                AND user_id=? AND task_id=? AND superseded_by IS NULL AND {active}
                ORDER BY updated_time DESC,id LIMIT 257""",
                (team_id, agent_id, user_id, task_id, *bounds)).fetchall()
        sample = [(r["id"], r["type"], bigrams(r["content"])) for r in rows[:256]]
        pairs = []
        for (left, kind, a), (right, other, b) in combinations(sample, 2):
            if kind == other and (score := jaccard_similarity(a, b)) > 0.92:
                pairs.append(dict(atom_ids=sorted((left, right)), similarity=score))
        pairs.sort(key=lambda item: (-item["similarity"], item["atom_ids"]))
        return dict(status="review" if pairs else "no_candidates", pairs=pairs[:100],
                    scanned=len(sample), truncated=len(rows)>256 or len(pairs)>100)

    def delete(self, record_id: str) -> bool:
        """Delete one current Atom and every derived index row."""
        with self._lock:
            if self._closed:
                return False
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if not self._remove_indexes(record_id):
                    return False
                self._conn.execute("DELETE FROM l1_entities WHERE atom_id=?", (record_id,))
                self._conn.execute("DELETE FROM l1_edges WHERE src_id=? OR dst_id=?", (record_id, record_id))
                self._conn.execute("DELETE FROM l1_records WHERE id=?", (record_id,))
                return True

    def retrieval_limit(self, limit: int | None = None) -> int:
        return max(1, min(int(self.retrieval.get("top_k", 2) if limit is None else limit), 50))

    def search(self, query: str, *, limit: int | None = None, **scope: Any) -> list[Atom]:
        """Return matching Atoms without the internal scoring metadata."""
        return [atom for atom, _ in self.search_scored(query, limit=limit, **scope)]

    def search_scored(self, query, **options):
        return self.search_bundle(query, **options)[0]

    def search_bundle(self, query, **options):
        return self.engine.search_bundle(query, **options)

    def scope_vocabulary_hints(self, **scope):
        return self.engine.hints(scope)

    def append_keywords(self, record_id: str, new_keywords: Sequence[str], max_keywords: int = 16,
                        *, expected: Atom | None = None) -> bool:
        """Update retrieval metadata only, without changing fact age or graph edges."""
        if not new_keywords or isinstance(new_keywords, str) or max_keywords <= 0:
            return False
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute("SELECT rowid,* FROM l1_records WHERE id=?", (record_id,)).fetchone()
                if row is None:
                    return False
                current = self._row(row)
                # The provider call and database write may straddle a replacement.
                if expected is not None and current != expected:
                    return False
                if current.superseded_by or not current.active_at(utc_iso()):
                    return False
                # Preserve terms previously projected by the local fallback.
                terms = current.keywords or extract_local_keywords(current.content)
                seen = {word.casefold() for word in terms}
                before = len(terms)
                for value in new_keywords:
                    if len(terms) >= min(max_keywords, 24):
                        break
                    term = value.strip() if isinstance(value, str) else ""
                    if 2 <= len(term) <= 32 and term.casefold() not in seen:
                        terms.append(term)
                        seen.add(term.casefold())
                if len(terms) == before:
                    return False
                current.keywords = terms
                self._conn.execute("UPDATE l1_records SET keywords_json=? WHERE id=?",
                                   (json.dumps(terms, ensure_ascii=False), record_id))
                self._conn.execute("DELETE FROM l1_fts WHERE rowid=?", (row["rowid"],))
                self._project(row["rowid"], current)
                return True

    def atomic_update(self, record_id: str, patch: Mapping[str, Any], *, mode: str = "chat") -> Atom:
        """Update a current record while retaining its id and createdAt."""
        self._require_open()
        current = self.get(record_id)
        if current is None:
            raise KeyError(record_id)
        value = current.as_dict(); value.update(dict(patch)); value["id"] = record_id
        value["version"] = current.version + 1; value["createdAt"] = current.createdAt
        # A replacement version is evidenced only by the newly supplied
        # messages, while temporal coverage remains the union of old and new
        # timestamps.  The historical JSONL rows retain the old evidence.
        if "timestamps" in patch:
            value["timestamps"] = sorted(set(current.timestamps) | set(patch.get("timestamps") or []))
        value["source_message_ids"] = list(patch.get("source_message_ids", []))
        atom = Atom.from_mapping(value, mode=mode, new_id=False)
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if self.get(record_id) != current:
                    raise RuntimeError("Atom changed during atomic_update")
                self._index_atom(atom)
            self._write_jsonl(atom)
        return atom

    def find_equivalent(self, atom: Atom) -> Atom | None:
        """Find the current scoped row used to make background mirroring idempotent."""
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute(
                "SELECT * FROM l1_records WHERE content=? AND type=? AND team_id=? AND agent_id=? AND user_id=? LIMIT 1",
                (atom.content, atom.type, atom.teamId, atom.agentId, atom.userId),
            ).fetchone()
            return self._row(row) if row else None

    def list_updated(self, *, updated_after: str = "", session_id: str = "", team_id: str = "", user_id: str = "", agent_id: str = "", limit: int = 100) -> list[Atom]:
        clauses, params = ["1=1"], []
        for col, val in (("updated_time", updated_after), ("session_id", session_id), ("team_id", team_id), ("user_id", user_id), ("agent_id", agent_id)):
            if val:
                clauses.append(f"{col} > ?" if col == "updated_time" else f"{col} = ?"); params.append(val)
        clause, bounds = _validity_clause("l1_records", utc_iso())
        clauses.append(clause)
        params.extend(bounds)
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute("SELECT * FROM l1_records WHERE " + " AND ".join(clauses) + " ORDER BY updated_time,id LIMIT ?", (*params, max(1, int(limit)))).fetchall()
            return self._rows(rows)

    def validate_source_ids(self, source_ids: Sequence[int], *, messages: Sequence[Mapping[str, Any]], session_id: str = "", team_id: str = "", user_id: str = "", agent_id: str = "", task_id: str = "") -> bool:
        """Validate evidence IDs against the current L0 batch and isolation."""
        def _get(row: Mapping[str, Any], *names: str) -> Any:
            for name in names:
                if name in row and row[name] not in (None, ""):
                    return row[name]
            return None
        by_id = {int(_get(m, "id", "message_id")): m for m in messages if _get(m, "id", "message_id") is not None}
        for mid in source_ids:
            row = by_id.get(int(mid))
            if row is None:
                return False
            fields = (("session_id", ("session_id", "sessionId"), session_id), ("team_id", ("team_id", "teamId"), team_id),
                      ("user_id", ("user_id", "userId"), user_id), ("agent_id", ("agent_id", "agentId"), agent_id),
                      ("task_id", ("task_id", "taskId"), task_id))
            for _key, names, expected in fields:
                if expected and _get(row, *names) not in (None, "", expected):
                    return False
        return bool(source_ids)
