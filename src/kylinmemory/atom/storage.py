"""L1 SQLite index and JSON Lines audit history."""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kylinmemory.atom.models import Atom
from kylinmemory.atom.preprocessing import fts_terms
from kylinmemory.common.config import get_hermes_home
from kylinmemory.common.sqlite import apply_wal_with_fallback
from kylinmemory.common.timestamps import normalize_validity_time, utc_iso
from kylinmemory.llm.embedding import create_atom_embedding
from kylinmemory.retrieval import graph as memory_graph
from kylinmemory.retrieval.vector import EmbeddingError, _normalize_embedding

logger = logging.getLogger(__name__)


_SQLITE_IN_CHUNK = 500


def _validity_clause(table: str, at: str) -> tuple[str, tuple[str, str]]:
    return (f"(julianday(COALESCE({table}.valid_from,{table}.created_time)) <= julianday(?) "
            f"AND ({table}.valid_until IS NULL OR julianday({table}.valid_until) > julianday(?)))", (at, at))


def _index_text(text: str) -> str:
    """Keep CJK characters independently searchable without Jieba."""
    return text


class AtomStore:
    """Durable L1 store.  SQLite contains current versions; JSONL keeps history."""

    def __init__(self, root: str | Path | None = None, *, db_name: str = "vectors.db",
                 embedding: Mapping[str, Any] | None = None,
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
        CREATE INDEX IF NOT EXISTS idx_l1_updated ON l1_records(updated_time, id);
        CREATE INDEX IF NOT EXISTS idx_l1_scope ON l1_records(team_id,agent_id,user_id,session_id,updated_time);
        CREATE VIRTUAL TABLE IF NOT EXISTS l1_fts USING fts5(content, content_original UNINDEXED, id UNINDEXED, type UNINDEXED, scene_name UNINDEXED, team_id UNINDEXED, user_id UNINDEXED, agent_id UNINDEXED, session_id UNINDEXED);
        CREATE VIRTUAL TABLE IF NOT EXISTS l1_fts_trigram USING fts5(content, content_original UNINDEXED, id UNINDEXED, type UNINDEXED, scene_name UNINDEXED, team_id UNINDEXED, user_id UNINDEXED, agent_id UNINDEXED, session_id UNINDEXED, tokenize='trigram');
        CREATE TABLE IF NOT EXISTS embedding_meta (
          model_id TEXT PRIMARY KEY, provider TEXT NOT NULL, model TEXT NOT NULL,
          dimensions INTEGER NOT NULL, status TEXT NOT NULL, updated_time TEXT NOT NULL
        );
        """)
        self._conn.executescript(memory_graph.SCHEMA)
        self._conn.commit()
        # NULL distinguishes unmigrated rows from newly written empty evidence.
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(l1_records)")}
            for column, declaration in {
                "source_message_ids_json": "TEXT", "timestamps_json": "TEXT",
                "valid_from": "TEXT", "valid_until": "TEXT", "ingested_at": "TEXT",
                "superseded_by": "TEXT", "is_ephemeral": "INTEGER NOT NULL DEFAULT 0",
            }.items():
                if column not in columns:
                    self._conn.execute(f"ALTER TABLE l1_records ADD COLUMN {column} {declaration}")
        self.embedding = None
        self.embedding_meta: dict[str, Any] | None = None
        self.needs_reindex = False
        self._sqlite_vec = None
        self._vec_table: str | None = None
        try:
            # sqlite-vec is loaded from the installed Python package. If it is
            # unavailable, vector writes are skipped and FTS remains usable.
            from kylinmemory.retrieval.vector import load_sqlite_vec_extension

            self._sqlite_vec = load_sqlite_vec_extension(self._conn)
        except Exception:
            self._sqlite_vec = None
        try:
            self.embedding = create_atom_embedding(embedding)
            self._sync_embedding_meta()
        except Exception:
            logger.info("L1 embedding service unavailable; using lexical retrieval", exc_info=True)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()
        close = getattr(self.embedding, "close", None)
        if callable(close):
            close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("AtomStore is closed")

    def _sync_embedding_meta(self) -> bool:
        """Create/update vector metadata once the embedding dimension is known."""
        with self._lock:
            self._require_open()
            if self.embedding is None or self.embedding.dimensions is None:
                return False
            meta = {
                "model_id": self.embedding.model_id,
                "provider": self.embedding.provider_name,
                "model": self.embedding.model,
                "dimensions": int(self.embedding.dimensions),
            }
            if self.embedding_meta == meta and self._vec_table is not None:
                return True
            self.embedding_meta = meta
            self._register_embedding_meta()
            return self._vec_table is not None

    def _register_embedding_meta(self) -> None:
        meta = self.embedding_meta
        if not meta or meta.get("dimensions") is None or self._sqlite_vec is None:
            # Embeddings without sqlite-vec have nowhere durable to go. Keep
            # the FTS-only mode explicit instead of pretending a vector index
            # is pending forever.
            self.needs_reindex = False
            return
        with self._lock, self._conn:
            if self._sqlite_vec is not None:
                digest = hashlib.sha256(str(meta["model_id"]).encode("utf-8")).hexdigest()[:20]
                self._vec_table = f"l1_vec_{digest}"
                self._conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS {self._vec_table} USING vec0(embedding float[{int(meta['dimensions'])}] distance_metric=cosine)"
                )
            current = self._conn.execute(
                "SELECT model_id,provider,model,dimensions FROM embedding_meta WHERE status='active' LIMIT 1"
            ).fetchone()
            changed = current is not None and (
                str(current["model_id"]) != str(meta["model_id"])
                or str(current["provider"]) != str(meta["provider"])
                or str(current["model"]) != str(meta["model"])
                or int(current["dimensions"]) != int(meta["dimensions"])
            )
            if changed:
                # Vectors are model/dimension-bound. Metadata and FTS remain
                # usable while the new model backfills the vector index.
                if current is not None and self._sqlite_vec is not None:
                    old_digest = hashlib.sha256(
                        str(current["model_id"]).encode("utf-8")
                    ).hexdigest()[:20]
                    old_table = f"l1_vec_{old_digest}"
                    if old_table != self._vec_table:
                        self._conn.execute(f"DROP TABLE IF EXISTS {old_table}")
                if self._vec_table:
                    self._conn.execute(f"DELETE FROM {self._vec_table}")
                self._conn.execute("UPDATE embedding_meta SET status='retired' WHERE status='active'")
                self.needs_reindex = True
            self._conn.execute(
                "INSERT OR REPLACE INTO embedding_meta(model_id,provider,model,dimensions,status,updated_time) VALUES(?,?,?,?, 'active', ?)",
                (meta["model_id"], meta["provider"], meta["model"], int(meta["dimensions"]), utc_iso()),
            )
            total = int(self._conn.execute("SELECT COUNT(*) FROM l1_records").fetchone()[0])
            indexed = (
                int(self._conn.execute(f"SELECT COUNT(*) FROM {self._vec_table}").fetchone()[0])
                if self._vec_table
                else 0
            )
            self.needs_reindex = self.needs_reindex or total > indexed

    def _atom_embedding_text(self, atom: Atom) -> str:
        return f"{atom.type}\n{atom.scene_name}\n{atom.content}\n" + " ".join(
            f"{key}:{value}" for key, value in sorted(atom.metadata.items())
        )

    def _remove_indexes(self, record_id: str) -> bool:
        row = self._conn.execute("SELECT rowid FROM l1_records WHERE id=?", (record_id,)).fetchone()
        if row is None:
            return False
        if self._vec_table:
            self._conn.execute(f"DELETE FROM {self._vec_table} WHERE rowid=?", (row[0],))
        for table in ("l1_fts", "l1_fts_trigram"):
            # A legacy FTS rowid may belong to a completely different Atom.
            removed = self._conn.execute(
                f"DELETE FROM {table} WHERE rowid=? AND id=?", (row[0], record_id)
            )
            if not removed.rowcount:
                self._conn.execute(f"DELETE FROM {table} WHERE id=?", (record_id,))
        return True

    def _table_exists(self, name: str) -> bool:
        return self._conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None

    def _insert_vector(self, rowid: int, vector: Sequence[float]) -> None:
        if not self.embedding_meta or not self._vec_table or self._sqlite_vec is None:
            return
        normalized = _normalize_embedding(
            vector, int(self.embedding_meta["dimensions"])
        )
        self._conn.execute(f"DELETE FROM {self._vec_table} WHERE rowid=?", (rowid,))
        self._conn.execute(
            f"INSERT INTO {self._vec_table}(rowid,embedding) VALUES(?,?)",
            (rowid, self._sqlite_vec.serialize(normalized)),
        )

    def _embed_atom(self, atom: Atom) -> list[float] | None:
        if self.embedding is None or self._sqlite_vec is None:
            return None
        try:
            vector = self.embedding.embed_query(self._atom_embedding_text(atom))
            self._sync_embedding_meta()
            if not self.embedding_meta or self._vec_table is None:
                return None
            return _normalize_embedding(vector, int(self.embedding_meta["dimensions"]))
        except Exception as exc:
            logger.warning("L1 embedding failed; retaining metadata/FTS (%s)", type(exc).__name__)
            return None

    def rebuild_vectors(self, *, batch_size: int | None = None) -> dict[str, Any]:
        """Commit each valid batch, stopping if the source changes during remote I/O."""
        with self._lock:
            if self._closed:
                return {"success": False, "embedded": 0, "reason": "store_closed"}
            if self.embedding is None or self._sqlite_vec is None:
                return {"success": False, "embedded": 0, "reason": "embedding_unavailable"}
            size = max(1, min(int(batch_size or getattr(self.embedding, "batch_size", 32) or 32), 256))
            version = self._conn.execute("PRAGMA data_version").fetchone()[0]
            total = self._conn.execute("SELECT count(*) FROM l1_records").fetchone()[0]
            if not total:
                with self._conn:
                    if self._vec_table:
                        self._conn.execute(f"DELETE FROM {self._vec_table}")
                self.needs_reindex = False
                return {"success": True, "embedded": 0,
                        "model_id": self.embedding_meta["model_id"] if self.embedding_meta else None}
            changes = self._conn.total_changes
            self.needs_reindex = True

        embedded = 0
        cursor = None
        try:
            while embedded < total:
                with self._lock:
                    if self._closed:
                        return {"success": False, "embedded": embedded, "total": total, "reason": "store_closed"}
                    where = "WHERE (updated_time,id) > (?,?)" if cursor else ""
                    rows = self._conn.execute(
                        "SELECT rowid,id,updated_time,type,scene_name,content,metadata_json "
                        f"FROM l1_records {where} ORDER BY updated_time,id LIMIT ?",
                        (*(cursor or ()), size),
                    ).fetchall()
                    if (not rows or self._conn.total_changes != changes
                            or self._conn.execute("PRAGMA data_version").fetchone()[0] != version):
                        return {"success": False, "embedded": embedded, "total": total, "reason": "store_changed"}
                cursor = (rows[-1]["updated_time"], rows[-1]["id"])
                atoms = [Atom(row["id"], row["content"], row["type"], 0,
                              scene_name=row["scene_name"] or "", metadata=json.loads(row["metadata_json"] or "{}"))
                         for row in rows]
                vectors = self.embedding.embed_documents([self._atom_embedding_text(a) for a in atoms])
                if len(vectors) != len(atoms):
                    raise EmbeddingError("embedding batch length mismatch")
                with self._lock:
                    if self._closed:
                        return {"success": False, "embedded": embedded, "total": total, "reason": "store_closed"}
                    if self._conn.total_changes != changes:
                        return {"success": False, "embedded": embedded, "total": total, "reason": "store_changed"}
                    if not self._sync_embedding_meta():
                        raise EmbeddingError("embedding index is unavailable")
                    with self._conn:
                        self._conn.execute("BEGIN IMMEDIATE")
                        if self._conn.execute("PRAGMA data_version").fetchone()[0] != version:
                            return {"success": False, "embedded": embedded, "total": total, "reason": "store_changed"}
                        if not embedded:
                            self._conn.execute(f"DELETE FROM {self._vec_table}")
                        for row, vector in zip(rows, vectors):
                            self._insert_vector(row["rowid"], vector)
                    changes = self._conn.total_changes
                    embedded += len(atoms)
                    if embedded == total:
                        self.needs_reindex = False
        except Exception as exc:
            logger.warning("L1 vector rebuild failed at %d/%d (%s)", embedded, total, type(exc).__name__)
            return {"success": False, "embedded": embedded, "total": total, "reason": type(exc).__name__}
        return {"success": True, "embedded": embedded, "model_id": self.embedding_meta["model_id"]}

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
            source_message_ids_json,timestamps_json,valid_from,valid_until,ingested_at,superseded_by,is_ephemeral
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            atom.id, atom.content, atom.type, atom.priority, atom.scene_name, atom.sessionKey, atom.sessionId,
            atom.taskId, atom.teamId, atom.userId, atom.agentId, atom.version,
            atom.timestamps[0] if atom.timestamps else None, min(atom.timestamps, default=None),
            max(atom.timestamps, default=None), atom.createdAt, atom.updatedAt,
            json.dumps(atom.metadata, ensure_ascii=False), json.dumps(atom.source_message_ids), json.dumps(atom.timestamps),
            atom.valid_from, atom.valid_until, atom.ingested_at or atom.createdAt, atom.superseded_by, int(atom.is_ephemeral),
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
        self._require_open()
        vector = self._embed_atom(atom)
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
                self._index_atom(atom, vector, relations)
            self._write_jsonl(atom)
            if expired:
                self._write_jsonl_many(expired, event={"action": "supersede", "reason": reason})
        return atom

    def _index_atom(self, atom: Atom, vector: list[float] | None,
                    relations: Sequence[tuple[str, str]] = ()) -> None:
        """Update all derived indexes inside the caller's locked transaction."""
        # REPLACE can change the rowid, so remove the previous vector first.
        self._remove_indexes(atom.id)
        rowid = self._write_record(atom)
        memory_graph.associate(self._conn, atom, relations)
        fields = (_index_text(atom.content), atom.content, atom.id, atom.type,
                  atom.scene_name, atom.teamId, atom.userId, atom.agentId, atom.sessionId)
        for table in ("l1_fts", "l1_fts_trigram"):
            insert = (f"INSERT INTO {table}(rowid,content,content_original,id,type,scene_name,"
                      "team_id,user_id,agent_id,session_id) VALUES (?,?,?,?,?,?,?,?,?,?)")
            try:
                self._conn.execute(insert, (rowid, *fields))
            except sqlite3.IntegrityError:
                # The old independent FTS sequence may still occupy this slot.
                self._conn.execute(insert, (None, *fields))
        if vector is not None:
            self._insert_vector(rowid, vector)
        elif self._vec_table:
            self.needs_reindex = True

    def upsert_many(self, atoms: Sequence[Atom]) -> list[Atom]:
        """Append and index a batch, embedding all Atom texts in one call."""
        values = list(atoms)
        if not values:
            return []
        self._require_open()
        vectors_per_atom: list[list[float] | None] = [None] * len(values)
        if self.embedding is not None and self._sqlite_vec:
            try:
                vectors = self.embedding.embed_documents([self._atom_embedding_text(atom) for atom in values])
                if len(vectors) != len(values):
                    raise EmbeddingError("embedding batch length mismatch")
                self._sync_embedding_meta()
                if not self.embedding_meta or self._vec_table is None:
                    raise EmbeddingError("embedding index is unavailable")
                vectors_per_atom = [_normalize_embedding(vector, int(self.embedding_meta["dimensions"])) for vector in vectors]
            except Exception as exc:
                logger.warning("L1 batch embedding failed; retaining metadata/FTS (%s)", type(exc).__name__)
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                for atom, vector in zip(values, vectors_per_atom):
                    self._index_atom(atom, vector)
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
                    source_message_ids=source_ids, metadata=json.loads(row["metadata_json"] or "{}"), timestamps=timestamps,
                    createdAt=row["created_time"], updatedAt=row["updated_time"], version=row["version"], sessionKey=row["session_key"] or "",
                    sessionId=row["session_id"] or "", taskId=row["task_id"] or "", teamId=row["team_id"] or "", userId=row["user_id"] or "", agentId=row["agent_id"] or "",
                    valid_from=row["valid_from"], valid_until=row["valid_until"],
                    ingested_at=row["ingested_at"] or row["created_time"],
                    superseded_by=row["superseded_by"], is_ephemeral=bool(row["is_ephemeral"]))

    def _search_fts(self, query: str, *, limit: int = 5, team_id: str = "", user_id: str = "", agent_id: str = "", session_id: str | None = "", task_id: str = "", types: Iterable[str] | None = None, exact_scope: bool = False, valid_at: str | None = None) -> list[Atom]:
        terms = fts_terms(query)
        if not terms:
            return []
        indexed_terms = list(terms)
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in indexed_terms)
        clauses, params = ["l1_fts MATCH ?"], [match]
        for col, val in (("team_id", team_id), ("user_id", user_id), ("agent_id", agent_id), ("session_id", session_id), ("task_id", task_id)):
            if val or (exact_scope and val is not None):
                clauses.append(f"l1_records.{col}=?"); params.append(val)
        if types:
            vals = list(types); clauses.append("l1_records.type IN (%s)" % ",".join("?" for _ in vals)); params.extend(vals)
        if valid_at:
            clause, bounds = _validity_clause("l1_records", valid_at)
            clauses.append(clause)
            params.extend(bounds)
        has_cjk = any(any("\u3400" <= c <= "\u9fff" for c in term) for term in terms)
        short_cjk = has_cjk and any(len(term) < 3 for term in terms)
        if short_cjk:
            like_clauses = clauses[1:]
            like_params = params[1:]
            like_clauses.append("(" + " OR ".join("l1_records.content LIKE ?" for _ in terms) + ")")
            like_params.extend(f"%{term}%" for term in terms)
            rows = self._conn.execute(
                "SELECT l1_records.* FROM l1_records WHERE " + " AND ".join(like_clauses) +
                " ORDER BY updated_time DESC LIMIT ?",
                (*like_params, max(1, min(int(limit), 50))),
            ).fetchall()
        else:
            table = "l1_fts_trigram" if has_cjk else "l1_fts"
            clauses[0] = f"{table} MATCH ?"
            rows = self._conn.execute("SELECT l1_records.* FROM " + table + " JOIN l1_records ON l1_records.id=" + table + ".id WHERE " + " AND ".join(clauses) + " ORDER BY bm25(" + table + ") LIMIT ?", (*params, max(1, min(int(limit), 50)))).fetchall()
            if not rows and has_cjk:
                # Unicode fallback for natural-language CJK queries whose
                # characters are separated by words not represented in the
                # trigram index.  This remains a scoped SQLite query.
                like_clauses = clauses[1:]
                like_params = params[1:]
                like_clauses.append("(" + " OR ".join("l1_records.content LIKE ?" for _ in terms) + ")")
                like_params.extend(f"%{term}%" for term in terms)
                rows = self._conn.execute(
                    "SELECT l1_records.* FROM l1_records WHERE " + " AND ".join(like_clauses) +
                    " ORDER BY updated_time DESC LIMIT ?",
                    (*like_params, max(1, min(int(limit), 50))),
                ).fetchall()
        return self._rows(rows)

    def _search_vector(self, query: str, *, limit: int = 5, team_id: str = "", user_id: str = "", agent_id: str = "", session_id: str | None = "", task_id: str = "", types: Iterable[str] | None = None, exact_scope: bool = False, valid_at: str | None = None) -> list[tuple[Atom, float]]:
        """Return cosine-ranked Atom candidates from the active L1 vectors."""
        if self.embedding is None or self._sqlite_vec is None:
            return []
        try:
            query_vector = self.embedding.embed_query(query)
            with self._lock:
                if self._closed or not self._sync_embedding_meta():
                    return []
                dimensions = int(self.embedding_meta["dimensions"])
            query_vector = _normalize_embedding(query_vector, dimensions)
        except Exception as exc:
            logger.debug("L1 vector query unavailable (%s)", type(exc).__name__)
            return []
        requested = max(1, min(int(limit), 50))
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("r.team_id", team_id),
            ("r.user_id", user_id),
            ("r.agent_id", agent_id),
            ("r.session_id", session_id),
            ("r.task_id", task_id),
        ):
            if value or (exact_scope and value is not None):
                clauses.append(f"{column}=?")
                params.append(value)
        if types:
            values = list(types)
            clauses.append("r.type IN (%s)" % ",".join("?" for _ in values))
            params.extend(values)

        if valid_at:
            clause, bounds = _validity_clause("r", valid_at)
            clauses.append(clause)
            params.extend(bounds)

        # Constrain rowids inside the KNN query, not after ranking. Otherwise
        # another tenant can fill the candidate window even with no data leak.
        scope = (" AND rowid IN (SELECT r.rowid FROM l1_records r WHERE "
                 + " AND ".join(clauses) + ")") if clauses else ""
        sql = (
            "SELECT r.*,v.distance FROM ("
            f"SELECT rowid,distance FROM {self._vec_table} "
            "WHERE embedding MATCH ? AND k=?" + scope + " ORDER BY distance"
            ") v JOIN l1_records r ON r.rowid=v.rowid ORDER BY v.distance,r.id"
        )
        try:
            with self._lock:
                if self._closed:
                    return []
                rows = self._conn.execute(
                    sql, (self._sqlite_vec.serialize(query_vector), requested, *params),
                ).fetchall()
                return [(atom, 1.0 - float(row["distance"])) for atom, row in zip(self._rows(rows), rows)]
        except sqlite3.DatabaseError as exc:
            logger.debug("sqlite-vec L1 query failed; using FTS-only recall (%s)", type(exc).__name__)
        return []

    def duplicate_candidates(self, *, team_id: str, agent_id: str, user_id: str,
                             task_id: str) -> dict[str, Any]:
        """Compare at most 256 recent active indexed Atoms without embedding or writing."""
        with self._lock:
            if self._closed or not self._vec_table or not self._sqlite_vec:
                return {'status': 'vector_unavailable', 'pairs': [], 'scanned': 0, 'truncated': False}
            active, bounds = _validity_clause('r', utc_iso())
            try:
                rows = self._conn.execute(f'''
                    WITH candidates AS MATERIALIZED (
                        SELECT r.id, r.type, v.embedding FROM l1_records r
                        JOIN {self._vec_table} v ON v.rowid=r.rowid
                        WHERE r.team_id=? AND r.agent_id=? AND r.user_id=? AND r.task_id=?
                          AND r.superseded_by IS NULL AND {active}
                        ORDER BY r.updated_time DESC, r.id LIMIT 257
                    ), sample AS MATERIALIZED (SELECT * FROM candidates LIMIT 256),
                    scores AS MATERIALIZED (
                        SELECT a.id AS first, b.id AS second,
                               1.0-vec_distance_cosine(a.embedding,b.embedding) AS similarity
                        FROM sample a JOIN sample b ON a.id < b.id AND a.type=b.type
                    )
                    SELECT first,second,similarity,(SELECT count(*) FROM candidates) AS total
                    FROM scores WHERE similarity > 0.92
                    UNION ALL SELECT NULL,NULL,NULL,count(*) FROM candidates
                    ORDER BY similarity DESC,first,second LIMIT 101
                ''', (team_id, agent_id, user_id, task_id, *bounds)).fetchall()
            except sqlite3.DatabaseError:
                logger.debug('Offline duplicate candidate scan unavailable', exc_info=True)
                return {'status': 'vector_unavailable', 'pairs': [], 'scanned': 0, 'truncated': False}
            total = int(rows[0]['total'])
            pairs = [{'atom_ids': [row['first'], row['second']], 'similarity': row['similarity']}
                     for row in rows[:100] if row['first'] is not None]
            return {'status': 'review' if pairs else 'no_candidates', 'pairs': pairs,
                    'scanned': min(total, 256), 'truncated': total > 256 or rows[-1]['first'] is not None}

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

    def search_scored(
        self, query: str, *, limit: int | None = None, mode: str | None = None,
        team_id: str = "", user_id: str = "", agent_id: str = "",
        session_id: str | None = "", task_id: str = "", types: Iterable[str] | None = None,
        exact_scope: bool = False, score_threshold: float | None = None,
        as_of: str | None = None, include_superseded: bool = False, multi_hop: bool = False,
    ) -> list[tuple[Atom, dict[str, Any]]]:
        """Fuse scoped candidates; a lexical hit is not gated by cosine score."""
        if self._closed or not query.strip():
            return []
        requested = self.retrieval_limit(limit)
        pool = max(requested, min(50, int(self.retrieval.get("candidate_k", 20))))
        mode = str(mode or self.retrieval.get("mode", "hybrid")).lower()
        threshold = float(self.retrieval.get("score_threshold", 0.5) if score_threshold is None else score_threshold)
        scope = dict(team_id=team_id, user_id=user_id, agent_id=agent_id, session_id=session_id,
                     task_id=task_id, types=tuple(types or ()), exact_scope=exact_scope,
                     valid_at=normalize_validity_time(as_of) if as_of else (None if include_superseded else utc_iso()))
        lexical = []
        if mode not in {"vector", "vector_only"}:
            with self._lock:
                if self._closed:
                    return []
                lexical = self._search_fts(query, limit=pool, **scope)
        # Don't hold the SQLite lock across a potentially remote embedding call.
        vector = [] if mode in {"fts", "lexical", "fts_only"} else self._search_vector(query, limit=pool, **scope)
        lexical_ranks = {atom.id: rank for rank, atom in enumerate(lexical, 1)}
        vector_scores = {atom.id: score for atom, score in vector}
        qualified = [atom for atom, score in vector if score >= threshold]
        vector_ranks = {atom.id: rank for rank, atom in enumerate(qualified, 1)}
        candidates = {atom.id: atom for atom in lexical}
        candidates.update((atom.id, atom) for atom in qualified)
        now = datetime.now(timezone.utc)
        scored = []
        for atom in candidates.values():
            lexical_rank = lexical_ranks.get(atom.id)
            vector_rank = vector_ranks.get(atom.id)
            vector_score = vector_scores.get(atom.id)
            rrf = 0.85 / (60 + lexical_rank) if lexical_rank is not None else 0.0
            if vector_rank is not None:
                rrf += 1.0 / (60 + vector_rank)
            freshness = 0.0
            try:
                updated = datetime.fromisoformat(atom.updatedAt.replace("Z", "+00:00"))
                if updated.tzinfo is None:
                    updated = updated.replace(tzinfo=timezone.utc)
                age_days = max(0.0, (now - updated).total_seconds() / 86400)
                half_life = 180 if atom.type in {"instruction", "persona"} else 30
                freshness = 2 ** (-age_days / half_life)
            except ValueError:
                pass
            priority = 1.0 if atom.priority == -1 else max(0, min(100, atom.priority)) / 100
            final = rrf * (1 + 0.06 * freshness + 0.06 * priority)
            scored.append((atom, {"lexical_rank": lexical_rank, "vector_score": vector_score,
                                  "final_score": final}))
        ranked = sorted(scored, key=lambda hit: (-hit[1]["final_score"], hit[0].id))[:requested]
        if not multi_hop or not ranked or requested < 2:
            return ranked
        valid_at = scope["valid_at"] or utc_iso()
        seed_scopes = {(a.teamId, a.userId, a.agentId, a.taskId) for a, _ in ranked}

        def allowed(row):
            if (row["team_id"], row["user_id"], row["agent_id"], row["task_id"]) not in seed_scopes:
                return None
            if (session_id or (exact_scope and session_id is not None)) and row["session_id"] != session_id:
                return None
            if scope["types"] and row["type"] not in scope["types"]:
                return None
            atom = self._row(row, entities=[])
            return atom if scope["valid_at"] is None or atom.active_at(valid_at) else None

        with self._lock:
            if self._closed:
                return ranked
            expanded = memory_graph.expand(self._conn, {a.id: a for a, _ in ranked}, allowed, valid_at)
            if expanded:
                atom, score = expanded[0]
                atom.entities = self._load_entities_map([atom.id]).get(atom.id, [])
                return [*ranked[:requested - 1], (atom, {"graph_score": score, "final_score": score})]
        return ranked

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
        vector = self._embed_atom(atom)
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if self.get(record_id) != current:
                    raise RuntimeError("Atom changed during atomic_update")
                self._index_atom(atom, vector)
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
