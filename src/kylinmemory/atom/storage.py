"""SQLite storage and indexes for L1 memories."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from kylinmemory.atom.models import ALLOWED_METADATA, ATOM_TYPES, Atom, distinct_keywords
from kylinmemory.common.config import get_hermes_home
from kylinmemory.common.scope import SCOPE_SQL, ensure_scope
from kylinmemory.common.sqlite import apply_wal_with_fallback
from kylinmemory.common.timestamps import calendar_zone, event_calendar_date, utc_iso
from kylinmemory.retrieval import graph as memory_graph
from kylinmemory.retrieval.engine import RetrievalEngine
from kylinmemory.retrieval.tokenizer import bigrams, index_text, jaccard_similarity, needs_reindex
from kylinmemory.scene import links as event_links
from kylinmemory.user_profile.schema import PROFILE_GROUPS


_SQLITE_IN_CHUNK = 500


class StaleCandidate(RuntimeError):
    """A conflict target changed while the model was deciding what to do."""


def _validity_clause(table: str, at: str) -> tuple[str, tuple[str, str]]:
    return (f"(julianday(COALESCE({table}.valid_from,{table}.created_time)) <= julianday(?) "
            f"AND ({table}.valid_until IS NULL OR julianday({table}.valid_until) > julianday(?)))", (at, at))


class AtomStore:
    """Durable L1 memory store backed by SQLite."""

    def __init__(self, root: str | Path | None = None, *, db_name: str = "memory.db",
                 embedding: Mapping[str, Any] | None = None,
                 l0_db=None, extra_channels=(), assist_fn=None, main_runtime=None, timezone_name=None,
                 retrieval: Mapping[str, Any] | None = None):
        self.calendar_zone = calendar_zone(timezone_name)
        self.retrieval = retrieval if retrieval is not None else {}
        self.root = Path(root or get_hermes_home())
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / db_name
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        zone = self.calendar_zone
        self._conn.create_function("event_day", 1, lambda stamp: event_calendar_date(stamp, zone),
                                   deterministic=True)
        self._conn.execute("PRAGMA foreign_keys=ON")
        if apply_wal_with_fallback(self._conn, db_label=self.db_path.name) == "wal":
            # L1 sorts and graph reads only. Keep the existing durability level.
            self._conn.execute("PRAGMA temp_store=MEMORY")
            self._conn.execute("PRAGMA cache_size=-32000")
            self._conn.execute("PRAGMA mmap_size=134217728")
        self._conn.executescript(SCOPE_SQL + """
        CREATE TABLE IF NOT EXISTS l1_records (
          id TEXT PRIMARY KEY, content TEXT NOT NULL, type TEXT NOT NULL,
          priority INTEGER NOT NULL, scene_name TEXT,
          scope_id INTEGER NOT NULL REFERENCES l1_scopes(scope_id),
          created_time TEXT NOT NULL, updated_time TEXT NOT NULL,
          metadata_json TEXT, keywords_json TEXT,
          event_start TEXT, event_end TEXT, valid_from TEXT, valid_until TEXT,
          superseded_by TEXT, is_ephemeral INTEGER NOT NULL DEFAULT 0, forgotten INTEGER
        );
        CREATE VIEW IF NOT EXISTS l1_scoped_records AS
          SELECT r.rowid AS record_rowid,r.*,s.team_id,s.user_id,s.agent_id,s.task_id
          FROM l1_records r JOIN l1_scopes s USING(scope_id);
        CREATE TABLE IF NOT EXISTS l3_pending (
          atom_id TEXT PRIMARY KEY REFERENCES l1_records(id) ON DELETE CASCADE,
          profile_group TEXT NOT NULL, failures INTEGER NOT NULL DEFAULT 0
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS l1_sources (
          atom_id TEXT, message_id INTEGER, link_kind TEXT, PRIMARY KEY(atom_id,message_id)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS l1_hidden_sources (
          message_id INTEGER NOT NULL, scope_id INTEGER NOT NULL REFERENCES l1_scopes(scope_id),
          PRIMARY KEY(scope_id, message_id)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS idx_l1_sources_msg ON l1_sources(message_id);
        CREATE INDEX IF NOT EXISTS idx_l1_valid_start ON l1_records(coalesce(valid_from,created_time));
        CREATE INDEX IF NOT EXISTS idx_l1_valid_until ON l1_records(valid_until) WHERE valid_until IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_l1_scene_recent
          ON l1_records(scene_name,scope_id,updated_time DESC,id);
        CREATE INDEX IF NOT EXISTS idx_l1_updated ON l1_records(updated_time, id);
        CREATE INDEX IF NOT EXISTS idx_l1_scope ON l1_records(scope_id,updated_time);
        """)
        self._conn.executescript(memory_graph.SCHEMA + event_links.SCHEMA)
        self._conn.commit()
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            if not any(row["name"] == "failures" for row in self._conn.execute("PRAGMA table_info(l3_pending)")):
                self._conn.execute("ALTER TABLE l3_pending ADD COLUMN failures INTEGER NOT NULL DEFAULT 0")
            if not any(row["name"] == "forgotten" for row in self._conn.execute("PRAGMA table_info(l1_records)")):
                self._conn.execute("ALTER TABLE l1_records ADD COLUMN forgotten INTEGER")
            if not any(row["name"] == "link_kind" for row in self._conn.execute("PRAGMA table_info(l1_sources)")):
                self._conn.execute("ALTER TABLE l1_sources ADD COLUMN link_kind TEXT")
            memory_graph.backfill_entity_stats(self._conn)
            self._migrate_search()
        self._scope_versions = {}
        self._revision = 0
        self.profile_queue_enabled = True
        self.profile_owner = None
        self.scene_callback = None
        self.l0_db = l0_db
        self.engine = RetrievalEngine(self, extra_channels, assist_fn, main_runtime)

    def _migrate_search(self):
        """Rebuild the full-text index if missing or its tokenizer changed."""
        db = self._conn
        if not needs_reindex(db, 'l1', revision=4) and self._table_exists('l1_fts'):
            return
        db.execute("DROP TABLE IF EXISTS l1_fts")
        # Newer SQLite can discard the redundant text while supporting normal DELETE.
        options = ", content='', contentless_delete=1" if sqlite3.sqlite_version_info >= (3, 43) else ""
        db.execute("CREATE VIRTUAL TABLE l1_fts USING fts5(entities, keywords, scene_name, content,"
                   f" tokenize='porter unicode61'{options})")
        cursor = db.execute("SELECT * FROM l1_scoped_records")
        while rows := cursor.fetchmany(256):
            for row, atom in zip(rows, self._rows(rows)):
                self._project(row['record_rowid'], atom)

    def _project(self, rowid, atom):
        fields = (' '.join(atom.entities), ' '.join(atom.keywords), atom.scene_name, atom.content)
        # Porter handles inflections once. Adding manual stems would inflate BM25 term frequencies.
        self._conn.execute("INSERT INTO l1_fts(rowid, entities, keywords, scene_name, content) VALUES (?,?,?,?,?)",
                           (rowid, *(index_text(field, stem=False) for field in fields)))

    def _remove_fts_and_sources(self, record_id: str) -> int | None:
        row = self._conn.execute(
            "SELECT record_rowid,scope_id,team_id,user_id,agent_id,task_id FROM l1_scoped_records WHERE id=?",
            (record_id,),
        ).fetchone()
        if row is None:
            return None
        self._changed(tuple(row[2:]))
        self._conn.execute("DELETE FROM l1_fts WHERE rowid=?", (row["record_rowid"],))
        self._conn.execute("DELETE FROM l1_sources WHERE atom_id=?", (record_id,))
        return row["scope_id"]

    def _scope_for_write(self, atom: Atom) -> int:
        """Called inside BEGIN IMMEDIATE, so another writer cannot insert between statements."""
        values = (atom.teamId, atom.userId, atom.agentId, atom.taskId)
        return ensure_scope(self._conn, values)

    def _prune_scope(self, scope_id: int) -> None:
        self._conn.execute("""
            DELETE FROM l1_scopes WHERE scope_id=?
            AND NOT EXISTS (SELECT 1 FROM l1_records WHERE scope_id=?)
            AND NOT EXISTS (SELECT 1 FROM sessions WHERE scope_id=?)
            AND NOT EXISTS (SELECT 1 FROM l1_hidden_sources WHERE scope_id=?)
        """, (scope_id, scope_id, scope_id, scope_id))

    def _changed(self, scope):
        # Track only scopes that have been read. Eviction creates a fresh revision.
        self._revision += 1
        if scope in self._scope_versions:
            self._scope_versions[scope] = self._revision

    def cache_version(self, scope=None):
        with self._lock:
            if self._closed:
                return None
            local = self._conn.total_changes
            if scope is not None:
                if scope not in self._scope_versions:
                    if len(self._scope_versions) >= 256:
                        self._scope_versions.pop(next(iter(self._scope_versions)))
                    self._revision += 1
                    self._scope_versions[scope] = self._revision
                local = self._scope_versions[scope]
            return local, self._conn.execute("PRAGMA data_version").fetchone()[0]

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

    def _write_record(self, atom: Atom, scope_id: int) -> int:
        if atom.type not in ATOM_TYPES:
            raise ValueError(f"unsupported atom type: {atom.type}")
        if atom.metadata:
            system_keys = {"promoted_from", "promoted_from_task", "promoted_from_agent"}
            if set(atom.metadata) - ALLOWED_METADATA[atom.type] - system_keys:
                raise ValueError("unknown atom metadata")
        inserted = self._conn.execute("""INSERT OR REPLACE INTO l1_records (
            id,content,type,priority,scene_name,scope_id,
            event_start,event_end,created_time,updated_time,metadata_json,
            valid_from,valid_until,superseded_by,is_ephemeral,keywords_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            atom.id, atom.content, atom.type, atom.priority, atom.scene_name, scope_id,
            atom.event_start, atom.event_end, atom.createdAt, atom.updatedAt,
            json.dumps(atom.metadata, ensure_ascii=False) if atom.metadata else None,
            atom.valid_from, atom.valid_until, atom.superseded_by, int(atom.is_ephemeral), json.dumps(atom.keywords, ensure_ascii=False) if atom.keywords else None,
        ))
        self._changed((atom.teamId, atom.userId, atom.agentId, atom.taskId))
        links = dict(atom._source_links)
        self._conn.executemany("INSERT OR IGNORE INTO l1_sources(atom_id,message_id,link_kind) VALUES (?,?,?)",
                               ((atom.id, mid, links.get(mid)) for mid in atom.source_message_ids))
        return inserted.lastrowid

    def _expire(self, record_id: str, at: str, replacement: str | None) -> bool:
        changed = self._conn.execute(
            """UPDATE l1_records SET valid_until=?,superseded_by=?,forgotten=? WHERE id=?
               AND (valid_until IS NULL OR julianday(valid_until)>julianday(?))""",
            (at, replacement, 1 if replacement is None else None, record_id, at),
        ).rowcount
        if changed:
            self._conn.execute("DELETE FROM l3_pending WHERE atom_id=?", (record_id,))
            scope = self._conn.execute(
                "SELECT team_id,user_id,agent_id,task_id FROM l1_scoped_records WHERE id=?", (record_id,)
            ).fetchone()
            self._changed(tuple(scope))
        return bool(changed)

    def expire(self, record_id: str, *, reason: str = "") -> bool:
        with self._lock:
            if self._closed:
                return False
            with self._conn:
                expired = self._expire(record_id, utc_iso(), None)
                if expired:
                    event_links.relink(self._conn, record_id)
        if expired:
            self._notify_change(forgotten=[record_id])
        return expired

    def explicitly_forgotten(self, user_id, ids):
        if not ids:
            return set()
        with self._lock:
            self._require_open()
            return {row[0] for row in self._conn.execute("""
                SELECT id FROM l1_scoped_records WHERE forgotten=1 AND user_id=?
                AND id IN (SELECT value FROM json_each(?))
            """, (user_id, json.dumps(list(ids))))}

    def _notify_change(self, *, replaced=(), **changes):
        # Always run after committing and releasing the SQLite writer lock.
        if self.scene_callback:
            try:
                self.scene_callback(replaced=replaced, **changes)
            except Exception:
                logging.getLogger(__name__).warning("L2 scheduling deferred", exc_info=True)
        if self.profile_owner and self.profile_queue_enabled:
            self.profile_owner.sync_links(**changes)

    def _pending_groups(self, atom, ids):
        groups = set()
        for mid in ids:
            row = self._conn.execute("""
                SELECT q.profile_group FROM l1_scoped_records r JOIN l3_pending q ON r.id=q.atom_id
                WHERE r.id=? AND team_id=? AND user_id=? AND agent_id=? AND task_id=?
            """, (mid, atom.teamId, atom.userId, atom.agentId, atom.taskId)).fetchone()
            if row:
                groups.update(row[0].split(","))
        return groups

    def _enqueue_profile(self, atom, groups):
        if not self.profile_queue_enabled or atom.is_ephemeral or atom.superseded_by:
            return
        route = ",".join(sorted(PROFILE_GROUPS.intersection(groups)))
        if route and atom.source_message_ids:
            self._conn.execute("INSERT OR REPLACE INTO l3_pending(atom_id,profile_group) VALUES (?,?)",
                               (atom.id, route))

    def queue_profile_rebuild(self, rows):
        """One queue row per source, even for merges involving multiple groups."""
        if not rows:
            return
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            for atom, groups in rows:
                if self.get(atom.id) != atom:
                    raise RuntimeError("L1 changed while reconciling profile")
                pending = self._pending_groups(atom, [atom.id])
                if not groups <= pending:
                    self._enqueue_profile(atom, groups | pending)

    def pending_profile(self, *, team_id, user_id, agent_id, task_id=""):
        """Read a scoped snapshot. Its L1 timestamps protect new confirmations during ACK."""
        now = utc_iso()
        active, bounds = _validity_clause("r", now)
        with self._lock:
            self._require_open()
            return [dict(row) for row in self._conn.execute(f"""
                SELECT r.id, r.content, r.updated_time, q.profile_group, q.failures,
                       r.superseded_by IS NOT NULL OR r.is_ephemeral OR
                       julianday(r.valid_until)<=julianday(?) AS expired
                FROM l3_pending q JOIN l1_scoped_records r ON r.id=q.atom_id
                WHERE team_id=? AND user_id=? AND agent_id=? AND task_id=?
                  AND ({active} OR julianday(r.valid_until)<=julianday(?))
                ORDER BY r.updated_time, r.record_rowid
            """, (now, team_id, user_id, agent_id, task_id, *bounds, now))]

    def acknowledge_profile(self, snapshot, *, failed=(), protected=(), attempts=None):
        if not snapshot:
            return
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            for mid, group, updated in snapshot:
                prior = (attempts or {}).get(mid)
                where = """WHERE atom_id=? AND profile_group=?
                    AND EXISTS (SELECT 1 FROM l1_records WHERE id=atom_id AND updated_time=?)
                    AND (? IS NULL OR failures=?)"""
                args = (mid, group, updated, prior, prior)
                if mid in failed:
                    if "boundaries" in group.split(",") or mid in protected or prior is None or prior < 2:
                        self._conn.execute("UPDATE l3_pending SET failures=failures+1 " + where, args)
                        continue
                removed = self._conn.execute("DELETE FROM l3_pending " + where, args)
                if mid in failed and removed.rowcount:
                    logging.getLogger(__name__).warning("L3 retry limit reached for atom %s; L1 retained", mid)

    def matches_active(self, expected: Atom, at: str) -> bool:
        # Both indexes return sorted, unique values. Normalize newly written
        # snapshots too so an ordering difference cannot invalidate the match.
        return (not expected.superseded_by and expected.active_at(at)
                and self.get(expected.id) == replace(expected, entities=sorted(set(expected.entities)),
                                                    source_message_ids=sorted(set(expected.source_message_ids))))

    def upsert(self, atom: Atom, *, profile_group: str = "", replace_ids: Sequence[str] = (),
               relations: Sequence[tuple[str, str]] = (), reason: str = "",
               expected: Atom | None = None, merge: bool = False) -> Atom:
        if merge and expected is None:
            raise ValueError("Merging evidence requires a single verified predecessor")
        if merge and self.l0_db:
            direct = set(expected.source_message_ids) - {mid for mid, _ in expected._source_links}
            if not (self.l0_db.valid_source_group(expected, direct)
                    and self.l0_db.valid_source_group(atom, atom.source_message_ids)):
                # Never turn an ambiguous legacy extraction into trusted
                # cross-session evidence. Read L0 before taking the write lock.
                raise StaleCandidate(expected.id)
        targets = [mid for mid in replace_ids if mid != atom.id]
        routed = isinstance(profile_group, str) and profile_group in PROFILE_GROUPS
        snapshot = (self.profile_owner.group_snapshot(atom.userId)
                    if targets and routed and self.profile_owner else None)
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                now = utc_iso()
                if expected is not None and (
                    targets != [expected.id] or not self.matches_active(expected, now)
                    or (atom.teamId, atom.userId, atom.agentId, atom.taskId) !=
                       (expected.teamId, expected.userId, expected.agentId, expected.taskId)
                ):
                    raise StaleCandidate(expected.id)
                groups = self._pending_groups(atom, replace_ids)
                if routed:
                    # Only a metadata check under the writer lock. Stale snapshots
                    # cannot suppress a queue entry, even after waiting on another writer.
                    redundant = snapshot and snapshot.current() and any(
                        profile_group in snapshot.groups.get(old.id, ()) and old.content == atom.content and
                        (old.teamId, old.userId, old.agentId, old.taskId) ==
                        (atom.teamId, atom.userId, atom.agentId, atom.taskId)
                        for old in self.get_many(targets))
                    if not redundant:
                        groups.add(profile_group)
                replaced = [mid for mid in targets if self._expire(mid, now, atom.id)]
                if expected is not None and not replaced:
                    raise StaleCandidate(expected.id)
                if merge:
                    # The model's five-entity extraction budget applies per
                    # input, not to the union of two already validated sets.
                    atom = replace(atom,
                        entities=sorted(set(atom.entities) | set(expected.entities)),
                        keywords=[*atom.keywords, *expected.keywords],
                        source_message_ids=sorted(set(atom.source_message_ids) | set(expected.source_message_ids)),
                        _source_links=tuple((mid, "merge") for mid in sorted(set(expected.source_message_ids))),
                    )
                edited = self._index_atom(atom, relations, groups)
                for mid in replaced:
                    event_links.relink(self._conn, mid, atom.id)
                    if merge:
                        memory_graph.inherit_edges(self._conn, mid, atom.id, now)
        if targets or edited:
            self._notify_change(replaced=targets, changed=[atom.id] if edited else ())
        return atom

    def _index_atom(self, atom: Atom, relations=(), groups=()):
        # Callers can change entities after constructing the Atom.
        if atom.keywords:
            atom.keywords = distinct_keywords(atom.keywords, atom.entities)
        previous = self._remove_fts_and_sources(atom.id)
        prior = self.get(atom.id) if previous is not None else None
        scope_id = self._scope_for_write(atom)
        # INSERT OR REPLACE cascades to the queue, so retain pending routing on same-scope edits.
        if previous == scope_id:
            groups = set(groups) | self._pending_groups(atom, [atom.id])
        rowid = self._write_record(atom, scope_id)
        self._enqueue_profile(atom, groups)
        moved = previous is not None and previous != scope_id
        if moved:
            self._conn.execute("DELETE FROM l1_edges WHERE src_id=? OR dst_id=?", (atom.id, atom.id))
        memory_graph.associate(self._conn, atom, relations, scope_id)
        if prior and (moved or prior.scene_name != atom.scene_name):
            event_links.relink(self._conn, atom.id, None if moved else atom.id)
        if moved:
            self._prune_scope(previous)
        self._project(rowid, atom)
        return prior is not None and (moved or prior.content != atom.content)

    def link_batch(self, edges: Sequence[tuple[Atom, Atom, str]]) -> None:
        """Publish validated local edges only after both endpoints are durable."""
        if not edges:
            return
        with self._lock, self._conn as db:
            self._require_open()
            db.execute("BEGIN IMMEDIATE")
            now = utc_iso()
            active, bounds = _validity_clause("r", now)
            ids = sorted({a.id for src, dst, _ in edges for a in (src, dst)})
            live = {r["id"]: r for r in db.execute(f"""
                SELECT r.id,r.content,r.team_id,r.user_id,r.agent_id,r.task_id
                FROM l1_scoped_records r WHERE r.id IN (SELECT value FROM json_each(?))
                AND r.superseded_by IS NULL AND r.forgotten IS NOT 1 AND {active}
            """, (json.dumps(ids), *bounds))}

            def scope(atom):
                return atom.teamId, atom.userId, atom.agentId, atom.taskId

            def unchanged(atom):
                row = live.get(atom.id)
                return row is not None and row[1:] == (atom.content, *scope(atom))

            for src, dst, kind in edges:
                if (kind not in memory_graph.RELATIONS or src.id == dst.id or scope(src) != scope(dst)
                        or not unchanged(src) or not unchanged(dst)):
                    continue
                change = db.execute("INSERT OR IGNORE INTO l1_edges VALUES (?,?,?,1.0,?)",
                                    (src.id, dst.id, kind, now))
                if change.rowcount:
                    self._changed(scope(src))

    def upsert_many(self, atoms: Sequence[Atom]) -> list[Atom]:
        """Store and index a batch, within one transaction."""
        values = list(atoms)
        if not values:
            return []
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                edited = [atom.id for atom in values if self._index_atom(atom)]
        if edited:
            self._notify_change(changed=edited)
        return values

    def count_atoms(self, *, team_id: str, agent_id: str, user_id: str, task_id: str | None = None) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self._conn.execute(
                "SELECT COUNT(*) FROM l1_scoped_records WHERE team_id=? AND agent_id=? AND user_id=?"
                + (" AND task_id=?" if task_id is not None else ""),
                (team_id, agent_id, user_id) if task_id is None else (team_id, agent_id, user_id, task_id),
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
                "SELECT COUNT(*) FROM l1_scoped_records "
                "WHERE team_id=? AND agent_id=? AND user_id=? AND task_id=? "
                "AND is_ephemeral=1 AND julianday(valid_until)<julianday(?)",
                (team_id, agent_id, user_id, task_id, cutoff_iso),
            ).fetchone()
            return int(row[0]) if row else 0

    def get(self, record_id: str) -> Atom | None:
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute("SELECT * FROM l1_scoped_records WHERE id=?", (record_id,)).fetchone()
            return self._row(row) if row else None

    def get_many(self, record_ids: Sequence[str], *, require_open=False) -> list[Atom]:
        """Return current Atom rows for the requested IDs in stable ID order."""
        ids = sorted({str(record_id) for record_id in record_ids if record_id})
        if not ids:
            return []
        with self._lock:
            if require_open:
                self._require_open()
            if self._closed:
                return []
            result: list[Atom] = []
            for start in range(0, len(ids), _SQLITE_IN_CHUNK):
                batch = ids[start : start + _SQLITE_IN_CHUNK]
                rows = self._conn.execute(
                    "SELECT * FROM l1_scoped_records WHERE id IN (%s) ORDER BY id"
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
                "SELECT * FROM l1_scoped_records WHERE "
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

    def _load_sources_map(self, ids: Sequence[str]) -> dict[str, list[tuple[int, str | None]]]:
        sources: dict[str, list[tuple[int, str | None]]] = {}
        for start in range(0, len(ids), _SQLITE_IN_CHUNK):
            chunk = ids[start : start + _SQLITE_IN_CHUNK]
            marks = ",".join("?" for _ in chunk)
            for atom_id, mid, kind in self._conn.execute(
                f"SELECT atom_id,message_id,link_kind FROM l1_sources WHERE atom_id IN ({marks}) "
                "ORDER BY atom_id,message_id", chunk
            ):
                sources.setdefault(atom_id, []).append((mid, kind))
        return sources

    def _rows(self, rows: Sequence[sqlite3.Row]) -> list[Atom]:
        ids = [row["id"] for row in rows]
        entities = self._load_entities_map(ids)
        sources = self._load_sources_map(ids)
        return [self._row(row, entities=entities.get(row["id"], []),
                          sources=sources.get(row["id"], [])) for row in rows]

    def _row(self, row: sqlite3.Row, *, entities: list[str] | None = None,
             sources: list[tuple[int, str | None]] | None = None) -> Atom:
        if sources is None:
            sources = self._load_sources_map([row["id"]]).get(row["id"], [])
        if entities is None:
            entities = self._load_entities_map([row["id"]]).get(row["id"], [])
        return Atom(id=row["id"], entities=entities, content=row["content"], type=row["type"], priority=row["priority"], scene_name=row["scene_name"] or "",
                    keywords=json.loads(row["keywords_json"] or "[]"), metadata=json.loads(row["metadata_json"] or "{}"),
                    source_message_ids=[mid for mid, _ in sources],
                    _source_links=tuple((mid, kind) for mid, kind in sources if kind),
                    event_start=row["event_start"], event_end=row["event_end"],
                    createdAt=row["created_time"], updatedAt=row["updated_time"],
                    taskId=row["task_id"] or "", teamId=row["team_id"] or "", userId=row["user_id"] or "", agentId=row["agent_id"] or "",
                    valid_from=row["valid_from"], valid_until=row["valid_until"],
                    superseded_by=row["superseded_by"], is_ephemeral=bool(row["is_ephemeral"]))

    def list_scoped(self, *, team_id, user_id, agent_id=None, task_id=None, limit=100):
        """List recent rows in one tenant, including historical versions."""
        clauses, params = ['team_id=?', 'user_id=?'], [team_id, user_id]
        for column, value in (('agent_id', agent_id), ('task_id', task_id)):
            if value is not None:
                clauses.append(column + '=?')
                params.append(value)
        with self._lock:
            self._require_open()
            return self._rows(self._conn.execute(
                "SELECT * FROM l1_scoped_records WHERE " + " AND ".join(clauses) +
                " ORDER BY updated_time DESC,id LIMIT ?", (*params, max(0, int(limit)))
            ).fetchall())

    def promote(self, *, team_id, user_id, agent_id, task_id, source_task,
                source_agent, min_priority, types, limit):
        """Copy eligible task facts once per destination under a serialized writer."""
        from dataclasses import replace
        from uuid import NAMESPACE_URL, uuid5

        if limit <= 0:
            return []
        filters = ['team_id=?', 'user_id=?', 'task_id=?', 'agent_id<>?', 'superseded_by IS NULL',
                   'CASE WHEN priority=-1 THEN 100 ELSE priority END >= ?']
        params = [team_id, user_id, source_task, agent_id, min_priority]
        if source_agent is not None:
            filters.append('agent_id=?')
            params.append(source_agent)
        if types:
            filters.append('type IN (' + ','.join('?' for _ in types) + ')')
            params.extend(types)
        sql = ("SELECT * FROM l1_scoped_records WHERE " + " AND ".join(filters) +
               " ORDER BY (priority=-1) DESC,priority DESC,updated_time DESC,id")
        promoted = []
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                now = utc_iso()
                cursor = self._conn.execute(sql, params)
                while len(promoted) < limit and (rows := cursor.fetchmany(64)):
                    for source in self._rows(rows):
                        if not source.active_at(now) or 'promoted_from' in source.metadata:
                            continue
                        identity = json.dumps([team_id, user_id, agent_id, task_id, source.id])
                        uid = 'promoted_' + uuid5(NAMESPACE_URL, identity).hex
                        if self._conn.execute('SELECT 1 FROM l1_records WHERE id=?', (uid,)).fetchone():
                            continue
                        metadata = dict(source.metadata, promoted_from=source.id,
                                        promoted_from_task=source_task, promoted_from_agent=source.agentId)
                        # Raw message IDs and session keys belong to the child.
                        promoted.append(replace(source, id=uid, metadata=metadata,
                            taskId=task_id, agentId=agent_id,
                            source_message_ids=[], createdAt=now, updatedAt=now,
                            valid_from=now))
                        if len(promoted) == limit:
                            break
                cursor.close()
                for atom in promoted:
                    self._index_atom(atom)
        return promoted

    def session_atom_ids(self, session_id: str) -> set[str]:
        """Resolve session membership only from unambiguous L0 source links."""
        if not self.l0_db or not session_id:
            return set()
        sources = self.l0_db.session_sources(session_id)
        if not sources:
            return set()
        with self._lock:
            if self._closed:
                return set()
            # Start at the source index, not every record in the same team.
            rows = self._conn.execute("""
                SELECT s.atom_id FROM json_each(?) j
                CROSS JOIN l1_sources s ON s.message_id=json_extract(j.value,'$[0]')
                CROSS JOIN l1_scoped_records r ON r.id=s.atom_id
                WHERE r.team_id=json_extract(j.value,'$[1]') AND r.user_id=json_extract(j.value,'$[2]')
                  AND r.agent_id=json_extract(j.value,'$[3]') AND r.task_id=json_extract(j.value,'$[4]')
                GROUP BY s.atom_id HAVING count(*)=(
                    SELECT count(*) FROM l1_sources x WHERE x.atom_id=s.atom_id)
            """, (json.dumps(sources),))
            return {row[0] for row in rows}

    def list_recent_by_scene(
        self, *, scene_name: str, team_id: str, agent_id: str, user_id: str,
        task_id: str, session_id: str | None, limit: int,
    ) -> list[Atom]:
        """Only a None session may widen the write scope."""
        if limit <= 0 or not scene_name:
            return []
        active, bounds = _validity_clause("r", utc_iso())
        sql = f"""SELECT r.* FROM l1_scoped_records r
                  WHERE team_id=? AND agent_id=? AND user_id=? AND task_id=? AND scene_name=?
                  AND superseded_by IS NULL AND {active}"""
        params = [team_id, agent_id, user_id, task_id, scene_name, *bounds]
        if session_id is not None:
            sql += " AND r.id IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(list(self.session_atom_ids(session_id))))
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
                SELECT id,type,content FROM l1_scoped_records r WHERE team_id=? AND agent_id=?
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
                deleted = self._delete_record(record_id)
        if deleted:
            self._notify_change(forgotten=[record_id])
        return deleted

    def _delete_record(self, record_id):
        """Called inside the writer transaction by delete and bulk maintenance."""
        # Keep the minimal exclusion after sources disappear, including for
        # bulk deletion. Re-indexing an existing atom does not come through here.
        self._conn.execute("""
            INSERT OR IGNORE INTO l1_hidden_sources(message_id,scope_id)
            SELECT s.message_id,r.scope_id FROM l1_sources s JOIN l1_records r ON r.id=s.atom_id
            WHERE r.id=?
        """, (record_id,))
        scope_id = self._remove_fts_and_sources(record_id)
        if scope_id is None:
            return False
        self._conn.execute("DELETE FROM l1_entities WHERE atom_id=?", (record_id,))
        self._conn.execute("DELETE FROM l1_edges WHERE src_id=? OR dst_id=?", (record_id, record_id))
        event_links.relink(self._conn, record_id)
        self._conn.execute("DELETE FROM l1_records WHERE id=?", (record_id,))
        self._prune_scope(scope_id)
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

    def search_with_quality(self, query, **options):
        return self.engine.search_with_quality(query, **options)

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
                row = self._conn.execute("SELECT * FROM l1_scoped_records WHERE id=?", (record_id,)).fetchone()
                if row is None:
                    return False
                current = self._row(row)
                # The provider call and database write may straddle a replacement.
                if expected is not None and current != expected:
                    return False
                if current.superseded_by or not current.active_at(utc_iso()):
                    return False
                limit = min(max_keywords, 24)
                if len(current.keywords) >= limit:
                    return False
                additions = (word.strip() for word in new_keywords
                             if isinstance(word, str) and 2 <= len(word.strip()) <= 32)
                terms = distinct_keywords(additions, [*current.entities, *current.keywords],
                                          limit=limit - len(current.keywords))
                if not terms:
                    return False
                terms = current.keywords + terms
                current.keywords = terms
                self._changed(tuple(row[k] for k in ('team_id', 'user_id', 'agent_id', 'task_id')))
                self._conn.execute("UPDATE l1_records SET keywords_json=? WHERE id=?",
                                   (json.dumps(terms, ensure_ascii=False), record_id))
                self._conn.execute("DELETE FROM l1_fts WHERE rowid=?", (row["record_rowid"],))
                self._project(row["record_rowid"], current)
                return True

    def confirm(self, expected: Atom, *, profile_group: str = "",
                source_message_ids: Sequence[int] | None = None) -> bool:
        """Refresh one unchanged, active candidate without creating another version."""
        if source_message_ids and self.l0_db and not self.l0_db.valid_source_group(expected, source_message_ids):
            return False
        snapshot = (self.profile_owner.group_snapshot(expected.userId)
                    if profile_group and self.profile_owner else None)
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            now = utc_iso()
            if not self.matches_active(expected, now):
                return False
            current = expected
            extra = set(source_message_ids or ()) - set(current.source_message_ids)
            if source_message_ids is not None and not extra:
                return True
            if current.updatedAt >= now:
                return False
            if extra:
                self._conn.executemany(
                    "INSERT INTO l1_sources(atom_id,message_id,link_kind) VALUES (?,?,'confirm')",
                    ((current.id, mid) for mid in sorted(extra)))
            self._conn.execute("UPDATE l1_records SET updated_time=? WHERE id=?", (now, current.id))
            self._changed((current.teamId, current.userId, current.agentId, current.taskId))
            groups = self._pending_groups(current, [current.id])
            if profile_group and not (snapshot and snapshot.current() and
                                      profile_group in snapshot.groups.get(current.id, ())):
                groups.add(profile_group)
            self._enqueue_profile(current, groups)
        self._notify_change(confirmed=current.id)
        return True

    def atomic_update(self, record_id: str, patch: Mapping[str, Any]) -> Atom:
        """Update a current record while retaining its id and createdAt."""
        self._require_open()
        current = self.get(record_id)
        if current is None:
            raise KeyError(record_id)
        value = current.as_dict(); value.update(dict(patch)); value["id"] = record_id
        value["createdAt"] = current.createdAt
        if "event_start" in patch and "event_end" not in patch:
            value.pop("event_end", None)
        value["source_message_ids"] = list(patch.get("source_message_ids", []))
        provenance = {k: v for k, v in current.metadata.items() if k.startswith('promoted_from')}
        if provenance:
            value['metadata'] = {k: v for k, v in value['metadata'].items() if k not in provenance}
        atom = Atom.from_mapping(value, new_id=False)
        if "entities" not in patch:
            atom.entities = current.entities.copy()
        atom.metadata.update(provenance)
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if self.get(record_id) != current:
                    raise RuntimeError("Atom changed during atomic_update")
                self._index_atom(atom)
        self._notify_change(changed=[atom.id])
        return atom

    def find_equivalent(self, atom: Atom) -> Atom | None:
        """Find the current scoped row used to make background mirroring idempotent."""
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute(
                "SELECT * FROM l1_scoped_records WHERE content=? AND type=? AND team_id=? AND agent_id=? AND user_id=? "
                "AND task_id=? AND event_start IS ? AND event_end IS ? LIMIT 1",
                (atom.content, atom.type, atom.teamId, atom.agentId, atom.userId, atom.taskId, atom.event_start, atom.event_end),
            ).fetchone()
            return self._row(row) if row else None

    def list_updated(self, *, updated_after: str = "", session_id: str = "", team_id: str = "", user_id: str = "", agent_id: str = "", limit: int = 100) -> list[Atom]:
        clauses, params = ["1=1"], []
        for col, val in (("updated_time", updated_after), ("team_id", team_id), ("user_id", user_id), ("agent_id", agent_id)):
            if val:
                clauses.append(f"{col} > ?" if col == "updated_time" else f"{col} = ?"); params.append(val)
        if session_id:
            clauses.append("id IN (SELECT value FROM json_each(?))")
            params.append(json.dumps(list(self.session_atom_ids(session_id))))
        clause, bounds = _validity_clause("l1_scoped_records", utc_iso())
        clauses.append(clause)
        params.extend(bounds)
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute("SELECT * FROM l1_scoped_records WHERE " + " AND ".join(clauses) + " ORDER BY updated_time,id LIMIT ?", (*params, max(1, int(limit)))).fetchall()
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
