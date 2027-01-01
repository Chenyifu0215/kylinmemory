"""Coordinate durable L1 and L2 memory operations."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kylinmemory.atom.conflict import ConflictResolutionMixin
from kylinmemory.atom.models import Atom
from kylinmemory.atom.preprocessing import should_extract_l1
from kylinmemory.atom.storage import AtomStore
from kylinmemory.common.scope import normalize_scope
from kylinmemory.conversation.messages import memory_message
from kylinmemory.scene.events import EventArchive
from kylinmemory.scene.provenance import ProvenanceCache
from kylinmemory.scene.propagation import ScenePropagationMixin
from kylinmemory.scene.sources import SceneSourcesMixin
from kylinmemory.scene.storage import ScenarioStore

from .checkpoint import CheckpointMixin
from .scheduler import SchedulingMixin

logger = logging.getLogger(__name__)


class MemoryPipelineManager(SchedulingMixin, CheckpointMixin, ConflictResolutionMixin, SceneSourcesMixin, ScenePropagationMixin):
    def __init__(self, root: str | Path | None = None, *, config: Mapping[str, Any] | None = None,
                 extractor: Callable[..., Any] | None = None,
                 consolidator: Callable[..., Any] | None = None,
                 deduper: Callable[..., Any] | None = None,
                 main_runtime: Mapping[str, Any] | Callable[[], dict[str, Any]] | None = None,
                 l0_db=None, extra_channels=(), assist_fn=None,
                 l0_reader: Callable[..., Sequence[Mapping[str, Any]]] | None = None):
        self.root = Path(root) if root else None
        self.config = dict(config or {})
        self.extractor = extractor
        self.consolidator = consolidator
        # Optional host supplied conflict resolver.  When absent, the manager
        # uses the configured auxiliary LLM and falls back to ``store`` for all
        # records, matching MemoryCore's fail-open batchDedup contract.
        self.deduper = deduper
        # Resolve at call time so background conflict checks follow model
        # switches and credential rotation just like L1/L2 extraction.
        self.main_runtime = main_runtime
        # The L1 runner reads incremental rows from durable L0 instead
        # of treating the scheduler's in-memory message buffer as evidence.
        # The built-in provider wires this to SQLite L0; tests and third-party
        # callers may omit it and retain the legacy buffer path.
        self.l0_reader = l0_reader
        self.enable_dedup = bool(self.config.get("enable_dedup", True))
        self.cross_session_conflict_detection = bool(self.config.get("cross_session_conflict_detection", True))
        self.conflict_scene_recent_k = max(0, int(self.config.get("conflict_scene_recent_k", 6) or 0))
        self.conflict_recall_top_k = max(
            1, int(self.config.get("conflict_recall_top_k", 5) or 5)
        )
        retrieval = self.config.get("retrieval")
        self.retrieval = retrieval if isinstance(retrieval, Mapping) else {}
        self.atoms = AtomStore(self.root, retrieval=self.retrieval, l0_db=l0_db,
                               timezone_name=self.config.get("timezone"),
                               main_runtime=main_runtime, extra_channels=extra_channels, assist_fn=assist_fn)
        self.atoms.profile_queue_enabled = self.config.get("profile_queue_enabled", True)
        self.profile_callback = None
        scenario = self.config.get("scenario") if isinstance(self.config.get("scenario"), Mapping) else {}
        self.events = EventArchive(self.atoms, scenario)
        self.max_scenes = int(scenario.get("max_scenes", 15))
        self.max_navigation_scenes = max(0, int(scenario.get("max_navigation_scenes", 20) or 0))
        self.candidate_fulltext_k = int(scenario.get("candidate_fulltext_k", 3))
        self._scenes: dict[str, ScenarioStore] = {}
        self._cursors: dict[str, str] = {}
        self._locks: defaultdict[str, threading.RLock] = defaultdict(threading.RLock)
        # MemoryCore-compatible scheduler state.  The public ``notify_*``
        # methods are deliberately synchronous-safe; hosts may call them from
        # their own worker thread without requiring an event loop.
        self._scheduler_state: dict[int | str, dict[str, Any]] = {}
        self._scheduler_timers: dict[str, threading.Timer] = {}
        # Lock order: layer queue -> session/scope -> leaf state locks.
        # Never invoke model requests or timer callbacks under a leaf lock.
        self._scheduler_guard = threading.RLock()
        self._scenes_lock = threading.Lock()
        self._provenance_lock = threading.Lock()
        self._provenance = ProvenanceCache(self.atoms.root / "memory-generation-logs" / "v1" / "layer=l2")
        # MemoryCore uses one SerialQueue per derived layer.  Separate global
        # locks preserve that concurrency=1 contract across session timers.
        self._l1_job_lock = threading.RLock()
        self._l2_job_lock = threading.RLock()
        self._closing = False
        self._closed = False
        atom_cfg = self.config
        self.l1_threshold = max(1, int(atom_cfg.get("every_n_conversations", atom_cfg.get("checkpoint_turns", 5)) or 5))
        self.l1_idle_seconds = max(0.0, float(atom_cfg.get("l1_idle_timeout_seconds", atom_cfg.get("idle_timeout_seconds", atom_cfg.get("settle_delay_seconds", 600))) or 0))
        # Warm-up is useful only when it can ramp through more than one
        # smaller checkpoint (1 -> 2 -> 4 -> target).  With a target of 2 it
        # used to flush the first conversation immediately, so the first
        # steady-state run contained only the second conversation.  That made
        # ``every_n_conversations: 2`` behave like two unrelated one-turn
        # extraction jobs.  Keep the configured threshold authoritative for
        # these small windows; larger targets retain MemoryCore warm-up.
        self.l1_warmup = (
            bool(atom_cfg.get("enable_warmup", True))
            and self.l1_threshold > 2
        )
        self.l1_retry_seconds = max(0.0, float(atom_cfg.get("retry_base_delay_seconds", 30) or 0))
        self.l1_max_retries = max(0, int(atom_cfg.get("max_attempts", 5) or 0))
        # L1 batch limits count user turns, not raw L0 rows. Assistant text is
        # retained as context but cannot crowd user evidence out of a batch.
        self.l1_batch_process = max(1, int(atom_cfg.get("l1_batch_process", 10) or 10))
        self.l1_batch_query = max(
            self.l1_batch_process,
            int(atom_cfg.get("l1_batch_query", self.l1_batch_process * 2) or self.l1_batch_process * 2),
        )
        self.l2_delay_seconds = max(0.0, float(scenario.get("l2_delay_after_l1_seconds", 10) or 0))
        self.l2_min_interval_seconds = max(0.0, float(scenario.get("l2_min_interval_seconds", 900) or 0))
        self.l2_max_interval_seconds = max(0.0, float(scenario.get("l2_max_interval_seconds", 3600) or 0))
        self.l2_active_window_seconds = max(0.0, float(scenario.get("session_active_window_hours", 24) or 0) * 3600.0)
        self._scheduler_dir = self.atoms.root / ".metadata" / "pipeline_sessions"
        self._scheduler_dir.mkdir(parents=True, exist_ok=True)

    def scene_store(self, *, team_id: str = "", agent_id: str = "", user_id: str = "") -> ScenarioStore:
        scope = normalize_scope(team_id, agent_id, user_id)
        with self._scenes_lock:
            if self._closed:
                raise RuntimeError("Memory pipeline is closed")
            if scope not in self._scenes:
                self._scenes[scope] = ScenarioStore(self.root, scope=scope, max_scenes=self.max_scenes,
                                                    candidate_fulltext_k=self.candidate_fulltext_k)
            return self._scenes[scope]

    def _notify_profile_queue(self):
        if self.profile_callback:
            try:
                self.profile_callback()
            except Exception:
                # L1 is already durable. Never replay it on L3 failure.
                logger.warning("Pending profile batch retained", exc_info=True)

    def ingest(self, messages: Sequence[Mapping[str, Any]], *, session_id: str = "", task_id: str = "", team_id: str = "", user_id: str = "", agent_id: str = "") -> dict[str, Any]:
        """Extract and persist one bounded L1 batch.

        A supplied extractor may return ``{"memories": [...]}``, a list, or
        Atom instances.  Invalid/low-quality entries are rejected individually.
        """
        clean = [memory_message(m) for m in messages if isinstance(m, Mapping) and should_extract_l1(m.get("content", ""))]
        def _message_id(m: Mapping[str, Any]) -> int | None:
            try:
                raw = m.get("id", m.get("message_id"))
                return int(raw) if raw is not None else None
            except (TypeError, ValueError):
                return None
        clean = [m for m in clean if _message_id(m) is not None]
        if not clean:
            return {"success": True, "written": [], "skipped": True}
        raw = self.extractor(clean, session_id=session_id) if self.extractor else []
        limit = int(self.config.get("max_memories_per_job", 20))
        if isinstance(raw, Mapping):
            # One durable cursor can cover several independent extraction jobs.
            # Apply the existing job budget once per request, excluding retries.
            limit *= max(1, int(raw.get("extraction_requests", 1)))
            raw = raw.get("memories", raw.get("atoms", []))
        written: list[str] = []
        accepted: list[Atom] = []
        profile_groups = {}
        candidate_matches: list[tuple[Atom, Sequence[Atom]]] = []
        for item in list(raw or [])[:limit]:
            try:
                value = item.as_dict() if isinstance(item, Atom) else dict(item)
                value.update(taskId=task_id, teamId=team_id, userId=user_id, agentId=agent_id)
                value.setdefault("source_message_ids", [_message_id(m) for m in clean if _message_id(m) is not None])
                atom = Atom.from_mapping(value)
                # Source ids must come from this batch; background/unknown ids
                # are rejected rather than silently creating unverifiable L1.
                allowed = {_message_id(m) for m in clean if _message_id(m) is not None}
                user_evidence = {
                    _message_id(m)
                    for m in clean
                    if str(m.get("role") or "").lower() == "user"
                    and _message_id(m) is not None
                }
                if (
                    not set(atom.source_message_ids) & user_evidence
                    or not self.atoms.validate_source_ids(atom.source_message_ids, messages=clean, session_id=session_id, team_id=team_id, user_id=user_id, agent_id=agent_id, task_id=task_id)
                    or not set(atom.source_message_ids) <= allowed
                ):
                    continue
                profile_groups[atom.id] = value.get("profile_group")
                accepted.append(atom)
                candidates = self._conflict_candidates(atom, session_id=session_id)
                candidate_matches.append((atom, candidates))
            except Exception as exc:
                logger.debug("L1 atom rejected: %s", exc)
        if accepted:
            decisions = self._resolve_conflicts(
                candidate_matches, session_id=session_id
            )
            stored = self._apply_decisions(candidate_matches, decisions, profile_groups)
            written.extend(atom.id for atom in stored)
        self._notify_profile_queue()
        return {"success": True, "written": written, "skipped": not bool(written)}

    def persist_candidates(
        self,
        candidates: Sequence[Mapping[str, Any] | Atom],
        messages: Sequence[Mapping[str, Any]],
        *,
        session_id: str = "", task_id: str = "",
        team_id: str = "", user_id: str = "", agent_id: str = "",
    ) -> dict[str, Any]:
        """Persist pre-extracted candidates and resolve conflicts without running extraction.

        Evidence is checked against the supplied L0 batch before any SQLite
        write, and equivalent current records are skipped on retry.
        """
        clean = [memory_message(m) for m in messages if isinstance(m, Mapping)]

        def _message_id(m: Mapping[str, Any]) -> int | None:
            try:
                raw = m.get("id", m.get("message_id"))
                return int(raw) if raw is not None else None
            except (TypeError, ValueError):
                return None

        allowed = {_message_id(m) for m in clean if _message_id(m) is not None}
        user_evidence = {
            _message_id(m)
            for m in clean
            if str(m.get("role") or "").lower() == "user"
            and _message_id(m) is not None
        }
        written: list[str] = []
        accepted: list[Atom] = []
        profile_groups = {}
        candidate_matches: list[tuple[Atom, Sequence[Atom]]] = []
        for item in candidates:
            try:
                value = item.as_dict() if isinstance(item, Atom) else dict(item)
                value.update(taskId=task_id,
                             teamId=team_id, userId=user_id, agentId=agent_id)
                value.setdefault("source_message_ids", sorted(allowed))
                atom = Atom.from_mapping(value)
                if (
                    not atom.source_message_ids
                    or not set(atom.source_message_ids) <= allowed
                    or not set(atom.source_message_ids) & user_evidence
                ):
                    continue
                if not self.atoms.validate_source_ids(atom.source_message_ids, messages=clean,
                        session_id=session_id, team_id=team_id, user_id=user_id,
                        agent_id=agent_id, task_id=task_id):
                    continue
                matches = self._conflict_candidates(atom, session_id=session_id)
                profile_groups[atom.id] = value.get("profile_group")
                accepted.append(atom)
                candidate_matches.append((atom, matches))
            except Exception as exc:
                logger.debug("L1 pre-extracted candidate rejected: %s", exc)
        if accepted:
            decisions = self._resolve_conflicts(
                candidate_matches, session_id=session_id
            )
            stored = self._apply_decisions(candidate_matches, decisions, profile_groups)
            written.extend(atom.id for atom in stored)
        self._notify_profile_queue()
        return {"success": True, "written": written, "skipped": not bool(written)}

    def _generate_scene(self, atoms, store, name, summary, session_id):
        options = dict(store=store, scene_name=name, summary=summary)
        try:
            return self.consolidator(atoms, session_id=session_id, **options)
        except TypeError as exc:
            if "unexpected keyword argument 'session_id'" not in str(exc):
                raise
            return self.consolidator(atoms, **options)

    def consolidate(self, *, team_id="", agent_id="", user_id="", session_id="", task_id=None,
                    scene_name="", summary="", body=None) -> dict[str, Any]:
        if body is not None or self.consolidator is not None:
            return self.consolidate_documents(team_id=team_id, agent_id=agent_id, user_id=user_id,
                                              session_id=session_id, task_id=task_id, scene_name=scene_name,
                                              summary=summary, body=body)
        try:
            return self.events.consolidate((team_id, user_id, agent_id, task_id or ""), session_id)
        except Exception:
            logger.exception("Local event transaction rolled back")
            return dict(success=False, failed=True, reason="l2_event_failed", changed=[])

    def consolidate_documents(self, *, team_id="", agent_id="", user_id="", session_id="", task_id=None,
                              scene_name="", summary="", body=None) -> dict[str, Any]:
        """Maintain explicit Markdown documents without changing automatic event routing."""
        scope = normalize_scope(team_id, agent_id, user_id)
        with self._locks[scope]:
            cursor_key = f"{scope}|session:{session_id}"
            cursor = self._cursors.get(cursor_key) or self._load_cursor(cursor_key)
            atoms = self.atoms.list_updated(
                updated_after=cursor,
                session_id=session_id,
                team_id=team_id,
                user_id=user_id,
                agent_id=agent_id,
            )
            store = self.scene_store(team_id=team_id, agent_id=agent_id, user_id=user_id)
            if task_id is not None:
                atoms = [a for a in atoms if a.taskId == task_id]
            try:
                covered, refreshed, deferred = self._refresh_scenes(
                    store, session_id, user_id, task_id, scene_name, body, summary)
            except Exception:
                logger.warning("L2 source refresh failed; keeping previous revision", exc_info=True)
                return dict(success=False, failed=True, reason="l2_refresh_failed", changed=[], latestCursor=cursor)
            latest_input = atoms[-1].updatedAt if atoms else cursor
            atoms = [atom for atom in atoms if atom.id not in covered]
            if deferred or (atoms and body is None and not callable(self.consolidator)):
                return dict(success=True, skipped=not refreshed, deferred=True,
                            reason="l2_consolidator_unavailable", changed=refreshed, latestCursor=cursor)
            if not atoms:
                if latest_input != cursor:
                    self._save_cursor(cursor_key, latest_input)
                    self._cursors[cursor_key] = latest_input
                return dict(success=True, skipped=not refreshed, changed=refreshed, latestCursor=latest_input)
            snapshot = {path: path.read_bytes() for path in self._scene_files(store)}
            transactions = []
            if body is None:
                try:
                    generated = self._generate_scene(atoms, store, scene_name or atoms[0].scene_name or "general",
                                                     summary, session_id)
                    # Handle both single transaction and multi-scene transactions
                    proposals = generated if isinstance(generated, list) else [generated]
                    if not proposals:
                        raise ValueError("empty scene transaction list")
                    for gen in proposals:
                        if not isinstance(gen, Mapping) or not isinstance(gen.get("body"), str) or not gen["body"].strip():
                            raise ValueError("missing scene transaction body")
                        explicit_action = any(
                            key in gen for key in ("action", "target_files", "targets", "delete_files")
                        )
                        action = str(gen.get("action") or "update").strip().lower()
                        if action not in {"create", "update", "merge"}:
                            action = "update"
                        target_files = gen.get("target_files") or gen.get("targets") or ()
                        if isinstance(target_files, str):
                            target_files = [target_files]
                        target_files = [str(x) for x in target_files if str(x).strip()]
                        proposed_scene_name = str(gen.get("scene_name") or "").strip()
                        txn_scene_name = proposed_scene_name or str(
                            scene_name or atoms[0].scene_name or "general"
                        )
                        # Older/custom consolidators may omit scene_name on an
                        # UPDATE. Preserve the target name in that compatibility
                        # case, but honor an explicit resulting semantic name so
                        # ScenarioStore can rename an evolved scene.
                        if action == "update" and target_files and not proposed_scene_name:
                            txn_scene_name = Path(target_files[0]).stem
                        txn_summary = str(gen.get("summary") or summary)
                        txn_body = gen.get("body")
                        delete_files = gen.get("delete_files", ())
                        if isinstance(delete_files, str):
                            delete_files = [delete_files]
                        if action == "merge":
                            delete_files = list(delete_files or ()) + target_files
                        transactions.append({
                            **dict(gen),
                            "_explicit_action": explicit_action,
                            "action": action,
                            "target_files": target_files,
                            "delete_files": list(delete_files or ()),
                            "scene_name": txn_scene_name,
                            "summary": txn_summary,
                            "body": txn_body,
                        })
                    grouped = [txn.get("_original_scene_name") for txn in transactions]
                    if any(grouped):
                        fallback = scene_name or atoms[0].scene_name or "general"
                        expected = {atom.scene_name or fallback for atom in atoms}
                        if set(grouped) != expected or len(grouped) != len(expected):
                            raise ValueError("incomplete or ambiguous scene transactions")
                    elif len(transactions) > 1:
                        raise ValueError("multiple scene transactions require input group names")
                except Exception as exc:
                    logger.warning("LLM L2 consolidation failed; cursor retained for retry (%s)", type(exc).__name__)
                    return {
                        "success": False,
                        "failed": True,
                        "reason": "l2_consolidation_failed",
                        "changed": [],
                        "latestCursor": cursor,
                    }
            provenance = self._scene_atom_provenance(scope)
            written_revisions: list[tuple[str, str, set[str]]] = []

            def apply(writer, batch, **kwargs):
                prior_ids = {}
                for entry in (*store.index(), *store.archived()):
                    try:
                        content = store.read_listed(entry.filename)
                    except (OSError, ValueError):
                        continue
                    prior_ids[entry.filename] = self._scene_source_ids(
                        provenance, entry.filename, content
                    )
                outcome = writer(batch, **kwargs)
                filename = outcome.pop("written_scene", None)
                parents = outcome.pop("prior_scenes", ())
                if filename and not outcome.get("skipped"):
                    ids = {atom.id for atom in batch}
                    for parent in parents:
                        if not prior_ids.get(parent):
                            ids.clear()
                            break
                        ids.update(prior_ids[parent])
                    digest = self._scene_digest(store.read(filename))
                    key = (filename, digest)
                    if key in provenance and provenance[key] != ids:
                        raise ValueError("conflicting sources for identical scene document")
                    provenance[key] = ids
                    written_revisions.append((filename, digest, ids))
                return outcome

            try:
                if transactions:
                    all_changed = []
                    for txn in transactions:
                        original = txn.get("_original_scene_name")
                        grouping_name = scene_name or atoms[0].scene_name or "general"
                        batch = [a for a in atoms if (a.scene_name or grouping_name) == original] if original else atoms
                        if not batch:
                            raise ValueError("scene transaction did not match any input atoms")
                        if txn["_explicit_action"]:
                            result = apply(
                                store.apply_action, batch, action=txn["action"],
                                scene_name=txn["scene_name"], target_files=txn["target_files"],
                                delete_files=txn["delete_files"], summary=txn["summary"],
                                body=txn["body"],
                            )
                        else:
                            result = apply(
                                store.consolidate, batch, scene_name=txn["scene_name"],
                                summary=txn["summary"], body=txn["body"],
                            )
                        if result.get("reason") == "scene_limit":
                            break
                        all_changed.extend(result.get("changed", []))
                    else:
                        result.update(changed=all_changed, latestCursor=atoms[-1].updatedAt)
                else:
                    result = apply(
                        store.consolidate, atoms,
                        scene_name=scene_name or atoms[0].scene_name or "general",
                        summary=summary, body=body,
                    )
            except Exception:
                logger.warning("L2 scene write failed; restoring snapshot", exc_info=True)
                self._restore_scenes(store, snapshot)
                return {
                    "success": False,
                    "failed": True,
                    "reason": "l2_write_failed",
                    "changed": [],
                    "latestCursor": cursor,
                }
            if result.get("reason") == "scene_limit":
                # MemoryCore treats a capacity violation as an unsuccessful
                # consolidation that must be retried with a MERGE; consuming
                # the L1 cursor here would lose that opportunity.
                self._restore_scenes(store, snapshot)
                return {
                    "success": False,
                    "failed": True,
                    "reason": "scene_limit",
                    "changed": [],
                    "latestCursor": cursor,
                }
            try:
                self._check_inputs(atoms)
                for filename, digest, ids in written_revisions:
                    sources = self.atoms.get_many(ids, require_open=True)
                    if len(sources) != len(ids):
                        raise ValueError("scene sources changed during consolidation")
                    self._record_scene(scope, filename, digest, sources)
            except Exception:
                logger.warning("L2 provenance write failed; restoring snapshot", exc_info=True)
                self._restore_scenes(store, snapshot)
                return dict(success=False, failed=True, reason="l2_write_failed", changed=refreshed, latestCursor=cursor)
            latest = max(result.get("latestCursor", atoms[-1].updatedAt), latest_input)
            result["latestCursor"] = latest
            result["changed"] = list(dict.fromkeys([*refreshed, *result.get("changed", [])]))
            self._save_cursor(cursor_key, latest)
            self._cursors[cursor_key] = latest
            return {"success": True, **result}

    @staticmethod
    def _scene_files(store: ScenarioStore) -> set[Path]:
        files = set(store.scene_dir.glob("*.md"))
        if not store.archive_dir.is_symlink():
            files.update(store.archive_dir.glob("*.md"))
        if store.index_path.exists():
            files.add(store.index_path)
        return {path for path in files if not path.is_symlink() and path.is_file()}

    @classmethod
    def _restore_scenes(cls, store: ScenarioStore, snapshot: Mapping[Path, bytes]) -> None:
        """Restore original bytes, including the navigation index."""
        for path in cls._scene_files(store) - snapshot.keys():
            path.unlink()
        for path, content in snapshot.items():
            if path.exists() and path.read_bytes() == content:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".restore.tmp")
            tmp.write_bytes(content)
            tmp.replace(path)

    def clean(self, *, before: str | None = None, max_records: int = 20) -> dict[str, int]:
        """Remove old L1 rows while keeping small stores intact."""
        cutoff = before or time.strftime("%Y-%m-%d", time.gmtime())
        with self.atoms._lock:
            if self.atoms._closed:
                return {"removed_files": 0, "removed_rows": 0}
            # Keep small stores intact as required by the architecture.
            count = int(self.atoms._conn.execute("SELECT COUNT(*) FROM l1_records").fetchone()[0])
            removed_rows = 0
            if count > max_records:
                with self.atoms._conn:
                    rows = self.atoms._conn.execute("SELECT id FROM l1_records WHERE updated_time < ?", (cutoff,)).fetchall()
                    if len(rows) <= count * 0.8:
                        for row in rows:
                            removed_rows += int(self.atoms._delete_record(row[0]))
        if removed_rows:
            self.atoms._notify_change(forgotten=[row[0] for row in rows])
        return {"removed_files": 0, "removed_rows": removed_rows}

    def delete_session(self, session_id: str, *, team_id: str = "", user_id: str = "", agent_id: str = "") -> int:
        """Remove L1 rows derived from one L0 session."""
        if not session_id:
            return 0
        with self.atoms._lock:
            if self.atoms._closed:
                return 0
            ids = self.atoms.session_atom_ids(session_id)
            if not ids:
                return 0
            sql = "SELECT id FROM l1_scoped_records WHERE id IN (SELECT value FROM json_each(?))"
            params = [json.dumps(list(ids))]
            for key, value in (("team_id", team_id), ("user_id", user_id), ("agent_id", agent_id)):
                if value:
                    sql += f" AND {key}=?"
                    params.append(value)
            rows = self.atoms._conn.execute(sql, params).fetchall()
            with self.atoms._conn:
                self.atoms._conn.execute("BEGIN IMMEDIATE")
                deleted = [row[0] for row in rows if self.atoms._delete_record(row[0])]
        if deleted:
            self.atoms._notify_change(forgotten=deleted)
        return len(deleted)

    def recall(self, query: str, *, team_id: str = "", user_id: str = "", agent_id: str = "", session_id: str = "", task_id: str = "", limit: int | None = None, **options: Any) -> list[Atom]:
        return self.atoms.search(query, limit=limit, team_id=team_id, user_id=user_id, agent_id=agent_id, session_id=session_id, task_id=task_id, **options)

    def recall_bundle(self, query, **options):
        return self.atoms.search_bundle(query, **options)

    def recall_scored(self, query: str, **options: Any) -> list[tuple[Atom, dict[str, Any]]]:
        return self.atoms.search_scored(query, **options)

    def close(self, *, flush: bool = True) -> None:
        with self._scheduler_guard:
            if self._closed or self._closing:
                return
            self._closing = True
            # Graceful shutdown: MemoryCore flushes L1 then L2.  Failures leave
            # their buffers/cursors checkpointed for the next initialization.
            for timer in list(self._scheduler_timers.values()):
                try:
                    timer.cancel()
                except Exception:
                    pass
            self._scheduler_timers.clear()
        # Wait for any timer callback already inside a layer queue, then keep
        # both queues blocked until SQLite has been closed and _closed is set.
        with self._l1_job_lock, self._l2_job_lock:
            with self._scheduler_guard:
                pending = list(self._scheduler_state.items()) if flush else []
            for key, state in pending:
                context = dict(state.get("context") or {})
                try:
                    if state.get("buffer") or (
                        callable(self.l0_reader)
                        and (
                            int(state.get("conversation_count") or 0)
                            or state.get("l1_backlog_pending")
                        )
                    ):
                        self.flush_conversation(key, **context)
                    if state.get("l2_pending"):
                        self.run_l2(key, source="shutdown", **context)
                except Exception:
                    logger.warning("memory pipeline shutdown flush failed for %s", key, exc_info=True)
            if flush:
                self._persist_scheduler_state()
            with self._scheduler_guard:
                self._closed = True
            with self._scenes_lock:
                stores = list(self._scenes.values())
            for store in stores:
                store.close()
            self.atoms.close()


__all__ = ["MemoryPipelineManager"]
