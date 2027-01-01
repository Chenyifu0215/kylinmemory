"""Host-independent lifecycle for the upstream four-layer memory system."""
from __future__ import annotations

from functools import wraps
from pathlib import Path
import logging
import math
import threading
import time
from types import SimpleNamespace
from typing import Callable

from kylinmemory.common.config import DEFAULT_CONFIG, get_hermes_home, load_config, merge_config, normalize_config, runtime_context
from kylinmemory.memory.manager import MemoryManager, build_memory_context_block
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.conversation.storage import SessionDB


def scoped(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        with self._lock, runtime_context(self.home, self.config):
            if self._closed:
                raise RuntimeError('MemorySystem is closed')
            return method(self, *args, **kwargs)
    return run


def writable(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if self._readonly:
            raise PermissionError('This subagent is read-only')
        return method(self, *args, **kwargs)
    return guarded


class MemorySystem:
    """One user's memory lifecycle, with independently isolated storage/config.

    Use a persistent instance per active user/session. ``observe`` commits one
    completed turn, ``context`` supplies recall, ``commit`` matches the original
    session boundary, and ``close`` flushes the original shutdown queues.
    Inject ``main_runtime`` to follow a host's live client/model switches.
    For short-lived capture, ``defer_if_unconfigured=True`` enables a single
    provider check at startup. If ``extraction_deferred`` is true, use a new
    configured instance for the same session to commit the saved turns.
    """

    def __init__(self, home: str | Path | None = None, *, config: dict | None = None,
                 session_id: str = 'default', user_id: str | None = None,
                 platform: str = 'cli', team_id: str = 'hermes', agent_id: str = 'default',
                 task_id: str = '', client=None, main_runtime: Callable[[], dict] | dict | None = None,
                 session_db=None, agent_context: str = 'primary', defer_if_unconfigured: bool = False):
        self.home = Path(home or get_hermes_home()).expanduser().resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.config = normalize_config(config or {}, base=load_config(self.home / 'config.yaml'))
        self.session_id = session_id
        self.user_id, self.platform = user_id, platform
        self.team_id, self.agent_id, self.task_id = team_id, agent_id, task_id
        self._runtime_source, self._client = main_runtime, client
        self._lock = threading.RLock()
        self._closed = False
        self._readonly = False
        self._is_child = False
        self._parent_scope = None
        self._owns_session_db = session_db is None
        self._replay_l0: set[str] = set()
        self._owned_clients = []
        self._client_cache = {}
        self._client_cache_lock = threading.RLock()
        self._router = None
        self.extraction_deferred = False
        if agent_context not in {'report_only', 'capture_only'}:
            from kylinmemory.llm.router import RuntimeRouter
            self._router = RuntimeRouter()
        with runtime_context(self.home, self.config):
            atom_config = self.config['memory']['atom']
            if defer_if_unconfigured and agent_context == 'primary' and atom_config.get('enabled'):
                # Only a definitive miss should bypass the usual extraction path.
                # A discovery error must not block the local append or disable retries.
                try:
                    auxiliary = (self.config.get('auxiliary') or {}).get('atom_memory') or {}
                    self.extraction_deferred = not self._router.has_atom_provider(self.current_runtime(), auxiliary)
                except Exception:
                    logging.getLogger(__name__).debug('Provider check inconclusive', exc_info=True)
                if self.extraction_deferred:
                    agent_context = 'capture_only'
            self._local_only = agent_context in {'report_only', 'capture_only'}
            self._capture_only = agent_context == 'capture_only'
            self.memory_db = MemoryDB(self.home / 'memory.db')
            self.session_db = self.memory_db if session_db is None else session_db
            self.agent = SimpleNamespace(
                platform=platform, _user_id=user_id, session_id=session_id,
                client=None, model='', api_mode='', _session_db=self.session_db,
                _get_l0_memory_db=lambda: self.memory_db,
                _current_main_runtime=self.current_runtime,
                _user_profile_runtime=None, _user_profile_committed_sessions={},
            )
            self.manager = MemoryManager()
            self.agent._memory_manager = self.manager
            self.provider = None
            if atom_config.get("enabled"):
                from kylinmemory.memory.layered import create_atom_memory_provider
                self.provider = create_atom_memory_provider(self.agent, {
                    **atom_config,
                    "timezone": self.config.get("timezone"),
                    "profile_queue_enabled": self.config["user_profile"].get("enabled", True)
                    or atom_config.get("host_manages_profile", False),
                })
            identity = self.provider.user_key if self.provider else user_id
            self.memory_db.bind_scope(team_id, identity, agent_id, task_id)
            if agent_context != 'report_only':
                self.session_db.ensure_session(session_id, source=platform, user_id=user_id)
            if self.provider:
                self.manager.add_provider(self.provider)
                self.manager.initialize_all(session_id, hermes_home=str(self.home), agent_workspace=team_id,
                                            agent_identity=agent_id, task_id=task_id, platform=platform,
                                            agent_context=agent_context)
            if not self._local_only:
                self._refresh_profile_client()
            if not self._capture_only and self.config['user_profile'].get('enabled', True):
                from kylinmemory.user_profile.runtime import initialize_user_profile
                from kylinmemory.user_profile.storage import ProfileDependencyError, require_profile_crypto
                try:
                    require_profile_crypto()
                    self.agent._user_profile_runtime = initialize_user_profile(self.agent, self.config['user_profile'])
                except ProfileDependencyError as exc:
                    logging.getLogger(__name__).warning("User profile disabled. %s", exc)

    def current_runtime(self):
        from kylinmemory.llm.client import resolve_runtime
        source = self._runtime_source() if callable(self._runtime_source) else self._runtime_source
        with runtime_context(self.home, self.config):
            values = resolve_runtime(source)
        if self._client is not None:
            values['client'] = self._client
        values['_client_cache'] = self._client_cache
        values['_client_cache_lock'] = self._client_cache_lock
        values['_router'] = self._router
        return values

    def _refresh_profile_client(self):
        if self._local_only or not self.config['user_profile'].get('enabled', True):
            return
        from kylinmemory.llm.client import _get_cached_client
        values = self.current_runtime()
        model = str(values.get('model') or '')
        mode = values.get('api_mode') or 'chat_completions'
        client = values.get('client')
        if client is None and model:
            client, _ = _get_cached_client('auto', model, main_runtime=values)
            # The L1/L2 adapter already exposes chat.completions on every mode.
            mode = 'chat_completions'
        self.agent.client, self.agent.model, self.agent.api_mode = client, model, mode

    def _timestamp_floor(self):
        get_max = getattr(self.session_db, 'get_max_message_timestamp', None)
        latest = get_max(self.session_id) if callable(get_max) else NotImplemented
        if latest is None:
            floor = 0
        elif isinstance(latest, (float, int)):
            floor = int(latest * 1000)
        else:
            # External session stores may only expose the original transcript API.
            previous = self.session_db.get_messages(self.session_id)
            floor = max((int(row['timestamp'] * 1000) for row in previous), default=0)
        if self.provider and self.provider._l0_recorder:
            floor = max(floor, self.provider._l0_recorder.plugin_start_ms)
        return floor

    @staticmethod
    def _next_timestamp(floor):
        # Avoid binary rounding back below the strict millisecond cursor.
        return math.nextafter(max(int(time.time() * 1000), floor + 1) / 1000, math.inf)

    def _capture_messages(self, messages, user='', assistant=''):
        """Share L0 capture and deferred scheduling across turns and imports."""
        if self.manager.capture_l0_all(messages, session_id=self.session_id):
            self._replay_l0.discard(self.session_id)
        elif self._capture_only:
            raise RuntimeError('Session messages saved, but L0 capture failed')
        if not self._capture_only:
            self.manager.sync_all(user, assistant, session_id=self.session_id)

    def _message_result(self, ids):
        result = {"session_id": self.session_id, "message_ids": ids}
        if not self._owns_session_db and self.provider and self.provider._l0_recorder:
            ref = self.provider._scheduler_key(self.session_id)
            result["message_ids"] = self.memory_db.imported_ids(ref, ids)
        return result

    @scoped
    @writable
    def observe(self, user: str, assistant: str = '', *, timestamp: float | None = None):
        """Commit one completed turn, then capture L0 and notify L1 scheduling."""
        if timestamp is None:
            timestamp = self._next_timestamp(self._timestamp_floor())
        # A partial append or failed capture must be replayed before a newer
        # timestamp can move the durable L0 cursor past the missed messages.
        sid = self.session_id
        replay = sid in self._replay_l0 or timestamp <= 0 or math.isnan(timestamp)
        self._replay_l0.add(sid)
        messages = []
        for role, content in (('user', user), ('assistant', assistant)):
            if role == 'assistant' and not content:
                continue
            message_id = self.session_db.append_message(sid, role, content, timestamp=timestamp)
            messages.append(dict(id=message_id, session_id=sid, role=role, content=content, timestamp=timestamp))
        ids = [message['id'] for message in messages]
        # Only the built-in provider accepts incremental turns. Preserve the
        # snapshot contract for externally registered providers.
        if replay or any(p is not self.provider for p in self.manager.providers):
            messages = self.session_db.get_messages(sid)
        self._capture_messages(messages, user, assistant)
        return self._message_result(ids)

    @scoped
    @writable
    def ingest(self, messages: list[dict], *, backfill: bool = False):
        """Import a transcript into memory.db and trigger the same L0/L1 path.

        Backfill is explicit and must be used on a fresh session, allowing an
        offline benchmark to retain historical timestamps without the live
        recorder's startup cutoff. Repeated calls append; they are not snapshots.
        """
        builtin_batch = getattr(type(self.session_db), "append_messages", None) is SessionDB.append_messages
        if backfill and not builtin_batch and self.session_db.get_messages(self.session_id):
            raise ValueError('Backfill requires a new empty session')
        allowed = {'role', 'content', 'timestamp', *SessionDB.DETAIL_FIELDS}
        records = []
        floor = self._timestamp_floor()
        for item in messages:
            if item.get('role') not in {'user', 'assistant', 'tool', 'system'}:
                raise ValueError('Every message needs a valid role')
            record = {key: value for key, value in item.items() if key in allowed}
            if record.get('timestamp') is None:
                record['timestamp'] = self._next_timestamp(floor)
            floor = max(floor, int(record['timestamp'] * 1000))
            records.append(record)
        self._replay_l0.add(self.session_id)
        append_many = getattr(self.session_db, "append_messages", None)
        if builtin_batch:
            ids = append_many(self.session_id, records, require_empty=backfill)
        elif callable(append_many):
            ids = append_many(self.session_id, records)
        else:
            ids = [self.session_db.append_message(self.session_id, **record) for record in records]
        recorder = self.provider._l0_recorder if self.provider else None
        old_start = recorder.plugin_start_ms if recorder else None
        try:
            if backfill and recorder:
                recorder.plugin_start_ms = 0
            self._capture_messages(self.session_db.get_messages(self.session_id))
        finally:
            if recorder:
                recorder.plugin_start_ms = old_start
        return self._message_result(ids)

    @scoped
    def context(self, query: str, *, multi_hop: bool = False):
        """Return distinct static context and request-only informational recall."""
        profile_prompt = ''
        if self.agent._user_profile_runtime is not None:
            from kylinmemory.user_profile.runtime import build_user_profile_prompt
            profile_prompt = build_user_profile_prompt(self.agent)
        # Scene navigation is shared across tasks of the same agent.
        static = '' if self._is_child else '\n\n'.join(filter(None, [profile_prompt, self.manager.build_system_prompt()]))
        if multi_hop and self.provider:
            recall = self.provider.prefetch(query, session_id=self.session_id, multi_hop=True)
        else:
            recall = self.manager.prefetch_all(query, session_id=self.session_id)
        return {'system': static, 'recall': recall,
                'request_context': build_memory_context_block(recall, authority='informational') if recall else ''}

    @scoped
    def recall(self, query: str, *, limit: int | None = None, as_of: str | None = None,
               include_superseded: bool = False, multi_hop: bool = False, explain: bool = False):
        if not self.provider:
            return []
        pipeline = self.provider._pipeline
        options = dict(team_id=self.team_id, user_id=self.provider.user_key, session_id=None,
                       limit=limit, as_of=as_of, include_superseded=include_superseded,
                       multi_hop=multi_hop, exact_scope=True)
        own = pipeline.recall_scored(query, agent_id=self.agent_id, task_id=self.task_id,
                                     allow_learning=self.provider.writes_allowed, **options)
        ranked = [(atom, scores, 'subagent' if self._is_child else 'self') for atom, scores in own]
        if self._parent_scope:
            agent, task = self._parent_scope
            parent = pipeline.recall_scored(query, agent_id=agent, task_id=task, include_l0=False,
                                            allow_learning=False, allow_assist=False, **options)
            ranked.extend((a, info, 'parent') for a, info in parent)
            ranked.sort(key=lambda hit: -hit[1]['final_score'])
            ranked = ranked[:pipeline.atoms.retrieval_limit(limit)]
        result = []
        for atom, scores, origin in ranked:
            row = atom.as_dict()
            if explain:
                row['explain'] = dict(lexical_rank=None, channel_ranks={}, temporal_bonus=0.0)
                row['explain'].update(scores, scope=origin)
            result.append(row)
        return result

    @scoped
    def fork_subagent(self, agent_id: str, task_id: str, *, session_id: str | None = None,
                      read_parent: bool = True, write_policy: str = 'isolated') -> 'MemorySystem':
        """Create a task-local handle. Only recall can optionally read parent L1 facts."""
        from uuid import uuid4

        if self._is_child:
            raise PermissionError('Only a primary handle can fork subagents')
        if not agent_id or not task_id or not agent_id.strip() or not task_id.strip() or agent_id == self.agent_id:
            raise ValueError('A distinct agent and non-empty task are required')
        if write_policy not in ('isolated', 'readonly'):
            raise ValueError('Unknown subagent write policy')
        if session_id is not None and (not session_id.strip() or session_id == self.session_id):
            raise ValueError('Use a separate session for the child')
        readonly = write_policy == 'readonly'
        if session_id and not readonly and self.session_db.get_session(session_id):
            raise ValueError('A writable task requires an unused session ID')
        mode = 'report_only' if readonly else ('capture_only' if self._local_only else 'primary')
        # L3 is shared per user. Task facts must not implicitly enter it.
        config = merge_config(self.config, {'user_profile': {'enabled': False},
                                           'memory': {'atom': {'scenario': {'enabled': False}}}})
        child = MemorySystem(self.home, session_id=session_id or f'task-{uuid4().hex}',
                             agent_id=agent_id, task_id=task_id, team_id=self.team_id,
                             user_id=self.user_id, platform=self.platform, agent_context=mode,
                             client=self._client, main_runtime=self._runtime_source, config=config)
        child._readonly = readonly
        child._is_child = True
        if read_parent:
            child._parent_scope = self.agent_id, self.task_id
        return child

    @scoped
    @writable
    def promote_task_memories(self, task_id: str, *, source_agent_id: str | None = None,
                              min_priority: int = 70, types=None, limit: int = 20):
        """Explicitly copy selected active task facts to the primary scope."""
        if self._is_child:
            raise PermissionError('Only a primary handle can promote task memories')
        if not self.provider or not task_id or not task_id.strip():
            return []
        rows = self.provider._pipeline.atoms.promote(
            team_id=self.team_id, user_id=self.provider.user_key, agent_id=self.agent_id,
            task_id=self.task_id, source_task=task_id,
            source_agent=source_agent_id, min_priority=min_priority, types=types, limit=limit)
        return [a.as_dict() for a in rows]

    @scoped
    def scenes(self):
        if not self.provider or self._is_child:
            return []
        return [entry.as_dict() for entry in self.provider._pipeline.current_scenes(
            team_id=self.team_id, agent_id=self.agent_id, user_id=self.provider.user_key, task_id=self.task_id)]

    @scoped
    def read_scene(self, filename: str):
        if self._is_child:
            raise PermissionError('Shared scene files are unavailable in task handles')
        if not self.provider:
            raise RuntimeError('Local memory is disabled')
        return self.provider._pipeline.read_scoped_scene(filename, team_id=self.team_id, agent_id=self.agent_id,
                                                        user_id=self.provider.user_key, task_id=self.task_id)

    def _skill_scene(self, filename):
        if not self.provider:
            raise RuntimeError('Local memory is disabled')
        return self.provider._pipeline.scoped_scene_sources(
            filename, team_id=self.team_id, agent_id=self.agent_id,
            user_id=self.provider.user_key, task_id=self.task_id,
        )

    @scoped
    def skill_candidate(self, filename: str, atom_id: str):
        """Preview the exact work method and version a user can confirm."""
        from kylinmemory.skills.export import candidate

        content, atoms = self._skill_scene(filename)
        _, preview = candidate(self.memory_db, filename, content, atoms, atom_id)
        return preview

    @scoped
    @writable
    def export_skill(self, filename: str, atom_id: str, confirmations: list[dict]):
        """Export a versioned work method; never execute or register its steps."""
        from kylinmemory.skills.export import export_skill

        content, atoms = self._skill_scene(filename)
        return export_skill(self.memory_db, filename, content, atoms, atom_id, confirmations)

    @scoped
    @writable
    def commit(self):
        """Flush L1 and process pending profile evidence."""
        return self._commit_snapshot(self.session_db.get_messages(self.session_id))

    def _end_session(self):
        snapshot = self.session_db.get_messages(self.session_id)
        self._commit_snapshot(snapshot)
        self.manager.on_session_end(snapshot)

    def _commit_snapshot(self, messages):
        from kylinmemory.user_profile.runtime import commit_user_profile_session
        self._refresh_profile_client()
        # Only the standalone runtime has just read this snapshot from the
        # owning store. Host callbacks must continue to verify their own rows.
        if self.provider:
            self.provider._boundary_snapshot = (self.session_id, messages)
        try:
            return {'profile': commit_user_profile_session(self.agent, messages)}
        finally:
            if self.provider:
                self.provider._boundary_snapshot = None

    @scoped
    @writable
    def consolidate(self):
        """Explicit competition/batch operation; does not alter automatic timing."""
        if not self.provider:
            return {'success': True, 'skipped': True}
        pipeline = self.provider._pipeline
        first = pipeline.flush_session(self.provider._scheduler_key(self.session_id), run_l2=False,
            session_id=self.session_id, team_id=self.team_id, agent_id=self.agent_id,
            user_id=self.provider.user_key, task_id=self.task_id)
        if first.get('success') is False:
            return first
        return pipeline.run_l2(self.provider._scheduler_key(self.session_id), source='manual',
            session_id=self.session_id, team_id=self.team_id, agent_id=self.agent_id, user_id=self.provider.user_key,
            task_id=self.task_id)

    @scoped
    def sleep_consolidate(self, *, retention_days: int = 30):
        """Report offline maintenance candidates without deleting records."""
        from datetime import datetime, timedelta, timezone
        import re

        if type(retention_days) is not int or not 0 <= retention_days <= 36500:
            raise ValueError('retention_days must be an integer between 0 and 36500')
        if not self.provider:
            return {'skipped': True, 'reason': 'memory_disabled'}
        pipeline = self.provider._pipeline
        scope = dict(team_id=self.team_id, agent_id=self.agent_id,
                     user_id=self.provider.user_key, task_id=self.task_id)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
        expired = pipeline.atoms.count_expired_ephemeral(**scope, cutoff_iso=cutoff)
        texts = []
        for entry in self.scenes():
            try:
                texts.append(pipeline.read_scoped_scene(entry['filename'], **scope))
            except (ValueError, OSError):
                continue
        pending = 0
        for text in texts:
            sections = re.split(r'^#{1,2}[ \t]+([^\n]+)\n', text, flags=re.M)
            for heading, content in zip(sections[1::2], sections[2::2]):
                if heading.strip() not in {'待确认', '矛盾点', '待确认/矛盾点', '待确认问题'}:
                    continue
                lines = (line.strip().lstrip('-*+').strip().rstrip('。.').casefold()
                         for line in content.splitlines())
                if any(line not in {'', '无', '暂无', 'none', 'n/a'} for line in lines):
                    pending += 1
                    break
        profile = self.agent._user_profile_runtime
        health = {'status': 'disabled'}
        if profile is not None:
            from kylinmemory.user_profile.storage import ProfileNotFoundError, ProfileDecryptionError
            try:
                entries = profile.service.store.load(profile.user_id).entries
            except ProfileNotFoundError:
                health = {'status': 'missing'}
            except ProfileDecryptionError:
                health = {'status': 'unreadable'}
            else:
                active = [entry for entry in entries.values() if not entry.archived]
                supported = sum(any(ev.quote in text for ev in entry.evidence for text in texts) for entry in active)
                health = {'status': 'ok' if supported == len(active) else 'review',
                          'active_entries': len(active), 'scene_supported': supported}
        return {'report_only': True, 'expired_ephemeral_candidates': expired,
                'pending_user_confirmation': pending, 'profile': health,
                'duplicates': pipeline.atoms.duplicate_candidates(**scope)}

    @scoped
    def call_memory_tool(self, name: str, arguments: dict):
        """Invoke a public read tool; the standalone API grants no management authority."""
        from kylinmemory.memory.tools import response, schemas

        if not self.provider or name not in {tool['name'] for tool in schemas()}:
            return response(error='tool_not_enabled')
        return self.provider.handle_tool_call(name, arguments)

    @scoped
    @writable
    def switch_session(self, session_id: str, *, reset: bool = False):
        if self._is_child:
            raise PermissionError('Fork a new task handle for another session')
        if not session_id:
            raise ValueError('session_id must not be empty')
        previous = self.session_id
        # The host commits while the old ID is still active, before emitting
        # on_session_switch. The standalone API must own that boundary too.
        self._end_session()
        self.session_db.ensure_session(session_id, source=self.platform, user_id=self.user_id)
        self.session_id = self.agent.session_id = session_id
        self.manager.on_session_switch(session_id, parent_session_id=previous, reset=reset)

    @scoped
    def status(self):
        result = {'home': str(self.home), 'session_id': self.session_id, 'l0': 0, 'l1': 0, 'l2': len(self.scenes()), 'profile_enabled': self.agent._user_profile_runtime is not None}
        if self.provider:
            p = self.provider
            scope = dict(team_id=self.team_id, agent_id=self.agent_id, user_id=p.user_key)
            if self._is_child:
                scope['task_id'] = self.task_id
            result['l0'] = self.memory_db.count_l0_conversations(**scope)
            result['l1'] = p._pipeline.atoms.count_atoms(**scope)
        return result

    def close(self):
        with self._lock, runtime_context(self.home, self.config):
            if self._closed:
                return
            try:
                if not self._local_only:
                    self._end_session()
            finally:
                self.manager.shutdown_all()
                profile = self.agent._user_profile_runtime
                if profile is not None:
                    from kylinmemory.user_profile.storage import FileKeyProvider
                    service = getattr(profile, 'service', None)
                    provider = getattr(getattr(service, 'store', None), 'key_provider', None)
                    if isinstance(provider, FileKeyProvider):
                        provider.clear_cache()
                self.memory_db.close()
                for client in self._client_cache.values():
                    close = getattr(client, 'close', None)
                    if callable(close):
                        close()
                self._client_cache.clear()
                if self._router is not None:
                    self._router.close()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
