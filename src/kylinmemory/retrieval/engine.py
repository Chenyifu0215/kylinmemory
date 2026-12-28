"""Scoped candidate generation and reciprocal-rank fusion for the memory layers."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import logging
from threading import Lock

from kylinmemory.common.timestamps import normalize_validity_time, utc_iso
from . import graph
from .assist import expand_query_with_llm, is_low_confidence
from .packer import deduplicate_atoms
from .temporal import parse_temporal_cue, temporal_match_bonus
from .tokenizer import build_fts_match, query_terms

logger = logging.getLogger(__name__)
_FIELDS = dict(team_id="teamId", user_id="userId", agent_id="agentId", task_id="taskId",
               session_id="sessionId")


def _filters(scope):
    predicates, args = [], []
    for key in _FIELDS:
        value = scope.get(key)
        if value or (scope.get('exact_scope') and value is not None):
            predicates.append(f'r.{key}=?')
            args.append(value)
    types = scope.get('types')
    if types:
        predicates.append('r.type IN (' + ','.join('?' for _ in types) + ')')
        args.extend(types)
    if at := scope.get('valid_at'):
        predicates.extend(['julianday(coalesce(r.valid_from,r.created_time))<=julianday(?)',
                           '(r.valid_until IS NULL OR julianday(r.valid_until)>julianday(?))'])
        args.extend([at, at])
    return ' AND '.join(predicates) or '1', args


def _allowed(atom, scope):
    for key, attr in _FIELDS.items():
        value = scope[key]
        if (value or (scope['exact_scope'] and value is not None)) and getattr(atom, attr) != value:
            return False
    return (not scope['types'] or atom.type in scope['types']) and (
        not scope['valid_at'] or atom.active_at(scope['valid_at']))


def _copy_hits(hits):
    # Atom and diagnostics are mutable public results. Share only immutable fields.
    return [(replace(atom, entities=atom.entities.copy(), keywords=atom.keywords.copy(),
                     source_message_ids=atom.source_message_ids.copy(), timestamps=atom.timestamps.copy(),
                     metadata=deepcopy(atom.metadata)),
             {k: v.copy() if isinstance(v, dict) else v for k, v in info.items()})
            for atom, info in hits]


class RetrievalEngine:
    def __init__(self, store, extra_channels=(), assist_fn=None, main_runtime=None):
        self.store = store
        self.channels = list(extra_channels)
        self.assist_fn = assist_fn
        self.runtime = main_runtime
        self._cache = OrderedDict()
        self._guard = Lock()
        self._version = None
        self._expires = ''

    def register_channel(self, channel):
        self.channels.append(channel)
        self.clear_cache()

    def clear_cache(self):
        with self._guard:
            self._cache.clear()

    def cache_version(self):
        db = self.store.l0_db
        return self.store.cache_version(), db.cache_version() if db is not None else None

    def _cached(self, key, version, now):
        with self.store._lock, self._guard:
            if self.store._closed:
                return None
            if version != self._version or now >= self._expires:
                self._cache.clear()
                self._version = version
                # Time alone can make a cached miss become a hit or a current fact expire.
                self._expires = self.store._conn.execute("""
                    SELECT min(bound) FROM (
                      SELECT min(coalesce(valid_from,created_time)) bound FROM l1_records
                      WHERE coalesce(valid_from,created_time)>?
                      UNION ALL SELECT min(valid_until) FROM l1_records WHERE valid_until>?
                    )""", (now, now)).fetchone()[0] or '9999'
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def _current_evidence(self, hits, scope):
        """Do not reintroduce forgotten or replaced facts through their source text."""
        if not hits or not scope['valid_at']:
            return hits
        where, args = _filters({**scope, 'valid_at': None})
        marks = ','.join('?' for _ in hits)
        with self.store._lock:
            if self.store._closed:
                return []
            hidden = set(map(tuple, self.store._conn.execute(f"""
                SELECT r.session_id,s.message_id FROM l1_sources s JOIN l1_records r ON r.id=s.atom_id
                WHERE s.message_id IN ({marks}) AND {where}
                AND julianday(r.valid_until)<=julianday(?)""",
                (*[h.message_id for h in hits], *args, scope['valid_at']))))
        return [h for h in hits if (h.session_id, h.message_id) not in hidden]

    def hints(self, scope):
        where, args = _filters(scope)
        with self.store._lock:
            def popular(field, join=''):
                rows = self.store._conn.execute(f"""SELECT {field} FROM l1_records r {join}
                    WHERE {where} AND {field}<>'' GROUP BY {field}
                    ORDER BY count(*) DESC,{field} LIMIT 12""", args)
                return [r[0][:80] for r in rows]
            return dict(scene_hints=popular('r.scene_name'),
                        entity_hints=popular('e.entity', 'JOIN l1_entities e ON e.atom_id=r.id'))

    def search_bundle(self, query, *, team_id='', user_id='', agent_id='', task_id='', session_id='',
                      types=None, exact_scope=False, limit=None, mode=None, multi_hop=False, as_of=None,
                      include_superseded=False, score_threshold=None, allow_assist=True, include_l0=None,
                      l0_limit=3):
        if self.store._closed or not query or not query.strip():
            return [], []
        cfg = self.store.retrieval
        now = datetime.now(timezone.utc)
        at = normalize_validity_time(as_of) if as_of else None
        scope = dict(team_id=team_id, user_id=user_id, agent_id=agent_id, task_id=task_id,
                     session_id=session_id, types=tuple(types or ()), exact_scope=exact_scope,
                     valid_at=at or (None if include_superseded else utc_iso(now)))
        size = self.store.retrieval_limit(limit)
        pool = max(size, min(64, int(cfg.get('candidate_k', 24))))
        local = (mode or cfg.get('mode')) in ('fts', 'lexical', 'fts_only')
        threshold = float(cfg.get('score_threshold', .5) if score_threshold is None else score_threshold)
        assist = cfg.get('llm_assist')
        if not isinstance(assist, dict):
            assist = {}
        use_assist = allow_assist and not local and assist.get('enabled') is True
        raw = cfg.get('enable_l0_recall', True) if include_l0 is None else include_l0
        # L0 is never searched across tenants or tasks, even in a wildcard L1 query.
        raw = raw and not scope['types'] and self.store.l0_db is not None and exact_scope and task_id is not None
        key = (query, team_id, user_id, agent_id, task_id, session_id, scope['types'], exact_scope,
               size, local, multi_hop, at, include_superseded, threshold, raw, l0_limit,
               now.date(), repr(cfg))
        cacheable = not (self.channels or use_assist) and len(query) <= 4096
        if cacheable:
            version = self.cache_version()
            cached = self._cached(key, version, utc_iso(now))
            if cached is not None:
                return _copy_hits(cached[0]), list(cached[1])
        evidence = []
        if raw:
            evidence = self.store.l0_db.search_l0_scoped(
                query, team_id=team_id, user_id=user_id, agent_id=agent_id, task_id=task_id,
                session_id=session_id, limit=min(50, l0_limit), as_of=at)
            evidence = self._current_evidence(evidence, scope)
        hits = self._rank(query, scope, evidence, size, pool, local, multi_hop, threshold, now)
        if use_assist:
            try:
                low = is_low_confidence(hits, float(assist.get('confidence_threshold', .0175)),
                                        int(assist.get('min_results', 1)))
                terms = expand_query_with_llm(query, config=assist, assist_fn=self.assist_fn,
                                              main_runtime=self.runtime, **self.hints(scope)) if low else []
                if not terms:
                    return hits, evidence
                more = self._rank(' '.join(terms), scope, [], size, pool, True, False, threshold, now)
                if more:
                    for _, info in more:
                        info['assist_triggered'] = True
                    seen = {a.id for a, _ in more}
                    hits = (more + [h for h in hits if h[0].id not in seen])[:size]
            except Exception:
                logger.debug("Optional recall unavailable, using local ranking")
        if cacheable and version == self.cache_version():
            with self._guard:
                if self._version == version:
                    self._cache[key] = _copy_hits(hits), tuple(evidence)
                    if len(self._cache) > 128:
                        self._cache.popitem(last=False)
        return hits, evidence

    def _candidates(self, query, terms, scope, evidence, cue, pool):
        store = self.store
        where, args = _filters(scope)

        def fetch(source, condition, params, order="r.priority DESC,r.updated_time DESC,r.id"):
            sql = f"""SELECT r.* FROM {source} JOIN l1_records r ON {condition}
                      WHERE {where} ORDER BY {order} LIMIT ?"""
            return store._rows(store._conn.execute(sql, (*params, *args, pool)).fetchall())

        if terms:
            yield 'fts', 1, fetch('l1_fts', 'r.rowid=l1_fts.rowid AND l1_fts MATCH ?',
                                  [build_fts_match(terms)],
                                  'bm25(l1_fts,4.0,3.2,1.5,1.0),r.priority DESC,r.updated_time DESC,r.id')
            names = list(dict.fromkeys([query.strip().casefold(), *terms]))
            conditions = ' OR '.join('(entity>=? AND entity<?)' for _ in names)
            params = [bound for name in names for bound in (name, name + chr(0x10ffff))]
            entities = fetch(f'(SELECT DISTINCT atom_id FROM l1_entities WHERE {conditions}) e',
                             'r.id=e.atom_id', params)
            if entities:
                whole = query.strip().casefold()
                direct = any(e.startswith(whole) for a in entities for e in a.entities)
                if direct:
                    entities.sort(key=lambda a: not any(e.startswith(whole) for e in a.entities))
                yield 'entity', 1.15 if direct else .85, entities
                # Only the highest ranked entities seed automatic expansion.
                # Keep two-hop personalized ranking for explicit multi_hop queries.
                seeds = [a.id for a in entities[:4]]
                marks = ','.join('?' for _ in seeds)
                cutoff = scope['valid_at'] or utc_iso()
                edges = f'''(SELECT neighbor, sum(weight) AS support FROM (
                    SELECT dst_id AS neighbor, weight FROM l1_edges
                     WHERE src_id IN ({marks}) AND created_time<=?
                    UNION ALL
                    SELECT src_id AS neighbor, weight FROM l1_edges
                     WHERE dst_id IN ({marks}) AND created_time<=?
                ) GROUP BY neighbor) edges'''
                neighbors = fetch(edges, f'r.id=edges.neighbor AND r.id NOT IN ({marks})',
                                  [*seeds, cutoff, *seeds, cutoff, *seeds], 'edges.support DESC,r.id')
                yield 'neighbor', .22, neighbors
        if cue.explicit_dates:
            conditions = ' OR '.join("t.value LIKE ?" for _ in cue.explicit_dates)
            yield 'date', .85, fetch('l1_records d', f"""r.id=d.id AND EXISTS (
                SELECT 1 FROM json_each(d.timestamps_json) t WHERE {conditions})""",
                [d+'%' for d in cue.explicit_dates])
        if evidence:
            matches = ' OR '.join('(s.message_id=? AND r.session_id=?)' for _ in evidence)
            yield 'source', .8, fetch('l1_sources s', f'r.id=s.atom_id AND ({matches})',
                                     [v for hit in evidence for v in (hit.message_id, hit.session_id)])

    def _expand(self, atoms, scope, limit):
        store = self.store
        tenants = {(a.teamId, a.userId, a.agentId, a.taskId) for a in atoms}

        def allowed(row):
            atom = store._row(row, entities=[])
            if (atom.teamId, atom.userId, atom.agentId, atom.taskId) in tenants and _allowed(atom, scope):
                return atom
            return None

        result = graph.expand(store._conn, {a.id: a for a in atoms}, allowed,
                              scope['valid_at'] or utc_iso())
        expanded = [atom for atom, _ in result[:limit]]
        entities = store._load_entities_map([atom.id for atom in expanded])
        for atom in expanded:
            atom.entities = entities.get(atom.id, [])
        return result[:limit]

    def _rank(self, query, scope, evidence, size, pool, local, multi, threshold, now):
        cue = parse_temporal_cue(query)
        terms = query_terms(query)
        candidates, scores = {}, {}

        def vote(name, weight, atoms):
            for rank, atom in enumerate(atoms, 1):
                info = scores.setdefault(atom.id, dict(lexical_rank=None, channel_ranks={}, final_score=0.0))
                if name in info['channel_ranks']:
                    continue
                candidates.setdefault(atom.id, atom)
                info['channel_ranks'][name] = rank
                if name == 'fts':
                    info['lexical_rank'] = rank
                info['final_score'] += weight / (60 + rank)

        with self.store._lock:
            if self.store._closed:
                return []
            for name, weight, atoms in self._candidates(query, terms, scope, evidence, cue, pool):
                vote(name, weight, atoms)
        if not local:
            for channel in self.channels:
                try:
                    pairs = [(a, score) for a, score in channel.search(query, limit=pool, scope=scope.copy())
                             if score >= threshold and _allowed(a, scope)][:pool]
                    vote(channel.name, channel.weight, [a for a, _ in pairs])
                    for a, score in pairs:
                        scores[a.id].setdefault('external_scores', {})[channel.name] = score
                except Exception:
                    logger.debug('External search unavailable')
        for uid, atom in candidates.items():
            info = scores[uid]
            half = 180 if atom.type in ('instruction', 'persona') else 30
            try:
                stamp = datetime.fromisoformat((atom.updatedAt or atom.createdAt).replace('Z', '+00:00'))
                age = max(0, (now - (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc))).days)
            except ValueError:
                age = 36500
            info['temporal_bonus'] = temporal_match_bonus(atom, cue, now)
            priority = 100 if atom.priority == -1 else atom.priority
            info['final_score'] *= 1 + .06*2**(-age/half) + .0006*priority + info['temporal_bonus']
        ranked = sorted(((a, scores[a.id]) for a in candidates.values()),
                        key=lambda item: (-item[1]['final_score'], item[0].id))
        threshold = float(self.store.retrieval.get('dedup_threshold', .9))
        hits = []
        for candidate in deduplicate_atoms(ranked, threshold):
            hits.append(candidate)
            if len(hits) == size:
                break
        if multi and hits and size > 1:
            with self.store._lock:
                if not self.store._closed:
                    extra = self._expand([a for a, _ in hits], scope, 1)
                    if extra:
                        atom, score = extra[0]
                        hits = hits[:size-1] + [(atom, dict(graph_score=score, final_score=score))]
        return hits
