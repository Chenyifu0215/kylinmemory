"""Scoped candidate generation and reciprocal-rank fusion for the memory layers."""
from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
import json
import logging
import re
from threading import Lock

from kylinmemory.common.timestamps import normalize_validity_time, utc_iso
from . import graph, single_hop
from .assist import expand_query_with_llm, fuse_rewrite, is_low_confidence, weak_query_evidence
from .channels import L0Hit
from .packer import LAST_REPLY, RAW_CUE, REPLY_CUE, deduplicate_atoms
from .qa_evidence import prioritize_sources, question_anchors, quoted_detail
from .questions import Question
from .temporal import open_time_query, parse_temporal_cue, relative_window, temporal_match_bonus
from .tokenizer import build_fts_match, index_text, query_terms, search_terms, span_scores, span_terms

logger = logging.getLogger(__name__)
_PREF_INTENT = re.compile(
    r"\b(?:recommend(?:ations?)?|suggest(?:ions?)?|advice|tips?|suitable|preferences?)\b"
    r"|\bwhat do i (?:prefer|like)\b|推荐|建议|适合我|帮我选|挑什么|要注意|注意啥|喜欢什么|平时习惯|我的偏好",
    re.I | re.ASCII,
)
_PREF_FRAME = frozenset(
    "advice tip tips suggest suggestion suggestions recommend recommendation recommendations "
    "useful interesting interest resources resource upcoming upcom soon lately".split()
)
_FIELDS = dict(team_id="teamId", user_id="userId", agent_id="agentId", task_id="taskId")
_DISTINCTIVE_ENTITY_MAX = 8


def _answered_by_source(query, evidence):
    """A single scoped user message must cover at least 75% of the query."""
    if not evidence:
        return False
    terms = set(search_terms(query))
    return bool(terms) and any(
        row.role == 'user' and 4 * len(terms.intersection(index_text(row.content, stem=False).split())) >= 3 * len(terms)
        for row in evidence
    )


def _select_evidence(rows, turns, limit, history, *, sources=None):
    """Spend one shared budget. Only questions about replies reserve a pair first."""
    selected = {}

    def key(row):
        return (row.role, row.content) if sources is not None else row.message_id

    def add_users(items, cap=limit):
        for row in items:
            if len(selected) >= cap:
                break
            if row.role == 'user':
                selected.setdefault(key(row), row)

    def direct():
        # A loose match to an assistant reply must never displace a user
        # hit. Preserve source order for QA with no matching replies.
        if turns:
            # Keep direct L1 proof even if a loose assistant match brought
            # in several raw user hits. A requested reply still comes first.
            add_users(rows, limit - 3 if sources and not history else limit)
        add_users(sources or ())
        add_users(rows)

    if not history:
        direct()
    if turns and len(selected) < limit:
        order = [h.message_id for h in rows]
        if history:
            order.extend(turns)
        for mid in dict.fromkeys(order):
            if mid not in turns:
                continue
            question, answer = turns[mid]
            if history and limit == 1:
                return [answer]
            # Identical text in another session is not this reply's anchor.
            existing = selected.get(key(question))
            if existing and existing.message_id != question.message_id:
                continue
            if len(selected.keys() | {key(question), key(answer)}) > limit:
                continue
            selected.setdefault(key(question), question)
            selected.setdefault(key(answer), answer)
            if not history or len(selected) == limit:
                break
    if history:
        direct()
    return list(selected.values())


def _filters(scope):
    predicates, args, fields = [], [], []
    for key in _FIELDS:
        value = scope.get(key)
        if value or (scope.get('exact_scope') and value is not None):
            fields.append(f'{key}=?')
            args.append(value)
    if fields:
        op = "=" if len(fields) == len(_FIELDS) else "IN"
        predicates.append(f"r.scope_id {op} (SELECT scope_id FROM l1_scopes WHERE " + " AND ".join(fields) + ")")
    if 'session_atoms' in scope:
        predicates.append("r.id IN (SELECT value FROM json_each(?))")
        args.append(json.dumps(list(scope['session_atoms'])))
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
    if 'session_atoms' in scope and atom.id not in scope['session_atoms']:
        return False
    for key, attr in _FIELDS.items():
        value = scope[key]
        if (value or (scope['exact_scope'] and value is not None)) and getattr(atom, attr) != value:
            return False
    return (not scope['types'] or atom.type in scope['types']) and (
        not scope['valid_at'] or atom.active_at(scope['valid_at']))


def _copy_hits(hits):
    # Atom and diagnostics are mutable public results. Share only immutable fields.
    result = []
    for atom, info in hits:
        # as_dict already copies all list fields. Only metadata can nest containers.
        fields = atom.as_dict()
        if atom.metadata:
            fields['metadata'] = deepcopy(atom.metadata)
        scores = {k: v.copy() if isinstance(v, (dict, list)) else v for k, v in info.items()}
        result.append((type(atom)(**fields, _source_links=atom._source_links), scores))
    return result


class RetrievalEngine:
    def __init__(self, store, extra_channels=(), assist_fn=None, main_runtime=None):
        self.store = store
        self.channels = list(extra_channels)
        self.assist_fn = assist_fn
        self.runtime = main_runtime
        self._cache = OrderedDict()
        self._guard = Lock()

    def register_channel(self, channel):
        self.channels.append(channel)
        self.clear_cache()

    def clear_cache(self):
        with self._guard:
            self._cache.clear()

    def cache_version(self, bucket=None, *, include_l0=True):
        db = self.store.l0_db
        return self.store.cache_version(bucket), db.cache_version() if include_l0 and db is not None else None

    def _cached(self, key, version, now):
        with self._guard:
            entry = self._cache.get(key)
            if entry and entry[0] == version and now < entry[1]:
                self._cache.move_to_end(key)
                return entry[2:]
        return None

    def _next_boundary(self, now):
        # Both minima use covering indexes. A future fact can invalidate a miss.
        return self.store._conn.execute("""
            SELECT min(bound) FROM (
              SELECT min(coalesce(valid_from,created_time)) bound FROM l1_records
              WHERE coalesce(valid_from,created_time)>?
              UNION ALL SELECT min(valid_until) FROM l1_records WHERE valid_until>?
            )""", (now, now)).fetchone()[0] or '9999'

    def _current_evidence(self, hits, scope):
        """Do not reintroduce forgotten or replaced facts through their source text."""
        hidden = self.hidden_source_ids([h.message_id for h in hits], scope)
        return [h for h in hits if h.message_id not in hidden]

    def _reply_turns(self, ids, scope, *, latest=False):
        """Only expose a reply if both sides are visible at the requested time."""
        at = scope.get("valid_at")
        cutoff = int(datetime.fromisoformat(at).timestamp() * 1000) if at else None
        turns = self.store.l0_db.read_qa_turns(
            ids, **{k: scope[k] for k in _FIELDS}, session_id=scope.get("session_id"),
            cutoff_ms=cutoff, latest=latest)
        hidden = self.hidden_source_ids([h.message_id for pair in turns.values() for h in pair], scope)
        return {mid: pair for mid, pair in turns.items() if not any(h.message_id in hidden for h in pair)}

    def hidden_source_ids(self, message_ids, scope):
        if not message_ids:
            return set()
        where, args = _filters({k: scope.get(k) for k in (*_FIELDS, 'exact_scope')})
        ids = json.dumps(message_ids)
        with self.store._lock:
            if self.store._closed:
                return set(message_ids)
            return {row[0] for row in self.store._conn.execute(f"""
                WITH requested AS (SELECT value AS mid FROM json_each(?))
                SELECT s.message_id FROM l1_sources s JOIN l1_records r ON r.id=s.atom_id
                WHERE s.message_id IN requested AND {where}
                AND (r.forgotten=1 OR (julianday(r.valid_until)<=julianday(?) AND NOT EXISTS (
                    SELECT 1 FROM l1_sources carried JOIN l1_records n ON n.id=carried.atom_id
                    WHERE carried.atom_id=r.superseded_by AND carried.message_id=s.message_id
                      AND n.scope_id=r.scope_id AND carried.link_kind='merge'
                )))
                UNION ALL
                SELECT r.message_id FROM l1_hidden_sources r
                WHERE r.message_id IN requested AND {where}
            """, (ids, *args, scope['valid_at'], *args))}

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

    def search_bundle(self, query, **options):
        return self.search_with_quality(query, **options)[:2]

    def search_with_quality(self, query, **options):
        """Return (facts, evidence, diagnostics), including on a complete miss."""
        return self._search_bundle(query, self.channels, **options)

    def search_local(self, query, **options):
        """Conflict checks and timeout recovery must never contact external services."""
        return self._search_bundle(query, (), allow_assist=False, **options)[:2]

    def _search_bundle(self, query, channels, /, *, team_id='', user_id='', agent_id='', task_id='', session_id=None,
                      types=None, exact_scope=False, limit=None, multi_hop=False, as_of=None,
                      include_superseded=False, score_threshold=None, allow_assist=True,
                      l0_limit=3, allow_learning=True, _supplement=True, _qa=False):
        quality = dict(top_score=0., span_coverage=0., strict_hit_count=0, matched_entity_count=0,
                       strict_evaluated=False, span_evaluated=False, has_distinctive_entity=False)
        if self.store._closed or not query or not query.strip():
            return [], [], quality
        if session_id == '':
            session_id = None
        cfg = self.store.retrieval
        now = datetime.now(timezone.utc)
        at = normalize_validity_time(as_of) if as_of else None
        reference = (datetime.fromisoformat(at) if at else now).astimezone(self.store.calendar_zone)
        scope = dict(team_id=team_id, user_id=user_id, agent_id=agent_id, task_id=task_id,
                     session_id=session_id, types=tuple(types or ()), exact_scope=exact_scope,
                     valid_at=at or (None if include_superseded else utc_iso(now)))
        size = self.store.retrieval_limit(limit)
        pool = max(size, min(64, int(cfg.get('candidate_k', 24))))
        threshold = float(cfg.get('score_threshold', .5) if score_threshold is None else score_threshold)
        assist = cfg.get('llm_assist')
        if not isinstance(assist, dict):
            assist = {}
        use_assist = allow_assist and assist.get('enabled') is True
        # L0 is never searched across tenants or tasks, even in a wildcard L1 query.
        raw = l0_limit > 0 and not scope['types'] and self.store.l0_db is not None and exact_scope and task_id is not None
        key = (query, team_id, user_id, agent_id, task_id, session_id, scope['types'], exact_scope,
               size, multi_hop, at, include_superseded, threshold, raw, l0_limit, _supplement, _qa,
               reference.date(), repr(cfg))
        cacheable = not (channels or use_assist) and len(query) <= 4096
        session_filter = session_id is not None
        if cacheable:
            tenant = (team_id, user_id, agent_id, task_id)
            bucket = tenant if exact_scope and None not in tenant else None
            version = self.cache_version(bucket, include_l0=raw or session_filter)
            cached = self._cached(key, version, utc_iso(now))
            if cached is not None:
                return _copy_hits(cached[0]), list(cached[1]), cached[2].copy()
        if session_filter:
            scope['session_atoms'] = self.store.session_atom_ids(session_id)
        evidence = []

        latest = bool(LAST_REPLY.fullmatch(query.strip()))
        history = latest or bool(REPLY_CUE.search(query))
        verbatim = history or bool(RAW_CUE.search(query))
        sampled = []
        turns = {}
        searched_l0 = False

        def load_evidence():
            nonlocal searched_l0
            searched_l0 = True
            rows = [] if latest else self.store.l0_db.search_l0_scoped(
                query, team_id=team_id, user_id=user_id, agent_id=agent_id, task_id=task_id,
                session_id=session_id, limit=min(50, l0_limit if verbatim else 3 * l0_limit), as_of=at)
            anchors = [h.message_id for h in rows if history or h.role == 'assistant']
            if anchors or latest:
                turns.update(self._reply_turns(anchors, scope, latest=latest))
                if latest:
                    rows = [answer for _, answer in turns.values()]
            sampled.extend(h for h in self._current_evidence(rows, scope)
                           if h.role == "user" or h.message_id in turns)
            # Extra rows are for evidence diversity only, never extra RRF votes.
            evidence.extend(sampled[:l0_limit])

        deferred = None
        if raw:
            if verbatim:
                load_evidence()
            else:
                deferred = load_evidence
        question = Question.parse(query) if _supplement and not multi_hop else None
        hits = self._rank(query, scope, evidence, size, pool, channels, multi_hop, threshold, reference,
                          deferred=deferred, quality=quality, supplement=_supplement, question=question)
        # Keep the diagnostics on the original query scale. A rewritten
        # query's coverage is measured against a different set of terms.
        if hits:
            quality['top_score'] = hits[0][1]['final_score']
            spans = [info['span_coverage'] for _, info in hits if 'span_coverage' in info]
            quality['span_evaluated'] = bool(spans)
            quality['span_coverage'] = max(spans, default=0.)
        if use_assist and not (verbatim and _answered_by_source(query, evidence)):
            try:
                low = is_low_confidence(
                    hits, threshold=float(assist.get('confidence_threshold', .0175)),
                    min_results=int(assist.get('min_results', 1)),
                    only_on_empty={'confidence_threshold', 'min_results'}.isdisjoint(assist),
                )
                terms = []
                # A rewrite keeps the local winner. It needs a free position
                # to help a nonempty result and must not start a second hop.
                if low or (not multi_hop and size > 1 and weak_query_evidence(quality)):
                    # Only custom adapters consume the scoped vocabulary.
                    hints = self.hints(scope) if self.assist_fn else {}
                    terms = expand_query_with_llm(query, config=assist, assist_fn=self.assist_fn,
                                                  main_runtime=self.runtime, **hints)
                more = self._rank(' '.join(terms), scope, [], size, pool, (), False,
                                  threshold, reference) if terms else []
                if more:
                    if (not hits and allow_learning and assist.get('learn_keywords') is True
                            and exact_scope and not at and not include_superseded
                            and team_id and user_id and agent_id and task_id is not None):
                        self._learn(query, more[0][0])
                    hits = fuse_rewrite(hits, more, size, question=question, multi_hop=multi_hop)
            except Exception:
                logger.debug("Optional recall unavailable, using local ranking")
        if hits and sampled and not verbatim:
            covered = {mid for atom, _ in hits for mid in atom.source_message_ids}
            if covered:
                sampled.sort(key=lambda row: row.message_id in covered)
                evidence = sampled[:l0_limit]
        if raw and history and not latest and not turns and hits:
            # A topic can match an L1 paraphrase but neither verbatim message.
            anchors = [mid for atom, _ in hits[:3] for mid in atom.source_message_ids[:3]]
            if anchors:
                turns.update(self._reply_turns(anchors, scope))
        # Even a full L1 result can miss a detail lost during extraction.
        # Search once, after ranking. This evidence never votes or triggers a rewrite.
        independent = None
        if raw and not searched_l0 and question and not include_superseded and len(hits) == size:
            def load_independent():
                rows = self.store.l0_db.search_l0_scoped(
                    query, team_id=team_id, user_id=user_id, agent_id=agent_id, task_id=task_id,
                    session_id=session_id, limit=3, as_of=scope['valid_at'], topics=question.topics)
                return self._current_evidence(rows, scope)

            independent = question.independent_source(hits, load_independent)
        # Resolve pairs once, after all direct evidence is known. Context
        # expansion must never create extra lexical votes.
        if raw and _qa:
            evidence = self._qa_evidence(query, hits, evidence, turns, history, scope, at, l0_limit,
                                         independent=independent, question=question)
        elif turns:
            evidence = _select_evidence(evidence, turns, l0_limit, history)
        elif independent:
            evidence = [independent]
        if cacheable:
            with self.store._lock:
                if self.store._closed or version != self.cache_version(bucket, include_l0=raw or session_filter):
                    return hits, evidence, quality
                expires = self._next_boundary(utc_iso(now))
                with self._guard:
                    self._cache[key] = version, expires, _copy_hits(hits), tuple(evidence), quality.copy()
                    self._cache.move_to_end(key)
                    if len(self._cache) > 128:
                        self._cache.popitem(last=False)
        return hits, evidence, quality

    def qa_bundle(self, query, *, team_id, user_id, agent_id, task_id, multi_hop=False,
                  limit=10, allow_assist=False, as_of=None):
        """Bound direct sources, matching replies and spare user neighbors to five rows."""
        if not all((team_id, user_id, agent_id)) or task_id is None:
            raise ValueError("QA requires a complete scope")
        return self._search_bundle(
            query, self.channels, team_id=team_id, user_id=user_id, agent_id=agent_id, task_id=task_id,
            exact_scope=True, limit=limit, multi_hop=multi_hop, allow_assist=allow_assist,
            allow_learning=False, l0_limit=5, as_of=as_of, _qa=True)[:2]

    def _qa_evidence(self, query, hits, rows, turns, history, scope, at, limit, *, independent=None, question=None):
        cutoff = int(datetime.fromisoformat(at).timestamp() * 1000) if at else None
        db = self.store.l0_db
        atoms = [a for a, _ in hits[:10]]
        groups = db.read_user_evidence_batch(atoms, **{k: scope[k] for k in _FIELDS})
        sources = {r['id']: L0Hit(r['id'], r['session_id'], 'user', r['content'], r['timestamp'], 0.)
                   for group in groups for r in group if cutoff is None or r['timestamp'] <= cutoff}
        visible = {h.message_id: h for h in self._current_evidence(sources.values(), scope)}
        grouped = [[visible[r['id']] for r in group if r['id'] in visible] for group in groups]
        current = prioritize_sources(query, atoms, grouped, calendar_zone=self.store.calendar_zone)
        selected = _select_evidence(rows, turns, limit, history, sources=current)
        if independent and all(r.content != independent.content for r in selected):
            # A fact with several sources may push another fact's only proof
            # down to the final slot. Protect it as well as the first three rows.
            if len(selected) == limit:
                protected = {next((r.message_id for r in selected if r.message_id in a.source_message_ids), None)
                             for a in atoms[:3]}
                for pos in range(limit - 1, 2, -1):
                    if selected[pos].message_id not in protected:
                        selected.pop(pos)
                        break
            if len(selected) < limit:
                selected.append(independent)
        if not current or len(selected) >= limit:
            return selected
        seen = {h.content for h in selected if h.role == 'user'}
        detail = quoted_detail(query, atoms, grouped, seen)
        if detail:
            selected.append(detail)
            seen.add(detail.content)
        if len(selected) < limit:
            # In a transcript two successive user rows can be different speakers.
            # Only give a question's immediate follow-up priority in spare slots.
            questions = question_anchors(grouped, question.topics if question else ())
            neighbors = db.read_adjacent_user_evidence(
                [h.message_id for h in current[:3]], questions=questions,
                **{k: scope[k] for k in _FIELDS}, cutoff_ms=cutoff)
            for row in self._current_evidence(neighbors, scope):
                if row.content not in seen:
                    selected.append(row)
                    seen.add(row.content)
                    if len(selected) == limit:
                        break
        return selected

    def _learn(self, query, atom):
        """Persist only short original terms from a successful zero-hit rewrite."""
        try:
            from kylinmemory.security.redact import redact_sensitive_text

            if (len(query) > 512 or '@' in query or RAW_CUE.search(query)
                    or redact_sensitive_text(query, force=True) != query):
                return
            cues = [word for word in query_terms(query, stem=False)
                    if word.isalpha() and 2 <= len(word) <= 32
                    and word not in {'when', 'where', 'why', 'who', 'which', 'would', 'could', 'should'}]
            if cues:
                self.store.append_keywords(atom.id, cues[:2], expected=atom)
        except Exception:
            logger.debug("Skipping optional retrieval keyword update")

    def _candidates(self, query, terms, scope, cue, pool, size, multi, now, quality, supplement):
        store = self.store
        where, args = _filters(scope)

        def fetch(source, condition, params, order="r.priority DESC,r.updated_time DESC,r.id"):
            sql = f"""SELECT r.id FROM {source} JOIN l1_records r ON {condition}
                      WHERE {where} ORDER BY {order} LIMIT ?"""
            return [row[0] for row in store._conn.execute(sql, (*params, *args, pool))]

        if terms:
            def lexical(strict, words=terms, kind=''):
                restriction = " AND r.type='persona'" if kind == 'persona' else ''
                return fetch('l1_fts', 'r.rowid=l1_fts.rowid AND l1_fts MATCH ?' + restriction,
                             [build_fts_match(words, require_all=strict)],
                             'bm25(l1_fts,4.0,3.2,1.5,1.0),r.priority DESC,r.updated_time DESC,r.id')

            quality["strict_evaluated"] = 2 <= len(terms) <= 6
            strict_hits = lexical(True) if quality["strict_evaluated"] else []
            quality["strict_hit_count"] = len(strict_hits)
            fts = strict_hits
            if len(fts) < pool:
                fts = list(dict.fromkeys(fts + lexical(False)))[:pool]
            yield 'fts', 1, fts
            if _PREF_INTENT.search(query) and not scope['types']:
                topic = [term for term in search_terms(_PREF_INTENT.sub(' ', query))
                         if term not in _PREF_FRAME]
                if topic and topic != terms:
                    yield 'pref_topic', .65, lexical(False, topic)
                count = min(4, size)
                # Let topic matches compete in reranking, without widening
                # the unrelated priority-only fallback below.
                profiles = lexical(False, topic or terms, 'persona')[:min(8, pool) if topic else count]
                # Unrelated identities must never be introduced by a broad search.
                if len(profiles) < count and scope['exact_scope'] and all(
                        scope[k] is not None for k in ('team_id', 'agent_id', 'user_id', 'task_id')):
                    rows = store._conn.execute(f'''
                        SELECT r.id FROM l1_records r WHERE r.type='persona' AND {where}
                        ORDER BY r.priority DESC,r.updated_time DESC,r.id LIMIT ?
                    ''', (*args, count))
                    profiles = list(dict.fromkeys([*profiles, *(r[0] for r in rows)]))[:count]
                if profiles:
                    yield 'persona', .28, profiles
            names = list(dict.fromkeys([query.strip().casefold(), *terms]))
            prefix = 'SELECT atom_id FROM l1_entities WHERE entity>=? AND entity<?'
            ranges = (' UNION '.join([prefix] * len(names)) if len(names) > 1
                      else 'SELECT DISTINCT atom_id FROM l1_entities WHERE entity>=? AND entity<?')
            params = [bound for name in names for bound in (name, name + chr(0x10ffff))]
            entities = fetch(f'({ranges}) e',
                             'r.id=e.atom_id', params)
            hub = False
            if entities:
                whole = names[0]
                slots = ','.join('?' for _ in entities)
                direct = set(entities) if len(names) == 1 else {row[0] for row in store._conn.execute(
                    f"SELECT atom_id FROM l1_entities WHERE atom_id IN ({slots}) AND entity>=? AND entity<?",
                    (*entities, whole, whole + chr(0x10ffff)))}
                if direct:
                    entities.sort(key=lambda uid: uid not in direct)
                # Priority truncation makes a saturated partial match a weak
                # signal. Use the existing lexical order without another lookup.
                hub = not direct and len(terms) >= 2 and bool(fts) and len(entities) >= pool
                if hub:
                    # A residual entity vote can still outweigh a one-rank
                    # difference. Reward full coverage over partial matches.
                    if strict_hits and len(strict_hits) < len(fts):
                        yield 'all_terms', .10, strict_hits
                    positions = {uid: i for i, uid in enumerate(fts)}
                    entities.sort(key=lambda uid: positions.get(uid, pool))
                weight = 1.15 if direct else (.02 if hub else .85)
                yield 'entity', weight, entities
                matches = single_hop.entity_matches(store._conn, names, (where, args), scope)
                quality['matched_entity_count'] = max(map(len, matches.values()), default=0)
                quality['has_distinctive_entity'] = any(
                    degree <= _DISTINCTIVE_ENTITY_MAX
                    for mentions in matches.values() for degree, _ in mentions)
                common, topical = 0, []
                if hub and supplement and not multi and len(fts) == pool:
                    common, topic = single_hop.topic_terms(query, terms, matches, pool)
                    if topic:
                        topical = strict_hits if len(strict_hits) == pool else lexical(False, topic)
                        yield 'topic', 1., topical
                if quality['matched_entity_count'] >= 2:
                    joint = single_hop.intersection(store._conn, matches, (where, args), terms, fts, pool)
                    # If the query has an exact hit, a saturated pair of common
                    # names alone must not crowd out the subject of the question.
                    if common >= 2 and topical and strict_hits and len(joint) == pool:
                        supported = set(topical).union(strict_hits)
                        joint = [uid for uid in joint if uid in supported]
                    yield 'intersection', single_hop.INTERSECTION_WEIGHT, joint
                seeds = (fts or entities)[:4] if multi or hub else entities[:4]
                neighbors = single_hop.shared_entity_neighbors(
                    store._conn, seeds, (where, args), terms, cue, now, pool)
                yield 'neighbor', .06 if hub else .22, neighbors
        intervals = [(prefix, prefix) for prefix in cue.explicit_dates]
        if not multi and open_time_query(query, cue):
            intervals.append(relative_window(cue.relative, now.date()))
        if intervals:
            # ISO timestamps sharing a date prefix form a contiguous text interval.
            # Keep windows separate: an event in February must not match Jan OR Mar.
            windows, params = [], []
            start, end = 'r.event_start', 'r.event_end'
            if store.calendar_zone is not timezone.utc:
                start, end = 'event_day(r.event_start)', 'event_day(r.event_end)'
            for low, high in intervals:
                windows.append(f"""({start}<? AND (COALESCE({end},{start})>=?
                    OR ? LIKE {end} || '%'))""")
                params.extend((high + '\uffff', low, low))
            sql = f"""SELECT r.id FROM l1_records r WHERE ({" OR ".join(windows)}) AND {where}
                      ORDER BY r.priority DESC,r.updated_time DESC,r.id LIMIT ?"""
            rows = store._conn.execute(sql, (*params, *args, pool))
            channel = 'date' if cue.explicit_dates else 'rel_date'
            yield channel, .85, [r[0] for r in rows]

    def _sources(self, evidence, scope, pool):
        where, args = _filters(scope)
        ids = self.store.l0_db.unique_source_ids(
            {hit.message_id for hit in evidence}, **{key: scope[key] for key in _FIELDS})
        if not ids:
            return []
        keys = 's.message_id IN (' + ','.join('?' for _ in ids) + ')'
        sql = f"""SELECT DISTINCT r.id FROM l1_sources s JOIN l1_records r ON r.id=s.atom_id
                  WHERE ({keys}) AND {where} ORDER BY r.priority DESC,r.updated_time DESC,r.id LIMIT ?"""
        return [row[0] for row in self.store._conn.execute(sql, (*ids, *args, pool))]

    def _expand(self, atoms, scope, limit, terms, cue, now):
        store = self.store
        tenants = {(a.teamId, a.userId, a.agentId, a.taskId) for a in atoms}

        def allowed(row):
            identity = tuple(row[k] for k in ('team_id', 'user_id', 'agent_id', 'task_id'))
            if identity not in tenants or (scope['types'] and row['type'] not in scope['types']):
                return None
            if 'session_atoms' in scope and row['id'] not in scope['session_atoms']:
                return None
            if scope['valid_at']:
                start = row['valid_from'] or row['created_time']
                end = row['valid_until']
                start_at = datetime.fromisoformat(start)
                if start_at.tzinfo is None:
                    start_at = start_at.replace(tzinfo=timezone.utc)
                if start_at > point or (end and datetime.fromisoformat(end) <= point):
                    return None
            return row['id']

        at = scope['valid_at'] or utc_iso()
        point = datetime.fromisoformat(at)
        result = graph.expand(store._conn, {a.id: a.id for a in atoms}, allowed, at,
                              size=64, filters=_filters(scope), terms=terms, cue=cue, now=now)
        winners = dict(result[:limit])
        loaded = {a.id: a for a in store.get_many(list(winners)) if _allowed(a, scope)
                  and (a.teamId, a.userId, a.agentId, a.taskId) in tenants}
        return [(loaded[uid], score) for uid, score in winners.items() if uid in loaded]

    def _rank(self, query, scope, evidence, size, pool, channels, multi, threshold, now, *,
              deferred=None, quality=None, supplement=True, question=None):
        cue = parse_temporal_cue(query)
        terms = question.terms if question else search_terms(query)
        scores, external = {}, {}
        if quality is None:
            quality = {}

        def vote(name, weight, ids):
            for rank, uid in enumerate(ids, 1):
                info = scores.setdefault(uid, dict(lexical_rank=None, channel_ranks={}, final_score=0.0))
                if name in info['channel_ranks']:
                    continue
                info['channel_ranks'][name] = rank
                if name == 'fts':
                    info['lexical_rank'] = rank
                elif name == 'topic' and info['lexical_rank']:
                    # One BM25 vote per atom. Agreement is a rerank signal.
                    continue
                info['final_score'] += weight / (60 + rank)

        with self.store._lock:
            if self.store._closed:
                return []
            for channel in self._candidates(query, terms, scope, cue, pool, size, multi, now, quality, supplement):
                vote(*channel)
            if evidence:
                vote('source', .8, self._sources(evidence, scope, pool))
        local_ids = set(scores)
        for channel in channels:
            try:
                pairs = [(a, score) for a, score in channel.search(query, limit=pool, scope={k: v for k, v in scope.items() if k != 'session_atoms'})
                         if score >= threshold and _allowed(a, scope)][:pool]
                vote(channel.name, channel.weight, [a.id for a, _ in pairs])
                for a, score in pairs:
                    external.setdefault(a.id, a)
                    scores[a.id].setdefault('external_scores', {})[channel.name] = score
            except Exception:
                logger.debug('External search unavailable')
        # Reuse votes and already loaded rows when a sparse result needs evidence.
        # Never call external channels twice for the same request.
        loaded = {}

        def finish():
            ordered = sorted(scores, key=lambda uid: (-scores[uid]['final_score'], uid))
            selected = ordered[:max(24, 4 * size)]
            missing = [uid for uid in selected if uid in local_ids and uid not in loaded]
            if missing:
                for atom in self.store.get_many(missing):
                    # Another connection can replace an ID in between the two reads.
                    if _allowed(atom, scope):
                        loaded[atom.id] = atom
            candidates = {uid: loaded.get(uid) if uid in local_ids else external.get(uid)
                          for uid in selected}
            return self._rerank(candidates, scores, cue, size, multi, scope, now, terms, query, question)

        hits = finish()
        if deferred and len(hits) < size:
            deferred()
            if evidence:
                with self.store._lock:
                    if self.store._closed:
                        return []
                    linked = self._sources(evidence, scope, pool)
                if linked:
                    local_ids.update(linked)
                    vote('source', .8, linked)
                    hits = finish()
        if supplement and not multi and hits and size > 1:
            self._supplement(hits, scope, size, pool, quality, loaded, terms)
        if multi and 0 < len(hits) < size and not any('graph_score' in info for _, info in hits):
            with self.store._lock:
                if not self.store._closed:
                    self._bridge(hits, terms, scope)
        return hits

    def _supplement(self, hits, scope, size, pool, quality, loaded, terms):
        """Expand direct local seeds once. Protect the winner and avoid reranking the full pool."""
        seeds = [a.id for a, info in hits[:2] if a.id in loaded
                 and info['channel_ranks'].keys() - {'neighbor'}]
        if not seeds:
            return
        filters = _filters(scope)
        coverage = max(info.get('span_coverage', 0.) for _, info in hits)
        complete = (quality.get('strict_hit_count') and coverage >= 1
                    and quality.get('matched_entity_count', 0) < 2)
        full = len(hits) >= size
        with self.store._lock:
            if self.store._closed:
                return
            db = self.store._conn
            links = single_hop.explicit_neighbors(db, seeds, scope['valid_at'] or utc_iso(), filters, pool)
            strong = {uid for pos, uid, relation in links
                      if seeds[pos] == hits[0][0].id and relation in ('CAUSES', 'PART_OF')}
            if full and hits[-1][0].id in strong:
                return
            skip_scene = full and (complete or hits[-1][1].get('span_coverage', 0.) >= 1)
            nearby = [] if skip_scene else single_hop.scene_neighbors(self.store, seeds, filters)

        # Only strong links from the winner and complementary scene facts can
        # replace a tail result. Never chain through a newly added fact.
        choices = {uid: 'explicit_neighbor' for _, uid, _ in links if not full or uid in strong}
        for uid in nearby:
            choices.setdefault(uid, 'scene')
        for atom, _ in hits:
            choices.pop(atom.id, None)
        if not choices:
            return
        missing = [uid for uid in choices if uid not in loaded]
        if missing:
            loaded.update((a.id, a) for a in self.store.get_many(missing))
        candidates = {uid: loaded[uid] for uid in choices if uid in loaded and _allowed(loaded[uid], scope)}
        # Stable ties retain temporal proximity within the scene.
        spans = span_scores(candidates, span_terms(terms))
        ordered = sorted(candidates, key=lambda uid: (uid not in strong, -spans.get(uid, 0.)))
        extra = []
        for i, uid in enumerate(ordered, 1):
            channel = choices[uid]
            weight = .20 if channel == 'scene' else .28
            info = dict(lexical_rank=None, channel_ranks={channel: i}, temporal_bonus=0.,
                        final_score=weight / (60 + i))
            extra.append((candidates[uid], info))
        threshold = float(self.store.retrieval.get('dedup_threshold', .9))
        for pair in deduplicate_atoms(hits + extra, threshold):
            if pair[0].id not in choices:
                continue
            if full:
                hits[-1] = pair
                break
            hits.append(pair)
            if len(hits) == size:
                break

    def _bridge(self, hits, terms, scope):
        """Fill empty slots only, using two shared non-query terms from one seed."""
        excluded = {a.id for a, _ in hits}
        for seed, _ in hits[:3]:
            hints = [word for word in query_terms(" ".join([*seed.entities, *seed.keywords]), stem=False)
                     if word not in terms and len(word) >= 2][:6]
            if len(hints) < 2:
                continue
            # Even wildcard searches must not bridge between tenants.
            exact = dict(scope, team_id=seed.teamId, agent_id=seed.agentId, user_id=seed.userId,
                         task_id=seed.taskId, exact_scope=True)
            if not scope['exact_scope'] and not scope['session_id']:
                exact['session_id'] = None
            where, args = _filters(exact)
            ids = self.store._conn.execute(f"""
                SELECT r.id FROM l1_fts JOIN l1_records r ON r.rowid=l1_fts.rowid
                WHERE l1_fts MATCH ? AND {where} ORDER BY rank,r.id LIMIT 16
            """, (build_fts_match(hints), *args))
            for candidate in self.store.get_many([r[0] for r in ids if r[0] not in excluded]):
                if not _allowed(candidate, exact):
                    continue
                overlap = set(hints).intersection(query_terms(candidate.content, stem=False))
                if len(overlap) < 2:
                    continue
                proposal = candidate, dict(bridge_terms=sorted(overlap), final_score=0.0)
                threshold = float(self.store.retrieval.get('dedup_threshold', .9))
                if any(atom is candidate for atom, _ in deduplicate_atoms([*hits, proposal], threshold)):
                    hits.append(proposal)
                    return

    def _rerank(self, candidates, scores, cue, size, multi, scope, now, terms, query, question):
        ranked = []
        coverage = span_scores(candidates, span_terms(terms))
        for uid, atom in candidates.items():
            if atom is None:
                continue
            info = scores[uid].copy()
            half = 180 if atom.type in ('instruction', 'persona') else 30
            try:
                stamp = datetime.fromisoformat((atom.updatedAt or atom.createdAt).replace('Z', '+00:00'))
                age = max(0, (now - (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc))).days)
            except ValueError:
                age = 36500
            info['temporal_bonus'] = temporal_match_bonus(atom, cue, now)
            priority = 100 if atom.priority == -1 else atom.priority
            info['final_score'] *= 1 + .06*2**(-age/half) + .0006*priority + info['temporal_bonus']
            if uid in coverage:
                info['pre_span_score'] = info['final_score']
                info['span_coverage'] = coverage[uid]
                info['final_score'] *= 1 + .25 * info['span_coverage']
            # Both searches use the same index. Agreement earns a fixed
            # fraction of a first-place RRF vote, outside assist confidence.
            if info['lexical_rank'] and 'topic' in info['channel_ranks']:
                info.setdefault('pre_span_score', info['final_score'])
                info['final_score'] += .20 / 61
            ranked.append((atom, info))
        ranked.sort(key=lambda item: (-item[1]['final_score'], item[0].id))
        if not multi:
            if question:
                question.rerank(ranked, cue)
            single_hop.spread_scenes(ranked, query, size, self.store.calendar_zone)
        threshold = float(self.store.retrieval.get('dedup_threshold', .9))
        hits = []
        for candidate in deduplicate_atoms(ranked, threshold):
            hits.append(candidate)
            if len(hits) == size:
                break
        if multi and hits and size > 1:
            with self.store._lock:
                if not self.store._closed:
                    extra = self._expand([a for a, _ in hits], scope, 1, terms, cue, now)
                    if extra and (len(hits) < size or extra[0][1] >= .20):
                        atom, score = extra[0]
                        hits = hits[:size-1] + [(atom, dict(graph_score=score, final_score=score))]
        return hits
