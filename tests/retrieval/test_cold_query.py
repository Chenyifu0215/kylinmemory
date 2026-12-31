"""Query plans and scope invariants for cold retrieval."""
from contextlib import closing
from unittest.mock import Mock

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.conversation.evidence import MemoryDB


SCOPE = dict(team_id='team', agent_id='agent', user_id='user', task_id='', session_id=None,
             exact_scope=True)


def fact(text, **extra):
    return Atom.from_mapping(dict(type='fact', priority=75, content=text,
                                  teamId='team', agentId='agent', userId='user', **extra))


@pytest.fixture
def store(tmp_path):
    with closing(MemoryDB(tmp_path / 'raw.db')) as db, closing(AtomStore(tmp_path, l0_db=db)) as atoms:
        yield atoms


def capture(store, *texts):
    store.l0_db.capture_l0_records('chat', [
        dict(SCOPE, session_id='chat', role='user', timestamp=1700000000000+i,
             id=i, content=text)
        for i, text in enumerate(texts, 1)
    ])


def test_exact_scope_without_session_does_not_filter_l1_or_l0(store):
    capture(store, "星桥发布")
    atom = store.upsert(fact("星桥发布", source_message_ids=[1]))
    store.upsert(fact("星桥发布记录", taskId="other"))
    scope = {key: value for key, value in SCOPE.items() if key != "session_id"}
    for opts in ({}, {"session_id": ""}, {"session_id": None}, {"session_id": "chat"}):
        assert [hit.id for hit in store.search("星桥", **scope, **opts)] == [atom.id]
        hits, raw = store.search_bundle("星桥", include_l0=True, **scope, **opts)
        assert [hit.id for hit, _ in hits] == [atom.id]
        assert [hit.session_id for hit in raw] == ["chat"]
    assert store.search_bundle("星桥", session_id="missing", **scope) == ([], [])


def test_unique_exact_evidence_does_not_run_partial_match(store):
    capture(store, 'failure ERR_CODE_10_42', 'failure ERR_CODE_11_43')
    sql = []
    store.l0_db._conn.set_trace_callback(sql.append)
    _, evidence = store.search_bundle('ERR_CODE_10_42', **SCOPE)
    assert [e.message_id for e in evidence] == [1]
    assert sum('l0_fts MATCH' in s for s in sql) == 1
    _, partial = store.search_bundle('failure missing', include_l0=True, **SCOPE)
    assert {e.message_id for e in partial} == {1, 2}


def test_adaptive_cache_does_not_override_explicit_modes(store):
    capture(store, '星桥已发布')
    store.upsert(fact('星桥架构'))
    options = dict(SCOPE, limit=1)
    assert not store.search_bundle('星桥', **options)[1]
    assert store.search_bundle('星桥', include_l0=True, **options)[1]
    assert not store.search_bundle('星桥', **options)[1]
    store.retrieval['l0_recall_mode'] = 'always'
    assert store.search_bundle('星桥', **options)[1]
    assert not store.search_bundle('星桥', include_l0=False, **options)[1]
    assert not store.search_bundle('星桥', types=['fact'], include_l0=True, **options)[1]
    assert not store.search_bundle('星桥', include_l0=True, limit=1)[1]
    store.retrieval['enable_l0_recall'] = False
    assert not store.search_bundle('星桥', **options)[1]


@pytest.mark.parametrize('cue', ['原话', '错误码', '日志', 'ERR_501', 'TKT-21', '412ms', '/var/log',
                                  'C:\\data', '#issue'])
def test_evidence_cues_override_saturation(store, cue):
    text = '星桥 ' + cue
    capture(store, text)
    store.upsert(fact(text))
    assert store.search_bundle(text, limit=1, **SCOPE)[1]


def test_sparse_lookup_reuses_external_votes_and_checks_sources(store):
    calls = []
    external = fact('外部记录')

    class Channel:
        name, weight = 'custom', 1.0

        def search(self, query, **kwargs):
            calls.append(query)
            return [(external, 1.0)]

    store.engine.register_channel(Channel())
    capture(store, '星桥已发布')
    linked = store.upsert(fact('部署清单', source_message_ids=[1]))
    hits, raw = store.search_bundle('星桥', limit=2, **SCOPE)
    assert calls == ['星桥'] and len(raw) == 1
    assert {a.id for a, _ in hits} == {external.id, linked.id}
    assert next(info for a, info in hits if a.id == linked.id)['channel_ranks']['source'] == 1


def test_l1_exact_precedes_fallback_and_ids_load_once(store, monkeypatch):
    store.upsert_many([fact('alpha beta'), fact('alpha only'), fact('beta only')])
    load = Mock(wraps=store.get_many)
    monkeypatch.setattr(store, 'get_many', load)
    hits = store.search_scored('alpha beta', limit=3, **SCOPE)
    assert len(hits) == 3 and hits[0][0].content == 'alpha beta'
    assert hits[0][1]['lexical_rank'] == 1
    load.assert_called_once()
    assert len(set(load.call_args.args[0])) == 3
    store.retrieval['candidate_k'] = 1
    sql = []
    store._conn.set_trace_callback(sql.append)
    store.search('alpha beta', limit=1, **SCOPE)
    assert sum('l1_fts MATCH' in s for s in sql) == 1


def test_no_neighbor_sql_when_both_channels_full(store):
    store.upsert(fact('SQLite 选型', entities=['sqlite']))
    sql = []
    store._conn.set_trace_callback(sql.append)
    for multi, adaptive, expected in [(False, True, False), (True, True, True), (False, False, True)]:
        store.retrieval['adaptive_neighbor'] = adaptive
        sql.clear()
        store.search('SQLite', limit=1, multi_hop=multi, **SCOPE)
        assert any('FROM l1_edges' in s for s in sql) is expected
    store.retrieval['adaptive_neighbor'] = True
    sql.clear()
    store.search('SQLite', limit=2, **SCOPE)
    assert any('FROM l1_edges' in s for s in sql)


def test_date_windows_reject_gaps_and_preserve_distinct_occurrences(store):
    store.upsert_many([
        fact('冬季', event_start='2025-12-31T23:59:59Z'),
        fact('跨月', event_start='2025-12-01'),
        fact('跨月', event_start='2026-02-01'),
        fact('月中', event_start='2026-01-15'),
        fact('新年', event_start='2026-01-01T00:00:00Z'),
    ])
    def matched(q):
        return {a.content for a, info in store.search_scored(q, limit=5, **SCOPE)
                if 'date' in info['channel_ranks']}
    assert matched('2025年12月 或 2026年2月') == {'冬季', '跨月'}
    assert matched('2026-01') == {'月中', '新年'}
    assert matched('2025-12-31') == {'冬季'}


def test_scope_rechecked_on_id_replacement(store, monkeypatch):
    item = store.upsert(fact('星桥发布'))
    load = store.get_many

    def replaced(ids):
        item.userId = 'other'
        store.upsert(item)
        return load(ids)

    monkeypatch.setattr(store, 'get_many', replaced)
    assert store.search('星桥', **SCOPE) == []


def test_cache_does_not_share_nested_lists_or_rank_info(store):
    store.upsert(Atom.from_mapping(dict(content='小王负责星桥计划', type='task', priority=80,
                                        teamId='team', agentId='agent', userId='user',
                                        entities=['小王'], metadata={'status': 'todo'})))
    for _ in range(3):
        (atom, scores), = store.search_scored('星桥', **SCOPE)
        assert atom.entities == ['小王'] and atom.metadata == {'status': 'todo'}
        assert scores['channel_ranks']['fts'] == 1
        atom.entities.clear()
        atom.metadata.clear()
        scores['channel_ranks'].clear()


def test_saturated_ordinary_queries_skip_l0_but_not_after_dedup(store, monkeypatch):
    store.upsert_many([fact('SQLite 版本记录'), fact('SQLite 版本记录！')])
    capture(store, 'SQLite 开发会议')
    search = Mock(wraps=store.l0_db.search_l0_scoped)
    monkeypatch.setattr(store.l0_db, 'search_l0_scoped', search)
    assert not store.search_bundle('SQLite', limit=1, **SCOPE)[1]
    assert not store.search_bundle('SQLite 2026年12月', limit=1, **SCOPE)[1]
    search.assert_not_called()
    assert store.search_bundle('SQLite', limit=2, **SCOPE)[1]
    search.assert_called_once()


def test_date_channel_respects_span_and_calendar_precision(store):
    trip = fact('旅行', event_start='2025-12-01', event_end='2026-02-01')
    month = fact('参赛', event_start='2026-01')
    store.upsert_many([trip, month])
    assert store.get(trip.id).valid_until is None
    assert store.get(month.id).event_fields() == {'event_start': '2026-01'}

    def matched(q):
        return {a.content for a, info in store.search_scored(q, limit=5, **SCOPE)
                if 'date' in info['channel_ranks']}

    assert matched('2026年') == {'旅行', '参赛'}
    assert matched('2026-01') == {'旅行', '参赛'}
    assert matched('2026-01-15') == {'旅行'}
    assert matched('2026-02-01') == {'旅行'}
    assert not matched('2026-02-02')


@pytest.mark.parametrize('start,end', [
    ('2025-02-29', None), (None, '2026-01'), ('2026-04', '2026-03'),
    ('2026-01-01T08:00:00', None),
])
def test_event_span_rejects_invalid_dates(start, end):
    with pytest.raises(ValueError):
        fact('活动', event_start=start, event_end=end)


def test_event_point_normalizes_timezone_and_omits_duplicate_end():
    item = fact('活动', event_start='2026-01-01T08:00:00+08:00', event_end='2026-01-01T00:00:00Z')
    assert item.event_fields() == {'event_start': '2026-01-01T00:00:00Z'}
    assert 'event_end' not in item.as_dict()
