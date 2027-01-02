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
        hits, raw = store.search_bundle("星桥", **scope, **opts)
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
    _, partial = store.search_bundle('failure missing', **SCOPE)
    assert {e.message_id for e in partial} == {1, 2}


def test_adaptive_evidence_respects_scope_and_query_budget(store):
    capture(store, '星桥已发布')
    store.upsert(fact('星桥架构'))
    assert not store.search_bundle('星桥', limit=1, **SCOPE)[1]
    assert store.search_bundle('星桥', limit=2, **SCOPE)[1]
    assert not store.search_bundle('星桥', limit=2, l0_limit=0, **SCOPE)[1]
    assert not store.search_bundle('星桥', types=['fact'], **SCOPE)[1]
    assert not store.search_bundle('星桥', limit=2)[1]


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


def test_single_result_needs_no_complementary_slot(store):
    store.upsert(fact('SQLite 选型', entities=['sqlite']))
    sql = []
    store._conn.set_trace_callback(sql.append)
    store.search('SQLite', limit=1, **SCOPE)
    assert not any('l1_edges' in statement or 'l2_event_atoms' in statement for statement in sql)


def test_hub_is_not_expanded_but_winner_keeps_one_causal_link(store, monkeypatch):
    from kylinmemory.retrieval import single_hop
    seed = fact('Mochi chocolate poisoning', entities=['mochi'])
    target = fact('Doctor prescribed an antiemetic')
    store.upsert_many([seed] + [fact(f'Mochi daily visit {i}', entities=['mochi']) for i in range(40)])
    store.upsert(target, relations=[(seed.id, 'CAUSES')])
    monkeypatch.setattr(single_hop, '_relevance', lambda *a: pytest.fail('expanded hub'))
    hits, _, quality = store.search_with_quality('Mochi chocolate', limit=5, **SCOPE)
    assert hits[0][0].id == seed.id
    assert hits[-1][0].id == target.id
    assert 'explicit_neighbor' in hits[-1][1]['channel_ranks']
    assert quality['strict_hit_count'] == quality['matched_entity_count'] == 1
    assert quality['top_score'] == hits[0][1]['final_score']
    assert quality['span_coverage'] == 1
    quality.clear()
    assert store.search_with_quality('Mochi chocolate', limit=5, **SCOPE)[2]['top_score'] > 0


def test_joint_query_covers_any_pair_and_large_groups_require_topic(store):
    pair = ['caroline', 'melanie']
    rare = fact('Cycling partners', entities=['alex'])
    target = fact('Caroline Melanie archery', entities=pair)
    store.upsert_many([rare, target])
    hits, _, quality = store.search_with_quality('Alex Caroline Melanie', **SCOPE)
    assert quality['matched_entity_count'] == 3
    assert any(a.id == target.id and 'intersection' in info['channel_ranks'] for a, info in hits)
    store.upsert_many([fact(f'Caroline Melanie trip {i}', entities=pair) for i in range(65)])
    hits = store.search_scored('Caroline Melanie', **SCOPE)
    assert hits and all('intersection' not in info['channel_ranks'] for _, info in hits)
    hits = store.search_scored('Caroline Melanie archery', **SCOPE)
    assert [a.id for a, info in hits if 'intersection' in info['channel_ranks']] == [target.id]


def test_common_pair_does_not_outvote_the_topic_or_require_both_speakers(store):
    pair = ['riley', 'jamie']
    exact = fact('Jamie built a telescope for Riley', entities=pair)
    repair = fact('Riley repaired the telescope', entities=['riley'])
    implicit = fact('Bought the telescope in an auction')
    outside = fact('Old telescope records', taskId='other')
    store.upsert_many([exact, repair, implicit, outside] + [
        fact(f'Riley and Jamie commute by bus {i}', entities=pair) for i in range(44)])
    query = 'Riley Jamie telescope'
    hits, _, quality = store.search_with_quality(query, **SCOPE, limit=5)
    assert quality['strict_hit_count'] == 1
    assert hits[0][0].id == exact.id
    assert {a.id for a, _ in hits[1:3]} == {repair.id, implicit.id}
    assert all('topic' in info['channel_ranks'] for _, info in hits[:3])
    assert [a.id for a, info in hits if 'intersection' in info['channel_ranks']] == [exact.id]
    assert outside.id not in {a.id for a, _ in hits}
    for text, options in [('Riley Jamie', {}), (query, dict(multi_hop=True)),
                          (query, dict(_supplement=False))]:
        others = store.search_scored(text, **SCOPE, **options)
        assert all('topic' not in info['channel_ranks'] for _, info in others)


def test_topic_probe_needs_a_common_entity_in_the_current_scope(store):
    store.upsert_many([fact(f'Riley local {i}', entities=['riley']) for i in range(25)] +
                      [fact(f'Riley private {i}', entities=['riley'], taskId='other') for i in range(45)])
    sql = []
    store._conn.set_trace_callback(sql.append)
    try:
        hits = store.search_scored('Riley local', **SCOPE, limit=5)
    finally:
        store._conn.set_trace_callback(None)
    assert hits and not any('topic' in info['channel_ranks'] for _, info in hits)
    assert sum('l1_fts MATCH' in s for s in sql) == 1


def test_common_identifier_fragments_are_not_topics_unless_used_separately():
    from kylinmemory.retrieval.single_hop import topic_terms
    from kylinmemory.retrieval.tokenizer import search_terms

    common = {1: [(400, 'cmake'), (120, 'sqlite')]}
    for query, topic in [('CMake SQLite', []), ('CMake Make SQLite', ['make']),
                         ('SQLite migration', ['migration']), ('SQLite Lite', ['lite'])]:
        assert topic_terms(query, search_terms(query), common, 20)[1] == topic
    assert topic_terms('CMake Make', ['cmake', 'make'], dict(common, other=[(35, 'cmake')]), 20) == (0, [])


def test_topic_coverage_beats_a_busy_entity_pair_without_recalibrating_assist(store):
    query = 'When did Riley submit the patent?'
    answer = fact('Riley submitted the patent', event_start='2026-02-18')
    store.upsert_many([answer, fact('Jamie asked Riley about the patent', entities=['Riley', 'patent']),
                       *(fact(f'Riley discussed lunch {i}', entities=['Riley']) for i in range(40))])
    hits, _, quality = store.search_with_quality(query, **SCOPE)
    assert hits[0][0].id == answer.id
    assert quality['top_score'] == hits[0][1]['final_score']
    assert 'intersection' in hits[1][1]['channel_ranks']
    assert hits[0][1]['base_confidence'] == hits[1][1]['pre_span_score']
    threshold = (hits[0][1]['pre_span_score'] + hits[0][1]['base_confidence']) / 2
    store.retrieval['llm_assist'] = dict(enabled=True, confidence_threshold=threshold)
    store.engine.assist_fn = Mock(return_value=['ignored'])
    store.search(query, **SCOPE)
    store.engine.assist_fn.assert_not_called()
    for options in ({'multi_hop': True}, {'_supplement': False}):
        plain, _ = store.engine.search_local(query, **SCOPE, **options)
        assert all('question_bonus' not in info for _, info in plain)


@pytest.mark.parametrize("query", ["When did Riley submit the patent?", "patent submit riley?", "RILEY patent submit?"])
def test_question_bonus_uses_body_coverage_without_positional_or_speaker_assumptions(query):
    from kylinmemory.retrieval.questions import Question
    from kylinmemory.retrieval.single_hop import topic_terms
    from kylinmemory.retrieval.tokenizer import span_terms

    question = Question.parse(query)
    _, words = topic_terms(query, question.terms, {1: [(50, 'riley')]}, 24)
    question.topics = span_terms(words)
    assert question.topics == {'submit', 'patent'}
    texts = ['Riley submitted the patent', 'Patent submitted', 'Other: submitted patent',
             'Riley discussed the patent', 'Riley']
    rows = [(fact(text, keywords=['submit', 'patent']),
             dict(lexical_rank=rank, channel_ranks={}, final_score=.02)) for rank, text in enumerate(texts, 1)]
    question.rerank(rows)
    bonus = {atom.content: info.get('question_bonus', 0) for atom, info in rows}
    assert bonus[texts[0]] == bonus[texts[1]] == bonus[texts[2]] > bonus[texts[3]] > bonus[texts[4]] == 0


def test_intersection_vote_requires_independent_topic_support_in_the_body():
    from kylinmemory.retrieval.questions import Question
    from kylinmemory.retrieval.single_hop import INTERSECTION_WEIGHT

    question = Question(['shared', 'topic'], {'topic'})
    rows = [(fact(text), dict(lexical_rank=None, final_score=.02, channel_ranks={'intersection': 1}))
            for text in ['shared', 'shared topic']]
    question.rerank(rows)
    assert rows[0][0].content == 'shared topic'
    assert rows[0][1]['final_score'] == .02
    assert rows[1][1]['final_score'] == pytest.approx(.02 - INTERSECTION_WEIGHT / 61)


def test_unanchored_partial_bigrams_do_not_outvote_an_alias(store):
    editor = fact('用户开发时用 VS Code', keywords=['编辑器'])
    store.upsert_many([editor, fact('写代码时听轻音乐')])
    hits = store.search_scored('平时用什么编辑器写代码？', **SCOPE)
    assert all('question_bonus' not in info for _, info in hits)


@pytest.mark.parametrize('term,body', [
    ('study', 'Studied'), ('sunrise', 'sun-rise'), ('陶艺', '陶艺'),
])
def test_question_prefilter_requires_real_tokens_but_keeps_variants(term, body):
    from kylinmemory.retrieval.questions import Question
    question = Question.parse(f'{term} pottery?')
    rows = [(fact(text), dict(lexical_rank=i, final_score=.02, channel_ranks={}))
            for i, text in enumerate((f'{term} potteryville', f'{body} pottery'), 1)]
    question.rerank(rows)
    assert rows[0][1]['question_bonus'] > 0
    assert 'question_bonus' not in rows[1][1]


@pytest.mark.parametrize('evidence,expected', [
    ([1], 'abdce'), ([1, 2], 'abdce'), ([1, 3], 'abcde'), ([3], 'abcde'), ([], 'abcde'),
])
def test_only_fully_repeated_sources_give_way_to_close_ties(evidence, expected):
    from kylinmemory.retrieval.single_hop import spread_sources

    rows = [(fact(key, scene_name='shared', source_message_ids=mids), dict(final_score=value))
            for key, mids, value in [('a', [1, 2], 1.), ('b', [1], .99), ('c', evidence, .98),
                                     ('d', [4], .96), ('e', [5], .8)]]
    spread_sources(rows, 3)
    assert ''.join(a.content for a, _ in rows) == expected
    assert [info['final_score'] for _, info in rows[:2]] == [1., .99]


@pytest.mark.parametrize('extra', [dict(event_start='2025-06-01'), dict(taskId='elsewhere')])
def test_source_diversity_keeps_distinct_dates_and_scopes(extra):
    from kylinmemory.retrieval.single_hop import spread_sources

    rows = [(fact(str(i), source_message_ids=[mid], **(extra if i == 2 else {})),
             dict(final_score=1 - i*.01)) for i, mid in enumerate([1, 2, 1, 3])]
    spread_sources(rows, 3)
    assert [a.content for a, _ in rows] == ['0', '1', '2', '3']


def test_quality_on_miss(store):
    assert store.search_with_quality('quasar', **SCOPE) == ([], [], dict(
        top_score=0., span_coverage=0., strict_hit_count=0, matched_entity_count=0,
        strict_evaluated=False, span_evaluated=False, has_distinctive_entity=False))


def test_quality_distinguishes_not_measured_from_an_actual_zero(store):
    store.upsert(fact('Cobalt compiler'))
    for query, strict, span in (
        ('cobalt', False, False), ('quasar pulsar', True, False),
        ('cobalt pulsar', True, True), ('cobalt alpha bravo delta solar omega pulsar', False, True),
    ):
        _, _, q = store.search_with_quality(query, **SCOPE)
        assert q['strict_hit_count'] == 0
        assert q['strict_evaluated'] is strict and q['span_evaluated'] is span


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
