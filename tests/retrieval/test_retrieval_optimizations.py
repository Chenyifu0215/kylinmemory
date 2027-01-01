from contextlib import closing
from datetime import date

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.retrieval import graph
from kylinmemory.retrieval.temporal import parse_temporal_cue, relative_window
from kylinmemory.retrieval.tokenizer import index_text, search_terms, span_coverage, span_terms


def fact(key, text, **params):
    stamp = '2024-03-01T00:00:00Z'
    return Atom(key, text, 'fact', 75, createdAt=stamp, updatedAt=stamp, **params)


def test_graph_exhausts_budget_before_hub_and_filters_before_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(graph, '_HOP_CANDIDATES', 4)
    with closing(AtomStore(tmp_path)) as store:
        store.upsert_many([fact(str(i), 'ordinary', entities=['hub', 'small'] if i < 4 else ['hub'])
                           for i in range(7)])
        store.upsert(fact('7', 'comet', entities=['hub']))
        store.upsert(fact('link', 'explicit'), relations=[('0', 'CAUSES')])
        scanned = []

        def instr(text, term):
            scanned.append(text)
            return text.find(term) + 1

        store._conn.create_function('instr', 2, instr)

        def ids(where):
            _, rows = next(graph.neighbors(store._conn, ['0'], '2099', terms=['comet'], filters=(where, ())))
            return {r['id'] for r, _ in rows}

        assert ids('1') == {'link', '1', '2'}
        assert not scanned
        assert ids("r.id NOT IN ('0','1')") == {'link', '2', '3', '7'}
        assert scanned


def test_overlapping_entity_ranges_deduplicate_before_limit(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        store.upsert(fact('a', 'one', entities=['alpha', 'alphabet']))
        store.upsert(fact('b', 'two', entities=['alphabetical']))
        assert {atom.id for atom in store.search('alpha alphabet')} == {'a', 'b'}
        store.upsert(fact('c', 'camping outdoors'))
        assert store.search('camped outdoors')[0].id == 'c'


def test_query_only_cleanup_and_ascii_fast_path():
    assert search_terms('Where did she go camping?') == ['camping']
    assert search_terms('who they') == ['who', 'they']
    assert search_terms('Go HTTP GET') == ['go', 'http', 'get']
    assert index_text('a 2 abc123 ＡＢＣ myHTTPServer foo-bar', stem=False) == (
        '2 abc123 abc myhttpserver my http server foobar foo bar')
    assert index_text('who camping') == 'who camping camp'


def test_span_counts_distinct_roots_and_metadata():
    roots = span_terms(['camped', 'camping', 'valley', 'tent', '旅行'])
    atom = fact('a', 'camping camping. valley', keywords=['tent'], entities=['旅行'])
    assert span_coverage(atom, roots) == .75
    atom.content = 'camping in valley'
    assert span_coverage(atom, roots) == 1


@pytest.mark.parametrize('query,low,high', [
    ('2 days ago', '2024-02-29', '2024-02-29'),
    ('两天前', '2024-02-29', '2024-02-29'),
    ('2 weeks ago', '2024-02-12', '2024-02-18'),
    ('两周前', '2024-02-12', '2024-02-18'),
    ('3 months ago', '2023-12', '2023-12'),
    ('三个月前', '2023-12', '2023-12'),
    ('past month', '2024-02-01', '2024-03-02'),
    ('过去一个月', '2024-02-01', '2024-03-02'),
])
def test_relative_calendar(query, low, high):
    cue = parse_temporal_cue(query)
    assert cue.relative == query
    assert relative_window(cue.relative, date(2024, 3, 2)) == (low, high)


def test_as_of_drives_decay_and_relative_channel_only_for_open_questions(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        store.upsert(fact('a', 'climbing', event_start='2024-02-29'))
        store.upsert(fact('b', 'surfing', event_start='2024-02-28'))
        at = '2024-03-02T00:00:00Z'
        for question in ('What happened 2 days ago?', '两天前发生了什么？'):
            hits, _ = store.search_bundle(question, as_of=at)
            assert [a.id for a, _ in hits] == ['a']
            assert hits[0][1]['channel_ranks']['rel_date'] == 1
            assert hits[0][1]['temporal_bonus'] == .2
            assert not store.search(question, as_of=at, multi_hop=True)
        assert not store.search('repairs 2 days ago', as_of=at)
        assert not store.search('recently', as_of=at)
        hits, _ = store.search_bundle('climbing 2 days ago', as_of=at)
        assert hits[0][1]['temporal_bonus'] == .2
        assert 'rel_date' not in hits[0][1]['channel_ranks']

        def score(point):
            return store.search_bundle('climbing', as_of=point)[0][0][1]['final_score']
        assert score(at) > score('2024-06-02T00:00:00Z')


def test_long_span_preserves_irregular_suffix_and_identifier():
    roots = span_terms(['study', 'sunrise', '旅行'])
    atom = fact('a', 'Other sentences. ' * 60 + 'studies sun-rise 旅行')
    assert span_coverage(atom, roots) == 1


def test_pruning_preserves_coverage_across_compounds_and_separate_spans():
    from kylinmemory.retrieval.tokenizer import span_scores

    roots = {'study', 'sunrise', 'apiv2', 'winter', '旅行'}
    samples = ['studies. studied sun-rise. study sun/rise api#v2. winter 旅行',
               'winter. 旅行. winter 旅行. studies. API_v2', 'ＳＴＵＤＩＥＤ sun-rise. sunrise']
    short = {str(i): fact(str(i), text) for i, text in enumerate(samples)}
    long = {key: fact(key, 'unrelated. ' * 60 + atom.content) for key, atom in short.items()}
    assert span_scores(long, roots) == span_scores(short, roots)
    assert span_coverage(long['0'], roots) == .6


def test_calendar_zone_applies_to_open_window_and_instant_bonus(tmp_path):
    with closing(AtomStore(tmp_path, timezone_name='Asia/Shanghai')) as store:
        store.upsert_many([fact('a', 'trip', event_start='2026-12-26T16:15:00Z'),
                           fact('b', 'trip', event_start='2026-12-26'),
                           fact('c', 'trip', event_start='2026-12-21')])
        for at in ('2026-12-28T00:30:00+08:00', '2026-12-27T16:30:00Z'):
            hits = store.search_scored('昨天发生了什么？', as_of=at)
            assert [(a.id, v['temporal_bonus']) for a, v in hits] == [('a', .2)]
            assert [a.id for a in store.search('上周一发生了什么？', as_of=at)] == ['c']


def test_stem_cache_skips_long_and_non_ascii_tokens():
    from kylinmemory.retrieval.tokenizer import _cached_stem, _stem_en
    _cached_stem.cache_clear()
    assert _stem_en('x' * 70 + 'ies') == 'x' * 70 + 'y'
    assert _stem_en('长字符串示例') == '长字符串示例'
    assert _cached_stem.cache_info().currsize == 0
    assert _stem_en('studied') == _stem_en('studied') == 'study'
    assert _cached_stem.cache_info().hits == 1
    assert _cached_stem.cache_info().maxsize == 8192
