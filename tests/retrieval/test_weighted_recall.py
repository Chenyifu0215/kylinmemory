from contextlib import closing
from math import log
from unittest.mock import Mock

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.retrieval.assist import fuse_rewrite, is_low_confidence, weak_query_evidence
from kylinmemory.retrieval.questions import Question
from kylinmemory.retrieval.tokenizer import span_scores


def record(uid, text, kind, priority, **kw):
    stamp = '2026-01-01T00:00:00Z'
    return Atom(uid, text, kind, priority, createdAt=stamp, updatedAt=stamp, **kw)


def test_candidate_frequency_counts_documents_not_sentences():
    docs = {'a': record('a', 'common. common. common', 'fact', 75),
            'b': record('b', 'common. rare', 'fact', 75),
            'c': record('c', 'other', 'fact', 75, keywords=['common']),
            'missing': None}
    scores = span_scores(docs, {'common', 'rare'})
    weight = 1 + .5 * log(4 / 2)
    assert scores == pytest.approx({'a': 1 / (1 + weight), 'b': weight / (1 + weight),
                                    'c': 1 / (1 + weight)})
    docs.update({str(i): None for i in range(20)})
    docs['outside'] = record('d', 'rare', 'fact', 75)
    assert scores == span_scores(docs, {'common', 'rare'})


def test_threshold_uses_winning_record_before_span_boost(tmp_path):
    rewrite = Mock(return_value=[])
    with closing(AtomStore(tmp_path, assist_fn=rewrite)) as db:
        db.upsert(record('a', 'alpha beta', 'fact', 75))
        hits = db.search_scored('alpha beta')
        info = hits[0][1]
        threshold = (info['pre_span_score'] + info['final_score']) / 2
        assert info['pre_span_score'] < threshold < info['final_score']
        db.retrieval['llm_assist'] = dict(enabled=True, confidence_threshold=threshold)
        db.search('alpha beta')
        rewrite.assert_called_once()
        assert not is_low_confidence(hits, threshold)
        assert is_low_confidence([(None, {'final_score': .01})], only_on_empty=False)


def test_persona_vote_widens_only_for_matching_topics(tmp_path):
    with closing(AtomStore(tmp_path)) as db:
        db.upsert_many([record(str(i), f'hiking trail {i}', 'persona', 70) for i in range(12)])
        hits = db.search_scored('recommend hiking', limit=12)
        assert sum('persona' in info['channel_ranks'] for _, info in hits) == 8
        assert len(db.search('recommend', exact_scope=True, limit=12)) == 4


@pytest.mark.parametrize('change', [
    {'strict_evaluated': False}, {'span_evaluated': False},
    {'strict_hit_count': 1}, {'span_coverage': .4}, {'has_distinctive_entity': True},
])
def test_weak_evidence_requires_measured_miss_without_rare_entity(change):
    quality = dict(strict_evaluated=True, strict_hit_count=0, span_evaluated=True,
                   span_coverage=.399, has_distinctive_entity=False)
    assert weak_query_evidence(quality)
    assert not weak_query_evidence({**quality, **change})


def test_weak_evidence_uses_scoped_entity_degree_and_keeps_local_winner(tmp_path):
    rewrite = Mock(return_value=['mountain'])
    query = 'alex concert theater tickets'
    def mention(i):
        return record(str(i), f'alex cooking {i}', 'fact', 75, entities=['alex'])
    with closing(AtomStore(tmp_path, retrieval={'llm_assist': {'enabled': True}},
                           assist_fn=rewrite)) as db:
        db.upsert_many([*(mention(i) for i in range(8)),
                        record('bridge', 'mountain', 'fact', 80),
                        record('foreign', 'alex', 'fact', 80, userId='other', entities=['alex'])])
        hits, _, quality = db.search_with_quality(query, limit=2, exact_scope=True)
        assert hits and quality['has_distinctive_entity']
        assert quality['span_coverage'] < .4
        rewrite.assert_not_called()
        db.upsert(mention(8))
        local, _, original = db.search_with_quality(query, limit=2, exact_scope=True, allow_assist=False)
        assert weak_query_evidence(original)
        db.search(query, limit=1, exact_scope=True)
        db.search(query, limit=2, exact_scope=True, multi_hop=True)
        rewrite.assert_not_called()
        hits, _, quality = db.search_with_quality(query, limit=2, exact_scope=True)
        assert [a.id for a, _ in hits] == [local[0][0].id, 'bridge']
        assert quality == original
        rewrite.assert_called_once()


def test_ordinary_rewrite_keeps_local_top_and_deduplicates(tmp_path):
    rewrite = Mock(return_value=['mountain', 'weekend'])
    config = dict(enabled=True, confidence_threshold=1)
    with closing(AtomStore(tmp_path, retrieval={'llm_assist': config}, assist_fn=rewrite)) as db:
        db.upsert_many([record('a', 'weekend plans', 'fact', 75),
                        record('b', 'mountain hiking', 'fact', 90)])
        assert [a.id for a in db.search('weekend', limit=2)] == ['a', 'b']
        rewrite.assert_called_once()
        assert db.search('weekend', limit=1)[0].id == 'a'
        assert db.search('summit', limit=1)[0].id == 'b'


def test_assist_fuses_both_lists_instead_of_overwriting_the_local_tail():
    def hits(keys):
        return [(record(k, 'Kai plays violin', 'fact', 80), {}) for k in keys]

    original, more = hits('abcde'), hits('xyczd')
    fused = fuse_rewrite(original, more, 5)
    ids = [a.id for a, _ in fused]
    assert ids == ['a', 'c', 'd', 'x', 'y']
    assert 'assist_triggered' not in fused[0][1]
    assert [a.id for a, _ in fuse_rewrite(hits('abcde'), hits('uvwxy'), 5)] == ['a', 'u', 'v', 'b', 'w']
    assert [a.id for a, _ in fuse_rewrite(hits('abcde'), hits('uvwxy'), 5, multi_hop=True)] == list('auvwx')
    only_name = [(record(k, 'Kai went hiking', 'fact', 80), {}) for k in 'abcde']
    # Candidate generation has already removed the high-degree entity.
    question = Question(['instrument', 'kai', 'play'], {'instrument', 'play'})
    assert [a.id for a, _ in fuse_rewrite(only_name, hits('uvwxy'), 5, question=question)] == list('auvwx')


def test_preference_query_uses_general_confidence_threshold(tmp_path):
    rewrite = Mock(return_value=['mountain'])
    config = dict(enabled=True, confidence_threshold=0)
    with closing(AtomStore(tmp_path, retrieval={'llm_assist': config}, assist_fn=rewrite)) as db:
        db.upsert_many([record('a', 'weekend events', 'fact', 75),
                        record('b', 'mountain trail', 'fact', 90),
                        record('c', 'hiking', 'persona', 70)])
        query = 'recommend weekend events'
        assert [a.id for a in db.search(query, limit=2)] == ['a']
        rewrite.assert_not_called()
        config['confidence_threshold'] = 1
        assert [a.id for a in db.search(query, limit=2)] == ['a', 'b']
        rewrite.assert_called_once()
