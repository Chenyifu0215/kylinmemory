from contextlib import closing
from math import log
from unittest.mock import Mock

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.retrieval.assist import is_low_confidence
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


def test_preference_rewrite_is_opt_in_and_persona_only(tmp_path):
    rewrite = Mock(return_value=['mountain'])
    config = dict(enabled=True)
    with closing(AtomStore(tmp_path, retrieval={'llm_assist': config}, assist_fn=rewrite)) as db:
        db.upsert_many([record('a', 'weekend events', 'fact', 75),
                        record('b', 'mountain', 'fact', 100),
                        record('c', 'mountain hiking', 'persona', 70)])
        question = 'recommend weekend events'
        assert db.search(question, limit=1)[0].id == 'a'
        config['preference_fallback'] = True
        db.search(question, types=['fact'])
        db.search('weekend events')
        rewrite.assert_not_called()
        assert db.search(question, limit=1)[0].id == 'c'
        rewrite.assert_called_once()
        db.search('recommend hiking')
        rewrite.assert_called_once()


def test_persona_vote_widens_only_for_matching_topics(tmp_path):
    with closing(AtomStore(tmp_path)) as db:
        db.upsert_many([record(str(i), f'hiking trail {i}', 'persona', 70) for i in range(12)])
        hits = db.search_scored('recommend hiking', limit=12)
        assert sum('persona' in info['channel_ranks'] for _, info in hits) == 8
        assert len(db.search('recommend', exact_scope=True, limit=12)) == 4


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


def test_persona_gate_checks_scope_and_validity_without_suppressing_empty_rewrite(tmp_path):
    rewrite = Mock(return_value=[])
    config = dict(enabled=True, preference_fallback=True)
    with closing(AtomStore(tmp_path, retrieval={'llm_assist': config}, assist_fn=rewrite)) as db:
        db.upsert_many([record('a', 'weekend events', 'fact', 75, userId='me'),
                        record('b', 'hiking', 'persona', 75, userId='other'),
                        record('c', 'cycling', 'persona', 75, userId='me', valid_until='2026-02-01T00:00:00Z')])
        opts = dict(user_id='me', limit=1, as_of='2026-04-01T00:00:00Z')
        assert db.search('recommend weekend events', **opts)
        rewrite.assert_not_called()
        assert not db.search('unrelatedxyz', **opts)
        rewrite.assert_called_once()
