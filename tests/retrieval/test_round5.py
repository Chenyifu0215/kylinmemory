"""Scoped recommendation, graph gating and evidence diversity regressions."""
from contextlib import closing
from unittest.mock import Mock

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.retrieval.channels import L0Hit
from kylinmemory.retrieval.tokenizer import query_terms


SCOPE = dict(team_id='t', agent_id='a', user_id='u', task_id='', exact_scope=True, session_id=None)


def fact(text, **changes):
    values = dict(content=text, type='fact', priority=72, teamId='t', userId='u',
                  agentId='a', taskId='')
    return Atom.from_mapping({**values, **changes})


def test_preference_is_scoped_and_does_not_interfere_with_fact_search(tmp_path):
    with closing(AtomStore(tmp_path)) as db:
        target = fact('喜欢安静的室内活动', type='persona')
        db.upsert_many([target, fact('外出徒步', type='persona', userId='other'),
                        fact('看电影', type='persona', taskId='other'),
                        fact('喜欢咖啡', type='persona', valid_until='2001-01-01T00:00:00Z')])
        assert db.search('推荐周末去处', **SCOPE) == [db.get(target.id)]
        assert not db.search('周末去处', **SCOPE)
        assert not db.search('推荐周末去处', types=['fact'], **SCOPE)
        assert not db.search('推荐周末去处')


def test_focused_topic_and_time_terms(tmp_path):
    with closing(AtomStore(tmp_path)) as db:
        target = fact('Acoustic guitar lessons', type='persona')
        db.upsert_many([target, fact('Recommend detailed resources', priority=99)])
        (first, info), *_ = db.search_scored('Could you recommend guitar resources?', **SCOPE)
        assert first.id == target.id
        assert {'persona', 'pref_topic'} <= info['channel_ranks'].keys()
        assert {'august', 'today'} <= set(query_terms('would it be in August or today'))


@pytest.mark.parametrize('score, limit, replace', [(.19, 2, False), (.20, 2, True), (.01, 3, True)])
def test_graph_tail_gate(tmp_path, monkeypatch, score, limit, replace):
    with closing(AtomStore(tmp_path)) as db:
        bridge = fact('bridge')
        db.upsert_many([fact('ruby airport'), fact('ruby cathedral')])
        monkeypatch.setattr(db.engine, '_expand', lambda *args: [(bridge, score)])
        hits = db.search('ruby', limit=limit, multi_hop=True, **SCOPE)
        assert (hits[-1].id == bridge.id) is replace


def test_l0_oversampling_never_gives_extra_source_votes(tmp_path):
    with closing(MemoryDB(tmp_path / 'l0.db')) as raw, closing(AtomStore(tmp_path, l0_db=raw)) as db:
        covered = fact('release', source_message_ids=[1])
        other = fact('different', source_message_ids=[2])
        db.upsert_many([covered, other])
        rows = [L0Hit(i, session, 'user', 'release notes', 1, 1)
                for i, session in [(1, 'chat'), (3, 'second'), (2, 'chat')]]
        for row in sorted(rows, key=lambda r: r.message_id):
            raw.capture_l0_records(row.session_id, [dict(SCOPE, session_id=row.session_id,
                id=row.message_id, timestamp=row.message_id,
                role=row.role, content=row.content)])
        raw.search_l0_scoped = Mock(side_effect=lambda q, **kw: rows[:kw['limit']])
        options = dict(SCOPE, include_l0=True, l0_limit=1)
        hits, evidence = db.search_bundle('release', **options)
        assert raw.search_l0_scoped.call_args.kwargs['limit'] == 3
        assert [a.id for a, _ in hits] == [covered.id]
        assert evidence == [rows[1]]
        assert db.search_bundle('release', **options)[1] == evidence
        assert db.search_bundle('ERR_KITE_42', **options)[1] == [rows[0]]
        assert raw.search_l0_scoped.call_args.kwargs['limit'] == 1
        assert db.search_bundle('release', **dict(options, l0_limit=3))[1][-1] == rows[2]
