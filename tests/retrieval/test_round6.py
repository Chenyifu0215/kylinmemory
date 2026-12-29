"""Behavioral tests for L1 buckets, graph migration, sparse expansion and L2 ranking."""
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.retrieval.packer import pack_context
from kylinmemory.scene.storage import ScenarioStore


SCOPE = dict(team_id='t', user_id='u', agent_id='a', task_id='', session_id=None, exact_scope=True)


def fact(uid, text, **options):
    return Atom.from_mapping(dict(dict(id=uid, type='episodic', priority=75, teamId='t', agentId='a',
                                       userId='u', content=text, entities=['satellite']), **options))


def test_scope_cache_tracks_moved_fact_and_external_commits(tmp_path):
    with closing(AtomStore(tmp_path)) as store, closing(AtomStore(tmp_path)) as peer:
        assert store._conn.execute('PRAGMA busy_timeout').fetchone()[0] == 5000
        store.upsert(fact('one', 'quartz'))
        with patch.object(store.engine, '_rank', wraps=store.engine._rank) as rank:
            assert store.search('quartz', **SCOPE)
            store.upsert(fact('two', 'quartz', taskId='elsewhere'))
            assert len(store.search('quartz', **SCOPE)) == 1
            assert rank.call_count == 1
            store.upsert(fact('one', 'quartz', taskId='elsewhere'))
            assert not store.search('quartz', **SCOPE)
            peer.upsert(fact('three', 'quartz'))
            assert [a.id for a in store.search('quartz', **SCOPE)] == ['three']
            assert store.expire('three')
            assert not store.search('quartz', **SCOPE)


def test_entity_migration_replacement_rollback_and_deletion(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        store.upsert_many([fact('one', 'first'), fact('two', 'second')])
        store._conn.executescript("""
            DROP TRIGGER mention_added;
            DROP TRIGGER mention_removed;
            DROP TABLE l1_entity_scope;
            DROP TABLE l1_entity_counts;
        """)
    with closing(AtomStore(tmp_path)) as store:
        def counts():
            return dict(store._conn.execute('SELECT entity,mention_count FROM l1_entity_counts'))
        assert counts() == {'satellite': 2}
        with patch.object(store, '_project', side_effect=RuntimeError), pytest.raises(RuntimeError):
            store.upsert(fact('one', 'changed', entities=['moon']))
        assert counts() == {'satellite': 2}
        store.upsert(fact('one', 'changed', entities=['moon']))
        assert counts() == {'satellite': 1, 'moon': 1}
        store.delete('two')
        assert counts() == {'moon': 1}


def test_sparse_expansion_never_crosses_tasks_or_changes_full_results(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        store.upsert_many([fact('a', 'moonshot', entities=['dolphin', 'silver']),
                           fact('b', 'silver dolphin guide', entities=[]),
                           fact('c', 'silver dolphin manual', taskId='private', entities=[]),
                           fact('d', 'silver dolphin note', valid_until='2000-01-01T00:00:00Z', entities=[])])
        assert [a.id for a in store.search('moonshot', **SCOPE)] == ['a']
        hits = store.search_scored('moonshot', multi_hop=True, limit=4, **SCOPE)
        assert [a.id for a, _ in hits] == ['a', 'b']
        assert hits[1][1]['bridge_terms'] == ['dolphin', 'silver']
        assert len(store.search('moonshot', multi_hop=True, limit=1, **SCOPE)) == 1


def test_scene_filter_stops_after_two_valid_results(tmp_path):
    with closing(ScenarioStore(tmp_path)) as store:
        store.archive_dir.mkdir()
        store.rebuild_index()
        for i in range(8):
            (store.archive_dir / f'{i}.md').write_text(
                '-----META-START-----\ncreated: 1\nupdated: 2\nsummary: saffron\nheat: 1\n-----META-END-----')
        checked = []

        def verify(entry):
            checked.append(entry.filename)
            return store.read_listed(entry.filename) and len(checked) > 1

        with patch.object(store, 'archived', wraps=store.archived) as scan:
            result = store.search_summaries('saffron', limit=2, allowed=verify)
            assert [e.filename for e in result] == checked[1:]
            assert len(checked) == 3 and scan.call_count == 1
        with patch('kylinmemory.scene.search.index_text', wraps=str) as tokenize:
            (store.archive_dir / '3.md').unlink()
            assert not store.search_summaries('unrelated', allowed=verify)
            tokenize.assert_not_called()
            assert len(checked) == 3
        with pytest.raises(ValueError):
            store.read_listed('archive/3.md')


def test_weighted_budget_and_redistribution():
    hit = [(fact('x', 'alpha ' * 250), {})]
    raw = [SimpleNamespace(role='user', message_id=1, content='beta ' * 250)]
    text = pack_context(hit, l0_hits=raw, scenes=['gamma ' * 250], max_context_tokens=502)
    assert list(map(len, text.split('\n\n'))) == [550, 250, 200]
    assert len(pack_context(hit, max_context_chars=620)) == 620
    assert not pack_context(hit, max_context_chars=0)
