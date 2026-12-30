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
    return Atom.from_mapping(dict(dict(id=uid, type='fact', priority=75, teamId='t', agentId='a',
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
            DROP TRIGGER entity_added;
            DROP TRIGGER entity_removed;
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


def test_shared_scopes_and_entity_keys(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        db = store._conn
        for table in ('l1_records', 'l1_entities', 'l1_entity_counts'):
            columns = {row[1] for row in db.execute(f'PRAGMA table_info({table})')}
            assert 'scope_id' in columns and not columns.intersection({'team_id', 'user_id', 'agent_id', 'task_id'})
            assert any(row[2:5] == ('l1_scopes', 'scope_id', 'scope_id')
                       for row in db.execute(f'PRAGMA foreign_key_list({table})'))
        assert [row[1] for row in db.execute('PRAGMA table_info(l1_entities)')] == ['atom_id', 'entity', 'scope_id']
        assert not store._table_exists('l1_entity_scope')
        store.upsert_many([fact('a', 'same', entities=['satellite', 'satellite']), fact('b', 'same'),
                           fact('c', 'same', taskId='other')])
        assert db.execute('SELECT count(*) FROM l1_scopes').fetchone()[0] == 2
        assert db.execute('SELECT count(*) FROM l1_entities').fetchone()[0] == 3
        counts = dict(db.execute('SELECT task_id,mention_count FROM l1_entity_counts JOIN l1_scopes USING(scope_id)'))
        assert counts == {'': 2, 'other': 1}
        assert store.find_equivalent(fact('probe', 'same', taskId='other')).id == 'c'
        assert store.count_atoms(team_id='t', user_id='u', agent_id='a') == 3
        assert store.count_atoms(team_id='t', user_id='u', agent_id='a', task_id='') == 2
        assert not store.search('same', **dict(SCOPE, task_id='absent'))
        assert db.execute('SELECT count(*) FROM l1_scopes').fetchone()[0] == 2

    with closing(AtomStore(tmp_path)) as store:
        assert store.get('c').taskId == 'other'
        assert store.get('a').entities == ['satellite']
        assert 'scope_id' not in store.get('c').as_dict()
        assert not store._conn.execute('PRAGMA foreign_key_check').fetchall()


def test_scope_pruning_and_rollback_on_move(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        db = store._conn
        store.upsert(fact('a', 'first'))
        store.upsert(fact('b', 'second'), relations=[('a', 'RELATES_TO')])
        assert db.execute('SELECT 1 FROM l1_edges').fetchone()
        with patch.object(store, '_project', side_effect=RuntimeError), pytest.raises(RuntimeError):
            store.atomic_update('b', {'taskId': 'discard'})
        assert store.get('b').taskId == ''
        assert db.execute('SELECT count(*) FROM l1_scopes').fetchone()[0] == 1
        store.atomic_update('b', {'taskId': 'new'})
        assert not db.execute('SELECT 1 FROM l1_edges').fetchone()
        assert store.expire('a')
        assert db.execute('SELECT count(*) FROM l1_scopes').fetchone()[0] == 2
        assert store.delete('a')
        assert db.execute('SELECT task_id FROM l1_scopes').fetchone()[0] == 'new'
        store.atomic_update('b', {'taskId': 'final'})
        assert [r[0] for r in db.execute('SELECT task_id FROM l1_scopes')] == ['final']
        assert store.delete('b')
        for table in ('l1_scopes', 'l1_entity_counts', 'l1_entities'):
            assert not db.execute(f'SELECT 1 FROM {table}').fetchone()


def test_pack_uses_query_and_source_without_mutating_recall():
    hit = [(fact('cat', '用户养了一只名叫年糕的橘猫。', source_message_ids=[9]), {})]
    raw = SimpleNamespace(role='user', message_id=9, content='我养了一只橘猫，叫年糕，今年两岁了。')
    assert 'L0 evidence' not in pack_context(hit, query='我的猫叫什么？', l0_hits=[raw])
    for query in ('我的猫多大了？', '我当时是怎么描述年糕的？', '我的猫叫什么，几岁了？'):
        assert raw.content in pack_context(hit, query=query, l0_hits=[raw])
    assert raw.content in pack_context([], query='我的猫叫什么？', l0_hits=[raw])
    raw.message_id = 10
    assert raw.content in pack_context(hit, query='我的猫叫什么？', l0_hits=[raw])
    assert hit[0][0].source_message_ids == [9]


@pytest.mark.parametrize('query', ['原话', '我什么时候说过这句话', '依据来源', '版本号', 'ERR_42',
                                    '/src/app.py', '日志', 'exact quote'])
def test_explicit_evidence_survives_even_identical_fact(query):
    raw = SimpleNamespace(role='user', message_id=9, content='星桥服务重启')
    hit = [(fact('restart', raw.content, source_message_ids=[9]), {})]
    assert '[user #9]' in pack_context(hit, query=query, l0_hits=[raw])


def test_pack_preserves_unknown_detail_and_does_not_hide_changed_values():
    hit = [(fact('dev', '用户使用 Python 3.12。', source_message_ids=[9]), {})]
    raw = SimpleNamespace(role='user', message_id=9, content='我使用 Python 3.12')
    assert 'L0 evidence' not in pack_context(hit, query='开发环境', l0_hits=[raw])
    for text in ('我使用 Python 3.13', '我不使用 Python 3.12', '我使用 Python 3.12 和 pnpm'):
        raw.content = text
        assert text in pack_context(hit, query='开发环境', l0_hits=[raw])


def test_prefetch_filters_only_rendered_evidence(tmp_path):
    from kylinmemory.memory.layered import AtomMemoryProvider
    from kylinmemory.pipeline.manager import MemoryPipelineManager
    from kylinmemory.retrieval.channels import L0Hit

    pipeline = MemoryPipelineManager(tmp_path)
    provider = AtomMemoryProvider(pipeline, None, user_key='u')
    hit = [(fact('one', '用户喜欢红茶。', source_message_ids=[9]), {})]
    raw = [L0Hit(9, 's', 'user', '我喜欢红茶', 1, 1)]
    try:
        with patch.object(pipeline, 'recall_bundle', return_value=(hit, raw)):
            regular = provider.prefetch('喜欢红茶')
            explicit = provider.prefetch('喜欢红茶的原话')
        assert '用户喜欢红茶' in regular and 'L0 evidence' not in regular
        assert '[user #9] 我喜欢红茶' in explicit
    finally:
        provider.shutdown()
