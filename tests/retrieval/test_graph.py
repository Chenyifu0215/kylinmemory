from kylinmemory.atom.models import Atom
from kylinmemory.pipeline.manager import MemoryPipelineManager
from kylinmemory.runtime import MemorySystem
from tests.helpers import config as runtime_config


def test_cross_session_bridge_is_scoped_and_current(tmp_path, l0_db, link_source):
    config = {'embedding': {'mode': 'disabled'}}
    store = MemoryPipelineManager(tmp_path, config=config, l0_db=l0_db).atoms

    def atom(content, session, **extra):
        return link_source(Atom.from_mapping(dict(content=content, type='fact', priority=70, **extra)), session)

    a = atom('mercury launch', 'first', entities=['flight'])
    b = atom('relay station', 'middle')
    c = atom('neptune landing', 'last')
    other = atom('private control room', 'other', userId='other')
    try:
        store.upsert(a)
        store.upsert(other)
        store.upsert(b, relations=[(a.id, 'CAUSES'), (other.id, 'PART_OF')])
        store.upsert(c, relations=[(b.id, 'PART_OF')])
        assert store.get(a.id).entities == ['flight']
        assert set(row[0] for row in store._conn.execute('SELECT relation FROM l1_edges')) == {'CAUSES', 'PART_OF'}
        assert not store._conn.execute('SELECT 1 FROM l1_edges WHERE dst_id=?', (other.id,)).fetchone()
        query = 'mercury neptune'
        assert {x.id for x in store.search(query, limit=3)} == {a.id, b.id, c.id}
        assert {x.id for x in store.search(query, session_id='first')} == {a.id}
        assert b.id in {x.id for x in store.search(query, multi_hop=True)}
        assert {x.id for x in store.search(query, multi_hop=True, session_id='first')} == {a.id}
        store.expire(b.id)
        assert b.id not in {x.id for x in store.search(query)}
        assert b.id not in {x.id for x in store.search(query, multi_hop=True)}
    finally:
        store.close()


def test_context_does_not_reuse_default_prefetch_for_multi_hop(tmp_path):
    settings = runtime_config()
    settings['user_profile']['enabled'] = False
    with MemorySystem(tmp_path, config=settings, user_id='u', task_id='t') as memory:
        store = memory.provider._pipeline.atoms
        scope = dict(teamId=memory.team_id, agentId=memory.agent_id,
                     userId=memory.provider.user_key, taskId=memory.task_id)

        def atom(content):
            return Atom.from_mapping(dict(scope, content=content,
                                          type='fact', priority=70, entities=['flight']))

        a = atom('mercury launch')
        b = atom('relay station')
        c = atom('neptune landing')
        store.upsert(a)
        store.upsert(b)
        store.upsert(c)
        query = 'mercury neptune'
        memory.provider.queue_prefetch(query, session_id=memory.session_id)
        assert 'relay station' not in memory.context(query)['request_context']
        assert 'relay station' in memory.context(query, multi_hop=True)['request_context']
        default = memory.context(query)['request_context']
        assert 'relay station' not in default
        assert 'mercury launch' in default and 'neptune landing' in default


def test_conflict_relations_are_persisted_across_reopen(tmp_path):
    config = {'embedding': {'mode': 'disabled'}}
    seen = []

    def deduper(matches):
        new, candidates = matches[0]
        seen.extend(a.id for a in candidates)
        return [{'record_id': new.id, 'action': 'store',
                 'relations': [{'target_id': old_id, 'relation': 'CAUSES'},
                               {'target_id': 'not-a-candidate', 'relation': 'PART_OF'}]}]

    pipeline = MemoryPipelineManager(tmp_path, config=config, deduper=deduper)
    try:
        def persist(text, session):
            result = pipeline.persist_candidates(
                [{'content': text, 'type': 'fact', 'priority': 70, 'entities': ['mercury']}],
                [{'id': 1, 'role': 'user', 'content': text}], session_id=session,
                team_id='team', user_id='user', agent_id='agent', task_id='task',
            )
            return result['written'][0]

        old_id = persist('mercury launch schedule', 'first')
        new_id = persist('mercury launch updates', 'second')
        assert old_id in seen
    finally:
        pipeline.close(flush=False)
    reopened = MemoryPipelineManager(tmp_path, config=config)
    try:
        assert reopened.atoms.get(new_id).entities == ['mercury']
        edges = list(reopened.atoms._conn.execute("SELECT src_id, dst_id FROM l1_edges WHERE relation='CAUSES'"))
        assert [tuple(row) for row in edges] == [(new_id, old_id)]
        original = reopened.atoms.get(old_id)
        assert original.active_at(original.createdAt)
        assert original.superseded_by is None
    finally:
        reopened.close(flush=False)


def test_dynamic_mentions_recover_old_identity_and_follow_corrections(tmp_path):
    from contextlib import closing
    from datetime import datetime, timedelta, timezone
    from kylinmemory.atom.storage import AtomStore

    def entry(i, text, priority=70, task=''):
        stamp = (datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(days=i)).isoformat()
        return Atom(f'm{i:03}', text, 'fact', priority, entities=['年糕'], taskId=task,
                    createdAt=stamp, updatedAt=stamp)

    query = '星桥诊所接种疫苗的是哪种猫？'
    with closing(AtomStore(tmp_path)) as store:
        store.upsert(entry(0, '年糕是我养的一只橘猫', 90))
        store.upsert_many([entry(i, f'年糕的第{i}次日常活动记录') for i in range(1, 100)])
        store.upsert(entry(100, '年糕在星桥诊所接种了疫苗'))
        assert not store._conn.execute("SELECT 1 FROM l1_edges").fetchone()
        assert [a.id for a in store.search(query, multi_hop=True)] == ['m100', 'm000']
        store.upsert(entry(101, '另一项任务中的年糕是波斯猫', 100, 'private'))
        store.upsert(entry(102, '年糕其实是狸花猫', 90), replace_ids=['m000'])
        assert [a.id for a in store.search(query, multi_hop=True)] == ['m100', 'm102']
        store.atomic_update('m102', {'entities': ['其他']})
        assert 'm102' not in [a.id for a in store.search(query, multi_hop=True)]
        assert not store._conn.execute("SELECT 1 FROM l1_edges").fetchone()


def test_hot_entity_matches_query_before_truncation_and_respects_time(tmp_path):
    from contextlib import closing
    from kylinmemory.atom.storage import AtomStore
    from kylinmemory.retrieval import graph
    from kylinmemory.retrieval.temporal import parse_temporal_cue

    with closing(AtomStore(tmp_path)) as store:
        def fact(key, text, event=None):
            return Atom(key, text, 'fact', 75, entities=['shared'], event_start=event,
                        createdAt='2020-01-01T00:00:00Z', updatedAt='2020-01-01T00:00:00Z')

        store.upsert_many([fact(f'a{i}', 'routine') for i in range(550)])
        store.upsert_many([fact('y', 'comet launch', '2025-04-16'),
                           fact('z', 'comet launch', '2025-11-10')])
        _, rows = next(graph.neighbors(store._conn, ['a0'], '2030', terms=['comet'],
                                       cue=parse_temporal_cue('2025-11-10')))
        assert [r['id'] for r, _ in rows[:2]] == ['z', 'y']


def test_explicit_relations_survive_entity_edits_and_restart(tmp_path):
    from contextlib import closing
    from kylinmemory.atom.storage import AtomStore

    with closing(AtomStore(tmp_path)) as store:
        for key in ('a', 'b', 'c', 'd'):
            store.upsert(Atom(key, key, 'fact', 80, entities=['shared']))
        links = [('a', 'CAUSES'), ('b', 'RELATES_TO'), ('c', 'PART_OF')]
        store.upsert(store.get('d'), relations=links)
        store.atomic_update('d', {'entities': ['unshared']})
    with closing(AtomStore(tmp_path)) as store:
        assert [tuple(r) for r in store._conn.execute(
            "SELECT dst_id,relation FROM l1_edges WHERE src_id='d' ORDER BY dst_id")] == links
        assert not store._conn.execute('PRAGMA foreign_key_check').fetchall()
