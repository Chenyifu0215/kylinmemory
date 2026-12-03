from kylinmemory.pipeline.memory_layers import Atom
from kylinmemory.pipeline.memory_pipeline import MemoryPipelineManager
from kylinmemory.runtime import MemorySystem
from test_runtime import config as runtime_config


def test_cross_session_bridge_is_scoped_and_current(tmp_path):
    config = {'embedding': {'mode': 'disabled'}}
    store = MemoryPipelineManager(tmp_path, config=config).atoms

    def atom(content, session, **extra):
        return Atom.from_mapping(dict(content=content, type='episodic', priority=70,
                                      sessionId=session, **extra))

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
        assert {x.id for x in store.search(query)} == {a.id, c.id}
        assert b.id in {x.id for x in store.search(query, multi_hop=True)}
        assert b.id not in {x.id for x in store.search(query, multi_hop=True, session_id='first')}
        store.expire(b.id)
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

        def atom(content, session):
            return Atom.from_mapping(dict(scope, content=content, sessionId=session,
                                          type='episodic', priority=70))

        a = atom('mercury launch', 'first')
        b = atom('relay station', 'middle')
        c = atom('neptune landing', 'last')
        store.upsert(a)
        store.upsert(b, relations=[(a.id, 'CAUSES')])
        store.upsert(c, relations=[(b.id, 'PART_OF')])
        query = 'mercury neptune'
        memory.provider.queue_prefetch(query, session_id=memory.session_id)
        assert 'relay station' not in memory.context(query)['request_context']
        assert 'relay station' in memory.context(query, multi_hop=True)['request_context']
        default = memory.context(query)['request_context']
        assert 'relay station' not in default
        assert 'mercury launch' in default and 'neptune landing' in default


def test_conflict_relations_are_persisted_across_reopen(tmp_path):
    config = {'embedding': {'mode': 'disabled'}, 'enable_dedup': True}
    seen = []

    def deduper(matches, *, mode):
        new, candidates = matches[0]
        seen.extend(a.id for a in candidates)
        return [{'record_id': new.id, 'action': 'store',
                 'relations': [{'target_id': old_id, 'relation': 'CAUSES'},
                               {'target_id': 'not-a-candidate', 'relation': 'PART_OF'}]}]

    pipeline = MemoryPipelineManager(tmp_path, config=config, deduper=deduper)
    try:
        def persist(text, session):
            result = pipeline.persist_candidates(
                [{'content': text, 'type': 'episodic', 'priority': 70, 'entities': ['mercury']}],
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
        assert original.active_at(original.ingested_at)
        assert original.superseded_by is None
    finally:
        reopened.close(flush=False)

