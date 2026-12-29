from concurrent.futures import ThreadPoolExecutor

import pytest

from kylinmemory import MemorySystem
from kylinmemory.atom.models import Atom
from tests.helpers import Model, config


def test_task_write_and_promotion_through_real_pipeline(tmp_path):
    with MemorySystem(tmp_path, session_id='main', user_id='u', client=Model(), config=config()) as primary:
        with primary.fork_subagent('notes', 'alpha') as child:
            child.observe('请记住，以后叫我小王。', '好的，小王。')
            child.commit()
            result = child.recall('小王', explain=True)
            assert result[0]['explain']['scope'] == 'subagent'
            assert result[0]['taskId'] == 'alpha'
            assert not child.status()['profile_enabled']
            assert not primary.recall('小王')
        with primary.fork_subagent('notes', 'beta') as sibling:
            assert sibling.status()['l1'] == sibling.status()['l0'] == 0
            assert not sibling.recall('小王')
        assert not primary.promote_task_memories('alpha', min_priority=101)
        rows = primary.promote_task_memories('alpha', min_priority=0)
        assert rows[0]['metadata']['promoted_from'] == result[0]['id']
        assert rows[0]['source_message_ids'] == []
        assert not primary.promote_task_memories('alpha', min_priority=0)
        assert primary.recall('小王')[0]['id'] == rows[0]['id']


def test_readonly_parent_and_own_explanations(tmp_path):
    with MemorySystem(tmp_path, agent_context='capture_only') as primary:
        store = primary.provider._pipeline.atoms
        store.upsert(Atom.from_mapping(dict(content='zircon', type='episodic', priority=80,
            teamId=primary.team_id, userId=primary.provider.user_key, agentId=primary.agent_id)))
        baseline = primary.recall('zircon')
        explained = primary.recall('zircon', explain=True)
        assert explained[0].pop('explain')['scope'] == 'self' and explained == baseline
        for inherit in (True, False):
            with primary.fork_subagent('expert', 'sample', read_parent=inherit, write_policy='readonly') as child:
                assert [r['explain']['scope'] for r in child.recall('zircon', explain=True)] == (
                    ['parent'] if inherit else [])
                for method, args in [(child.observe, ('abc',)), (child.ingest, ([],)), (child.commit, ()),
                                     (child.switch_session, ('main',)), (child.consolidate, ()),
                                     (child.promote_task_memories, ('sample',))]:
                    with pytest.raises(PermissionError):
                        method(*args)


def test_concurrent_promotion_is_atomic_and_respects_filters(tmp_path):
    with MemorySystem(tmp_path, agent_context='capture_only') as first, \
            MemorySystem(tmp_path, agent_context='capture_only', session_id='peer') as second:
        store = first.provider._pipeline.atoms
        base = dict(type='episodic', priority=80, teamId=first.team_id, userId=first.provider.user_key,
                    agentId='worker', taskId='job')
        store.upsert_many([Atom.from_mapping(dict(base, content='lime')),
                           Atom.from_mapping(dict(base, content='peach', valid_until='2000-01-01T00:00:00Z'))])
        assert not first.promote_task_memories('job', types=['persona'])
        assert not first.promote_task_memories('job', source_agent_id='other')
        with ThreadPoolExecutor(2) as workers:
            results = list(workers.map(lambda m: m.promote_task_memories('job'), [first, second]))
        assert [r['content'] for batch in results for r in batch] == ['lime']


def test_old_promotion_survives_large_parent_history_and_restart(tmp_path):
    with MemorySystem(tmp_path, agent_context='capture_only') as main:
        store = main.provider._pipeline.atoms
        base = dict(type='episodic', priority=82, teamId=main.team_id, userId=main.provider.user_key)
        store.upsert(Atom.from_mapping(dict(base, content='cobalt', agentId='worker', taskId='job')))
        row, = main.promote_task_memories('job')
        store.upsert_many([Atom.from_mapping(dict(base, agentId=main.agent_id, content=f'draft {i}'))
                           for i in range(510)])
        assert store.atomic_update(row['id'], {'content': 'revised cobalt'}).metadata == row['metadata']
    with MemorySystem(tmp_path, agent_context='capture_only') as main:
        assert not main.promote_task_memories('job')
