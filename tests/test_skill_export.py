import pytest

from kylinmemory.integration.cli import dispatch
from kylinmemory.pipeline.memory_layers import Atom
from kylinmemory.runtime import MemorySystem
from test_runtime import config, response


def offline_runtime(**kwargs):
    # These cases supply their own Atoms. Session cleanup still flushes L1.
    assert kwargs["task"] == "atom_memory"
    return response("l1_memory_extraction", {"scenes": []})


def code_config():
    settings = config()
    settings['memory']['atom']['prompt_mode'] = 'code'
    settings['memory']['atom']['every_n_conversations'] = 100
    settings['user_profile']['enabled'] = False
    return settings


def test_versioned_skill_requires_distinct_user_confirmations(tmp_path):
    with MemorySystem(tmp_path, config=code_config(), main_runtime={"call_llm": offline_runtime}, session_id='origin', user_id='u', task_id='t') as memory:
        provider = memory.provider
        pipeline = provider._pipeline
        msg_id = memory.observe('Save a repeatable procedure: review the checklist before release.')['message_ids'][0]
        scope = dict(team_id=memory.team_id, agent_id=memory.agent_id, user_id=provider.user_key)
        atom = Atom.from_mapping(dict(content='Review the checklist before release.', type='work_method',
            scene_name='release', priority=75, teamId=memory.team_id, agentId=memory.agent_id,
            userId=provider.user_key, taskId='t', sessionId='origin', sessionKey=provider._scheduler_key('origin'),
            source_message_ids=[msg_id]), mode='code')
        pipeline.atoms.upsert(atom)
        assert pipeline.consolidate(session_id='origin', scene_name='release', body='Release checklist', **scope)['success']
        args = dict(filename='release.md', atom_id=atom.id)
        preview = dispatch(memory, {'method': 'skill_candidate', 'params': args})
        assert preview['method'] == atom.content and preview['source_message_ids'] == [msg_id]
        assert len(preview['version']) == 64

        def confirm(session, run, role, *, task='t'):
            with MemorySystem(tmp_path, config=code_config(), main_runtime={"call_llm": offline_runtime}, session_id=session, user_id='u', task_id=task) as other:
                result = other.ingest([{'role': role, 'content': f"CONFIRM SKILL SUCCESS {preview['version']} {run}"}])
                return dict(session_id=session, message_id=result['message_ids'][0])

        first = confirm('first', 'run1', 'user')
        same_run = confirm('duplicate', 'run1', 'user')
        tool = confirm('tool', 'run2', 'tool')
        wrong_scope = confirm('wrong-scope', 'run2', 'user', task='other')
        for invalid in (first, same_run, tool, wrong_scope, {**first, 'session_id': 'invented'}):
            with pytest.raises(ValueError, match='independent'):
                memory.export_skill(**args, confirmations=[first, invalid])
        second = confirm('second', 'run2', 'user')
        exported = dispatch(memory, {'method': 'export_skill', 'params': {**args, 'confirmations': [first, second]}})
        assert exported['version'] == preview['version']
        assert {row['run_id'] for row in exported['confirmations']} == {'run1', 'run2'}
        assert {tuple(row['source_message_ids']) for row in exported['confirmations']} == {
            (first['message_id'],), (second['message_id'],),
        }
        alternate = confirm('first', 'run2', 'user')
        paired = memory.export_skill(**args, confirmations=[first, same_run, alternate])
        assert {row['session_id']: row['run_id'] for row in paired['confirmations']} == {
            'duplicate': 'run1', 'first': 'run2',
        }
        # A valid, tracked revision invalidates confirmations independently of
        # provenance checks; an untracked edit is rejected for provenance.
        extra = Atom.from_mapping(dict(content='Review the release notes as well.', type='work_method',
            scene_name='release', priority=75, teamId=memory.team_id, agentId=memory.agent_id,
            userId=provider.user_key, taskId='t', sessionId='origin', sessionKey=provider._scheduler_key('origin'),
            source_message_ids=[msg_id]), mode='code')
        pipeline.atoms.upsert(extra)
        pipeline.consolidator = lambda *a, **kw: dict(action='update', scene_name='release',
            target_files=['release.md'], body='Revised release checklist')
        assert pipeline.consolidate(session_id='origin', **scope)['success']
        assert memory.skill_candidate(**args)['version'] != preview['version']
        with pytest.raises(ValueError, match='independent'):
            memory.export_skill(**args, confirmations=[first, second])

        scene = pipeline.scene_store(**scope)
        scene.write('release.md', scene.read_listed('release.md') + '\nUntracked revision\n')
        with pytest.raises(ValueError, match='provenance'):
            memory.export_skill(**args, confirmations=[first, second])


def test_code_ingest_preserves_tool_trace_through_session_storage(tmp_path):
    with MemorySystem(tmp_path, config=code_config(), main_runtime={"call_llm": offline_runtime}) as memory:
        result = memory.ingest([
            {'role': 'user', 'content': 'Check the build.'},
            {'role': 'tool', 'tool_name': 'runner', 'content': 'checks passed', 'command': 'pytest -q',
             'path': 'tests/test_build.py', 'exit_code': 0, 'status': 'success'},
        ])
        probe = Atom.from_mapping({'type': 'work_fact', 'priority': 70, 'content': 'Build check',
            'teamId': memory.team_id, 'agentId': memory.agent_id, 'userId': memory.provider.user_key,
            'sessionId': memory.session_id, 'sessionKey': memory.provider._scheduler_key(memory.session_id),
            'source_message_ids': result['message_ids']}, mode='code')
        with memory.memory_db._lock:
            row = memory.memory_db._conn.execute("SELECT message_text FROM l0_conversations WHERE role='tool'").fetchone()
        assert row['message_text'] == 'tool=runner command=pytest -q path=tests/test_build.py exit_code=0 status=success checks passed'
        assert [item['id'] for item in memory.memory_db.read_user_evidence(probe)] == result['message_ids'][:1]
