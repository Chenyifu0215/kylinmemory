import json
import subprocess
import sys

from kylinmemory.integration.cli import dispatch
from kylinmemory.ingestion.l0_recorder import L0Recorder
from kylinmemory.pipeline.memory_layers import Atom
from kylinmemory.runtime import MemorySystem

from test_runtime import Model, config


def test_code_trace_bounded_and_not_user_evidence(tmp_path):
    recorder = L0Recorder(tmp_path, plugin_start_ms=0)
    blob = 'aBc123+/' * 24
    secret = 'sk-' + 'example0123456789' * 2
    messages = [
        {'id': 1, 'role': 'user', 'content': 'Please check the build.'},
        {'id': 2, 'role': 'assistant', 'content': 'Checking.\n```sh\npytest -q\n```'},
        {'id': 3, 'role': 'TOOL', 'tool_name': 'runner', 'exit_code': 0,
         'content': f'Passed\nAuthorization: Bearer {secret}\n{blob}\n' + 'result ' * 120},
    ]
    scope = dict(team_id='team', user_id='user', agent_id='agent', task_id='task')
    try:
        chat = recorder.capture('chat', messages, session_id='chat', **scope)
        assert [row['role'] for row in chat.messages] == ['user', 'assistant']
        assert 'pytest' not in chat.messages[1]['content']
        code = recorder.capture('code', messages, session_id='code', prompt_mode='code', **scope)
        assert [row['role'] for row in code.messages] == ['user', 'assistant', 'tool']
        assert 'pytest' in code.messages[1]['content']
        tool = code.messages[-1]['content']
        assert tool.startswith('tool=runner exit_code=0 Passed')
        assert len(tool) <= 500 and '\n' not in tool and blob not in tool and secret not in tool
        atom = Atom.from_mapping(dict(content='Build check', type='episodic', priority=70, sessionKey='code',
            sessionId='code', teamId='team', userId='user', agentId='agent', taskId='task',
            source_message_ids=[1, 3]))
        assert [row['id'] for row in recorder.database.read_user_evidence(atom)] == [1]
    finally:
        recorder.close()


def test_sleep_report_counts_only_current_scope_and_preserves_history(tmp_path):
    settings = config()
    settings['user_profile']['enabled'] = False
    with MemorySystem(tmp_path, config=settings, task_id='audit', client=Model()) as memory:
        store = memory.provider._pipeline.atoms
        fields = dict(type='episodic', priority=70, is_ephemeral=True, valid_until='2020-01-01T00:00:00Z',
                      teamId=memory.team_id, userId=memory.provider.user_key, agentId=memory.agent_id)
        expired = Atom.from_mapping(dict(fields, content='Temporary status', taskId='audit'))
        unrelated = Atom.from_mapping(dict(fields, content='Another status', taskId='other'))
        for atom in (expired, unrelated):
            store.upsert(atom)
        report = dispatch(memory, {'method': 'sleep_consolidate', 'params': {'retention_days': 30}})
        assert report == {'report_only': True, 'expired_ephemeral_candidates': 1,
                          'pending_user_confirmation': 0, 'profile': {'status': 'disabled'},
                          'duplicates': {'status': 'vector_unavailable', 'pairs': [], 'scanned': 0, 'truncated': False}}
        assert store.get(expired.id) and store.get(unrelated.id)
        result = memory.call_memory_tool('memory_manage', {
            'action': 'forget', 'atom_id': expired.id, 'user_authorized': True,
        })
        assert 'authorization_required' in result
        assert store.get(expired.id).valid_until == expired.valid_until


def test_sleep_report_ignores_empty_pending_sections(tmp_path):
    settings = config()
    settings['user_profile']['enabled'] = False
    with MemorySystem(tmp_path, config=settings, client=Model(), agent_context='report_only') as memory:
        pipeline = memory.provider._pipeline
        scope = dict(team_id=memory.team_id, agent_id=memory.agent_id, user_id=memory.provider.user_key)
        for name, body in [('empty', '## 待确认/矛盾点\n- 无。\n## 其他\n内容'),
                           ('pending', '## 待确认问题\n- 确认部署日期'),
                           ('other', '## 待确认后续安排\n- 确认会议日期')]:
            pipeline.atoms.upsert(Atom.from_mapping(dict(content=name, scene_name=name, type='episodic',
                priority=70, teamId=scope['team_id'], agentId=scope['agent_id'], userId=scope['user_id'],
                sessionId=name)))
            assert pipeline.consolidate(session_id=name, scene_name=name, body=body, **scope)['success']
        assert memory.sleep_consolidate()['pending_user_confirmation'] == 1


def test_sleep_report_cli_and_jsonl(tmp_path):
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('user_profile:\n  enabled: false\nmemory:\n  atom:\n    enabled: true\n'
                   '    allow_non_primary_writes: true\n    embedding:\n      mode: disabled\n')
    command = [sys.executable, '-m', 'kylinmemory', '--home', str(tmp_path), '--config', str(cfg)]
    cli = subprocess.run([*command, 'sleep-consolidate', '--retention-days', '7'],
                         capture_output=True, text=True, cwd=tmp_path, check=True)
    served = subprocess.run([*command, 'serve'], input=json.dumps({
        'id': 1, 'method': 'sleep_consolidate', 'params': {'retention_days': 7},
    }) + '\n', capture_output=True, text=True, cwd=tmp_path, check=True)
    assert json.loads(cli.stdout) == json.loads(served.stdout)['result'] == {
        'report_only': True, 'expired_ephemeral_candidates': 0,
        'pending_user_confirmation': 0, 'profile': {'status': 'disabled'},
        'duplicates': {'status': 'vector_unavailable', 'pairs': [], 'scanned': 0, 'truncated': False},
    }
    with MemorySystem(tmp_path, agent_context='report_only') as memory:
        assert memory.provider._pipeline.config['allow_non_primary_writes'] is True
        assert not memory.provider.writes_allowed


def test_sleep_report_cli_does_not_consume_pending_queue(tmp_path):
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('user_profile:\n  enabled: false\nmemory:\n  atom:\n    enabled: true\n'
                   '    allow_non_primary_writes: true\n    embedding:\n      mode: disabled\n')
    with MemorySystem(tmp_path, agent_context='report_only') as memory:
        provider = memory.provider
        pipeline = provider._pipeline
        key = provider._scheduler_key(memory.session_id)
        pipeline.notify_conversation(key, [{'id': 1, 'role': 'user', 'content': 'Pending record'}],
                                     session_id=memory.session_id, team_id=memory.team_id,
                                     agent_id=memory.agent_id, user_id=provider.user_key, schedule=False)
        checkpoint = pipeline._scheduler_file(key)
    before = checkpoint.read_bytes()
    before_mtime = checkpoint.stat().st_mtime_ns
    assert json.loads(before)['state']['buffer'][0]['content'] == 'Pending record'

    cli = subprocess.run([sys.executable, '-m', 'kylinmemory', '--home', str(tmp_path), 'sleep-consolidate'],
                         capture_output=True, text=True, cwd=tmp_path, check=True)
    assert json.loads(cli.stdout)['report_only']
    assert checkpoint.read_bytes() == before
    assert checkpoint.stat().st_mtime_ns == before_mtime

