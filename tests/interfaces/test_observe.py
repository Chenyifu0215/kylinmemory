"""Deferred CLI capture must survive a process boundary without running models."""
import json
import subprocess
import sys
from unittest.mock import DEFAULT, patch

import pytest

from kylinmemory.interfaces.cli import main
from kylinmemory.pipeline.manager import MemoryPipelineManager
from kylinmemory.runtime import MemorySystem
from tests.helpers import Model, config


def test_no_flush_cli_then_commit(tmp_path, monkeypatch, capsys):
    args = ['--home', str(tmp_path), '--session', 'offline', '--user', 'demo']
    command = [sys.executable, '-m', 'kylinmemory', *args, 'observe']
    for i, text in enumerate(('请记住，以后叫我小王。', '我喜欢简短的回答。')):
        result = subprocess.run([*command, text, '--assistant', '记住了。', '--no-flush'],
                                cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30)
        assert result.stderr == ''
        assert json.loads(result.stdout) == {'session_id': 'offline', 'message_ids': [2 * i + 1, 2 * i + 2]}

    scope = dict(session_id='offline', user_id='demo')
    with MemorySystem(tmp_path, **scope, agent_context='report_only') as db:
        assert db.status()['l0'] == 4
        assert db.status()['l1'] == db.status()['l2'] == 0
        assert len(db.session_db.get_messages('offline')) == 4

    # The next ordinary CLI invocation discovers pending rows from durable L0.
    (tmp_path / 'config.yaml').write_text(
        'user_profile: {enabled: false}\nmemory: {atom: {enabled: true, enable_warmup: false, '
        'every_n_conversations: 5, scenario: {llm_enabled: false}}}\n')
    model = Model()
    monkeypatch.setattr('kylinmemory.llm.client.call_llm', model.create)
    main([*args, 'commit'])
    capsys.readouterr()
    assert len(model.calls) == 1
    prompt = model.calls[0]['messages'][-1]['content']
    assert '小王' in prompt and '简短' in prompt
    main([*args, 'commit'])
    assert len(model.calls) == 1
    with MemorySystem(tmp_path, **scope, agent_context='report_only') as db:
        assert db.status()['l0'] == 4
        assert db.recall('小王')[0]['source_message_ids'] == [1]


def test_normal_observe_still_flushes(tmp_path, monkeypatch):
    settings = config()
    settings['user_profile']['enabled'] = False
    settings['memory']['atom']['scenario']['llm_enabled'] = False
    (tmp_path / 'config.yaml').write_text(json.dumps(settings))
    model = Model()
    monkeypatch.setattr('kylinmemory.llm.client.call_llm', model.create)
    main(['--home', str(tmp_path), 'observe', '请记住，以后叫我小王。'])
    assert len(model.calls) == 1
    with MemorySystem(tmp_path, agent_context='report_only') as db:
        assert db.status()['l1'] == 1


def test_no_flush_preserves_existing_checkpoint(tmp_path):
    settings = config()
    settings['memory']['atom'].update(every_n_conversations=1, allow_non_primary_writes=True)
    (tmp_path / 'config.yaml').write_text(json.dumps(settings))
    with MemorySystem(tmp_path, agent_context='report_only') as db:
        pipeline = db.provider._pipeline
        key = db.provider._scheduler_key(db.session_id)
        pipeline.notify_conversation(key, [{'id': 42, 'role': 'user', 'content': 'pending'}], schedule=False)
        checkpoint = pipeline._scheduler_file(key)
    before = checkpoint.read_bytes()
    settings['memory']['atom']['embedding'] = {
        'mode': 'remote', 'model': 'other', 'dimensions': 3, 'api_key_env': '',
    }
    (tmp_path / 'config.yaml').write_text(json.dumps(settings))
    with (patch('kylinmemory.llm.router.RuntimeRouter') as router,
          patch('kylinmemory.atom.storage.create_atom_embedding', return_value=None) as embedding,
          patch.object(MemoryPipelineManager, 'resume_scheduled_work') as resume,
          patch.object(MemoryPipelineManager, 'notify_conversation') as notify,
          patch.object(MemoryPipelineManager, 'flush_conversation') as flush):
        main(['--home', str(tmp_path), 'observe', '--no-flush', 'Another offline turn'])
        embedding.assert_called_once_with({'mode': 'disabled'})
        for hook in (router, resume, notify, flush):
            hook.assert_not_called()
    assert checkpoint.read_bytes() == before


def test_no_flush_reports_capture_failure(tmp_path, monkeypatch):
    monkeypatch.setattr('kylinmemory.memory.manager.MemoryManager.capture_l0_all',
                        lambda *args, **kwargs: False)
    with pytest.raises(RuntimeError, match='L0 capture failed'):
        main(['--home', str(tmp_path), 'observe', 'test turn', '--no-flush'])


def test_default_observe_defers_when_discovery_finds_no_provider(tmp_path, monkeypatch, capsys):
    from kylinmemory.llm.router import RuntimeRouter

    router = RuntimeRouter()
    monkeypatch.setattr('kylinmemory.llm.router.RuntimeRouter', lambda: router)
    monkeypatch.setattr(router.module, '_get_provider_chain', lambda: [])
    args = ['--home', str(tmp_path), '--session', 'offline']
    original_log = router.module.logger
    with (patch.object(router.module, '_resolve_auto', wraps=router.module._resolve_auto) as discover,
          patch.object(MemoryPipelineManager, 'resume_scheduled_work') as resume,
          patch.object(MemoryPipelineManager, 'flush_conversation') as flush):
        main([*args, 'observe', '请记住，以后叫我小王。'])
        discover.assert_called_once()
        resume.assert_not_called()
        flush.assert_not_called()
    assert router.module.logger is original_log
    output = capsys.readouterr()
    assert json.loads(output.out) == {'session_id': 'offline', 'message_ids': [1]}
    assert len(output.err.splitlines()) == 1 and 'commit' in output.err
    with MemorySystem(tmp_path, session_id='offline', agent_context='report_only') as db:
        assert db.status()['l0'] == 1 and db.status()['l1'] == 0
    with MemorySystem(tmp_path, session_id='offline', config=config(), client=Model()) as db:
        db.commit()
        assert db.recall('小王')[0]['source_message_ids'] == [1]


def test_observe_retries_temporary_error_after_successful_discovery(tmp_path, monkeypatch, capsys):
    from kylinmemory.llm.router import RuntimeRouter

    settings = config()
    settings['user_profile']['enabled'] = False
    settings['memory']['atom'].update(extraction_retry_base_delay_seconds=0,
                                     scenario={'llm_enabled': False})
    (tmp_path / 'config.yaml').write_text(json.dumps(settings))
    router = RuntimeRouter()
    model = Model()
    monkeypatch.setattr('kylinmemory.llm.router.RuntimeRouter', lambda: router)
    monkeypatch.setattr(router.module, '_resolve_auto', lambda **kw: (model, 'local'))
    with patch.object(model, 'create', wraps=model.create,
                      side_effect=[TimeoutError('transient'), DEFAULT]) as request:
        main(['--home', str(tmp_path), 'observe', '请记住，以后叫我小王。'])
        assert request.call_count == 2
    assert 'Saved locally' not in capsys.readouterr().err
    with MemorySystem(tmp_path, agent_context='report_only') as db:
        assert db.status()['l1'] == 1
