"""One-shot queries must not drain pending captures or require a chat model."""
import json
from unittest.mock import patch

import pytest

from kylinmemory.interfaces.cli import main
from kylinmemory.pipeline.manager import MemoryPipelineManager
from kylinmemory.runtime import MemorySystem
from tests.helpers import Model, config


def test_queries_read_existing_memory_without_processing_offline_turn(tmp_path, capsys):
    with MemorySystem(tmp_path, config=config(), client=Model(), session_id='first') as system:
        system.observe('请记住，以后叫我小王。')
        system.commit()
        system.consolidate()
        filename = system.scenes()[0]['filename']

    args = ['--home', str(tmp_path), '--session', 'pending']
    main([*args, 'observe', '新对话暂时不要提取。', '--no-flush'])
    capsys.readouterr()

    def query(*command):
        main([*args, *command])
        output = capsys.readouterr()
        assert not output.err
        return json.loads(output.out)

    with (patch('kylinmemory.llm.router.RuntimeRouter') as router,
          patch.object(MemoryPipelineManager, 'resume_scheduled_work') as resume,
          patch.object(MemoryPipelineManager, 'flush_conversation') as flush,
          patch.object(MemorySystem, 'commit') as commit):
        before = query('status')
        assert before['l0'] == 2 and before['l1'] == 1
        assert '小王' in query('recall', '小王')[0]['content']
        assert query('recall', '小王', '--as-of', '2000-01-01T08:00:00+08:00') == []
        assert query('recall', '小王', '--as-of', '2099-01-01T00:00:00Z')
        assert query('scenes')[0]['filename'] == filename
        assert '小王' in query('read-scene', filename)
        context = query('context', '小王')
        assert '小王' in context['system'] and '小王' in context['request_context']
        assert query('status') == before
        for hook in (router, resume, flush, commit):
            hook.assert_not_called()

    with MemorySystem(tmp_path, agent_context='report_only', session_id='unused') as system:
        assert system.session_db.get_session('unused') is None
        assert system.session_db.get_messages('pending')[0]['content'] == '新对话暂时不要提取。'


@pytest.mark.parametrize('backfill', [False, True])
@pytest.mark.parametrize('no_flush', [False, True])
def test_ingest_offline_then_commit(tmp_path, capsys, backfill, no_flush):
    path = tmp_path / 'history.json'
    message = {'role': 'user', 'content': '以后叫我小王。'}
    args = ['--home', str(tmp_path), '--session', 'history', 'ingest', str(path)]
    if backfill:
        message['timestamp'] = 1700000000
        args.append('--backfill')
    if no_flush:
        args.append('--no-flush')
    path.write_text(json.dumps({'messages': [message]} if backfill else [message]), encoding='utf-8')
    with (patch('kylinmemory.llm.router.RuntimeRouter.has_atom_provider', return_value=False) as discover,
          patch.object(MemoryPipelineManager, 'notify_conversation') as notify):
        main(args)
        assert discover.call_count == (0 if no_flush else 1)
        notify.assert_not_called()
    output = capsys.readouterr()
    assert json.loads(output.out) == {'session_id': 'history', 'message_ids': [1]}
    if no_flush:
        assert output.err == ''
    else:
        assert len(output.err.splitlines()) == 1 and 'commit' in output.err

    with MemorySystem(tmp_path, session_id='history', agent_context='report_only') as db:
        assert db.status()['l0'] == 1 and db.status()['l1'] == 0
        if backfill:
            assert db.session_db.get_messages('history')[0]['timestamp'] == message['timestamp']
    with MemorySystem(tmp_path, session_id='history', config=config(), client=Model()) as db:
        db.commit()
        assert db.recall('小王')[0]['source_message_ids'] == [1]


def test_ingest_no_flush_reports_failed_capture(tmp_path):
    path = tmp_path / 'messages.json'
    path.write_text('[{"role":"user","content":"test message"}]')
    with (patch('kylinmemory.memory.manager.MemoryManager.capture_l0_all', return_value=False),
          pytest.raises(RuntimeError, match='L0 capture failed')):
        main(['--home', str(tmp_path), 'ingest', str(path), '--no-flush'])


def test_ingest_with_available_provider_still_extracts(tmp_path, monkeypatch, capsys):
    settings = config()
    settings['user_profile']['enabled'] = False
    settings['memory']['atom']['scenario']['llm_enabled'] = False
    (tmp_path / 'config.yaml').write_text(json.dumps(settings))
    path = tmp_path / 'messages.json'
    path.write_text('[{"role":"user","content":"以后叫我小王。"}]', encoding='utf-8')
    model = Model()
    monkeypatch.setattr('kylinmemory.llm.client.call_llm', model.create)
    with patch('kylinmemory.llm.router.RuntimeRouter.has_atom_provider', return_value=True):
        main(['--home', str(tmp_path), 'ingest', str(path)])
    assert len(model.calls) == 1
    assert 'Saved locally' not in capsys.readouterr().err
    with MemorySystem(tmp_path, agent_context='report_only') as db:
        assert db.status()['l1'] == 1
