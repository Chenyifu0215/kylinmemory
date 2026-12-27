from contextlib import closing

from kylinmemory.conversation.recorder import L0Recorder


def test_replay_after_restart_only_records_new_messages(tmp_path):
    messages = [{'id': 1, 'role': 'user', 'content': 'Remember this project.', 'timestamp': 1000}]
    with closing(L0Recorder(tmp_path, plugin_start_ms=0)) as recorder:
        assert recorder.capture('s', messages).recorded_count == 1
        cursor = recorder.read_after('s')[0]['recorded_at_ms']
    messages.append({'id': 2, 'role': 'user', 'content': 'Second turn.', 'timestamp': 1001})
    with closing(L0Recorder(tmp_path, plugin_start_ms=0)) as recorder:
        assert recorder.capture('s', messages).recorded_count == 1
        assert [m['id'] for m in recorder.read_after('s', after_recorded_at_ms=cursor)] == [2]
        assert recorder.read_after('other') == []
