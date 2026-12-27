from unittest.mock import Mock

from kylinmemory.memory.manager import MemoryManager


def test_failed_capture_is_reported_and_next_capture_can_recover():
    provider = Mock()
    provider.name = 'builtin'
    provider.capture_l0_messages.side_effect = [OSError('busy'), None]
    manager = MemoryManager()
    manager.add_provider(provider)
    rows = [{'id': 1, 'role': 'user', 'content': 'pending'}]
    assert not manager.capture_l0_all(rows, session_id='s')
    assert manager.capture_l0_all(rows, session_id='s')
    provider.capture_l0_messages.assert_called_with(rows, session_id='s')
