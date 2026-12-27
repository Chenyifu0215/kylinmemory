from unittest.mock import Mock

import pytest

from kylinmemory.pipeline.retry import request_with_retry


def test_transient_error_retries_and_permanent_error_stops(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr('kylinmemory.pipeline.retry.time.sleep', sleep)
    denied = RuntimeError('denied')
    denied.status_code = 403
    request = Mock(side_effect=[TimeoutError(), denied, 'unexpected'])
    with pytest.raises(RuntimeError, match='denied'):
        request_with_retry('L1', request, attempts=3, base_delay=1)
    assert request.call_count == 2
    sleep.assert_called_once()
