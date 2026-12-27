from contextlib import closing
from unittest.mock import Mock

import pytest

from kylinmemory.llm.router import RuntimeRouter


@pytest.mark.parametrize('provider', ['openrouter', 'custom'])
def test_missing_named_route_can_fall_back_to_auto(provider):
    with closing(RuntimeRouter()) as router:
        lookup = Mock(side_effect=[(None, None), (object(), 'fallback')])
        router.module._get_cached_client = lookup
        assert router.has_atom_provider({}, {'provider': provider})
        assert [c.args[0] for c in lookup.call_args_list] == [provider, 'auto']


def test_keyless_local_endpoint_resolves_without_sending_request():
    with closing(RuntimeRouter()) as router:
        router.module.OpenAI = Mock()
        url = 'http://127.0.0.1:1234/v1'
        assert router.has_atom_provider({}, {'base_url': url, 'model': 'local'})
        assert router.module.OpenAI.call_args.kwargs['base_url'] == url
        router.module.OpenAI.return_value.chat.completions.create.assert_not_called()


def test_pinned_endpoint_does_not_fall_back():
    with closing(RuntimeRouter()) as router:
        lookup = Mock(return_value=(None, None))
        router.module._get_cached_client = lookup
        assert not router.has_atom_provider({}, {'base_url': 'https://example.test/v1'})
        lookup.assert_called_once()
