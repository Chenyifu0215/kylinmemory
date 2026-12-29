"""Native model transport tests with no network or credentials."""
from contextlib import closing
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kylinmemory.common.config import normalize_config, runtime_context
from kylinmemory.llm.client import call_llm, extract_tool_call_arguments, resolve_runtime
from kylinmemory.llm.router import RuntimeRouter


def test_transient_failure_uses_explicit_backup_only(tmp_path):
    cfg = normalize_config({'auxiliary': {'atom_memory': {'fallback_chain': [
        {'provider': 'custom', 'model': 'skip', 'base_url': 'https://same.invalid'},
        {'provider': 'deepseek', 'model': 'backup', 'api_key': 'backup-key'},
    ]}}})
    injected = Mock()
    injected.chat.completions.create.side_effect = TimeoutError()
    with runtime_context(tmp_path, cfg), closing(RuntimeRouter()) as router:
        router.OpenAI = Mock()
        backup = router.OpenAI.return_value
        runtime = dict(_router=router, client=injected, provider='custom', model='first', api_key='first-key')
        call_llm(task='atom_memory', main_runtime=runtime, messages=[])
        router.OpenAI.assert_called_once_with(api_key='backup-key', base_url='https://api.deepseek.com/v1')
        assert backup.chat.completions.create.call_args.kwargs['model'] == 'backup'
    backup.close.assert_called_once()
    injected.close.assert_not_called()


def test_http_transport_when_sdk_missing(monkeypatch, tmp_path):
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{'message': {
            'content': 'ok', 'tool_calls': [{'function': {'name': 'save', 'arguments': {'id': 2}}}]
        }}]})

    factory = httpx.Client
    monkeypatch.setitem(sys.modules, 'openai', None)
    monkeypatch.setattr(httpx, 'Client', lambda **kw: factory(transport=httpx.MockTransport(handle), **kw))
    with runtime_context(tmp_path, normalize_config({})), closing(RuntimeRouter()) as router:
        runtime = dict(_router=router, model='small', base_url='http://localhost:9999')
        result = call_llm(messages=[], main_runtime=runtime, timeout=5, extra_body={'flag': 1})
        assert result.choices[0].message.content == 'ok'
        assert extract_tool_call_arguments(result, 'save') == {'id': 2}
        assert requests[0].url.path == '/v1/chat/completions'
        assert json.loads(requests[0].content) == {'flag': 1, 'messages': [], 'model': 'small'}


def test_switch_custom_endpoint_drops_previous_secret(tmp_path, monkeypatch):
    cfg = normalize_config({'model': {'provider': 'custom', 'base_url': 'https://first.invalid',
                                      'api_key': 'private'}})
    monkeypatch.setenv('OPENAI_API_KEY', 'private')
    with runtime_context(tmp_path, cfg):
        assert not resolve_runtime({'base_url': 'https://other.invalid'})['api_key']


def test_anthropic_oauth_maps_call_and_response(tmp_path):
    pytest.importorskip('anthropic')
    with runtime_context(tmp_path, normalize_config({})), closing(RuntimeRouter()) as router:
        router.Anthropic = Mock()
        create = router.Anthropic.return_value.messages.create
        create.return_value = SimpleNamespace(content=[
            dict(type='tool_use', name='mcp_record', input={'items': [1]}, id='call')])
        response = call_llm(main_runtime={'_router': router}, provider='anthropic', model='test',
                            api_key='sk-ant-oat-test', messages=[dict(role='user', content='data')],
                            tools=[dict(type='function', function=dict(name='record'))],
                            tool_choice={'type': 'function', 'function': {'name': 'record'}})
        assert create.call_args.kwargs['tool_choice']['name'] == 'mcp_record'
        assert extract_tool_call_arguments(response, 'record') == {'items': [1]}


def test_named_provider_does_not_forward_credentials_to_runtime_override(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'private')
    cfg = normalize_config({'providers': {'openai': {'default_headers': {'X-Token': 'private'}}}})
    with runtime_context(tmp_path, cfg), closing(RuntimeRouter()) as router:
        router.OpenAI = Mock()
        runtime = dict(provider='openai', base_url='http://localhost:7890')
        router._get_cached_client(main_runtime=runtime)
        router.OpenAI.assert_called_once_with(api_key='local', base_url='http://localhost:7890/v1')
