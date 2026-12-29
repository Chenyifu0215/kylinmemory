import json
import sys
from unittest.mock import Mock

import httpx
import pytest

from kylinmemory.common.config import get_memory_home, get_hermes_home
from kylinmemory.llm.structured import call_structured_tool, extract_tool_arguments
from kylinmemory.user_profile.extractors import OpenAICompatibleProfileExtractor


def test_structured_validation_and_wrong_tool_guard():
    assert get_memory_home is get_hermes_home
    message = {'content': '{"id":1}', 'tool_calls': [{'function': {'name': 'other', 'arguments': '{}'}}]}
    assert extract_tool_arguments({'choices': [{'message': message}]}, 'save') is None
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = ['{}', '```json\n{"id":2}\n```']
    assert call_structured_tool(client, model='test', messages=[], tool_name='save',
                                parameters={'type': 'object'}, validator=lambda d: d['id']) == 2
    assert create.call_count == 2
    assert create.call_args.kwargs['tool_choice']['function']['name'] == 'save'


def test_structured_transport_error_does_not_repeat():
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        call_structured_tool(client, model='test', messages=[], tool_name='save', parameters={})
    assert create.call_count == 1


def test_profile_chat_without_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, 'openai', None)
    factory = httpx.Client

    def handle(request):
        assert request.url.path == '/v1/chat/completions'
        assert request.headers['Authorization'] == 'Bearer test'
        assert json.loads(request.content)['model'] == 'local'
        return httpx.Response(200, json={'choices': [{'message': {'content': 'ok'}}]})

    monkeypatch.setattr(httpx, 'Client', lambda **kw: factory(transport=httpx.MockTransport(handle), **kw))
    profile = OpenAICompatibleProfileExtractor('local', base_url='http://localhost:9898',
                                               api_mode='auto', api_key='test')
    try:
        assert profile.api_mode == 'chat_completions'
        result = profile.client.chat.completions.create(model='local', messages=[])
        assert result.choices[0].message.content == 'ok'
    finally:
        profile.client.close()
    with pytest.raises(RuntimeError, match=r'kylinmemory\[openai\]'):
        OpenAICompatibleProfileExtractor('model', api_mode='responses')


def test_fallback_transport_retries_explicit_thinking_incompatibility():
    from kylinmemory.llm.adapters import HttpChatClient

    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(400, text='Thinking mode does not support this tool_choice')
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"ok":true}'}}]})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        client = HttpChatClient(base_url='http://localhost/v1', api_key='local', http_client=http)
        assert call_structured_tool(client, model='test', messages=[], tool_name='save',
                                    parameters={}, max_retries=0) == {'ok': True}
        assert len(requests) == 2
        assert requests[-1]['thinking'] == {'type': 'disabled'}
