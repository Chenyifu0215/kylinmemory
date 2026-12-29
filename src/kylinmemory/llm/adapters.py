"""Translate the memory pipeline's chat and function calls at the protocol boundary."""
from __future__ import annotations

import json
from types import SimpleNamespace


def field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def raw_tool_arguments(response, expected_name=None):
    choices = field(response, 'choices')
    if not choices or not isinstance(choices, (list, tuple)):
        return None
    calls = field(field(choices[0], 'message'), 'tool_calls')
    if isinstance(calls, (list, tuple)):
        for call in calls:
            function = field(call, 'function', call)
            if not expected_name or field(function, 'name') == expected_name:
                return field(function, 'arguments')
    return None


def extract_tool_call_arguments(response, expected_name=None):
    value = raw_tool_arguments(response, expected_name)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def tool_name(choice):
    if isinstance(choice, str):
        return None if choice in ('auto', 'required', 'none', 'any') else choice
    return field(field(choice, 'function') or choice, 'name')


def _result(response, blocks, prefix=''):
    calls, text = [], []
    for block in blocks:
        kind = field(block, 'type')
        if kind in ('function_call', 'tool_use'):
            arguments = field(block, 'arguments', field(block, 'input', {}))
            function = SimpleNamespace(name=field(block, 'name').removeprefix(prefix),
                                       arguments=arguments if isinstance(arguments, str) else json.dumps(arguments))
            calls.append(SimpleNamespace(type='function', id=field(block, 'call_id') or field(block, 'id'),
                                         function=function))
        elif kind == 'message':
            text.extend(field(c, 'text', '') for c in field(block, 'content', []))
        elif kind in ('text', 'output_text'):
            text.append(field(block, 'text', ''))
    message = SimpleNamespace(content=''.join(text) or field(response, 'output_text'), tool_calls=calls)
    choice = SimpleNamespace(message=message, finish_reason='tool_calls' if calls else 'stop')
    return SimpleNamespace(choices=[choice], usage=field(response, 'usage'), model=field(response, 'model'))


def _split_messages(messages):
    system, turns = [], []
    for message in messages:
        if message['role'] in ('system', 'developer'):
            system.append(message['content'])
        else:
            turns.append(message)
    return '\n'.join(system), turns


def build_anthropic_kwargs(*, model, messages, tools=None, max_tokens=None, tool_choice=None,
                           is_oauth=False, temperature=None, reasoning_config=None, **options):
    system, turns = _split_messages(messages)
    body = dict(model=model, messages=turns, max_tokens=max_tokens or 4096)
    if system:
        body['system'] = system
    if temperature is not None:
        body['temperature'] = temperature
    if tools:
        prefix = 'mcp_' if is_oauth else ''
        body['tools'] = [dict(name=prefix + fn['name'], description=fn.get('description', ''),
                              input_schema=fn.get('parameters', {'type': 'object'}))
                         for fn in (t.get('function', t) for t in tools)]
        if name := tool_name(tool_choice):
            body['tool_choice'] = dict(type='tool', name=prefix + name)
        elif tool_choice:
            body['tool_choice'] = dict(type='any' if tool_choice == 'required' else tool_choice)
    for key in ('timeout', 'extra_body'):
        if key in options:
            body[key] = options[key]
    return body


class AnthropicAuxiliaryClient:
    def __init__(self, client, model=None, *, is_oauth=False):
        self.client, self.model, self.oauth = client, model, is_oauth
        self.chat = SimpleNamespace(completions=self)

    def create(self, *, model=None, **kwargs):
        body = build_anthropic_kwargs(model=model or self.model, is_oauth=self.oauth, **kwargs)
        reply = self.client.messages.create(**body)
        return _result(reply, reply.content, 'mcp_' if self.oauth else '')

    def close(self):
        self.client.close()


class _CodexCompletionsAdapter:
    def __init__(self, client, model=None):
        self.client, self.model = client, model

    def create(self, *, messages, model=None, tools=None, tool_choice=None, **options):
        system, turns = _split_messages(messages)
        body = dict(model=model or self.model, input=turns, instructions=system, store=False)
        if tools:
            body['tools'] = [dict(t.get('function', t), type='function') for t in tools]
            if name := tool_name(tool_choice):
                body['tool_choice'] = dict(type='function', name=name)
            elif tool_choice:
                body['tool_choice'] = tool_choice
        for key in ('timeout', 'extra_body'):
            if key in options:
                body[key] = options[key]
        with self.client.responses.stream(**body) as stream:
            for _ in stream:
                pass
            reply = stream.get_final_response()
        return _result(reply, reply.output)


class CodexAuxiliaryClient:
    def __init__(self, client, model=None):
        self.client = client
        self.chat = SimpleNamespace(completions=_CodexCompletionsAdapter(client, model))

    def close(self):
        self.client.close()


class HttpChatClient:
    """Minimal synchronous chat transport for environments without the OpenAI SDK."""
    def __init__(self, *, base_url, api_key, default_headers=None, http_client=None):
        import httpx
        self.http = http_client if http_client is not None else httpx.Client()
        self.base_url = base_url
        self.headers = {'Authorization': f'Bearer {api_key}', **(default_headers or {})}
        url = httpx.URL(base_url)
        self.endpoint = url.copy_with(path=url.path.rstrip('/') + '/chat/completions')
        self.chat = SimpleNamespace(completions=self)

    def create(self, *, timeout=30, extra_body=None, **body):
        response = self.http.post(self.endpoint, headers=self.headers, json={**body, **(extra_body or {})}, timeout=timeout)
        # httpx exceptions omit the response body. Preserve the one capability
        # signal needed by both tool retry paths without logging arbitrary text.
        if response.status_code in (400, 422):
            detail = response.text.casefold()
            if 'thinking' in detail and 'tool_choice' in detail:
                import httpx
                raise httpx.HTTPStatusError('thinking mode does not support this tool_choice',
                                            request=response.request, response=response)
        response.raise_for_status()
        data = response.json()
        for choice in data['choices']:
            message = choice['message']
            message.setdefault('tool_calls', [])
            message.setdefault('content', None)
            for call in message['tool_calls'] or []:
                function = call.get('function') or {}
                if isinstance(function.get('arguments'), dict):
                    function['arguments'] = json.dumps(function['arguments'])
        return json.loads(json.dumps(data), object_hook=lambda d: SimpleNamespace(**d))

    def close(self):
        self.http.close()
