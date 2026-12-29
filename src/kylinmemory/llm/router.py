"""Per-runtime provider selection, client ownership and bounded failover."""
from __future__ import annotations

from contextvars import ContextVar
import logging
import threading
from urllib.parse import urlsplit, urlunsplit

import httpx

from kylinmemory.common.config import get_env_value, load_config
from .adapters import (AnthropicAuxiliaryClient, CodexAuxiliaryClient, HttpChatClient,
                       _CodexCompletionsAdapter, build_anthropic_kwargs,
                       extract_tool_call_arguments, tool_name)

_ENDPOINTS = {
    'openai': ('https://api.openai.com/v1', 'OPENAI_API_KEY', 'gpt-4o-mini'),
    'openrouter': ('https://openrouter.ai/api/v1', 'OPENROUTER_API_KEY', 'openai/gpt-4o-mini'),
    'deepseek': ('https://api.deepseek.com/v1', 'DEEPSEEK_API_KEY', 'deepseek-chat'),
    'anthropic': ('https://api.anthropic.com', 'ANTHROPIC_API_KEY', 'claude-sonnet-4-20250514'),
    'gemini': ('https://generativelanguage.googleapis.com/v1beta/openai/', 'GEMINI_API_KEY', 'gemini-2.5-flash'),
}


_live = ContextVar('memory_model_override', default=('', ''))


def set_runtime_main(provider, model):
    _live.set(((provider or '').strip().lower(), (model or '').strip()))


def clear_runtime_main():
    _live.set(('', ''))


def _read_main_model():
    cfg = load_config().get('model') or {}
    return _live.get()[1] or (cfg if isinstance(cfg, str) else cfg.get('model') or cfg.get('default', ''))


def _read_main_provider():
    cfg = load_config().get('model') or {}
    return _live.get()[0] or (cfg.get('provider', '') if isinstance(cfg, dict) else '')


def configure_source():
    """Compatibility hook. The standalone router needs no host configuration."""


def _endpoint_speaks_anthropic_messages(url):
    parts = urlsplit(url or '')
    host = parts.hostname or ''
    return (host == 'anthropic.com' or host.endswith('.anthropic.com')
            or parts.path.rstrip('/').endswith(('/anthropic', '/messages')))


def chat_url(url):
    parts = urlsplit(url)
    if parts.hostname and parts.scheme in ('http', 'https') and not parts.path.strip('/'):
        return urlunsplit(parts._replace(path='/v1'))
    return url


def _resolve_task_provider_model(task, provider=None, model=None, base_url=None, api_key=None, api_mode=None):
    task_cfg = {} if provider or base_url or api_key else load_config().get('auxiliary', {}).get(task, {})
    return (provider or task_cfg.get('provider') or 'auto', model or task_cfg.get('model') or None,
            base_url or task_cfg.get('base_url') or None, api_key or task_cfg.get('api_key') or None,
            api_mode or task_cfg.get('api_mode') or None)


def _build_call_kwargs(provider, model, messages, temperature=None, max_tokens=None, tools=None,
                       timeout=30, extra_body=None, base_url=None, tool_choice=None):
    body = dict(model=model, messages=messages)
    name = (model or '').lower().split('/')[-1]
    reasoning = name.startswith(('o1', 'o3', 'o4', 'gpt-5'))
    if temperature is not None and not reasoning:
        body['temperature'] = temperature
    if max_tokens is not None:
        body['max_completion_tokens' if reasoning else 'max_tokens'] = max_tokens
    if timeout is not None:
        body['timeout'] = timeout
    extra = dict(extra_body or {})
    if tools:
        body['tools'] = tools
        if tool_choice is not None:
            body['tool_choice'] = tool_choice
        if tool_name(tool_choice) and 'deepseek' in f'{provider} {model} {base_url}'.lower():
            if any(tag in name for tag in ('v4', 'reasoner', 'r1', 'thinking')) or extra.get('thinking'):
                extra['thinking'] = {'type': 'disabled'}
    if extra:
        body['extra_body'] = extra
    return body


def _adapter(client, mode, model, oauth=False):
    if mode in ('responses', 'codex_responses') and hasattr(client, 'responses'):
        return CodexAuxiliaryClient(client, model)
    if mode == 'anthropic_messages' and hasattr(client, 'messages'):
        return AnthropicAuxiliaryClient(client, model, is_oauth=oauth)
    return client


def _complete(client, body):
    create = client.chat.completions.create
    try:
        return create(**body)
    except Exception as exc:
        error = str(exc).lower()
        if not (tool_name(body.get('tool_choice')) and 'thinking' in error and 'tool_choice' in error):
            raise
        retry = dict(body.get('extra_body', {}), thinking={'type': 'disabled'})
        return create(**{**body, 'extra_body': retry})


class RuntimeRouter:
    logger = logging.getLogger(__name__)
    OpenAI = Anthropic = None
    _resolve_task_provider_model = staticmethod(_resolve_task_provider_model)

    def __init__(self):
        self.module = self  # Preserve the per-instance discovery/transport hooks.
        self._lock = threading.RLock()
        self._clients = {}

    def _get_provider_chain(self):
        return ('openrouter', 'openai', 'deepseek', 'anthropic', 'gemini')

    def _resolve_auto(self, main_runtime=None):
        runtime = main_runtime or {}
        provider = runtime.get('provider')
        if runtime.get('base_url') or provider not in (None, '', 'auto'):
            return self._get_cached_client(provider if provider and provider != 'auto' else 'custom',
                                           runtime.get('model'), main_runtime=runtime)
        for name in self._get_provider_chain():
            client, model = self._get_cached_client(name, runtime.get('model'), main_runtime=runtime)
            if client is not None:
                return client, model
        return None, runtime.get('model')

    def _create(self, url, key, mode, model, headers):
        kwargs = dict(api_key=key, base_url=url)
        if headers:
            kwargs['default_headers'] = headers
        oauth = mode == 'anthropic_messages' and key.startswith('sk-ant-oat')
        if mode == 'anthropic_messages':
            import anthropic
            if oauth:
                kwargs['auth_token'] = kwargs.pop('api_key')
            raw = (self.Anthropic or anthropic.Anthropic)(**kwargs)
        else:
            factory = self.OpenAI
            if factory is None:
                try:
                    from openai import OpenAI as factory
                except ImportError as exc:
                    if mode != 'chat_completions':
                        raise RuntimeError("Responses requires pip install 'kylinmemory[openai]'") from exc
                    factory = HttpChatClient
            raw = factory(**kwargs)
        return _adapter(raw, mode, model, oauth)

    def _get_cached_client(self, provider='auto', model=None, async_mode=False, base_url=None, api_key=None,
                           api_mode=None, main_runtime=None, is_vision=False):
        runtime = main_runtime or {}
        provider = (provider or 'auto').strip().lower()
        same = provider in ('auto', runtime.get('provider'))
        injected = runtime.get('client')
        active_url = str(runtime.get('base_url') or getattr(injected, 'base_url', '')).rstrip('/')
        same = same and (not base_url or base_url.rstrip('/') == active_url)
        if same and injected is not None and (not api_key or api_key == runtime.get('api_key')):
            selected = model or runtime.get('model')
            return _adapter(injected, api_mode or runtime.get('api_mode'), selected), selected
        if provider == 'auto' and not base_url and not api_key:
            if api_mode:
                runtime = dict(runtime, api_mode=api_mode)
            client, default = self._resolve_auto(main_runtime=runtime)
            return client, model or default
        if provider == 'auto':
            provider = 'custom' if base_url else runtime.get('provider') or 'openai'
        cfg = (load_config().get('providers') or {}).get(provider) or {}
        endpoint, env, default = _ENDPOINTS.get(provider, ('', '', None))
        url = base_url or (runtime.get('base_url') if same else None) or cfg.get('base_url') or endpoint
        selected = model or (runtime.get('model') if same else None) or cfg.get('model') or default
        if not url:
            return None, selected
        mode = api_mode or (runtime.get('api_mode') if same else None) or cfg.get('api_mode')
        if not mode:
            mode = ('anthropic_messages' if provider == 'anthropic' or _endpoint_speaks_anthropic_messages(url)
                    else 'chat_completions')
        # Never attach a named provider's credentials to a different pinned endpoint.
        key = api_key or (runtime.get('api_key') if same else None)
        configured_url = cfg.get('base_url') or endpoint
        trusted = url.rstrip('/') == configured_url.rstrip('/')
        if trusted:
            variable = cfg.get('key_env') or cfg.get('api_key_env') or env
            key = key or cfg.get('api_key') or (get_env_value(variable) if variable else '')
        if not key and provider == 'custom' and same and runtime.get('base_url') and selected:
            key = 'not-needed'
        if not key and urlsplit(url).hostname in {'127.0.0.1', 'localhost', '::1', '0.0.0.0'}:
            key = 'local'
        if not key:
            return None, selected
        if mode == 'chat_completions':
            url = chat_url(url)
        headers = dict(cfg.get('default_headers') or {}) if trusted else {}
        if provider == 'openrouter':
            headers.setdefault('HTTP-Referer', 'https://github.com/Chenyifu0215/kylinmemory')
            headers.setdefault('X-Title', 'KylinMemory')
        cache_key = (provider, url, key, mode, selected, tuple(sorted(headers.items())))
        with self._lock:
            if cache_key not in self._clients:
                self._clients[cache_key] = self._create(url, key, mode, selected, headers)
            return self._clients[cache_key], selected

    def _lookup(self, route, runtime):
        provider, model, url, key, mode = route
        client, selected = self._get_cached_client(provider, model, base_url=url, api_key=key,
                                                   api_mode=mode, main_runtime=runtime)
        if client is None and not url and provider in ('custom', 'openrouter'):
            return self._get_cached_client('auto', main_runtime=runtime)
        return client, selected

    def has_atom_provider(self, runtime, auxiliary):
        if runtime.get('client') is not None or callable(runtime.get('call_llm')):
            return True
        route = self._resolve_task_provider_model('atom_memory', **{
            k: auxiliary.get(k) or None for k in ('provider', 'model', 'base_url', 'api_key', 'api_mode')
        })
        return self._lookup(route, runtime)[0] is not None

    def call(self, *, task=None, main_runtime=None, provider=None, model=None, base_url=None,
             api_key=None, api_mode=None, **options):
        primary = self._resolve_task_provider_model(task, provider, model, base_url, api_key, api_mode)
        cfg = load_config()
        task_cfg = (cfg.get('auxiliary') or {}).get(task) or {}
        chain = task_cfg.get('fallback_chain') or cfg.get('fallback_providers') or []
        routes = [primary]
        current = (main_runtime or {}).get('provider') if primary[0] == 'auto' else primary[0]
        for entry in chain:
            spec = {'provider': entry} if isinstance(entry, str) else entry
            if not isinstance(spec, dict) or not spec.get('provider'):
                continue
            if spec['provider'] in (primary[0], current):
                continue
            routes.append(tuple(spec.get(k) for k in ('provider', 'model', 'base_url', 'api_key', 'api_mode')))
        last = None
        for i, route in enumerate(routes):
            if i:
                client, selected = self._get_cached_client(route[0], route[1], base_url=route[2],
                                                           api_key=route[3], api_mode=route[4])
            else:
                client, selected = self._lookup(route, main_runtime)
            if client is None:
                continue
            params = dict(options)
            params['timeout'] = params.get('timeout') or task_cfg.get('timeout') or 30
            if not i and not (provider or base_url or api_key):
                params['extra_body'] = {**task_cfg.get('extra_body', {}), **(params.get('extra_body') or {})}
            body = _build_call_kwargs(route[0], selected, base_url=route[2] or getattr(client, 'base_url', ''),
                                      **params)
            try:
                return _complete(client, body)
            except Exception as exc:
                status = getattr(exc, 'status_code', None) or getattr(getattr(exc, 'response', None), 'status_code', None)
                if status not in (402, 408, 429, 500, 502, 503, 504) and not isinstance(
                        exc, (httpx.TransportError, ConnectionError, TimeoutError)) and type(exc).__name__ not in (
                            'APIConnectionError', 'APITimeoutError'):
                    raise
                last = exc
        if last is not None:
            raise last
        raise RuntimeError('No LLM provider configured for this memory task')

    call_llm = call

    def close(self):
        with self._lock:
            clients, self._clients = self._clients, {}
        for client in clients.values():
            client.close()

    shutdown_cached_clients = close
