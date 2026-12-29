"""Standalone memory model entry points."""
from __future__ import annotations

from kylinmemory.common.config import load_config, get_env_value
from .adapters import (AnthropicAuxiliaryClient, CodexAuxiliaryClient, _CodexCompletionsAdapter,
                       build_anthropic_kwargs, extract_tool_call_arguments)
from .router import (RuntimeRouter, _build_call_kwargs, _endpoint_speaks_anthropic_messages,
                     _resolve_task_provider_model, chat_url, _read_main_model, _read_main_provider,
                     clear_runtime_main, configure_source, set_runtime_main)

_default_router = None


def resolve_runtime(runtime=None):
    cfg = load_config().get('model') or {}
    if isinstance(cfg, str):
        cfg = {'default': cfg}
    values = {**cfg, **(runtime or {})}
    if runtime and runtime.get('provider') and runtime['provider'] != cfg.get('provider'):
        for key in ('base_url', 'api_key', 'api_key_env', 'api_mode'):
            values[key] = runtime.get(key) or ''
    switched_url = (runtime and runtime.get('base_url') and cfg.get('base_url')
                    and chat_url(str(cfg['base_url'])).rstrip('/') != chat_url(str(runtime['base_url'])).rstrip('/'))
    if switched_url:
        for key in ('api_key', 'api_key_env'):
            values[key] = runtime.get(key) or ''
    values['model'] = values.get('model') or values.get('default') or get_env_value('KYLINMEMORY_MODEL')
    # A URL without a named provider selects the custom chat adapter.
    if not values.get('provider') or values['provider'] == 'auto':
        if values.get('base_url'):
            values['provider'] = 'custom'
    if values.get('api_key_env'):
        values['api_key'] = values.get('api_key') or get_env_value(values['api_key_env'])
    if not switched_url and values.get('base_url') and values.get('provider') == 'custom':
        values['api_key'] = values.get('api_key') or get_env_value('OPENAI_API_KEY')
    base_url = str(values.get('base_url') or '').strip()
    mode = values.get('api_mode') or ''
    chat_mode = mode == 'chat_completions' or (
        not mode and values.get('provider') == 'custom'
        and not _endpoint_speaks_anthropic_messages(base_url)
    )
    if base_url and chat_mode and values.get('client') is None:
        values['base_url'] = chat_url(base_url)
    return values


def _router(runtime):
    global _default_router
    if runtime.get('_router') is not None:
        return runtime['_router']
    if _default_router is None:
        _default_router = RuntimeRouter()
    return _default_router


def _get_cached_client(provider='auto', model=None, *, base_url=None, api_key=None, api_mode=None, main_runtime=None):
    runtime = resolve_runtime(main_runtime)
    return _router(runtime).module._get_cached_client(provider, model, base_url=base_url,
        api_key=api_key, api_mode=api_mode, main_runtime=runtime)


def call_llm(task=None, *, provider=None, model=None, base_url=None, api_key=None,
             api_mode=None, main_runtime=None, messages, temperature=None,
             max_tokens=None, tools=None, tool_choice=None, timeout=None, extra_body=None):
    runtime = resolve_runtime(main_runtime)
    callback = runtime.pop('call_llm', None)
    kwargs = dict(task=task, provider=provider, model=model, base_url=base_url, api_key=api_key,
        api_mode=api_mode, main_runtime=runtime, messages=messages, temperature=temperature,
        max_tokens=max_tokens, tools=tools, tool_choice=tool_choice, timeout=timeout, extra_body=extra_body)
    if callable(callback):
        return callback(**kwargs)
    return _router(runtime).call(**kwargs)


def shutdown_cached_clients():
    if _default_router is not None:
        _default_router.close()
