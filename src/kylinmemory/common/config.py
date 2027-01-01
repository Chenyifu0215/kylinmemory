"""Standalone configuration; runtime contexts never change process environment."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import deepcopy
import logging
import os
import re
from pathlib import Path
import threading

DEFAULT_CONFIG = {
    "model": "",
    "providers": {},
    "fallback_providers": [],
    "memory": {
        "provider": "",
        "atom": {
            "enabled": True,
            "every_n_conversations": 5,
            "enable_warmup": True,
            "l1_idle_timeout_seconds": 600,
            "l1_batch_process": 10,
            "l1_batch_query": 20,
            "max_input_chars": 24000,
            "max_memories_per_job": 20,
            "enable_dedup": True,
            "precheck_enabled": False,
            "max_attempts": 5,
            "empty_result_max_attempts": 2,
            "retry_base_delay_seconds": 30,
            "retrieval": {
                "mode": "hybrid",
                "top_k": 2,
                "candidate_k": 20,
                "max_context_chars": 3500,
                "score_threshold": 0.5
            },
            "scenario": {
                "enabled": True,
                "event_window_days": 7,
                "max_navigation_scenes": 20,
                "l2_delay_after_l1_seconds": 10,
                "l2_min_interval_seconds": 900,
                "l2_max_interval_seconds": 3600,
                "session_active_window_hours": 24,
                "scene_backup_count": 10
            }
        }
    },
    "user_profile": {
        "enabled": True,
        "prompt_max_chars": 4000,
        "min_confidence": 0.5,
        "batch_size": 5,
        "max_pending_turns": 20,
        "max_attempts": 3,
        "retry_base_delay_seconds": 1.0
    },
    "timezone": "",
    "agent": {
        "max_turns": 90,
        "api_max_retries": 3,
        "verbose_logging": False
    },
    "auxiliary": {
        "atom_memory": {
            "provider": "auto",
            "model": "",
            "base_url": "",
            "api_key": "",
            "api_mode": "",
            "timeout": 120,
            "extra_body": {}
        },
        "profile_describer": {
            "provider": "auto",
            "model": "",
            "base_url": "",
            "api_key": "",
            "timeout": 60,
            "extra_body": {}
        }
    },
    "security": {
        "redact_secrets": True
    },
    "sessions": {}
}

_context = ContextVar('kylinmemory_context', default=None)


def get_memory_home() -> Path:
    context = _context.get()
    if context is not None:
        return context[0]
    return Path(os.environ.get('KYLINMEMORY_HOME') or os.environ.get('HERMES_HOME') or Path.home() / '.kylinmemory').expanduser()


get_hermes_home = get_memory_home


def get_config_path() -> Path:
    return get_hermes_home() / 'config.yaml'


def merge_config(base, overrides):
    result = deepcopy(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path: str | Path | None = None) -> dict:
    context = _context.get()
    if path is None and context is not None:
        return deepcopy(context[1])
    config_path = Path(path) if path is not None else get_config_path()
    values = {}
    if config_path.exists():
        import yaml
        try:
            values = yaml.safe_load(config_path.read_text(encoding='utf-8')) or {}
            if not isinstance(values, dict):
                raise ValueError('config.yaml must contain a mapping')
        except Exception as exc:
            logging.getLogger(__name__).warning("Ignoring invalid configuration at %s (%s)",
                                                 config_path, type(exc).__name__)
            values = {}
    return normalize_config(values)


def _expand(value):
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, str):
        return re.sub(r'\$\{([^}]+)\}', lambda m: os.environ.get(m[1], m[0]), value)
    return value


def normalize_config(values, *, base=None):
    values = deepcopy(values or {})
    if 'max_turns' in values:
        agent = values.get('agent') or {}
        if agent.get('max_turns') is None:
            agent['max_turns'] = values['max_turns']
        values['agent'] = agent
        del values['max_turns']
    result = merge_config(DEFAULT_CONFIG if base is None else base, values)
    for key in ('provider', 'base_url', 'context_length'):
        fallback = result.pop(key, None)
        if fallback:
            model = result.get('model')
            if not isinstance(model, dict):
                model = result['model'] = {'default': model} if model else {}
            if not model.get(key):
                model[key] = fallback
    return _expand(result)


def get_env_value(name: str, default: str = '') -> str:
    if value := os.getenv(name):
        return value
    try:
        lines = (get_hermes_home() / '.env').read_text(encoding='utf-8-sig').splitlines()
    except (OSError, UnicodeError):
        return default
    for line in reversed(lines):
        key, sep, raw = line.strip().removeprefix('export ').partition('=')
        if sep and key.strip() == name:
            value = raw.strip()
            if len(value) >= 2 and value[0] in "'\"" and value.endswith(value[0]):
                value = value[1:-1]
            return value or default
    return default


@contextmanager
def runtime_context(root: Path, config: dict):
    token = _context.set((Path(root), config))
    try:
        yield
    finally:
        _context.reset(token)


def context_timer(interval, function, args=None, kwargs=None):
    """Carry per-instance configuration into upstream scheduler callbacks."""
    context = copy_context()
    return threading.Timer(interval, context.run, args=(function, *(args or ())), kwargs=kwargs or {})
