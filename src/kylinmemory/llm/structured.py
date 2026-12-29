"""Named tool requests shared by synchronous chat clients."""
from __future__ import annotations

import json
import re

from .adapters import extract_tool_call_arguments, field
from .schema import sanitize_tool_schemas


def extract_tool_arguments(response, expected_name=None):
    """Use text JSON only when there was no tool call to disambiguate."""
    choices = field(response, 'choices')
    if choices:
        message = field(choices[0], 'message')
        if field(message, 'tool_calls'):
            return extract_tool_call_arguments(response, expected_name)
        text = field(message, 'content')
    else:
        text = response if isinstance(response, str) else field(response, 'output_text')
        for item in field(response, 'output') or ():
            if field(item, 'type') == 'function_call':
                if expected_name and field(item, 'name') != expected_name:
                    text = None
                    continue
                text = field(item, 'arguments')
                break
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    fenced = re.fullmatch(r'\s*```(?:json)?\s*(.*?)\s*```\s*', text, re.I | re.S)
    try:
        parsed = json.loads(fenced[1] if fenced else text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def call_structured_tool(client, *, model, messages, tool_name, parameters, description='',
                         validator=None, max_retries=1, temperature=0.0, extra_kwargs=None):
    """Retry malformed output only. Transport retry policy belongs to the caller."""
    from .router import _build_call_kwargs, _complete

    function = dict(name=tool_name, parameters=parameters, description=description)
    tools = sanitize_tool_schemas([dict(type='function', function=function)])
    choice = dict(type='function', function={'name': tool_name})
    request = _build_call_kwargs('', model, list(messages), tools=tools, tool_choice=choice,
                                 temperature=temperature, base_url=getattr(client, 'base_url', ''))
    request.update(extra_kwargs or {})
    if max_retries < 0:
        raise ValueError('max_retries must be nonnegative')
    for attempt in range(max_retries + 1):
        response = _complete(client, request)
        try:
            payload = extract_tool_arguments(response, tool_name)
            if payload is None:
                raise ValueError('Missing or malformed tool arguments')
            return validator(payload) if validator else payload
        except (ValueError, TypeError, KeyError):
            if attempt == max_retries:
                raise
