"""Bounded, redacted responses for the active memory tools."""
from __future__ import annotations

import json

from kylinmemory.security.redact import redact_sensitive_text
from kylinmemory.llm.schema import sanitize_tool_schemas


def schemas():
    string = {"type": "string"}
    definitions = [
        ("memory_search", "Search facts and event directory in scope.", {
            "query": string, "types": {"type": "array", "items": string},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            "include_superseded": {"type": "boolean"}, "as_of": string,
            "multi_hop": {"type": "boolean"},
        }, ["query"]),
        ("memory_read_scene", "Read an event by filename (E12). Continue with next_offset.", {
            "filename": string, "offset": {"type": "integer", "minimum": 0},
        }, ["filename"]),
        ("memory_trace_evidence", "Read user evidence for a scoped memory.", {"atom_id": string}, ["atom_id"]),
        ("memory_manage", "Forget or correct a memory only with explicit user authorization.", {
            "action": {"type": "string", "enum": ["forget", "correct"]},
            "atom_id": string, "content": string, "reason": string,
        }, ["action", "atom_id"]),
    ]
    wrapped = [{"type": "function", "function": {
        "name": name, "description": desc, "parameters": {
            "type": "object", "properties": properties, "required": required,
            "additionalProperties": False,
        },
    }} for name, desc, properties, required in definitions]
    return [entry["function"] for entry in sanitize_tool_schemas(wrapped)]


def safe_text(value: str, limit: int = 2000) -> str:
    return redact_sensitive_text(value, force=True)[:limit]


def response(**values) -> str:
    def redact(value):
        if isinstance(value, str):
            return safe_text(value, 6000)
        if isinstance(value, list):
            return [redact(item) for item in value[:50]]
        if isinstance(value, dict):
            return {key: redact(item) for key, item in value.items()}
        return value

    values = redact(values)
    result = json.dumps(values, ensure_ascii=False)
    while len(result) > 8000:
        values["truncated"] = True
        key = max(values, key=lambda field: len(str(values[field])))
        value = values[key]
        if isinstance(value, str):
            values[key] = value[:len(value) // 2]
        elif isinstance(value, list):
            values[key] = value[:-1]
        else:
            return '{"error":"response_too_large"}'
        result = json.dumps(values, ensure_ascii=False)
    return result


def scene_page(filename, content, offset=0):
    """Redact before slicing so a credential cannot span two unredacted pages."""
    if type(offset) is not int or offset < 0:
        raise ValueError("invalid scene offset")
    text = redact_sensitive_text(content, force=True)
    page = text[offset:offset+6000]
    while len(json.dumps(page, ensure_ascii=False)) > 7400:
        page = page[:len(page)//2]
    result = dict(filename=filename, content=page)
    if offset + len(page) < len(text):
        result['next_offset'] = offset + len(page)
    return response(**result)
