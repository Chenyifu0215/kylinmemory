"""Persistent JSON Lines request handling."""
import json
import sys


def emit(value):
    print(json.dumps(value, ensure_ascii=False, default=str), flush=True)


def dispatch(system, request):
    method = request.get('method')
    params = request.get('params') or {}
    methods = {'observe', 'ingest', 'context', 'recall', 'scenes', 'read_scene', 'commit',
               'consolidate', 'sleep_consolidate', 'status', 'switch_session', 'skill_candidate', 'export_skill'}
    if method not in methods:
        raise ValueError(f'Unknown method: {method}')
    return getattr(system, method)(**params)


def serve(system):
    for line in sys.stdin:
        if not line.strip():
            continue
        request = None
        try:
            request = json.loads(line)
            result = dispatch(system, request)
            emit({'id': request.get('id'), 'result': result})
        except Exception as exc:
            from kylinmemory.security.redact import redact_sensitive_text
            emit({'id': request.get('id') if isinstance(request, dict) else None,
                  'error': {'type': type(exc).__name__, 'message': redact_sensitive_text(str(exc), force=True)}})
