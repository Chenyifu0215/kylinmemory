"""JSON errors returned to tool callers."""
import json


def tool_error(message, **extra) -> str:
    return json.dumps({"error": str(message), **extra}, ensure_ascii=False)
