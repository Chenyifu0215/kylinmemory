"""Filter conversation text before extraction and indexing."""
from __future__ import annotations

import re
from typing import Any

_NOISE = re.compile(r"^\s*(?:/\S+|NO_REPLY|bootstrap|session reset|system note)\b", re.I)
_XML = re.compile(r"</?\s*(?:memory|persona|scene|user[-_ ]profile)[^>]*>", re.I)
_SPEAKER = re.compile(r"^(?!\d+[:：]\d)([\w.-]{1,40})[:：]\s*")


def split_speaker(text: str) -> tuple[str, str]:
    """Separate a transcript label without treating a clock time as a name."""
    label = _SPEAKER.match(text)
    return (label[1], text[label.end():]) if label else ('', text)


def sanitize_l0_text(value: Any) -> str:
    if isinstance(value, list):
        value = "\n".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in value)
    text = _XML.sub(" ", str(value or ""))
    text = re.sub(r"\x00|data:image/[^;]+;base64,[^\s]+", " ", text, flags=re.I)
    text = re.sub(r"^\s*\[[^\]]*(?:gateway|telegram|discord|timestamp)[^\]]*\]\s*", "", text, flags=re.I)
    return " ".join(text.split()).strip()


def fts_terms(query: str) -> list[str]:
    terms = re.findall(r"[A-Za-z0-9_./+#-]+|[\u3400-\u9fff]+", sanitize_l0_text(query))
    return [x for x in terms if len(x) >= 2][:12]


def should_extract_l1(content: str) -> bool:
    text = sanitize_l0_text(content)
    if not text or _NOISE.search(text) or text in {"?", "？"}:
        return False
    if len(text) <= 5 and not any(ch.isalnum() for ch in text):
        return False
    return True
