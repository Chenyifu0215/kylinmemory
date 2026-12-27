"""Scene file naming and index entries."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

_SAFE_FILENAME = re.compile(r"[^\w\-.\u3400-\u9fff]+", re.UNICODE)


def normalize_scene_filename(name: str, existing: Iterable[str] = ()) -> str:
    base = _SAFE_FILENAME.sub("-", str(name or "scene").strip()).strip("-.") or "scene"
    base = re.sub(r"-+", "-", base).lower()
    if not base.endswith(".md"):
        base += ".md"
    used = set(existing)
    if base not in used:
        return base
    stem = base[:-3]
    n = 2
    while f"{stem}-{n}.md" in used:
        n += 1
    return f"{stem}-{n}.md"


@dataclass(slots=True)
class SceneIndexEntry:
    filename: str
    summary: str
    heat: int
    created: str
    updated: str

    def as_dict(self) -> dict[str, Any]:
        return {"filename": self.filename, "summary": self.summary, "heat": self.heat, "created": self.created, "updated": self.updated}
