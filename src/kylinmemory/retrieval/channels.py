"""Contracts shared by first-party evidence and extension channels."""
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol

from kylinmemory.atom.models import Atom


class RetrievalChannel(Protocol):
    name: str
    weight: float

    def search(self, query: str, *, limit: int, scope: Mapping[str, Any]) -> list[tuple[Atom, float]]: ...


@dataclass(slots=True, frozen=True)
class L0Hit:
    record_id: str
    message_id: int
    session_id: str
    role: str
    content: str
    timestamp: int
    score: float

    def as_dict(self):
        return asdict(self)
