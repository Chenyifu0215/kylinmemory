"""Plugin templates installed before the move to interfaces import this path."""
from kylinmemory.interfaces.plugin import LayeredMemoryProvider, attach

__all__ = ["LayeredMemoryProvider", "attach"]
