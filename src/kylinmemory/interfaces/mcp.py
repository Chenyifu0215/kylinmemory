"""Optional stdio MCP adapter for one standalone memory scope."""
from __future__ import annotations

import json


def require_fastmcp():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError('Install kylinmemory[mcp] to use the MCP server') from exc
    return FastMCP


def create_server(system):
    server = require_fastmcp()('kylinmemory')

    @server.tool()
    def observe(user: str, assistant: str = '') -> dict:
        """Record a conversation turn supplied by the connected client."""
        return system.observe(user, assistant)

    @server.tool()
    def context(query: str) -> dict:
        """Return static context and request-specific informational recall."""
        from kylinmemory.memory.tools import response

        return json.loads(response(**system.context(query)))

    def invoke(name, **arguments):
        return json.loads(system.call_memory_tool(name, arguments))

    @server.tool()
    def memory_search(query: str, types: list[str] | None = None, limit: int = 5,
                      as_of: str | None = None, include_superseded: bool = False,
                      multi_hop: bool = False) -> dict:
        """Search facts and event directory in scope."""
        return invoke('memory_search', query=query, types=types, limit=limit,
                      as_of=as_of, include_superseded=include_superseded, multi_hop=multi_hop)

    @server.tool()
    def memory_read_scene(filename: str, offset: int = 0) -> dict:
        """Read a listed event. Continue with next_offset for long events."""
        return invoke('memory_read_scene', filename=filename, offset=offset)

    @server.tool()
    def memory_trace_evidence(atom_id: str) -> dict:
        """Return the original in-scope user evidence."""
        return invoke('memory_trace_evidence', atom_id=atom_id)

    @server.tool()
    def memory_manage(action: str, atom_id: str, content: str | None = None,
                      reason: str | None = None) -> dict:
        """This standalone transport cannot grant trusted management authorization."""
        return invoke('memory_manage', action=action, atom_id=atom_id, content=content, reason=reason)

    @server.tool()
    def consolidate() -> dict:
        """Run explicit consolidation for the current session."""
        from kylinmemory.memory.tools import response

        return json.loads(response(**system.consolidate()))

    @server.tool()
    def status() -> dict:
        """Inspect the active session and memory counts."""
        return system.status()

    @server.tool()
    def scenes() -> list[dict]:
        """List scenes and their filenames for memory_read_scene."""
        return system.scenes()

    return server


def run(system):
    create_server(system).run(transport='stdio')
