"""Command-line entry point for local memory, JSON Lines and MCP."""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

from kylinmemory import __version__
from kylinmemory.common.timestamps import normalize_validity_time

from .jsonl import emit, serve


def install_plugin(destination):
    root = Path(destination).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parents[1] / 'plugin_template'
    for name in ('__init__.py', 'plugin.yaml'):
        target = root / name
        data = (source / name).read_bytes()
        if target.exists() and target.read_bytes() != data:
            raise FileExistsError(f'Refusing to overwrite existing plugin file: {target}')
    for name in ('__init__.py', 'plugin.yaml'):
        shutil.copyfile(source / name, root / name)
    return {'installed': str(root)}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='kylinmemory',
        description='Record conversations locally and recall memories across sessions.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  kylinmemory --session demo observe "Please call me Alex."
  kylinmemory --session demo commit
  kylinmemory --session demo recall Alex

If no provider is available, observe and ingest save locally and defer extraction.
Use --no-flush with either command to skip provider discovery.
Queries read existing memories without starting pending extraction jobs.
For module tests in a source checkout, run bash tests/run_tests.sh --help.""")
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--debug', action='store_true', help='show tracebacks for input errors')
    parser.add_argument('--home', type=Path, help='data and configuration directory')
    parser.add_argument('--config', type=Path, help='configuration file override')
    parser.add_argument('--session', default='default', help='session ID (default: %(default)s)')
    parser.add_argument('--user', help='user ID for memory and profile lookup')
    parser.add_argument('--platform', default='cli', help='identity platform (default: %(default)s)')
    parser.add_argument('--team', default='hermes', help='team ID (default: %(default)s)')
    parser.add_argument('--agent', default='default', help='agent ID (default: %(default)s)')
    sub = parser.add_subparsers(dest='command', required=True, metavar='COMMAND', title='commands')
    observe = sub.add_parser(
        'observe', help='record a turn, deferring extraction if no provider is available',
        description='Record a completed turn. If no provider is available, save locally and '
                    'run commit later with the same data directory, identity and session.')
    observe.add_argument('user_text', help='user message')
    observe.add_argument('--assistant', default='', help='assistant reply, if available')
    ingest = sub.add_parser(
        'ingest', help='append messages from a JSON file, deferring extraction if offline',
        description='Append messages locally. If no provider is available, run commit later '
                    'with the same data directory, identity and session.')
    for command in (observe, ingest):
        command.add_argument('--no-flush', action='store_true',
                             help='skip provider discovery and extraction for this invocation')
    ingest.add_argument('file', type=Path, help='JSON message array, or {messages: [...]}')
    ingest.add_argument('--backfill', action='store_true', help='preserve timestamps in a new empty session')
    sub.add_parser('commit', help='process pending turns in this session and update the profile',
                   description='Process pending turns with a configured model. Use the same data '
                               'directory, identity and session as observe or ingest. Run consolidate to build scenes.')
    recall = sub.add_parser('recall', help='search structured memories across sessions')
    recall.add_argument('query')
    recall.add_argument('--limit', type=int, default=5, help='maximum results (default: %(default)s)')
    recall.add_argument('--as-of', type=normalize_validity_time, help='ISO 8601 timestamp with UTC offset')
    recall.add_argument('--explain', action='store_true', help='show retrieval scores and scope')
    recall.add_argument('--multi-hop', action='store_true', help='expand the search along related memories')
    context = sub.add_parser('context', help='build model context for a question')
    context.add_argument('query')
    sub.add_parser('status', help='show session, memory counts and profile status')
    sub.add_parser('consolidate', help='organize extracted memories into scenes')
    sub.add_parser('scenes', help='list event directory entries')
    read_scene = sub.add_parser('read-scene', help='read an event by its listed identifier')
    read_scene.add_argument('filename')
    sleep_parser = sub.add_parser('sleep-consolidate', help='report maintenance candidates without deleting them')
    sleep_parser.add_argument('--retention-days', type=int, default=30, help='retention period (default: %(default)s days)')
    sub.add_parser('serve', help='process JSON Lines requests over stdin/stdout')
    sub.add_parser('mcp', help='serve memory tools over MCP stdio')
    install = sub.add_parser('install-plugin', help='install the host plugin into a directory')
    install.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    try:
        return _run(args, parser)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        if args.debug:
            raise
        detail = ' '.join(str(exc).splitlines())
        parser.exit(2, f'{parser.prog}: error: {detail}\n')


def _run(args, parser):
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    if args.command == 'install-plugin':
        emit(install_plugin(args.directory))
        return
    if args.command == 'mcp':
        from kylinmemory.interfaces.mcp import require_fastmcp
        try:
            require_fastmcp()
        except RuntimeError as exc:
            parser.error(str(exc))
    from kylinmemory.common.config import load_config
    from kylinmemory.runtime import MemorySystem
    config = load_config(args.config) if args.config else None
    capture = args.command in {'observe', 'ingest'}
    agent_context = 'primary'
    if args.command in {'status', 'recall', 'context', 'scenes', 'read-scene', 'sleep-consolidate'}:
        agent_context = 'report_only'
    elif capture and args.no_flush:
        agent_context = 'capture_only'
    system = MemorySystem(args.home, config=config, session_id=args.session, user_id=args.user,
                          platform=args.platform, team_id=args.team, agent_id=args.agent,
                          agent_context=agent_context, defer_if_unconfigured=capture)
    try:
        if args.command == 'mcp':
            from kylinmemory.interfaces.mcp import run
            run(system)
        elif args.command == 'serve':
            serve(system)
        elif capture:
            if args.command == 'observe':
                result = system.observe(args.user_text, args.assistant)
            else:
                payload = json.loads(args.file.read_text(encoding='utf-8'))
                messages = payload.get('messages') if isinstance(payload, dict) else payload
                if not isinstance(messages, list) or not all(isinstance(row, dict) for row in messages):
                    raise ValueError('Expected a JSON array of messages or a messages object')
                result = system.ingest(messages, backfill=args.backfill)
            emit(result)
            if system.extraction_deferred:
                print('No model provider available. Saved locally. Configure a provider and run '
                      'commit for the same session to extract memories.', file=sys.stderr)
        elif args.command in {'recall', 'context'}:
            emit(system.recall(args.query, limit=args.limit, as_of=args.as_of, multi_hop=args.multi_hop, explain=args.explain) if args.command == 'recall' else system.context(args.query))
        elif args.command == 'sleep-consolidate':
            emit(system.sleep_consolidate(retention_days=args.retention_days))
        elif args.command == 'read-scene':
            emit(system.read_scene(args.filename))
        else:
            emit(getattr(system, args.command)())
    finally:
        system.close()
