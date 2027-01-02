"""Replay LoCoMo and LongMemEval through isolated local memory instances.

The supplied backend module provides answer(question, context) and
count_tokens(text). It can also supply is_correct(prediction, expected),
make_memory(home, session_id), and configure its own model clients. Running
this script may send dataset conversations to the configured model backend.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import json
from itertools import groupby, islice
from pathlib import Path
import statistics
from time import perf_counter
from tempfile import TemporaryDirectory

from kylinmemory import MemorySystem
from kylinmemory.llm.client import resolve_runtime
from kylinmemory.retrieval.packer import pack_context
from kylinmemory.retrieval.qa_evidence import time_question
from kylinmemory.security.context_fence import build_memory_context_block


def answer_context(query, recall):
    """Put evaluation-only answer instructions outside the untrusted memory block."""
    block = build_memory_context_block(recall, authority='informational')
    if not block or not time_question(query):
        return block
    # Keep the fixed answer format outside the untrusted evidence. Never
    # interpolate text from the question, archive or provider here.
    return block + (
        "\n\nAnswer with an explicit calendar date or range. Match the requested person, event "
        "and period. Use the L1 event date or resolve relative wording using the same quote's "
        "[sent] date. Preserve year, month or week precision. If unclear, say so.")


@dataclass
class Case:
    sessions: list
    question: str
    answer: str
    category: str
    as_of: str | None = None


def timestamp(date):
    for fmt in ('%Y/%m/%d (%a) %H:%M', '%I:%M %p on %d %B, %Y'):
        try:
            return datetime.strptime(date, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            pass
    parsed = datetime.fromisoformat(date)
    return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)).timestamp()


def load_cases(records, dataset, *, detailed=False):
    if dataset == 'locomo':
        for sample in records:
            conversation = sample['conversation']
            keys = sorted((k for k, v in conversation.items() if k.startswith('session_') and isinstance(v, list)),
                          key=lambda k: int(k.split('_')[1]))
            sessions = []
            for key in keys:
                start = timestamp(conversation[key + '_date_time'])
                # LoCoMo conversation turns have speaker labels, not assistant authority.
                sessions.append([{'role': 'user', 'content': f"{turn['speaker']}: {turn['text']}",
                                  'timestamp': start + i / 10}
                                 for i, turn in enumerate(conversation[key])])
            for qa in sample['qa']:
                category = {1: 'single_hop', 2: 'multi_hop', 5: 'abstention'}.get(int(qa['category']))
                if detailed and int(qa['category']) in (1, 2, 3, 4):
                    category = f"locomo_c{qa['category']}"
                if category:
                    yield Case(sessions, qa['question'], str(qa.get('answer', '')) if category != 'abstention' else '', category)
        return
    for row in records:
        sessions = []
        for date, session in zip(row['haystack_dates'], row['haystack_sessions'], strict=True):
            start = timestamp(date)
            sessions.append([{'role': turn['role'], 'content': turn['content'], 'timestamp': start + i / 10}
                             for i, turn in enumerate(session)])
        category = row['question_type']
        if row['question_id'].endswith('_abs'):
            category = 'abstention'
        elif detailed:
            category = row['question_type']
        elif category == 'knowledge-update':
            category = 'knowledge_update'
        elif category == 'multi-session':
            category = 'multi_hop'
        elif category.startswith('single-session'):
            category = 'single_hop'
        else:
            continue
        asked = timestamp(row['question_date']) if row.get('question_date') else None
        if asked is not None:
            # Do not let a later statement influence an earlier profile or correction.
            sessions = [[m for m in session if m['timestamp'] <= asked] for session in sessions]
            sessions = [session for session in sessions if session]
        as_of = datetime.fromtimestamp(asked, timezone.utc).isoformat() if asked is not None else None
        yield Case(sessions, row['question'], '' if category == 'abstention' else str(row['answer']),
                   category, as_of)


def exact_match(prediction, expected):
    def normalize(value):
        return ' '.join(value.casefold().strip().rstrip('.!?。！？').split())
    return normalize(prediction) == normalize(expected)


def _align_replay_clock(memory, home):
    """Use source time instead of today's import time in the isolated benchmark DB."""
    store = memory.provider._pipeline.atoms
    if store.db_path.resolve() != (Path(home) / 'memory.db').resolve():
        raise ValueError("Historical replay requires an isolated benchmark database")
    with store._lock, store._conn:
        # Preserve explicit effective dates. Superseded records must also stop
        # being current at the replayed correction, not at wall-clock import.
        store._conn.execute("BEGIN IMMEDIATE")
        store._conn.execute("""
            WITH observed AS (
                SELECT s.atom_id,
                       strftime('%Y-%m-%dT%H:%M:%fZ',
                                coalesce(max(l.timestamp) FILTER (WHERE s.link_kind IS NULL),
                                         max(l.timestamp))/1000.0, 'unixepoch') AS stamp,
                       strftime('%Y-%m-%dT%H:%M:%fZ', max(l.timestamp)/1000.0, 'unixepoch') AS latest
                FROM l1_sources s JOIN l0_conversations l ON l.message_id=s.message_id
                GROUP BY s.atom_id
            )
            UPDATE l1_records AS r SET created_time=o.stamp, updated_time=o.latest
            FROM observed o WHERE r.id=o.atom_id AND o.stamp IS NOT NULL
        """)
        store._conn.execute("""
            UPDATE l1_records AS old SET valid_until=new.created_time
            FROM l1_records new WHERE new.id=old.superseded_by
        """)
    store.engine.clear_cache()


def qa_context(memory, query, count_tokens, *, multi_hop=False, top_k=10,
               budget=4000, live=None, as_of=None):
    """Use a synchronous retrieval pass so the interactive prefetch timeout cannot mask a rewrite."""
    static = memory.context('')['system']
    store = memory.provider._pipeline.atoms
    original = store.retrieval, store.engine.assist_fn
    try:
        if live:
            store.retrieval = dict(store.retrieval, llm_assist=live.config)
            store.engine.assist_fn = live
        hits, evidence = store.engine.qa_bundle(
            query, team_id=memory.team_id, user_id=memory.provider.user_key,
            agent_id=memory.agent_id, task_id=memory.task_id, multi_hop=multi_hop,
            limit=top_k, allow_assist=bool(live), as_of=as_of)
    finally:
        store.retrieval, store.engine.assist_fn = original

    # Keep the informational fence intact and shrink the evidence and facts
    # together using the answer backend's tokenizer, including static content.
    def render(chars):
        packed = pack_context(hits, l0_hits=evidence, max_context_chars=chars, query=query,
                              calendar_zone=store.calendar_zone)
        block = answer_context(query, packed)
        return '\n\n'.join(filter(None, (static, block)))

    if count_tokens(static) > budget:
        raise ValueError("Static context exceeds the QA token budget")
    low, high = 0, budget * 8
    context = render(high)
    if count_tokens(context) <= budget:
        return context
    while low < high:
        mid = (low + high + 1) // 2
        if count_tokens(render(mid)) <= budget:
            low = mid
        else:
            high = mid - 1
    return render(low)


def evaluate(cases, backend, *, compare_multi_hop=False, qa=False, top_k=10,
             budget=4000, live=None):
    def empty_results():
        return {} if qa else {key: [] for key in ('single_hop', 'multi_hop', 'knowledge_update', 'abstention')}

    runs = {False: (empty_results(), [])}
    if compare_multi_hop:
        runs[True] = (empty_results(), [])

    def default_memory(home, session_id):
        return MemorySystem(home, session_id=session_id, main_runtime=resolve_runtime() if qa else None)

    make_memory = getattr(backend, 'make_memory', default_memory)
    elapsed = {key: 0. for key in runs}
    judge = getattr(backend, 'is_correct', exact_match)
    # LoCoMo questions share one history object. In QA mode reads do not
    # learn keywords, so ingest it once and never store the answers.
    groups = groupby(cases, key=lambda case: id(case.sessions) if qa else object())
    for _, group in groups:
        batch = list(group)
        with TemporaryDirectory(prefix='kylinmemory-eval-', dir=None) as home:
            with make_memory(home, 'session-0') as memory:
                for index, session in enumerate(batch[0].sessions):
                    if index:
                        memory.switch_session(f'session-{index}')
                    memory.ingest(session, backfill=True)
                    outcome = memory.consolidate()
                    if not outcome.get('success'):
                        raise RuntimeError(f'Consolidation failed for session {index}: {outcome.get("reason", "unknown")}')
                memory.commit()
                if qa and batch[0].as_of:
                    _align_replay_clock(memory, home)
                for case in batch:
                    for multi_hop, (results, tokens) in runs.items():
                        start = perf_counter()
                        if qa:
                            context = qa_context(memory, case.question, backend.count_tokens, multi_hop=multi_hop,
                                                 top_k=top_k, budget=budget, live=live,
                                                 as_of=case.as_of)
                        else:
                            blocks = (memory.context(case.question, multi_hop=True) if multi_hop
                                      else memory.context(case.question))
                            context = '\n\n'.join(filter(None, (blocks['system'], blocks['request_context'])))
                        elapsed[multi_hop] += perf_counter() - start
                        tokens.append(backend.count_tokens(context))
                        prediction = backend.answer(case.question, context)
                        results.setdefault(case.category, []).append(bool(judge(prediction, case.answer)))

    def summarize(results, tokens):
        return {**{key: {'accuracy': statistics.mean(values) if values else None, 'count': len(values)}
                   for key, values in results.items()},
                'mean_injected_tokens': statistics.mean(tokens) if tokens else None, 'query_count': len(tokens)}

    if qa:
        metrics = {}
        for graph, (results, tokens) in runs.items():
            values = [v for group in results.values() for v in group]
            metrics['multi_hop_on' if graph else 'multi_hop_off'] = dict(
                summarize(results, tokens), accuracy=statistics.mean(values) if values else None,
                mean_context_ms=elapsed[graph]*1000/len(tokens) if tokens else None)
        return dict(top_k=top_k, budget=budget, runs=metrics,
                    assist=live.report(sum(len(t) for _, t in runs.values())) if live else None)
    baseline = summarize(*runs[False])
    if compare_multi_hop:
        return {'multi_hop_off': baseline, 'multi_hop_on': summarize(*runs[True])}
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('locomo', 'longmemeval'))
    parser.add_argument('file', type=Path)
    parser.add_argument('--backend', required=True, help='Importable module with answer() and count_tokens()')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--qa', action='store_true', help='Evaluate synchronous Top-K with targeted L0 sources')
    parser.add_argument('--top-k', type=int, choices=(5, 10), default=10)
    parser.add_argument('--budget', type=int, default=4000)
    parser.add_argument('--live-assist', action='store_true')
    parser.add_argument('--threshold', type=float, default=.0175)
    parser.add_argument('--compare-multi-hop', action='store_true', help='Compare single-hop and multi-hop retrieval against the same imported history')
    args = parser.parse_args()

    live = None
    if args.live_assist:
        if __package__:
            from .live_assist import LiveAssist
        else:
            from live_assist import LiveAssist
        live = LiveAssist(args.threshold)
    qa = args.qa or args.live_assist
    if not qa and (args.top_k != 10 or args.budget != 4000):
        parser.error('Use --qa for QA retrieval options')
    cases = load_cases(json.loads(args.file.read_text(encoding='utf-8')), args.dataset, detailed=qa)
    if args.limit is not None:
        cases = islice(cases, args.limit)
    print(json.dumps(evaluate(cases, importlib.import_module(args.backend),
                              compare_multi_hop=args.compare_multi_hop, qa=qa, top_k=args.top_k,
                              budget=args.budget, live=live),
                     ensure_ascii=False, indent=2))
    if live and live.errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
