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
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

from kylinmemory import MemorySystem


@dataclass
class Case:
    sessions: list
    question: str
    answer: str
    category: str


def timestamp(date):
    for fmt in ('%Y/%m/%d (%a) %H:%M', '%I:%M %p on %d %B, %Y'):
        try:
            return datetime.strptime(date, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            pass
    parsed = datetime.fromisoformat(date)
    return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)).timestamp()


def load_cases(records, dataset):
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
        elif category == 'knowledge-update':
            category = 'knowledge_update'
        elif category == 'multi-session':
            category = 'multi_hop'
        elif category.startswith('single-session'):
            category = 'single_hop'
        else:
            continue
        yield Case(sessions, row['question'], '' if category == 'abstention' else str(row['answer']), category)


def exact_match(prediction, expected):
    def normalize(value):
        return ' '.join(value.casefold().strip().rstrip('.!?。！？').split())
    return normalize(prediction) == normalize(expected)


def evaluate(cases, backend, *, compare_multi_hop=False):
    def empty_results():
        return {key: [] for key in ('single_hop', 'multi_hop', 'knowledge_update', 'abstention')}

    runs = {False: (empty_results(), [])}
    if compare_multi_hop:
        runs[True] = (empty_results(), [])
    make_memory = getattr(backend, 'make_memory', lambda home, session_id: MemorySystem(home, session_id=session_id))
    judge = getattr(backend, 'is_correct', exact_match)
    for case in cases:
        with TemporaryDirectory(prefix='kylinmemory-eval-', dir=None) as home:
            with make_memory(home, 'session-0') as memory:
                for index, session in enumerate(case.sessions):
                    if index:
                        memory.switch_session(f'session-{index}')
                    memory.ingest(session, backfill=True)
                    outcome = memory.consolidate()
                    if not outcome.get('success'):
                        raise RuntimeError(f'Consolidation failed for session {index}: {outcome.get("reason", "unknown")}')
                memory.commit()
                for multi_hop, (results, tokens) in runs.items():
                    blocks = (memory.context(case.question, multi_hop=True) if multi_hop
                              else memory.context(case.question))
                    context = '\n\n'.join(filter(None, (blocks['system'], blocks['request_context'])))
                    tokens.append(backend.count_tokens(context))
                    prediction = backend.answer(case.question, context)
                    results[case.category].append(bool(judge(prediction, case.answer)))

    def summarize(results, tokens):
        return {**{key: {'accuracy': statistics.mean(values) if values else None, 'count': len(values)}
                   for key, values in results.items()},
                'mean_injected_tokens': statistics.mean(tokens) if tokens else None, 'query_count': len(tokens)}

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
    parser.add_argument('--compare-multi-hop', action='store_true', help='Evaluate graph recall off and on against the same imported history')
    args = parser.parse_args()
    from itertools import islice

    cases = load_cases(json.loads(args.file.read_text(encoding='utf-8')), args.dataset)
    if args.limit is not None:
        cases = islice(cases, args.limit)
    print(json.dumps(evaluate(cases, importlib.import_module(args.backend),
                              compare_multi_hop=args.compare_multi_hop), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
