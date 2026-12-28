"""Offline replay of the supplied 60 synthetic queries and a separate scale workload."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.conversation.recorder import L0Recorder

TENANT = dict(team_id='t1', agent_id='a1', user_id='u1', task_id='')
SCOPE = dict(TENANT, exact_scope=True, session_id=None, limit=5)


def open_db(stack, **options):
    root = Path(stack.enter_context(TemporaryDirectory()))
    db = MemoryDB(root / 'l0_memory.db')
    stack.callback(db.close)
    store = AtomStore(root, l0_db=db, **options)
    stack.callback(store.close)
    return store, L0Recorder(root, plugin_start_ms=0, database=db)


def parse(item):
    atom = Atom.from_mapping(item, new_id=False)
    atom.updatedAt = item.get('updatedAt', atom.updatedAt)
    return atom


def quality(enabled, learn=False):
    dataset = json.loads(Path(__file__).with_name('retrieval_cases.json').read_text(encoding='utf8'))
    calls = []

    def rewrite(query, **hints):
        calls.append(query)
        return dataset['rewrites'].get(query, [])

    with ExitStack() as stack:
        store, recorder = open_db(stack, assist_fn=rewrite, retrieval={
            'llm_assist': {'enabled': enabled, 'learn_keywords': learn},
        })
        for user in ('u1', 'u2'):
            messages = [m for m in dataset['messages'] if m['user_id'] == user]
            recorder.capture(f't1|a1|{user}|s1', messages, session_id='s1', **dict(TENANT, user_id=user))
        store.upsert_many([parse(a) for a in dataset['atoms']])
        for change, previous in dataset['updates']:
            store.upsert(parse(change), replace_ids=previous)
        if learn:
            first = _replay(store, dataset, calls)
            store.engine.clear_cache()
            calls.clear()
            return dict(first=first, repeat=_replay(store, dataset, calls))
        return _replay(store, dataset, calls)


def _replay(store, dataset, calls):
    ranks = []
    misses = defaultdict(list)
    leaks = expired = 0
    for q in dataset['questions']:
        atoms, evidence = store.search_bundle(q['q'], **SCOPE, as_of=q.get('as_of'),
                                              multi_hop=q.get('multi_hop', False))
        leaks += sum(a.userId != 'u1' for a, _ in atoms)
        leaks += sum('SECRET' in h.content for h in evidence)
        if 'expected_l0' in q:
            ids, expected = [h.message_id for h in evidence], q['expected_l0']
        else:
            ids, expected = [a.id for a, _ in atoms], q['expected']
        if expected is None:
            expired += bool(ids)
            ranks.append(int(not ids))
        elif expected in ids:
            ranks.append(ids.index(expected)+1)
        else:
            ranks.append(0)
            misses[q['cat']].append(q['q'])
    n = len(ranks)
    return dict(n=n, recall1=ranks.count(1)/n, recall5=sum(bool(r) for r in ranks)/n,
                mrr=sum(1/r for r in ranks if r)/n, leaks=leaks, expired=expired,
                simulated_calls=len(calls), misses=misses)


def scale():
    topics = '火锅 地铁 咖啡 摄影 量化 部署 报销 架构 旅行 健身'.split()
    tools = 'SQLite RetrievalEngine Redis Docker Pytest CMake Opus gRPC Nginx AWQ'.split()
    with ExitStack() as stack:
        store, recorder = open_db(stack)
        start = perf_counter()
        for batch in range(20):
            messages = []
            for pos in range(500):
                n = batch*500 + pos
                body = f'第{n}条历史消息：讨论 {topics[n%10]} 与 {tools[n%10]} 配置项 ERR_CODE_{batch}_{pos}'
                messages.append(dict(id=n+1, content=body, timestamp=1766000000+n,
                                     role='assistant' if n%2 else 'user'))
            recorder.capture('t1|a1|u1|s_scale', messages, session_id='s_scale', **TENANT)
        raw_seconds = perf_counter()-start
        fact_seconds = 0
        for batch in range(6):
            facts = []
            for pos in range(500):
                topic, tool = topics[pos%10], tools[(pos+batch)%10]
                body = f'记忆片段 {batch*500+pos}：用户在{topic}场景下使用 {tool} 工具完成任务_{batch}_{pos}'
                facts.append(parse(dict(id=f'scale_{batch}_{pos}', content=body, type='episodic',
                                        scene_name='场景_'+topic, priority=60+pos%40, entities=[topic, tool],
                                        keywords=[f'tag_{pos%20}', topics[(pos+3)%10]],
                                        teamId='t1', userId='u1', agentId='a1', sessionId='s1',
                                        timestamps=['2026-12-20T10:00:00Z'])))
            start = perf_counter()
            store.upsert_many(facts)
            fact_seconds += perf_counter()-start
        queries = topics + ['请问我平时关于火锅的记录', '我的摄影器材配置是什么', 'SQLite RetrievalEngine',
                            'Docker Pytest', 'ERR_CODE_10_42', '上周架构讨论', '2026年12月旅行',
                            'Redis gRPC', 'CMake Opus', 'Nginx AWQ']

        def measure(cold):
            elapsed = []
            for q in queries * (2 if cold else 5):
                if cold:
                    store.engine.clear_cache()
                start = perf_counter()
                store.search_bundle(q, **SCOPE)
                elapsed.append((perf_counter()-start)*1000)
            return round(sorted(elapsed)[round(.95*(len(elapsed)-1))], 4)

        cold = measure(True)
        for q in queries:
            store.search_bundle(q, **SCOPE)
        hot = measure(False)
        # Count committed pages, including those not yet checkpointed out of the WAL.
        sizes = {}
        for db in (store, store.l0_db):
            pages = db._conn.execute('PRAGMA page_count').fetchone()[0]
            size = db._conn.execute('PRAGMA page_size').fetchone()[0]
            sizes[db.db_path.name] = pages*size//1024
        return dict(cold_p95_ms=cold, hot_p95_ms=hot, files_KiB=sizes,
                    l0_seconds=raw_seconds, l1_seconds=fact_seconds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-p2', action='store_true', help='use deterministic fixture rewrites')
    parser.add_argument('--learn-keywords', action='store_true', help='enable P2 and replay twice on one temporary database')
    parser.add_argument('--skip-scale', action='store_true')
    parser.add_argument('--label', default='local')
    args = parser.parse_args()
    report = dict(label=args.label, quality=quality(args.enable_p2 or args.learn_keywords, args.learn_keywords))
    if not args.skip_scale:
        report['scale'] = scale()
    print(json.dumps(report, ensure_ascii=False, indent=2))
