"""Offline latency probe for multi-hop expansion on a dense synthetic graph."""
from contextlib import closing
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore


def measure():
    with TemporaryDirectory() as home, closing(AtomStore(home)) as db:
        db.upsert_many([
            Atom.from_mapping(dict(
                id=f'id{i}', content=f'marker{i // 5} topic{i} {i * 2654435761:012x}',
                type='episodic', priority=72, entities=[f'group{i // 25}', f'link{i % 25}'],
                teamId='t', agentId='a', userId='u', taskId='', sessionId='s',
            )) for i in range(500)
        ])
        elapsed = []
        for j in range(210):
            db.engine.clear_cache()
            start = perf_counter()
            hits = db.search(f'marker{j % 100}', multi_hop=True, limit=5, team_id='t',
                             agent_id='a', user_id='u', task_id='', session_id=None,
                             exact_scope=True)
            elapsed.append(1000 * (perf_counter() - start))
            assert len(hits) == 5, (j, len(hits))
        samples = elapsed[10:]
        return median(samples), quantiles(samples, n=100, method='inclusive')[94]


if __name__ == '__main__':
    p50, p95 = measure()
    print(f'P50 {p50:.3f} ms, P95 {p95:.3f} ms')
