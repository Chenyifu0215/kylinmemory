"""Isolated SQLite probes. Use the same script with either revision on PYTHONPATH."""
from contextlib import closing
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.scene.storage import ScenarioStore


def measure(call, repeats=7):
    call()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        samples.append(1000 * (perf_counter() - start))
    return round(median(samples), 4)


def scenes():
    with TemporaryDirectory() as root, closing(ScenarioStore(root)) as store:
        store.archive_dir.mkdir()
        store.rebuild_index()
        for i in range(120):
            (store.archive_dir / f'{i}.md').write_text(
                '-----META-START-----\ncreated: 1\nupdated: 2\nsummary: roadmap\nheat: 2\n-----META-END-----',
                encoding='utf-8')

        def lookup():
            rows = store.search_summaries('roadmap', limit=2, allowed=lambda e: bool(store.read_listed(e.filename)))
            assert len(rows) == 2
        return measure(lookup)


def validity():
    with TemporaryDirectory() as root, closing(AtomStore(root)) as store:
        db = store._conn
        with db:
            db.execute("INSERT INTO l1_scopes VALUES (1,'t','u','a','')")
            db.executemany("""INSERT INTO l1_records
                (id,content,type,priority,scope_id,created_time,updated_time)
                VALUES (?,'content','fact',75,1,'2025-01-01','2025-01-01')""",
                           ((str(i),) for i in range(50000)))
        sql = """SELECT min(bound) FROM (
            SELECT min(coalesce(valid_from,created_time)) bound FROM l1_records WHERE coalesce(valid_from,created_time)>?
            UNION ALL SELECT min(valid_until) FROM l1_records WHERE valid_until>?)"""
        return measure(lambda: db.execute(sql, ('2026-01-01',) * 2).fetchone(), 31)


def graph():
    with TemporaryDirectory() as root, closing(AtomStore(root)) as store:
        elapsed = []
        for batch in range(4):
            atoms = [Atom.from_mapping(dict(content=f'item {batch} {i}', type='fact',
                                            entities=['shared'], priority=75)) for i in range(500)]
            start = perf_counter()
            store.upsert_many(atoms)
            elapsed.append(round(1000 * (perf_counter() - start), 2))
        return elapsed


if __name__ == '__main__':
    print('archive_ms', scenes(), 'boundary_ms', validity(), 'batches_ms', graph())
