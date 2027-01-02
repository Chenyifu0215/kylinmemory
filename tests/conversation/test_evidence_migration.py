from contextlib import closing
from pathlib import Path

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore


def test_new_records_do_not_scan_audit(tmp_path, monkeypatch):
    store = AtomStore(tmp_path)
    glob = Path.glob

    def guard(path, pattern):
        assert pattern != "*.jsonl"
        return glob(path, pattern)

    monkeypatch.setattr(Path, "glob", guard)
    try:
        atoms = [Atom.from_mapping({"type": "fact", "priority": 80,
                                    "content": f"Migration example {i}", "source_message_ids": [i]})
                 for i in range(1000)]
        store.upsert_many(atoms)
        for atom in atoms[:100]:
            store.upsert(atom)
            assert store.get(atom.id).source_message_ids == atom.source_message_ids
            assert store.search(atom.content)
    finally:
        store.close()


def _fact(ids):
    return Atom.from_mapping(dict(type="fact", priority=80, content="旅行记录",
                                  source_message_ids=ids))


def test_source_links_are_batched_and_replaced(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        db = store._conn
        assert "source_message_ids_json" not in {r[1] for r in db.execute("PRAGMA table_info(l1_records)")}
        first, second, empty = store.upsert_many([_fact([18, 12, 12]), _fact([12]), _fact([])])
        queries = []
        db.set_trace_callback(queries.append)
        rows = store.get_many([first.id, second.id, empty.id])
        db.set_trace_callback(None)
        assert {a.id: a.source_message_ids for a in rows} == {
            first.id: [12, 18], second.id: [12], empty.id: [],
        }
        assert sum("FROM l1_sources" in sql for sql in queries) == 1
        first.source_message_ids = [22]
        store.upsert(first)
        assert store.get(first.id).source_message_ids == [22]
        assert store.delete(first.id)
        assert [tuple(r) for r in db.execute("SELECT * FROM l1_sources")] == [(second.id, 12, None)]


def test_index_rebuild_preserves_source_links(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        atom = store.upsert(_fact([12, 15, 18]))
        with store._conn as db:
            db.execute("DELETE FROM retrieval_versions WHERE layer='l1'")
    with closing(AtomStore(tmp_path)) as store:
        assert store.get(atom.id).source_message_ids == [12, 15, 18]
        assert store.search("旅行记录")[0].source_message_ids == [12, 15, 18]


def test_current_schema_reopens_and_keeps_updates_writable(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        first = store.upsert(_fact([12, 15]))
        columns = {r[1] for r in store._conn.execute("PRAGMA table_info(l1_records)")}
        assert not columns.intersection({"version", "source_message_ids_json", "ingested_at", "session_key", "session_id"})
        assert {"event_start", "event_end", "valid_from", "valid_until", "superseded_by",
                "is_ephemeral", "metadata_json", "keywords_json"} <= columns

    with closing(AtomStore(tmp_path)) as store:
        assert store.get(first.id).source_message_ids == [12, 15]
        updated = store.atomic_update(first.id, {"content": "旅行记录修正", "source_message_ids": [18]})
        assert updated.createdAt == first.createdAt
        assert store.get(first.id).source_message_ids == [18]
        replacement = store.upsert(Atom.from_mapping(dict(
            type="task", priority=80, content="检查部署", source_message_ids=[21],
            metadata={"status": "doing"},
        )), replace_ids=[first.id])
        assert store.get(first.id).superseded_by == replacement.id
        assert store.get(replacement.id).metadata == {"status": "doing"}


def test_sqlite_replacement_and_forget_survive_reopen_without_snapshots(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        first = store.upsert(_fact([7]))
        replacement = store.upsert(Atom.from_mapping(dict(
            content="周五交付报告", type="task", priority=80, scene_name="项目交付",
            teamId="team", userId="user", agentId="agent",
            taskId="job", entities=["报告"], keywords=["交付物"], source_message_ids=[8],
            metadata={"status": "doing"}, event_start="2026-12-25",
            valid_from="2026-12-20T00:00:00Z", valid_until="2099-12-26T00:00:00Z",
            is_ephemeral=True,
        )), replace_ids=[first.id], reason="更新计划")
        assert store.expire(replacement.id, reason="计划取消")
        assert not store.expire(replacement.id)
    with closing(AtomStore(tmp_path)) as store:
        old = store.get(first.id)
        assert old.superseded_by == replacement.id and old.valid_until
        assert old.source_message_ids == [7]
        current = store.get(replacement.id)
        assert current.valid_until < replacement.valid_until
        assert current.metadata == replacement.metadata
        assert current.source_message_ids == [8]
        assert not store.search("交付报告")
        assert not (tmp_path / "records").exists()


def test_clean_leaves_existing_snapshots_untouched(tmp_path):
    from kylinmemory.pipeline.manager import MemoryPipelineManager

    records = tmp_path / "records"
    records.mkdir()
    old = records / "2000-01-01.jsonl"
    old.write_bytes(b'{"id":"existing"}\n')
    with closing(MemoryPipelineManager(tmp_path)) as pipeline:
        atom = pipeline.atoms.upsert(_fact([1]))
        pipeline.atoms.atomic_update(atom.id, {"content": "更新记录"})
        assert pipeline.clean(before="2099-01-01") == {"removed_rows": 0, "removed_files": 0}
    assert list(records.iterdir()) == [old]
    assert old.read_bytes() == b'{"id":"existing"}\n'
