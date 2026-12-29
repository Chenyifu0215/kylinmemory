"""Regression checks for concurrent L1/L2 storage and ranking."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.scene.storage import ScenarioStore
from kylinmemory.scene.search import SceneSearchIndex


def atom(i):
    return Atom(str(i), f"telescope {i}", "episodic", 70, createdAt="2020-01-01T00:00:00+00:00", entities=[f"z{i}", f"a{i}"])


def test_entities_are_loaded_in_bulk(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        store.upsert_many([atom(i) for i in range(50)])
        statements = []
        store._conn.set_trace_callback(statements.append)
        rows = store.list_after_cursor()
        assert len(rows) == 50
        assert all(a.entities == [f"a{a.id}", f"z{a.id}"] for a in rows)
        assert len(statements) <= 3


def test_concurrent_atoms_and_closed_reads(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        def worker(n):
            for i in range(20):
                item = store.upsert(atom(n * 20 + i))
                assert store.get(item.id).content == item.content
                assert store.get_many([item.id])[0].id == item.id
                assert store.list_after_cursor() and store.search_scored("telescope")

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))
        assert len(store.list_updated()) == 80
    assert store.get("0") is store.find_equivalent(atom(0)) is None
    assert store.get_many(["0"]) == store.list_after_cursor() == store.list_updated() == []
    assert store.search_scored("telescope") == []


def test_batch_audit_opens_once(tmp_path, monkeypatch):
    with closing(AtomStore(tmp_path)) as store:
        opened = []
        original = Path.open

        def track(path, *args, **kwargs):
            if path.suffix == ".jsonl":
                opened.append(path)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", track)
        store.upsert_many([atom(i) for i in range(10)])
        assert len(opened) == 1
        assert [json.loads(line)["id"] for line in opened[0].read_text().splitlines()] == list(map(str, range(10)))


def test_scene_index_rechecks_permissions_on_reuse():
    with closing(SceneSearchIndex()) as index:
        texts = {"A": "launch alpha", "B": "launch beta"}
        assert set(index.lexical(texts, set(texts), "launch")) == set(texts)
        assert index.lexical(texts, {"B"}, "launch") == ["B"]


def test_merge_rebuilds_once(tmp_path, monkeypatch):
    with closing(ScenarioStore(tmp_path)) as store:
        for name in ("first", "second"):
            store.apply_action([atom(1)], action="create", scene_name=name, body=name)
        rebuild = store.rebuild_index
        snapshots = []

        def track():
            snapshots.append(rebuild())
            return snapshots[-1]

        monkeypatch.setattr(store, "rebuild_index", track)
        result = store.apply_action([atom(1)], action="merge", scene_name="merged",
                                    target_files=["first.md", "second.md"], body="combined")
        assert json.loads(store.index_path.read_text()) == result["sceneIndex"]
        assert [e.filename for e in store.index()] == ["merged.md"]
        assert not list(tmp_path.rglob("*.tmp"))
        assert len(snapshots) == 1


def test_concurrent_scene_writes_leave_unrelated_temp_files(tmp_path):
    with closing(ScenarioStore(tmp_path)) as store:
        sentinel = store.index_path.with_suffix(".tmp")
        sentinel.write_text("unrelated")
        def worker(n):
            for i in range(20):
                doc = store._scene_document(created="now", updated="now", summary="telescope",
                                            heat=i, body=str(i))
                store.write(f"scene{n}.md", doc)
                assert store.index() and store.search_summaries("telescope")
                assert json.loads(store.index_path.read_text())
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(worker, range(2)))
        assert len(store.index()) == 2
        assert sentinel.read_text() == "unrelated"
