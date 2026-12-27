"""Regression checks for concurrent L1/L2 storage and ranking."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import httpx
import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.retrieval.vector import EmbeddingError
from kylinmemory.llm.embedding import OpenAICompatibleEmbedding
from kylinmemory.scene.storage import ScenarioStore
from kylinmemory.scene.search import SceneSearchIndex


def atom(i):
    return Atom(str(i), f"telescope {i}", "episodic", 70, createdAt="2020-01-01T00:00:00+00:00", entities=[f"z{i}", f"a{i}"])


class Embeddings:
    model = model_id = provider_name = "local"
    dimensions = 2

    def __init__(self):
        self.batches = []
        self.fail_at = None

    def embed_query(self, text):
        return [1, 0]

    def embed_documents(self, texts):
        self.batches.append(list(texts))
        if len(self.batches) == self.fail_at:
            raise EmbeddingError("offline")
        vectors = {"near": [4, 3], "far": [0, 1]}
        return [vectors.get(text, [1, 0]) for text in texts]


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


def test_rebuild_preserves_first_failure_and_commits_batches(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        store.embedding = fake = Embeddings()
        store.upsert_many([atom(i) for i in range(5)])
        count = f"SELECT count(*) FROM {store._vec_table}"
        fake.fail_at = 2
        assert not store.rebuild_vectors(batch_size=2)["success"]
        assert store._conn.execute(count).fetchone()[0] == 5
        fake.batches.clear()
        result = store.rebuild_vectors(batch_size=2)
        assert list(map(len, fake.batches)) == [2, 2]
        assert not result["success"] and (result["embedded"], result["total"]) == (2, 5)
        assert store.needs_reindex and store._conn.execute(count).fetchone()[0] == 2
        assert store.rebuild_vectors(batch_size=2)["success"]
        assert not store.needs_reindex and store._conn.execute(count).fetchone()[0] == 5


def test_subthreshold_vector_does_not_boost_lexical_score(tmp_path, monkeypatch):
    with closing(AtomStore(tmp_path)) as store:
        item = store.upsert(atom(1))
        monkeypatch.setattr(store, "_search_vector", lambda *a, **k: [(item, 0.2)])
        lexical = store.search_scored("telescope", mode="fts")[0][1]
        hybrid = store.search_scored("telescope", score_threshold=0.5)[0][1]
        assert hybrid["vector_score"] == 0.2
        assert hybrid["final_score"] == lexical["final_score"]


def test_retry_boundary_and_pool_lifetime(tmp_path, monkeypatch):
    statuses = iter([429, 200, 401])
    requests = []
    clients = []
    client = httpx.Client

    def respond(request):
        requests.append(request)
        return httpx.Response(next(statuses), json={"data": [{"index": 0, "embedding": [3, 4]}]})

    def factory(**kwargs):
        clients.append(client(transport=httpx.MockTransport(respond), **kwargs))
        return clients[-1]

    monkeypatch.setattr(httpx, "Client", factory)
    with closing(AtomStore(tmp_path)) as store:
        store.embedding = embedding = OpenAICompatibleEmbedding(
            model="local", dimensions="auto", base_url="https://example.test", retry_base_delay=0)
        assert embedding.embed_query("first") == [0.6, 0.8]
        assert len(requests) == 2
        with pytest.raises(EmbeddingError):
            embedding.embed_query("second")
        assert len(requests) == 3
    assert len(clients) == 1 and clients[0].is_closed
    with pytest.raises(EmbeddingError):
        embedding.embed_query("closed")


def test_scene_subset_reuses_only_eligible_vectors():
    fake = Embeddings()
    with closing(SceneSearchIndex(fake)) as index:
        both = {"A": "near", "B": "exact"}
        assert index.vector("q", both, 2) == ["B", "A"]
        assert index.vector("q", {"A": "near"}, 2) == ["A"]
        assert index.vector("q", both, 2) == ["B", "A"]
        assert len(fake.batches) == 1
        fake.model_id = "new"
        assert index.vector("q", {"A": "near"}, 2) == ["A"]
        assert fake.batches[-1] == ["near"]


def test_scene_cosine_without_new_sqlite_connection(monkeypatch):
    with closing(SceneSearchIndex(Embeddings())) as index:
        def unexpected(*args, **kwargs):
            pytest.fail("vector lookup opened SQLite")
        monkeypatch.setattr(sqlite3, "connect", unexpected)
        texts = {"A": "near", "B": "exact", "C": "far"}
        assert index.vector("q", texts, 3) == ["B", "A"]
        assert index.vector("q", texts, 1) == ["B"]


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
