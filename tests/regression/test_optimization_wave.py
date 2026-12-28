"""Cross-layer invariants for imports, indexing and the standalone interfaces."""
from contextlib import closing
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import pytest

from kylinmemory import MemorySystem
from kylinmemory.atom.extraction import AtomCandidate, OpenAICompatibleAtomExtractor
from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.interfaces import cli, mcp
from kylinmemory.retrieval import graph
from tests.helpers import Model, config


def fact(n):
    return AtomCandidate(content=f"用户负责项目编号 {n}", type="persona", priority=80,
                         scene_name=f"项目{n}", metadata={}, source_message_ids=[n])


def test_import_reaches_storage_without_losing_early_turns(tmp_path):
    settings = config()
    settings["user_profile"]["enabled"] = False
    settings["memory"]["atom"]["every_n_conversations"] = 100
    seen = []

    def respond(batch, **options):
        ids = [row["message_id"] for row in batch]
        seen.append((ids, options["previous_scene_name"]))
        return [fact(n) for n in ids] + [fact(999)]

    with MemorySystem(tmp_path, config=settings, client=Model()) as system:
        with patch.object(system.provider._extractor, "_request", side_effect=respond):
            result = system.ingest([dict(role="user", content=f"我负责项目编号 {n}", timestamp=1000+n)
                                    for n in range(25)], backfill=True)
            system.commit()
            system.commit()
        assert [len(part) for part, _ in seen] == [10, 10, 5]
        assert [n for part, _ in seen for n in part] == result["message_ids"]
        assert [scene for _, scene in seen][1:] == ["项目10", "项目20"]
        assert system.status()["l1"] == 25


@pytest.mark.parametrize("length,count", [(9000, 4), (30000, 1)])
def test_rendered_input_budget(length, count):
    model = Model()
    extractor = OpenAICompatibleAtomExtractor(max_input_chars=12000)
    messages = [dict(id=i+1, role="user", content="鲸"*length) for i in range(count)]
    with patch("kylinmemory.llm.client.call_llm", side_effect=model.create):
        extractor.extract(messages)
    assert len(model.calls) == 4
    assert all(sum(len(m["content"]) for m in call["messages"]) <= 12000 for call in model.calls)
    assert sum(call["messages"][-1]["content"].count("鲸") for call in model.calls) == length * count


def test_checkpoint_migration_and_replay(tmp_path):
    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""CREATE TABLE l0_capture_checkpoints(
            session_key TEXT PRIMARY KEY, last_captured_timestamp INTEGER, last_recorded_at_ms INTEGER);
            INSERT INTO l0_capture_checkpoints VALUES ('old', 200, 1);""")
    def row(n, ts):
        return dict(id=n, record_id=str(n), timestamp=ts, role="user", content=f"note {n}")

    with closing(MemoryDB(path)) as db:
        assert db.capture_l0_records("old", [row(1, 200)])[0]
        db.capture_l0_records("new", [row(2, 200)], initial_cursor=100)
    with closing(MemoryDB(path)) as db:
        replay = [row(2, 200), row(3, 200), row(4, 150), row(5, 100)]
        added, high = db.capture_l0_records("new", replay, initial_cursor=300)
        assert [m["id"] for m in added] == [3, 4]
        assert high == 200
        assert db.capture_l0_records("new", replay) == ([], 200)


def test_backfill_failure_rolls_back_counts_and_rows(tmp_path):
    with MemorySystem(tmp_path, agent_context="capture_only") as system:
        conn = system.session_db._conn
        conn.execute("""CREATE TEMP TRIGGER reject_tool BEFORE INSERT ON messages
            WHEN NEW.role='tool' BEGIN SELECT RAISE(ABORT, 'tool failed'); END""")
        batch = [dict(role="user", content="Remember the project"),
                 dict(role="tool", content="result", tool_calls=[{}, {}])]
        counts = "SELECT message_count, tool_call_count FROM sessions"
        with pytest.raises(sqlite3.IntegrityError):
            system.ingest(batch, backfill=True)
        assert tuple(conn.execute(counts).fetchone()) == (0, 0)
        assert system.session_db.get_messages("default") == []
        conn.execute("DROP TRIGGER reject_tool")
        assert len(system.ingest(batch, backfill=True)["message_ids"]) == 2
        assert tuple(conn.execute(counts).fetchone()) == (2, 2)


def item(key, text="astronomy 天文观测"):
    return Atom(key, text, "persona", 80, createdAt="2025-01-01T00:00:00Z")


def test_legacy_fts_collision_never_removes_another_record(tmp_path):
    tables = ("l1_fts", "l1_fts_trigram")
    with closing(AtomStore(tmp_path)) as store:
        store.upsert_many([item("a"), item("b")])
        with store._conn:
            for table in tables:
                store._conn.execute(f"UPDATE {table} SET rowid=rowid+10")
                store._conn.execute(f"UPDATE {table} SET rowid=1 WHERE id='b'")
                store._conn.execute(f"UPDATE {table} SET rowid=3 WHERE id='a'")
    with closing(AtomStore(tmp_path)) as store:
        store.upsert(item("c", "dawn 晨间日出"))
        store.upsert(item("a", "sunset 傍晚日落"))
        assert store.delete("c")
        for table in tables:
            assert sorted(r[0] for r in store._conn.execute(f"SELECT id FROM {table}")) == ["a", "b"]
        for query, expected in [("astronomy", "b"), ("傍晚日落", "a")]:
            assert [a.id for a in store.search(query, mode="fts")] == [expected]


@pytest.mark.parametrize("operation", ["replace", "batch", "expire", "update"])
def test_failed_commit_leaves_audit_unchanged(tmp_path, operation):
    with closing(AtomStore(tmp_path)) as store:
        store.upsert(item("a"))
        audit, = store.records_dir.glob("*.jsonl")
        original = audit.read_bytes()
        def reject_commit(action, name, *_):
            if action == sqlite3.SQLITE_TRANSACTION and name == "COMMIT":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        store._conn.set_authorizer(reject_commit)
        with pytest.raises(sqlite3.DatabaseError, match="authorized"):
            if operation == "replace":
                store.upsert(item("b"), replace_ids=["a"])
            elif operation == "batch":
                store.upsert_many([item("b"), item("c")])
            elif operation == "update":
                store.atomic_update("a", {"content": "updated fact"})
            else:
                store.expire("a")
        assert audit.read_bytes() == original
        assert store.get("a").valid_until is None and store.get("b") is None


def test_graph_expansion_uses_one_query_per_hop(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        nodes = [item(str(n)) for n in range(60)]
        for n, atom in enumerate(nodes):
            atom.entities = [f"e{n}", f"e{n+1}"]
        store.upsert_many(nodes)
        sql = []
        store._conn.set_trace_callback(sql.append)
        hits = graph.expand(store._conn, {a.id: a for a in nodes[::6]},
                            lambda r: store._row(r, entities=[]), "2030")
        assert len(sql) == 2
        assert {int(a.id) for a, _ in hits} == {i for i in range(57) if i % 6 in (1, 2, 4, 5)}


def test_imports_stay_light():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from kylinmemory.runtime import MemorySystem
import kylinmemory.user_profile
import kylinmemory.llm.embedding
assert 'httpx' not in sys.modules
assert 'kylinmemory.user_profile.extractors' not in sys.modules
from kylinmemory.user_profile import ProfileExtractor, OpenAICompatibleProfileExtractor
"""], check=True)


def test_session_end_reuses_snapshot(tmp_path):
    with MemorySystem(tmp_path, config=config(), client=Model()) as system:
        db = system.session_db
        with patch.object(db, "get_messages", wraps=db.get_messages) as read:
            system.switch_session("other")
            system.close()
            assert [call.args[0] for call in read.call_args_list] == ["default", "other"]


def test_cli_input_failures(tmp_path, capsys):
    path = tmp_path / "messages.json"
    args = ["--home", str(tmp_path), "ingest", str(path), "--backfill", "--no-flush"]
    for data in (None, "{", '[{"role":"user","content":"remember this"}]'):
        if data:
            path.write_text(data)
        if data and data.startswith("["):
            cli.main(args)
        with pytest.raises(SystemExit) as error:
            cli.main(args)
        stderr = capsys.readouterr().err
        assert error.value.code == 2 and stderr.startswith("kylinmemory: error:")
        assert len(stderr.splitlines()) == 1
    with pytest.raises(ValueError, match="empty session"):
        cli.main(["--debug", *args])


def test_mcp_read_tools(tmp_path, monkeypatch):
    registered = {}
    class Registry:
        def tool(self):
            def register(fn):
                registered[fn.__name__] = fn
                return fn
            return register
    monkeypatch.setattr(mcp, "require_fastmcp", lambda: lambda name: Registry())
    with MemorySystem(tmp_path, agent_context="report_only") as system:
        mcp.create_server(system)
        assert len(registered) == 9
        assert registered["status"]() == system.status()
        assert registered["scenes"]() == system.scenes()


def test_legacy_session_store_can_still_import(tmp_path):
    from kylinmemory.conversation.storage import SessionDB

    with closing(SessionDB(tmp_path / "legacy.db")) as db:
        class Legacy:
            ensure_session = db.ensure_session
            append_message = db.append_message
            get_messages = db.get_messages

        with MemorySystem(tmp_path, agent_context="capture_only", session_db=Legacy()) as system:
            result = system.ingest([{"role": "user", "content": "a legacy turn"}], backfill=True)
            assert result["message_ids"] == [1]
            assert system.status()["l0"] == 1


def test_large_import_rejects_foreign_evidence_and_preserves_order():
    extractor = OpenAICompatibleAtomExtractor()
    messages = [dict(role="user", id=n, content=f"project {n}") for n in range(1, 101)]
    seen = []

    def respond(batch, **options):
        ids = [m["message_id"] for m in batch]
        seen.extend(ids)
        return [fact(n) for n in ids] + [fact(101)]

    with patch.object(extractor, "_request", side_effect=respond):
        result = extractor.extract(messages)
    assert seen == list(range(1, 101))
    assert sorted(a.source_message_ids[0] for a in result.memories) == seen


def test_vector_pages_break_ties_and_stop_on_concurrent_write(tmp_path):
    from tests.regression.test_storage_hot_paths import Embeddings

    with closing(AtomStore(tmp_path)) as store:
        store.embedding = fake = Embeddings()
        store.upsert_many([item(str(n), f"unique {n}") for n in range(7)])
        fake.batches.clear()
        trace = []
        store._conn.set_trace_callback(trace.append)
        assert store.rebuild_vectors(batch_size=3)["embedded"] == 7
        assert list(map(len, fake.batches)) == [3, 3, 1]
        assert len({text for batch in fake.batches for text in batch}) == 7
        pages = [sql for sql in trace if "ORDER BY updated_time,id" in sql]
        assert len(pages) == 3 and all("LIMIT 3" in sql for sql in pages)

        def mutate(texts):
            with closing(sqlite3.connect(store.db_path)) as db, db:
                db.execute("UPDATE l1_records SET updated_time='2031' WHERE id='5'")
            return [[1, 0] for _ in texts]

        fake.embed_documents = mutate
        assert store.rebuild_vectors(batch_size=2)["reason"] == "store_changed"
