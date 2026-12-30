"""Exercise the shared SQLite connection across session features."""
from contextlib import closing

from kylinmemory.conversation.storage import SessionDB


def test_session_features_survive_reopen(tmp_path):
    path = tmp_path / "memory.db"
    with closing(SessionDB(path)) as db:
        db.create_session("s", "cli")
        db.append_message("s", "user", "telescope calibration")
        db.update_token_counts("s", input_tokens=7, output_tokens=5, reasoning_tokens=2)
        db.apply_telegram_topic_migration()
        db.bind_telegram_topic(chat_id="1", thread_id="2", user_id="3", session_id="s")

    with closing(SessionDB(path)) as db:
        assert db.search_messages("telescope")[0]["session_id"] == "s"
        assert db.get_session("s")["reasoning_tokens"] == 2
        assert db.get_telegram_topic_binding(chat_id="1", thread_id="2")["session_id"] == "s"


def test_replay_details_are_lossless_and_excluded_from_memory(tmp_path):
    from kylinmemory.runtime import MemorySystem

    details = dict(reasoning="privatecanary", reasoning_content="",
                   reasoning_details=[{"text": "privatecanary"}],
                   codex_reasoning_items=[{"nested": [False, 42]}], codex_message_items=[],
                   token_count=13, tool_calls=[{"id": "t", "arguments": {"path": "/tmp"}}],
                   platform_message_id="host-12", finish_reason="tool_calls")
    records = [
        dict(role="system", content="system prompt"),
        dict(role="user", content="Remember this observation."),
        dict(role="assistant", content="Observation saved.", **details),
        dict(role="tool", tool_call_id="t", content={"output": "saved"}, command="printf", exit_code=0),
        dict(role="user", content="/reset"),
    ]
    with MemorySystem(tmp_path, agent_context="capture_only") as system:
        ids = system.ingest(records)["message_ids"]
        db = system.memory_db
        assert db is system.session_db
        assert db.db_path == system.provider._pipeline.atoms.db_path == tmp_path / "memory.db"
        ref = system.provider._scheduler_key("default")
        assert isinstance(ref, int)
        conn = db._conn
        assert conn.execute("SELECT count(*) FROM message_details").fetchone()[0] == 2
        assert conn.execute("SELECT count(*) FROM message_imports").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM messages WHERE memory_content IS NOT NULL").fetchone()[0] == 1
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
        assert not names.intersection({"task_runs", "task_subruns", "task_checkpoints"})
        cols = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
        assert {"model", "system_prompt", "model_config", "input_tokens", "output_tokens",
                "cache_read_tokens", "cache_write_tokens", "reasoning_tokens"} <= cols
        assert not any("cost" in name or "billing" in name or "handoff" in name for name in cols)
        assert not cols.intersection({"message_count", "tool_call_count", "api_call_count", "ended_at", "end_reason"})

    with MemorySystem(tmp_path, agent_context="capture_only") as system:
        db = system.memory_db
        history = db.get_messages("default")
        assert [r["id"] for r in history] == ids
        for raw, row in zip(records, history):
            assert all(row[k] == value for k, value in raw.items())
        assert db.get_messages_as_conversation("default")[2]["reasoning_details"] == details["reasoning_details"]
        memory = db.query_l0_for_l1(ref)
        assert [r["id"] for r in memory] == ids[1:3]
        assert "privatecanary" not in str(memory)
        assert not db.search_messages("privatecanary")
        assert not db.search_l0_scoped("privatecanary", team_id=system.team_id, agent_id=system.agent_id,
                                       user_id=system.provider.user_key)
        assert not db._conn.execute("PRAGMA foreign_key_check").fetchall()


def test_session_references_isolate_same_name_and_share_atom_scope(tmp_path):
    from kylinmemory.atom.models import Atom
    from kylinmemory.runtime import MemorySystem

    refs, ids = [], []
    for task in ("alpha", "beta"):
        with MemorySystem(tmp_path, session_id="same", agent_context="capture_only", task_id=task) as system:
            db = system.memory_db
            mid, = system.observe(f"Remember {task}")["message_ids"]
            ref = system.provider._scheduler_key("same")
            assert [r["id"] for r in db.get_messages("same")] == [mid]
            assert [r["id"] for r in db.query_l0_for_l1(ref)] == [mid]
            assert not db.search_messages("beta" if task == "alpha" else "alpha")
            store = system.provider._pipeline.atoms
            atom = store.upsert(Atom.from_mapping(dict(
                type="fact", priority=80, content=task, source_message_ids=[mid],
                teamId=system.team_id, userId=system.provider.user_key, agentId=system.agent_id, taskId=task)))
            assert db._conn.execute("SELECT count(*) FROM sessions JOIN l1_records USING(scope_id) "
                                    "WHERE sessions.id=? AND l1_records.id=?", (ref, atom.id)).fetchone()[0] == 1
            assert store.delete(atom.id)
            assert db.get_session("same")["session_ref"] == ref
            refs.append(ref)
            ids.append(mid)
    assert refs[0] != refs[1] and ids[0] != ids[1]
    with MemorySystem(tmp_path, session_id="same", agent_context="capture_only", task_id="alpha") as system:
        assert system.provider._scheduler_key("same") == refs[0]
        assert [r["id"] for r in system.session_db.get_messages("same")] == ids[:1]


def test_external_store_ids_are_mapped_and_deleted_indexes_stay_clean(tmp_path):
    from kylinmemory.runtime import MemorySystem

    with MemorySystem(tmp_path, agent_context="capture_only") as system:
        assert system.observe("original message")["message_ids"] == [1]
    with closing(SessionDB(tmp_path / "host.db")) as host:
        with MemorySystem(tmp_path, session_id="host", session_db=host, agent_context="capture_only") as system:
            mid, = system.observe("Externalcanary")["message_ids"]
            assert mid != 1
            db = system.memory_db
            ref = system.provider._scheduler_key("host")
            assert db.query_l0_for_l1(ref)[0]["id"] == mid
            system.provider.capture_l0_messages(host.get_messages("host"), session_id="host")
            assert db.message_count("host") == 1
            assert db.delete_session("host")
            assert not db._conn.execute("SELECT rowid FROM l0_fts WHERE rowid=?", (mid,)).fetchall()
            assert not db._conn.execute("PRAGMA foreign_key_check").fetchall()
            assert db.message_count("default") == 1
        assert host.get_messages("host")[0]["id"] == 1


def test_host_snapshot_can_be_captured_without_a_shared_connection(tmp_path):
    from kylinmemory.runtime import MemorySystem

    with MemorySystem(tmp_path, agent_context="capture_only") as system:
        provider = system.provider
        timestamp = (provider._l0_recorder.plugin_start_ms + 10) / 1000
        snapshot = [dict(id=1, role="user", content="External snapshot", timestamp=timestamp)]
        for _ in range(2):
            provider.capture_l0_messages(snapshot)
        assert system.session_db.message_count("default") == 1
        assert system.memory_db.query_l0_for_l1(provider._scheduler_key("default"))[0]["content"] == "External snapshot"
