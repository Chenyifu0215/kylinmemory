"""Runtime, L0 and profile regressions for the per-turn hot path."""
from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from kylinmemory.atom.models import Atom
from kylinmemory.runtime import MemorySystem
from kylinmemory.common import diagnostics as memory_debug
from kylinmemory.user_profile.models import UserProfile
from kylinmemory.user_profile.storage import EncryptedFileProfileStore, FileKeyProvider
from tests.helpers import config, response


def runtime(root):
    settings = config()
    settings["user_profile"]["enabled"] = False
    settings["memory"]["atom"]["every_n_conversations"] = 100
    return MemorySystem(root, config=settings, main_runtime={
        "call_llm": lambda **kw: response("l1_memory_extraction", {"scenes": []})})


def test_observe_uses_only_new_rows_and_indexed_timestamp(tmp_path):
    with runtime(tmp_path) as memory:
        session = memory.session_id
        db = memory.session_db
        for i in range(100):
            db.append_message(session, "user", f"old message {i}", timestamp=1000 + i)
        with patch.object(db, "get_messages", wraps=db.get_messages) as reads:
            first = memory.observe("Please remember astronomy.", "I will remember.")
            second = memory.observe("I also like planets.")
            assert reads.call_count == 0
        messages = db.get_messages(session)
        assert messages[-1]["timestamp"] > messages[-2]["timestamp"]
        assert db.get_max_message_timestamp(session) == messages[-1]["timestamp"]
        assert db.get_max_message_timestamp("empty") is None
        rows = memory.memory_db.query_l0_for_l1(memory.provider._scheduler_key(session))
        assert [r["id"] for r in rows] == first["message_ids"] + second["message_ids"]
        assert [r["role"] for r in rows] == ["user", "assistant", "user"]


def test_failed_turn_recovered_before_cursor_advances(tmp_path):
    with runtime(tmp_path) as memory:
        db = memory.session_db
        with patch.object(db, "get_messages", wraps=db.get_messages) as reads:
            with patch.object(memory.memory_db, "capture_l0_records", side_effect=OSError("offline")):
                first = memory.observe("Remember the first observation.")
            second = memory.observe("Remember the second observation.")
            rows = memory.memory_db.query_l0_for_l1(memory.provider._scheduler_key(memory.session_id))
            assert [r["id"] for r in rows] == first["message_ids"] + second["message_ids"]
            assert reads.call_count == 1


def test_locked_counters_preserve_user_and_task_scope(tmp_path):
    with runtime(tmp_path) as memory:
        memory.observe("Please remember this project.")
        store = memory.provider._pipeline.atoms
        db = memory.memory_db
        scope = dict(team_id=memory.team_id, agent_id=memory.agent_id, user_id=memory.provider.user_key)
        for i, (user, task) in enumerate([(scope["user_id"], ""), (scope["user_id"], "other"), ("other", "")]):
            store.upsert(Atom(str(i), "Temporary status", "fact", 70, teamId=scope["team_id"],
                              agentId=scope["agent_id"], userId=user, taskId=task,
                              is_ephemeral=True, valid_until="2020-01-01T00:00:00Z"))
        expired = dict(**scope, task_id="", cutoff_iso="2021-01-01T00:00:00Z")
        status = memory.status()
        assert db.count_l0_conversations(**scope) == status["l0"] == 1
        assert store.count_atoms(**scope) == status["l1"] == 2
        assert store.count_expired_ephemeral(**expired) == memory.sleep_consolidate()["expired_ephemeral_candidates"] == 1
        def counts(_):
            return db.count_l0_conversations(**scope), store.count_atoms(**scope), store.count_expired_ephemeral(**expired)

        with ThreadPoolExecutor(4) as pool:
            assert set(pool.map(counts, range(40))) == {(1, 2, 1)}
    assert store.count_atoms(**scope) == store.count_expired_ephemeral(**expired) == 0
    assert db.count_l0_conversations(**scope) == 0


def test_key_cache_detects_same_size_atomic_replacement(tmp_path, monkeypatch):
    key = FileKeyProvider(tmp_path / "profile.key")
    original = key.create()
    reads = []
    read = Path.read_bytes

    def track(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", track)
    assert [key.get_key() for _ in range(3)] == [original] * 3
    assert reads == [key.path]
    replacement = Fernet.generate_key()
    new = tmp_path / "new.key"
    new.write_bytes(replacement + b"\n")
    stat = key.path.stat()
    os.utime(new, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(new, key.path)
    assert key.get_key() == replacement
    assert len(reads) == 2
    # Rapid in-place rotation can reuse the file's inode, size and timestamp.
    for _ in range(5):
        updated = Fernet.generate_key()
        key.path.write_bytes(updated + b"\n")
        assert key.get_key() == updated
    key.clear_cache()


def test_profile_store_without_fchmod_and_one_key_per_operation(tmp_path, monkeypatch):
    provider = FileKeyProvider(tmp_path / "profile.key")
    provider.create()
    store = EncryptedFileProfileStore(tmp_path / "profiles", provider)
    profile = UserProfile(user_id="demo")
    monkeypatch.delattr(os, "fchmod", raising=False)
    with patch.object(provider, "get_key", wraps=provider.get_key) as key:
        store.save(profile)
        assert store.load("demo") == profile
        assert key.call_count == 2

    def worker(n):
        for _ in range(10):
            store.save(profile)
            assert store.load("demo") == profile

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker, range(2)))
    assert store.exists("demo") and store.delete("demo") and not store.exists("demo")


def test_disabled_diagnostics_skip_conversion_and_enabled_logs_redact(caplog):
    secret = "sk-" + "example0123456789" * 2
    def emit():
        memory_debug.log_memory_llm_input("L1", task="test", messages=[{"content": secret}])
        memory_debug.log_memory_llm_output("L1", task="test", response={"value": secret})
        memory_debug.log_memory_retrieval("L1", query=secret, results=[1, 2])
        memory_debug.log_memory_user_input(secret)

    name = memory_debug.logger.name
    with patch.object(memory_debug, "_to_plain", wraps=memory_debug._to_plain) as convert:
        with caplog.at_level(logging.WARNING, logger=name):
            emit()
            assert convert.call_count == 0
        with caplog.at_level(logging.INFO, logger=name):
            emit()
            assert convert.call_count > 0
    assert secret not in caplog.text
    assert all(label in caplog.text for label in ("MEMORY_LLM_INPUT", "MEMORY_LLM_OUTPUT",
                                                  "MEMORY_RETRIEVAL", "MEMORY_USER_INPUT"))


def test_l0_store_legacy_import_identity():
    from kylinmemory.conversation import evidence as l0_store, storage as state
    assert l0_store.MemoryDB is state.MemoryDB
    assert l0_store.DEFAULT_MEMORY_DB_PATH == state.DEFAULT_DB_PATH
    assert l0_store.DEFAULT_MEMORY_DB_PATH == state.DEFAULT_MEMORY_DB_PATH
