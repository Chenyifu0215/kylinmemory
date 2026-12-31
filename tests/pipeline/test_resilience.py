"""Exercise extraction failures and scheduler recovery without network or wall-clock delays."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from threading import Event

import pytest

from kylinmemory.atom.extraction import AtomCandidate, OpenAICompatibleAtomExtractor
from kylinmemory.memory.layered import AtomMemoryProvider
from kylinmemory.scene.consolidation import OpenAICompatibleSceneConsolidator
from kylinmemory.pipeline.manager import MemoryPipelineManager


def message(n=1):
    return {"id": n, "role": "user", "content": "Please remember my telescope project.",
            "recorded_at_ms": n * 10}


def candidate(scene="astronomy"):
    return AtomCandidate(content="The user studies astronomy.", type="persona", priority=80, profile_group="background",
                         scene_name=scene, source_message_ids=[1], metadata={})


@pytest.mark.parametrize("durable", [False, True])
def test_failed_extraction_replays_evidence_through_profile(tmp_path, durable, session_db_with_source):
    def read(key, *, after_recorded_at_ms, limit):
        return [message()] if after_recorded_at_ms < 10 else []

    extractor = OpenAICompatibleAtomExtractor(max_attempts=1)
    calls = []

    def request(messages, **kwargs):
        calls.append([m["message_id"] for m in messages])
        if len(calls) <= 2:
            raise TimeoutError("offline")
        return [candidate()]

    extractor._request = request
    manager = MemoryPipelineManager(tmp_path, l0_db=session_db_with_source('s', content=message()['content']), config={"max_attempts": 0, "enable_dedup": False,
        "scenario": {"l2_delay_after_l1_seconds": 3600, "l2_max_interval_seconds": 0}},
        l0_reader=read if durable else None,
        consolidator=lambda *a, **kw: {"action": "create", "scene_name": "astronomy",
                                       "body": "Telescope project", "summary": "astronomy"})
    provider = AtomMemoryProvider(manager, extractor, user_key="user")
    try:
        manager.notify_conversation("s", [message()], user_id="user", team_id="team", agent_id="agent", schedule=False)
        assert not manager.flush_conversation("s")["success"]
        saved = json.loads(manager._scheduler_file("s").read_text())["state"]
        assert saved["last_l1_cursor"] == 0 and saved["buffer"] == [message()]
        with pytest.raises(TimeoutError):
            extractor.extract([message()])
        result = manager.flush_conversation("s")
        assert result["success"] and len(result["written"]) == 1
        assert calls == [[1], [1], [1]]
        assert manager._scheduler_state["s"]["last_l1_cursor"] == (10 if durable else 0)
        assert manager.run_l2("s")["success"]
        batch = manager.prepare_profile_sources(user_id="user", team_id="team", agent_id="agent")
        assert set(batch["input_refs"]) == {"l1:" + result["written"][0]}
        manager.acknowledge_profile_sources(batch)
        assert not manager.prepare_profile_sources(user_id="user", team_id="team", agent_id="agent")["input_refs"]
    finally:
        provider.shutdown()


def test_request_retry_boundaries_and_redaction(caplog):
    extractor = OpenAICompatibleAtomExtractor(retry_base_delay_seconds=0)
    attempts = []

    def request(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError("temporary failure api_key=dummy-value")
        if len(attempts) == 2:
            return [candidate()]
        error = RuntimeError("Authorization: Bearer secret-value-123456789\nprivate transcript")
        error.status_code = 401
        raise error

    extractor._request = request
    assert extractor.extract([message()]).memories == [candidate()]
    with pytest.raises(RuntimeError):
        extractor.extract([message()])
    assert len(attempts) == 3
    assert "TimeoutError" in caplog.text and "401" in caplog.text
    assert "temporary failure" in caplog.text and "dummy-value" not in caplog.text
    assert "secret-value" not in caplog.text and "private transcript" not in caplog.text


def test_scene_context_is_per_session_and_bounded():
    extractor = OpenAICompatibleAtomExtractor(previous_scene_name="legacy", max_tracked_sessions=2)
    previous = []

    def request(*args, session_id, previous_scene_name, **kwargs):
        previous.append(previous_scene_name)
        return [candidate(session_id or "fallback")]

    extractor._request = request
    for key in ("a", "b", "a", "c", "b", ""):
        extractor.extract([message()], session_id=key)
    assert previous == ["无", "无", "a", "无", "无", "legacy"]


def test_multi_scene_stops_at_exhausted_group():
    consolidator = OpenAICompatibleSceneConsolidator(retry_base_delay_seconds=0)
    calls = []

    def process(entries, *, scene_name, **kw):
        calls.append(scene_name)
        if scene_name == "a" and len(calls) == 2:
            return {"scene_name": scene_name}
        raise TimeoutError("temporary")

    consolidator._process_single_scene = process
    with pytest.raises(TimeoutError):
        consolidator([{"scene_name": name} for name in "abc"], store=None, scene_name="a")
    assert calls == ["a", "a", "b", "b"]


def test_replaced_timer_cannot_consume_or_remove_new_work(tmp_path):
    received = []
    def extract(messages, **kw):
        received.extend(m["id"] for m in messages)
        return []

    with closing(MemoryPipelineManager(tmp_path, extractor=extract)) as manager:
        manager.notify_conversation("s", [message()], schedule=False)
        manager._schedule_idle_flush("s", delay=3600)
        old = manager._scheduler_timers["l1:s"]
        manager._schedule_idle_flush("s", delay=3600)
        new = manager._scheduler_timers["l1:s"]
        old.function(*old.args, **old.kwargs)
        assert not received and manager._scheduler_timers["l1:s"] is new
        manager.close(flush=False)
        new.function(*new.args, **new.kwargs)
        assert not received and not manager._scheduler_timers


def test_notify_during_flush_preserves_inflight_checkpoint(tmp_path):
    entered, release = Event(), Event()

    def extract(messages, **kwargs):
        entered.set()
        assert release.wait(5)
        return []

    with closing(MemoryPipelineManager(tmp_path, extractor=extract)) as manager, ThreadPoolExecutor(4) as pool:
        manager.notify_conversation("s", [message()], schedule=False)
        task = pool.submit(manager.flush_conversation, "s")
        try:
            assert entered.wait(5)
            manager.notify_conversation("s", [message(2)], schedule=False)
            saved = json.loads(manager._scheduler_file("s").read_text())["state"]
        finally:
            release.set()
        assert task.result(timeout=5)["success"]
        assert saved["buffer"] == [message(), message(2)]
        state = manager._scheduler_state["s"]
        assert state["buffer"] == [message(2)] and state["conversation_count"] == 1
        jobs = [pool.submit(manager.close, flush=False), pool.submit(manager.flush_conversation, "s"),
                pool.submit(manager.notify_conversation, "s", [message(3)])]
        for job in jobs:
            job.result(timeout=5)
        assert not manager._scheduler_timers and manager.atoms._closed


def test_single_session_checkpoint_write(tmp_path, monkeypatch):
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        for i in range(10):
            manager.notify_conversation(str(i), [message()], schedule=False)
        replaced = []
        replace = os.replace
        def track(src, dst):
            replaced.append(dst)
            return replace(src, dst)
        monkeypatch.setattr(os, "replace", track)
        manager.notify_conversation("5", [message(2)], schedule=False)
        assert replaced == [manager._scheduler_file("5")]
        assert json.loads(replaced[0].read_text())["state"]["buffer"] == [message(), message(2)]
        assert not list(tmp_path.rglob("*.tmp"))


def test_provenance_reuses_json_and_detects_external_revisions(tmp_path, monkeypatch):
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        digest = "a" * 64
        manager._generation_log("l2", ["first"], ["a.md"], scope="scope", scene_digest=digest)
        path = next(tmp_path.rglob("*__lid=*.json"))
        payload = json.loads(path.read_text())
        lookup = manager._scene_atom_provenance
        assert lookup("scope") == {("a.md", digest): {"first"}}
        parsed = []
        loads = json.loads
        def track(data, **kw):
            parsed.append(data)
            return loads(data, **kw)
        monkeypatch.setattr(json, "loads", track)
        assert lookup("scope") == {("a.md", digest): {"first"}}
        assert not parsed
        other = path.with_name("zzz.json")
        other.write_text(json.dumps({**payload, "input_refs": ["other"]}))
        assert lookup("scope")[("a.md", digest)] == set() and len(parsed) == 1
        stat = other.stat()
        other.write_text(json.dumps({**payload, "input_refs": ["first"]}))
        os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert lookup("scope")[("a.md", digest)] == {"first"} and len(parsed) == 2
        other.unlink()
        assert lookup("scope")[("a.md", digest)] == {"first"} and len(parsed) == 2
