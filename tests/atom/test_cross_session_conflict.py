import pytest

from kylinmemory.pipeline.manager import MemoryPipelineManager


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("action", ["update", "merge"])
def test_conflict_search_across_sessions(tmp_path, enabled, action):
    seen = []

    def resolve(matches, **kwargs):
        atom, candidates = matches[0]
        seen.extend(item.id for item in candidates)
        return [{"record_id": atom.id, "action": action, "target_ids": [item.id for item in candidates],
                 "merged_content": atom.content}]

    pipeline = MemoryPipelineManager(tmp_path, config={"cross_session_conflict_detection": enabled}, deduper=resolve)
    try:
        def store(session, place, task=""):
            content = f"Current residence {place}"
            return pipeline.persist_candidates(
                [{"type": "persona", "content": content, "priority": 80}],
                [{"id": 1, "role": "user", "content": content}],
                session_id=session, user_id="u", agent_id="a", team_id="t", task_id=task,
            )["written"][0]

        store("other", "Beijing", task="other")
        old_id = store("old", "Shenzhen" if action == "update" else "Chengdu")
        new = pipeline.atoms.get(store("new", "Chengdu"))
        assert seen == ([old_id] if enabled else [])
        assert "merged_session_ids" not in new.metadata
        assert "sessionId" not in new.as_dict()
        old = pipeline.atoms.get(old_id)
        assert "sessionKey" not in old.as_dict()
        assert old.superseded_by == (new.id if enabled else None)
        assert new.content == "Current residence Chengdu"
    finally:
        pipeline.close()


def test_reconfirmation_refreshes_latest_time_and_adds_only_new_evidence(tmp_path, monkeypatch):
    from kylinmemory.atom import storage

    pipeline = MemoryPipelineManager(tmp_path)
    store = pipeline.atoms
    try:
        fact = dict(type="persona", content="用户喜欢喝咖啡", priority=80,
                    scene_name="咖啡偏好", entities=["咖啡"])
        ids = {}
        def remember(session):
            return pipeline.persist_candidates(
                [fact], [{"id": ids.setdefault(session, len(ids)+1), "role": "user", "content": fact["content"]}],
                session_id=session, user_id="u",
            )["written"]

        key, = remember("first")
        initial = store.get(key)
        assert initial.event_start is None and initial.event_end is None
        assert "timestamps" not in initial.as_dict()
        assert "ingested_at" not in initial.as_dict()
        assert "ingested_at" not in {row[1] for row in store._conn.execute("PRAGMA table_info(l1_records)")}
        assert tuple(store._conn.execute(
            "SELECT event_start,event_end FROM l1_records WHERE id=?", (key,)
        ).fetchone()) == (None, None)
        pipeline.deduper = lambda matches, **_: [
            {"record_id": matches[0][0].id, "action": "skip", "target_ids": [key]}
        ]
        assert not remember("first")
        assert store.get(key) == initial
        for i in range(1, 4):
            now = f"2099-01-0{i}T00:00:00Z"
            monkeypatch.setattr(storage, "utc_iso", lambda: now)
            assert not remember(f"next-{i}")
            current = store.get(key)
            assert current.as_dict() == {**initial.as_dict(), "updatedAt": now,
                                         "source_message_ids": list(range(1, i + 2))}
            assert store._conn.execute(
                "SELECT updated_time FROM l1_records WHERE id=?", (key,)
            ).fetchone()[0] == now
        pipeline.deduper = lambda matches, **_: [
            {"record_id": matches[0][0].id, "action": "skip", "target_ids": []}
        ]
        now = "2099-02-01T00:00:00Z"
        assert not remember("vague")
        assert store.get(key) == current
        assert store.list_updated() == [current]
    finally:
        pipeline.close(flush=False)


@pytest.mark.parametrize("action", ["skip", "merge"])
def test_separate_visits_survive_conflict_resolution(tmp_path, action):
    from kylinmemory.retrieval.packer import deduplicate_atoms, pack_context

    pipeline = MemoryPipelineManager(tmp_path)
    try:
        def visit(month):
            fact = dict(type="fact", content="用户去北京旅行", priority=80,
                        event_start=month, entities=["北京"])
            key, = pipeline.persist_candidates(
                [fact], [{"id": 1, "role": "user", "content": fact["content"]}],
                session_id=month, user_id="u",
            )["written"]
            return pipeline.atoms.get(key)

        first = visit("2025-03")
        pipeline.deduper = lambda matches, **_: [
            {"record_id": matches[0][0].id, "action": action, "target_ids": [first.id]}
        ]
        second = visit("2025-06")
        assert pipeline.atoms.get(first.id).superseded_by is None
        context = pack_context(list(deduplicate_atoms([(first, {}), (second, {})])))
        assert "2025-03" in context and "2025-06" in context
    finally:
        pipeline.close(flush=False)


def test_task_does_not_overwrite_prior_event_without_correction(tmp_path):
    pipeline = MemoryPipelineManager(tmp_path)
    try:
        def write(session, kind, text, metadata):
            key, = pipeline.persist_candidates(
                [dict(type=kind, content=text, scene_name="索引设计", priority=80, metadata=metadata)],
                [dict(id=1 if session == "first" else 2, role="user", content=text)], session_id=session, user_id="u",
            )["written"]
            return pipeline.atoms.get(key)

        old = write("first", "fact", "数据库索引设计仍在讨论", {})
        pipeline.deduper = lambda matches: [{
            "record_id": matches[0][0].id, "action": "update", "target_ids": [old.id],
            "merged_type": "task", "merged_priority": 90, "merged_content": "周五提交数据库索引设计",
        }]
        new = write("second", "task", "周五提交数据库索引设计", {"status": "todo"})
        assert new.type == "task" and new.metadata == {"status": "todo"}
        assert new.source_message_ids == [2]
        previous = pipeline.atoms.get(old.id)
        assert previous.type == "fact" and previous.superseded_by is None
        assert previous.source_message_ids == [1]
    finally:
        pipeline.close(flush=False)
