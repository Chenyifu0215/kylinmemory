import pytest

from kylinmemory.pipeline.memory_pipeline import MemoryPipelineManager


@pytest.mark.parametrize("enabled", [True, False])
def test_conflict_search_across_sessions(tmp_path, enabled):
    seen = []

    def resolve(matches, **kwargs):
        atom, candidates = matches[0]
        seen.extend(item.sessionId for item in candidates)
        return [{"record_id": atom.id, "action": "update", "target_ids": [item.id for item in candidates]}]

    pipeline = MemoryPipelineManager(tmp_path, config={"cross_session_conflict_detection": enabled}, deduper=resolve)
    try:
        def store(session, place, task=""):
            content = f"Current residence {place}"
            return pipeline.persist_candidates(
                [{"type": "episodic", "content": content, "priority": 80}],
                [{"id": 1, "role": "user", "content": content}],
                session_id=session, user_id="u", agent_id="a", team_id="t", task_id=task,
            )["written"][0]

        store("other", "Beijing", task="other")
        store("old", "Shenzhen")
        new = pipeline.atoms.get(store("new", "Chengdu"))
        assert seen == (["old"] if enabled else [])
        assert new.metadata.get("merged_session_ids", []) == (["old"] if enabled else [])
        assert new.content == "Current residence Chengdu"
    finally:
        pipeline.close()
