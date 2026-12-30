from types import SimpleNamespace

from kylinmemory.memory.layered import AtomMemoryProvider
from kylinmemory.pipeline.manager import MemoryPipelineManager


class _Extractor:
    def extract(self, messages, *, session_id=""):
        candidate = SimpleNamespace(
            content="The project runtime is Python.",
            type="fact",
            priority=90,
            scene_name="runtime",
            source_message_ids=[messages[0]["id"]],
            entities=["Python"],
        )
        return SimpleNamespace(memories=[candidate])


def test_boundary_writes_atom_then_builds_scenario_without_legacy_db(tmp_path, session_db_with_source):
    pipeline = MemoryPipelineManager(
        tmp_path, l0_db=session_db_with_source(),
        config={"embedding": {"mode": "disabled"}},
        consolidator=lambda *args, **kwargs: {"scene_name": "runtime", "body": "## Runtime\nPython"},
    )
    provider = AtomMemoryProvider(pipeline, _Extractor(), user_key="user", session_id="s1")
    provider.initialize("s1", agent_workspace="team", agent_identity="agent")

    result = provider.commit_session(
        [{"id": 1, "session_id": "s1", "role": "user", "content": "This project uses Python."}],
        session_id="s1",
    )

    assert result["written"]
    recalled = pipeline.recall("Python", team_id="team", user_id="user", agent_id="agent")
    assert [atom.type for atom in recalled] == ["fact"]
    assert pipeline.scene_store(team_id="team", agent_id="agent").navigation()
    assert (tmp_path / "memory.db").exists()
    assert not (tmp_path / "semantic_memory.db").exists()
    provider.shutdown()


def test_pipeline_uses_memorycore_l2_consolidator_when_configured(tmp_path, session_db_with_source):
    seen = {}

    def consolidate(atoms, *, store, scene_name, summary):
        seen.update(scene_name=scene_name, files=[x.filename for x in store.index()])
        return {"scene_name": scene_name, "summary": "LLM summary", "body": "## 任务场景\nRuntime\n\n## 核心 SOP\n- verify"}

    pipeline = MemoryPipelineManager(
        tmp_path, l0_db=session_db_with_source(),
        config={"embedding": {"mode": "disabled"}},
        extractor=lambda messages, **kwargs: [],
        consolidator=consolidate,
    )
    result = pipeline.persist_candidates(
        [{"content": "The runtime uses Python.", "type": "fact", "priority": 90,
          "scene_name": "runtime", "source_message_ids": [1], "metadata": {}}],
        [{"id": 1, "role": "user", "content": "The runtime uses Python."}],
        session_id="s1", team_id="team", user_id="user", agent_id="agent",
    )
    assert result["written"]
    consolidated = pipeline.consolidate(team_id="team", user_id="user", agent_id="agent", session_id="s1")
    assert consolidated["changed"]
    assert "核心 SOP" in pipeline.scene_store(team_id="team", agent_id="agent").read(consolidated["changed"][0])
    pipeline.close()


def test_technical_fact_and_l2_scene_do_not_trigger_profile(tmp_path, session_db_with_source):
    pipeline = MemoryPipelineManager(
        tmp_path, l0_db=session_db_with_source(),
        config={"embedding": {"mode": "disabled"}},
        consolidator=lambda *args, **kwargs: {"scene_name": "runtime", "body": "## Runtime\nPython"},
    )
    provider = AtomMemoryProvider(
        pipeline, _Extractor(), user_key="user", session_id="s1"
    )
    provider.initialize("s1", agent_workspace="team", agent_identity="agent")
    provider.commit_session(
        [
            {
                "id": 1,
                "session_id": "s1",
                "role": "user",
                "content": "This project uses Python.",
            }
        ],
        session_id="s1",
    )

    batch = provider.prepare_profile_sources()

    assert batch["messages"] == []
    assert batch["input_refs"] == []

    provider.acknowledge_profile_sources(batch)
    assert provider.prepare_profile_sources()["messages"] == []
    provider.shutdown()


def test_mixed_user_l2_scene_is_not_projected_into_personal_l3(tmp_path):
    pipeline = MemoryPipelineManager(
        tmp_path,
        config={"embedding": {"mode": "disabled"}},
        consolidator=lambda *args, **kwargs: {"scene_name": "runtime", "body": "## Runtime\nPython"},
    )
    for user_id, session_id, message_id, content in (
        ("user-a", "s-a", 1, "User A uses Python."),
        ("user-b", "s-b", 2, "User B uses Rust."),
    ):
        persisted = pipeline.persist_candidates(
            [
                {
                    "content": content,
                    "type": "fact",
                    "profile_group": "ecosystem",
                    "priority": 90,
                    "scene_name": "runtime",
                    "source_message_ids": [message_id],
                    "metadata": {},
                }
            ],
            [{"id": message_id, "role": "user", "content": content}],
            session_id=session_id,
            team_id="team",
            user_id=user_id,
            agent_id="agent",
        )
        assert persisted["written"]
        pipeline.consolidate(
            team_id="team",
            user_id=user_id,
            agent_id="agent",
            session_id=session_id,
        )

    batch = pipeline.prepare_profile_sources(
        team_id="team", agent_id="agent", user_id="user-a"
    )

    assert [message["memory_layer"] for message in batch["messages"]] == ["l1"]
    assert batch["messages"][0]["content"] == "User A uses Python."
    pipeline.close()
