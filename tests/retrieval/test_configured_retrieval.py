from dataclasses import replace

from kylinmemory.memory.layered import AtomMemoryProvider
from kylinmemory.atom.models import Atom
from kylinmemory.pipeline.manager import MemoryPipelineManager


def _atom(content, **kwargs):
    return replace(Atom.from_mapping({"type": "episodic", "content": content,
                                      "priority": 70, "teamId": "team", "agentId": "agent",
                                      "userId": "user"}), **kwargs)


def test_prefetch_threshold_limits_and_diagnostics(tmp_path, monkeypatch):
    config = {"top_k": 1, "candidate_k": 3, "score_threshold": 0.5}
    pipeline = MemoryPipelineManager(tmp_path, config={"retrieval": config})
    provider = AtomMemoryProvider(pipeline, object(), user_key="user")
    provider.initialize("session", team_id="team", agent_id="agent")
    a, b = _atom("first note"), _atom("second note")
    pools, diagnostics = [], []

    class Channel:
        name, weight = 'test', 1

        def search(self, query, *, limit, scope):
            pools.append(limit)
            return [(a, .4), (b, .3)]

    pipeline.atoms.engine.register_channel(Channel())
    monkeypatch.setattr("kylinmemory.common.diagnostics.log_memory_retrieval",
                        lambda layer, **fields: diagnostics.append(fields))
    try:
        assert provider.prefetch("unrelated") == ""
        config["score_threshold"] = 0.3
        assert "first note" in provider.prefetch("unrelated")
        assert len(diagnostics[-1]["results"]) == 1
        assert diagnostics[-1]["results"][0]["external_scores"]["test"] == 0.4
        assert diagnostics[-1]["results"][0]["final_score"] > 0
        assert diagnostics[-1]["results"][0]["lexical_rank"] is None
        config["top_k"] = 2
        assert "second note" in provider.prefetch("unrelated")
        config["max_context_chars"] = 20
        assert len(provider.prefetch("unrelated")) == 20
        config["mode"] = "fts"
        assert provider.prefetch("unrelated") == ""
        assert pools == [3, 3, 3, 3]
    finally:
        provider.shutdown()


def test_freshness_and_priority_rerank_similar_candidates(tmp_path, monkeypatch):
    pipeline = MemoryPipelineManager(tmp_path, config={"retrieval": {"mode": "fts"}})
    old = _atom("outdated note", updatedAt="2000-01-01T00:00:00Z")
    fresh = _atom("current note", priority=100)
    pipeline.atoms.upsert_many([old, fresh])
    try:
        assert pipeline.recall("note", limit=1) == [pipeline.atoms.get(fresh.id)]
    finally:
        pipeline.close()
