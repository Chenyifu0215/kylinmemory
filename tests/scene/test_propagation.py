from contextlib import closing

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.pipeline.manager import MemoryPipelineManager
from kylinmemory.runtime import MemorySystem
from tests.helpers import Model, config


SCOPE = dict(team_id="", agent_id="", user_id="", task_id="")


def fact(content, name="project"):
    return Atom.from_mapping(dict(content=content, scene_name=name, type="fact", priority=80))


def rebuild(calls):
    def run(atoms, *, store, **kwargs):
        target, = store.index()
        assert not target.summary and not store.read(target.filename)
        calls.append([a.content for a in atoms])
        return dict(action="update", target_files=[target.filename], body="## " + " ".join(calls[-1]),
                    summary=" ".join(calls[-1]))
    return run


def test_confirm_and_equivalent_merge_skip_model_and_rebind_sources(tmp_path):
    calls = []
    with closing(MemoryPipelineManager(tmp_path, consolidator=rebuild(calls))) as p:
        first, second = p.atoms.upsert_many([fact("same"), fact("same")])
        p.consolidate(body="## original", scene_name="project")
        assert p.atoms.confirm(first)
        assert p.consolidate()["skipped"]
        replacement = p.atoms.upsert(fact("same"), replace_ids=[first.id, second.id])
        assert p.consolidate()["changed"] == ["project.md"]
        text, sources = p.scoped_scene_sources("project.md", **SCOPE)
        assert "## original" in text and sources == [replacement]
        assert p.consolidate()["skipped"]
        assert not calls


def test_rebuild_only_affected_scene_and_remove_last_source(tmp_path):
    calls = []
    with closing(MemoryPipelineManager(tmp_path, consolidator=rebuild(calls))) as p:
        first, second = p.atoms.upsert_many([fact("old"), fact("keep")])
        p.consolidate(body="## old and keep", scene_name="project")
        p.atoms.upsert(fact("unrelated", "other"))
        p.consolidate(body="## other", scene_name="other")
        other = p.scene_store().read("other.md")
        new = p.atoms.upsert(fact("new"), replace_ids=[first.id])
        with pytest.raises(ValueError):
            p.read_scoped_scene("project.md", **SCOPE)
        assert [e.filename for e in p.current_scenes(**SCOPE)] == ["other.md"]
        assert p.consolidate()["changed"] == ["project.md"]
        assert calls == [["keep", "new"]]
        assert "old" not in p.read_scoped_scene("project.md", **SCOPE)
        assert p.atoms.expire(second.id)
        assert p.consolidate()["changed"] == ["project.md"]
        assert calls[-1] == ["new"]
        assert p.atoms.delete(new.id)
        assert p.consolidate()["changed"] == ["project.md"]
        assert len(calls) == 2 and not (p.scene_store().scene_dir / "project.md").exists()
        assert p.scene_store().read("other.md") == other


def test_rebuild_retry_after_restart_keeps_archive_cold(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as p:
        a = p.atoms.upsert(fact("old"))
        p.consolidate(body="## old", scene_name="project")
        store = p.scene_store()
        store._archive("project.md")
        p.atoms.atomic_update(a.id, {"content": "new"})
        assert p.consolidate_documents()["deferred"]
    with closing(MemoryPipelineManager(tmp_path, consolidator=lambda *args, **kw: {})) as p:
        assert not p.consolidate()["success"]
        assert "old" in p.scene_store().read_listed("archive/project.md")
        with pytest.raises(ValueError):
            p.read_scoped_scene("archive/project.md", **SCOPE)
    calls = []
    with closing(MemoryPipelineManager(tmp_path, consolidator=rebuild(calls))) as p:
        assert p.consolidate()["changed"] == ["archive/project.md"]
        assert p.scene_store().index() == []
        assert "new" in p.read_scoped_scene("archive/project.md", **SCOPE)
        assert calls == [["new"]]


def test_forget_immediately_unlinks_event_even_with_profile_disabled(tmp_path):
    settings = config()
    settings["user_profile"]["enabled"] = False
    with MemorySystem(tmp_path, config=settings, client=Model()) as mem:
        mem.observe("请叫我小王")
        assert mem.consolidate()["success"]
        p = mem.provider._pipeline
        key = mem.provider._scheduler_key(mem.session_id)
        assert not p._scheduler_state[key]["l2_pending"]
        old = mem.recall("小王")[0]
        assert p.atoms.expire(old["id"])
        assert not p._scheduler_state[key]["l2_pending"]
        assert not mem.scenes()
        assert not mem.provider.system_prompt_block()
        assert mem.consolidate()["skipped"]
        assert not p.atoms._conn.execute("SELECT 1 FROM l2_events").fetchone()


def test_replacement_during_model_call_discards_stale_output(tmp_path):
    calls = []
    with closing(MemoryPipelineManager(tmp_path)) as p:
        first = p.atoms.upsert(fact("first"))
        p.consolidate(body="## first", scene_name="project")
        second = p.atoms.upsert(fact("second"), replace_ids=[first.id])

        def mutate(*args, **kwargs):
            p.atoms.upsert(fact("third"), replace_ids=[second.id])
            return dict(body="## second")

        p.consolidator = mutate
        assert not p.consolidate()["success"]
        assert "second" not in p.scene_store().read("project.md")
        p.consolidator = rebuild(calls)
        assert p.consolidate()["success"] and calls == [["third"]]
        assert "third" in p.read_scoped_scene("project.md", **SCOPE)


def test_expired_revision_is_hidden_before_cleanup(tmp_path, monkeypatch):
    with closing(MemoryPipelineManager(tmp_path)) as p:
        a = fact("expired")
        a.valid_until = "2099-01-01T00:00:00Z"
        p.atoms.upsert(a)
        p.consolidate(body="## expired", scene_name="project")
        monkeypatch.setattr("kylinmemory.scene.sources.utc_iso", lambda: "2100-01-01T00:00:00Z")
        monkeypatch.setattr("kylinmemory.scene.propagation.utc_iso", lambda: "2100-01-01T00:00:00Z")
        assert not p.current_scenes(**SCOPE)
        assert p.consolidate_documents()["changed"] == ["project.md"]
        assert not p.scene_store().index()


def test_one_replacement_updates_profile_and_scene(tmp_path):
    settings = config()
    model = Model()
    with MemorySystem(tmp_path, config=settings, client=model) as mem:
        mem.observe("请叫我小王")
        mem.consolidate()
        mem.commit()
        pipeline = mem.provider._pipeline
        old = pipeline.atoms.get(mem.recall("小王")[0]["id"])
        runtime = mem.agent._user_profile_runtime
        assert runtime.groups_for_atoms(runtime.user_id, [old.id]) == {"basic"}
        replacement = Atom.from_mapping(dict(old.as_dict(), id="renamed", content="用户希望被称呼为小李。"))
        filename = mem.scenes()[0]["filename"]
        pipeline.atoms.upsert(replacement, replace_ids=[old.id])
        assert not pipeline._scheduler_state[mem.provider._scheduler_key(mem.session_id)]["l2_pending"]
        assert mem.provider.prepare_profile_sources()["input_refs"] == ["l1:renamed"]
        assert "小王" not in runtime.profile_prompt()
        assert mem.scenes()[0]["filename"] == filename
        assert "小李" in mem.read_scene(filename) and "小王" not in mem.read_scene(filename)
        before = len(model.calls)
        assert mem.consolidate()["skipped"]
        assert len(model.calls) == before
        assert mem.provider.prepare_profile_sources()["input_refs"] == ["l1:renamed"]
