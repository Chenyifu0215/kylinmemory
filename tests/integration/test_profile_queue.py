"""Exercise delayed profile processing against real SQLite and encrypted profiles."""
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock


from kylinmemory.atom.models import Atom
from kylinmemory.pipeline.manager import MemoryPipelineManager
from kylinmemory.runtime import MemorySystem
from kylinmemory.user_profile.extractors import OpenAICompatibleProfileExtractor, PROFILE_EXTRACTION_TOOL_NAME
from kylinmemory.user_profile.models import InteractionMessage, ProfileEntry, UserProfile
from tests.helpers import Model, config, response


def fact(n, user="u", **kw):
    return Atom.from_mapping(dict(content=f"用户喜欢第{n}只猫", type="fact", priority=80,
                                  source_message_ids=[n], teamId="t", agentId="a", userId=user, **kw))


def batch(manager, user="u"):
    return manager.prepare_profile_sources(team_id="t", user_id=user, agent_id="a")


def test_queue_snapshot_survives_reopen_confirmation_and_replacement(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        store = manager.atoms
        store.upsert(fact(1))  # no signal
        old = store.upsert(fact(2), profile_group="life")
        store.upsert(fact(3, user="other"), profile_group="life")
        store.upsert(fact(4, taskId="private"), profile_group="life")
        store.upsert(fact(5, is_ephemeral=True, valid_until="2099-01-01T00:00:00Z"), profile_group="life")
        first = batch(manager)
        assert first["input_refs"] == ["l1:" + old.id]
        assert store.confirm(old)
        manager.acknowledge_profile_sources(first)
        assert batch(manager)["input_refs"] == first["input_refs"]
        new = store.upsert(fact(6), replace_ids=[old.id])
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        current = batch(manager)
        assert current["input_refs"] == ["l1:" + new.id]
        assert current["messages"][0]["profile_group"] == "life"
        assert set(manager.atoms.get(new.id).as_dict()).isdisjoint({"profile_group"})
        more = manager.atoms.upsert(fact(7), profile_group="life")
        manager.acknowledge_profile_sources(current)
        assert batch(manager)["input_refs"] == ["l1:" + more.id]
        assert manager.atoms.delete(more.id)
        assert batch(manager)["messages"] == []
        assert len(batch(manager, "other")["messages"]) == 1


def test_queue_reconfirmation_with_new_evidence_only(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        old = manager.atoms.upsert(fact(1))
        for n in (1, 2):
            incoming = fact(n)
            manager._apply_decisions([(incoming, [old])],
                                     [dict(record_id=incoming.id, action="skip", target_ids=[old.id])],
                                     {incoming.id: "life"})
            assert len(batch(manager)["messages"]) == n - 1


def test_routed_empty_result_costs_one_call_and_only_sends_its_subtree():
    create = MagicMock(return_value=response(PROFILE_EXTRACTION_TOOL_NAME, {"updates": []}))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    extractor = OpenAICompatibleProfileExtractor(client=client, model="test", api_mode="chat_completions")
    def entry(value):
        return ProfileEntry(value=value, confidence=1, source="explicit", lifecycle="static")
    profile = UserProfile(user_id="u", entries={
        "life.relations.pets": entry(["年糕：橘猫"]), "basic.preferred_name": entry("privatecanary")})
    messages = [InteractionMessage(role="user", content=f"用户喜欢第{i}只猫", source="l1",
                                   profile_group="life") for i in range(2)]
    assert not extractor.extract("u", messages, profile).updates
    create.assert_called_once()
    args = create.call_args.kwargs
    payload = json.loads(args["messages"][1]["content"])
    assert set(payload["current_profile"]) == {"life.relations.pets"}
    assert "privatecanary" not in str(args) and "basic.preferred_name" not in str(args)
    paths = args["tools"][0]["function"]["parameters"]["properties"]["updates"]["items"]["properties"]["path"]
    assert all(p.startswith("life.") for p in paths["enum"])


class ProfileModel(Model):
    def __init__(self, broken=False):
        super().__init__()
        self.broken = broken
        self.profiles = []

    def create(self, **kwargs):
        if kwargs["tools"][0]["function"]["name"] == PROFILE_EXTRACTION_TOOL_NAME:
            self.profiles.append(kwargs)
            if self.broken:
                return response(PROFILE_EXTRACTION_TOOL_NAME, {})
        return super().create(**kwargs)


def system(home, model, **profile):
    cfg = config()
    cfg["memory"]["atom"].update(enable_dedup=False, every_n_conversations=99,
                                  scenario={"enabled": False, "llm_enabled": False})
    cfg["user_profile"].update(max_attempts=1, **profile)
    return MemorySystem(home, config=cfg, client=model, main_runtime={"model": "memory-test", "call_llm": model.create})


def flush_l1(mem):
    p = mem.provider
    result = p._pipeline.flush_session(p._scheduler_key(mem.session_id))
    assert result["success"]


def test_five_signals_are_processed_once(tmp_path):
    model = ProfileModel()
    with system(tmp_path, model) as mem:
        for n in range(5):
            mem.observe(f"称呼我小王，第{n}条")
            flush_l1(mem)
            assert len(model.profiles) == int(n == 4)
        assert len(json.loads(model.profiles[0]["messages"][1]["content"])["messages"]) == 5
        assert not mem.provider.prepare_profile_sources()["messages"]
        assert "小王" in mem.context("姓名")["system"]
    assert len(model.profiles) == 1


def test_twenty_turn_limit_flushes_small_batch(tmp_path):
    model = ProfileModel()
    with system(tmp_path, model) as mem:
        mem.observe("叫我小王")
        flush_l1(mem)
        for i in range(18):
            mem.observe(f"项目进度{i}")
        assert not model.profiles
        mem.observe("项目更新")
        assert len(model.profiles) == 1


def test_urgent_turn_does_not_wait_for_threshold(tmp_path):
    model = ProfileModel()
    with system(tmp_path, model) as mem:
        mem.observe("更正一下，请叫我小王")
        assert len(model.profiles) == 1
        assert "小王" in mem.context("称呼")["system"]


def test_invalid_response_retained_and_recovered_at_startup(tmp_path):
    broken = ProfileModel(broken=True)
    with system(tmp_path, broken) as mem:
        mem.observe("叫我小王")
        assert mem.commit()["profile"]["status"] == "failed"
        assert mem.provider.prepare_profile_sources()["messages"]
    working = ProfileModel()
    with system(tmp_path, working) as mem:
        assert len(working.profiles) == 1
        assert not mem.provider.prepare_profile_sources()["messages"]
        assert "小王" in mem.context("称呼")["system"]
    assert len(working.profiles) == 1


def test_unmarked_technical_fact_does_not_invoke_profile(tmp_path):
    class TechnicalModel(ProfileModel):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            fn = result.choices[0].message.tool_calls[0].function
            if fn.name == "l1_memory_extraction":
                data = json.loads(fn.arguments)
                fact = data["scenes"][0]["memories"][0]
                fact.pop("profile_group")
                fact.update(type="fact", content="项目使用 SQLite。")
                fn.arguments = json.dumps(data)
            return result

    model = TechnicalModel()
    with system(tmp_path, model) as mem:
        mem.observe("项目使用 SQLite。")
        mem.commit()
        assert mem.status()["l1"] == 1
        assert not mem.provider.prepare_profile_sources()["messages"]
    assert not model.profiles


def test_explicit_deletion_is_immediate_and_survives_restart(tmp_path):
    class DeletionModel(ProfileModel):
        deleting = False

        def create(self, **kwargs):
            result = super().create(**kwargs)
            if not self.deleting:
                return result
            fn = result.choices[0].message.tool_calls[0].function
            data = json.loads(fn.arguments)
            quote = "用户明确要求忘记我的称呼。"
            if fn.name == "l1_memory_extraction":
                data["scenes"][0]["memories"][0].update(content=quote, type="instruction")
            if fn.name == PROFILE_EXTRACTION_TOOL_NAME:
                data["updates"][0].update(action="delete", value=None, evidence_quote=quote)
            fn.arguments = json.dumps(data)
            return result

    model = DeletionModel()
    with system(tmp_path, model) as mem:
        mem.observe("叫我小王")
        mem.commit()
        assert "小王" in mem.context("称呼")["system"]
        model.deleting = True
        mem.observe("请忘记我的称呼")
        assert len(model.profiles) == 2
        assert not mem.provider.prepare_profile_sources()["messages"]
        assert "小王" not in mem.context("称呼")["system"]
    with system(tmp_path, model) as mem:
        assert "小王" not in mem.context("称呼")["system"]


class MixedProfileModel(ProfileModel):
    def create(self, **kwargs):
        if kwargs["tools"][0]["function"]["name"] != PROFILE_EXTRACTION_TOOL_NAME:
            return super().create(**kwargs)
        rows = json.loads(kwargs["messages"][1]["content"])["messages"]
        self.profiles.append([row["content"] for row in rows])
        updates = []
        for row in rows:
            text = row["content"]
            item = dict(source_id=row["source_id"], path="interests.items", action="append",
                        value=[text], explicit=True, confidence=1.0, evidence_quote=text)
            if text.startswith("错误"):
                item["path"] = "unknown.field"
            if text == "错引":
                item["evidence_quote"] = "未出现"
            if text == "未知来源":
                item["source_id"] = 999
            if text == "断网":
                raise TimeoutError("offline")
            updates.append(item)
        return response(PROFILE_EXTRACTION_TOOL_NAME, {"updates": updates})


def enqueue(mem, text, group="interests"):
    p = mem.provider
    atom = Atom.from_mapping(dict(content=text, type="persona", priority=80,
                                  source_message_ids=[1], userId=p.user_key, teamId=p._team_id,
                                  taskId=p._task_id, agentId=p._agent_id))
    return p._pipeline.atoms.upsert(atom, profile_group=group)


def test_partial_success_retries_only_bad_rows_and_keeps_l1(tmp_path):
    model = MixedProfileModel()
    with system(tmp_path, model) as mem:
        for text in ["足球", "音乐", "摄影", "游泳"]:
            enqueue(mem, text)
        bad = enqueue(mem, "错误字段")
        result = mem.commit()["profile"]
        assert result["status"] == "partial" and result["applied"] == 4
        snapshot = mem.provider.prepare_profile_sources()
        assert snapshot["failures"] == {bad.id: 1}
        enqueue(mem, "骑行")
        mem.commit()
        assert model.profiles[1:] == [["错误字段"], ["骑行"]]
        assert mem.provider.prepare_profile_sources()["failures"] == {bad.id: 2}
        mem.commit()
        assert not mem.provider.prepare_profile_sources()["messages"]
        assert mem.provider._pipeline.atoms.get(bad.id)
        runtime = mem.agent._user_profile_runtime
        interests = runtime.service.profile(runtime.user_id).entries["interests.items"]
        assert interests.value == ["足球", "音乐", "摄影", "游泳", "骑行"]


def test_isolation_and_protected_failures_survive_restart(tmp_path):
    model = MixedProfileModel()
    with system(tmp_path, model) as mem:
        enqueue(mem, "足球")
        bad = enqueue(mem, "未知来源")
        assert mem.commit()["profile"]["applied"] == 1
        assert model.profiles == [["足球", "未知来源"], ["足球"], ["未知来源"]]
        assert mem.provider.prepare_profile_sources()["failures"] == {bad.id: 1}
        boundary = enqueue(mem, "错误隐私", "boundaries")
        deletion = enqueue(mem, "错误删除请求", "life")
        for _ in range(3):
            mem.commit()
        assert set(mem.provider.prepare_profile_sources()["failures"]) == {boundary.id, deletion.id}
    with system(tmp_path, model) as mem:
        assert all(n > 3 for n in mem.provider.prepare_profile_sources()["failures"].values())
        assert mem.agent._user_profile_runtime.urgent_pending


def test_network_error_does_not_count_as_bad_source(tmp_path):
    with system(tmp_path, MixedProfileModel()) as mem:
        bad = enqueue(mem, "断网")
        assert mem.commit()["profile"]["status"] == "failed"
        assert mem.provider.prepare_profile_sources()["failures"] == {bad.id: 0}


def test_valid_boundary_and_bad_quote_do_not_keep_prompt_hidden(tmp_path):
    class PrivacyModel(MixedProfileModel):
        def create(self, **kwargs):
            result = super().create(**kwargs)
            fn = result.choices[0].message.tool_calls[0].function
            payload = json.loads(fn.arguments)
            for update in payload["updates"]:
                if update["evidence_quote"] == "不要透露住址":
                    update["path"] = "boundaries.content_policies"
            return response(fn.name, payload)

    with system(tmp_path, PrivacyModel()) as mem:
        enqueue(mem, "不要透露住址", "boundaries")
        bad = enqueue(mem, "错引")
        result = mem.commit()["profile"]
        assert result["status"] == "partial" and result["applied"] == 1
        assert mem.provider.prepare_profile_sources()["failures"] == {bad.id: 1}
        assert "不要透露住址" in mem.agent._user_profile_runtime.profile_prompt()


def test_pending_upgrade_and_stale_failure_snapshot(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        old = manager.atoms.upsert(fact(1), profile_group="life")
        db = manager.atoms.db_path
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("ALTER TABLE l3_pending DROP COLUMN failures")
    with closing(MemoryPipelineManager(tmp_path)) as manager:
        snapshot = batch(manager)
        assert snapshot["failures"] == {old.id: 0}
        snapshot["failed_refs"] = [old.id]
        manager.acknowledge_profile_sources(snapshot)
        manager.acknowledge_profile_sources(snapshot)
        assert batch(manager)["failures"] == {old.id: 1}
        assert manager.atoms.confirm(old, profile_group="life")
        manager.acknowledge_profile_sources(snapshot)
        assert batch(manager)["failures"] == {old.id: 0}
