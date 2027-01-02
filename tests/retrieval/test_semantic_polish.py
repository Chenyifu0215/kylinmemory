"""Exercise semantic hints through real local indexes, with no network access."""
from contextlib import closing
from unittest.mock import Mock

import pytest

from kylinmemory.atom.extraction import _parse_scene_extraction
from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.pipeline.manager import MemoryPipelineManager
from kylinmemory.retrieval.assist import expand_query_with_llm
from kylinmemory.retrieval.tokenizer import index_text, query_terms
from kylinmemory.scene.storage import ScenarioStore


def fact(text, **fields):
    defaults = dict(content=text, scene_name="通勤", priority=70, type="fact",
                    teamId="team", userId="user", agentId="agent")
    return Atom.from_mapping({**defaults, **fields})


@pytest.mark.parametrize("content, phrase", [
    ("出门只乘地铁", "交通方式"),
    ("妈妈喜欢兰花", "母亲节礼物"),
    ("医生叮嘱少吃辛辣", "胃不舒服"),
])
def test_predicted_phrases_bridge_disjoint_text(tmp_path, content, phrase):
    # Simulate model output, including malformed and duplicated optional terms.
    raw = dict(content=content, source_message_ids=[1], keywords=[
        "日常", None, "x" * 33, " ABC ", "abc", phrase, "一号", "二号", "三号", "四号", "五号",
    ])
    candidate, = _parse_scene_extraction([raw])
    assert candidate.keywords == ["ABC", phrase, "一号", "二号", "三号", "四号"]
    with closing(AtomStore(tmp_path)) as db:
        record = fact(content)
        db.upsert(record)
        assert not db.search(phrase)
        db.atomic_update(record.id, {"keywords": candidate.keywords})
        assert db.search(phrase)[0].id == record.id


@pytest.mark.parametrize("options, expected", [
    ({}, 0), ({"confidence_threshold": 1}, 1), ({"min_results": 2}, 1),
])
def test_rewrite_policy(tmp_path, options, expected):
    rewrite = Mock(return_value=["地铁"])
    config = {"llm_assist": {"enabled": True, **options}}
    with closing(AtomStore(tmp_path, retrieval=config, assist_fn=rewrite)) as db:
        record = fact("地铁换乘")
        db.upsert(record)
        assert db.search("地铁")
        assert rewrite.call_count == expected
        assert db.search("出行")[0].id == record.id
        assert rewrite.call_count == expected + 1


@pytest.mark.parametrize("options, budget", [({}, 64), ({"max_tokens": 512}, 128)])
def test_provider_budget(monkeypatch, options, budget):
    provider = Mock(return_value='[" a ", "a", "", "b", "c", "d", "e", "f"]')
    monkeypatch.setattr("kylinmemory.llm.client.call_llm", provider)
    terms = expand_query_with_llm("出行", scene_hints=[], entity_hints=[], config=options)
    assert terms == list("abcde")
    assert provider.call_args.kwargs["max_tokens"] == budget


def test_query_boundaries_leave_index_and_short_queries_intact():
    assert query_terms("请问平时有没有关于通勤的记录呀") == ["通勤", "记录"]
    assert "勤的" in index_text("通勤的记录")
    assert query_terms("我的狗呢")
    assert {"的士", "目的", "了解", "了不"} <= set(query_terms("的士目的地，了解了不起"))


def test_recent_scene_filters_before_limit_and_deduplicates(tmp_path, l0_db, link_source):
    config = {"cross_session_conflict_detection": False, "conflict_scene_recent_k": 1}
    with closing(MemoryPipelineManager(tmp_path, config=config, l0_db=l0_db)) as pipeline:
        old = link_source(fact("骑车"), "chat")
        excluded = [fact("散步", **change) for change in [
            {"taskId": "other"}, {"userId": "other"}, {"teamId": "other"},
            {"agentId": "other"}, {"scene_name": "运动"},
            {"valid_from": "2100-01-01T00:00:00Z"}, {"valid_until": "2001-01-01T00:00:00Z"},
        ]]
        for item in excluded:
            link_source(item, "chat")
        excluded.append(link_source(fact("散步"), "other"))
        pipeline.atoms.upsert_many([old, *excluded])
        assert not pipeline._conflict_candidates(fact("步行"), session_id="chat")
        for query in ("因为下雨改步行", "骑车"):
            assert [a.id for a in pipeline._conflict_candidates(fact(query), session_id="chat")] == [old.id]
        assert not pipeline._conflict_candidates(old, session_id="chat")
        pipeline.conflict_scene_recent_k = 0
        assert not pipeline._conflict_candidates(fact("因为下雨改步行"), session_id="chat")


def test_navigation_cap_does_not_mutate_index(tmp_path):
    with closing(ScenarioStore(tmp_path, scope="global")) as store:
        for day, heat in enumerate([9, 1, 1], start=1):
            stamp = f"2026-01-0{day}T00:00:00+00:00"
            doc = store._scene_document(updated=stamp, summary="摘要", heat=heat, body="正文")
            store.write(f"day{day}.md", doc)
        before = store.navigation()
        first, second, footer = store.navigation(max_entries=2).splitlines()
        assert "day1.md" in first and "day3.md" in second
        assert "memory_search" in footer
        assert store.navigation(max_entries=0) == before
        assert "day2.md" in before


def test_default_rewrite_omits_unrelated_scope_hints(monkeypatch):
    import json
    provider = Mock(return_value='["茶叶"]')
    monkeypatch.setattr("kylinmemory.llm.client.call_llm", provider)
    expand_query_with_llm("泡饮", scene_hints=['项目A'], entity_hints=['张三'], config={})
    messages = provider.call_args.kwargs['messages']
    assert json.loads(messages[-1]['content']) == {'query': '泡饮'}
