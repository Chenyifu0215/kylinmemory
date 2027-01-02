"""Temporary relation references must resolve to current, scoped L1 records."""
from contextlib import closing
from dataclasses import replace
import json

import pytest

from kylinmemory.atom.extraction import OpenAICompatibleAtomExtractor, _l1_extraction_tool
from kylinmemory.atom.models import Atom
from kylinmemory.memory.layered import AtomMemoryProvider
from kylinmemory.pipeline.manager import MemoryPipelineManager


def message(mid):
    return dict(id=mid, role="user", content="年糕误食巧克力，兽医给年糕打了止吐针。")


def fact(text, mid=1, **kw):
    return dict(content=text, type="fact", priority=80, source_message_ids=[mid], **kw)


def edge(src, dst, kind="CAUSES"):
    return {"from": src, "to": dst, "type": kind}


def response(memories, relations=(), *scenes):
    args = dict(scenes=[dict(scene_name="宠物就诊", message_ids=[1], memories=memories,
                             relations=relations), *scenes])
    function = dict(name="l1_memory_extraction", arguments=json.dumps(args))
    return dict(choices=[dict(message=dict(tool_calls=[dict(function=function)]))])


def edges(store):
    return [tuple(row) for row in store._conn.execute("""
        SELECT a.content,b.content,e.relation FROM l1_edges e JOIN l1_records a ON a.id=e.src_id
        JOIN l1_records b ON b.id=e.dst_id ORDER BY a.content,b.content""")]


def provider(tmp_path):
    pipeline = MemoryPipelineManager(tmp_path, deduper=lambda _: [])
    extractor = OpenAICompatibleAtomExtractor(max_attempts=1, checkpoint_dir=tmp_path / "checkpoints")
    return AtomMemoryProvider(pipeline, extractor, user_key="u")


def test_extract_forward_edge_and_resolve_after_dedup(tmp_path, monkeypatch):
    calls = []
    def request(**kw):
        calls.append(kw)
        return response([fact("年糕误食巧克力"), fact("兽医给年糕打止吐针"), fact("兽医给年糕打止吐针", 2)],
                        [edge(1, 2), edge(1, 2), edge(3, 2, "PART_OF")])
    monkeypatch.setattr("kylinmemory.llm.client.call_llm", request)
    owner = provider(tmp_path)
    try:
        p = owner._pipeline
        result = p.ingest([message(1), message(2)], user_id="u")
        assert len(calls) == 1 and len(result["written"]) == 2
        assert edges(p.atoms) == [("年糕误食巧克力", "兽医给年糕打止吐针", "CAUSES")]
        assert not any("batch_refs" in a.as_dict() for a in p.atoms.get_many(result["written"]))
        assert any(a.source_message_ids == [1, 2] for a in p.atoms.get_many(result["written"]))
    finally:
        owner.shutdown()


def test_schema_numbers_memories_implicitly_per_scene():
    scene = _l1_extraction_tool()["function"]["parameters"]["properties"]["scenes"]["items"]
    properties = scene["properties"]
    assert "relations" in scene["required"]
    assert {"ref", "relations"}.isdisjoint(properties["memories"]["items"]["properties"])
    fields = properties["relations"]["items"]["properties"]
    assert fields["from"] == fields["to"] == {"type": "integer", "minimum": 1}
    assert set(fields["type"]["enum"]) == {"CAUSES", "PART_OF", "RELATES_TO"}


@pytest.mark.parametrize("whole, part", [
    ("The Atlas migration project includes a separate billing migration.", "The billing migration finished."),
    ("春季工程包含车站改造。", "车站改造已竣工。"),
])
def test_explicit_inclusion_never_links_whole_to_component(whole, part):
    from kylinmemory.atom.extraction import _parse_scene_extraction
    items = _parse_scene_extraction([dict(scene_name="工程", memories=[fact(whole), fact(part)],
                                          relations=[edge(1, 2, "PART_OF"), edge(2, 1, "PART_OF")])])
    assert not items[0].batch_links
    assert items[1].batch_links == ((items[0].batch_refs[0], "PART_OF"),)


def test_rejected_endpoints_leave_holes_in_each_scene(tmp_path, monkeypatch):
    batch = response(
        [fact("原因 A"), fact("被过滤", 99), fact("无效日期", event_start="bad"), None, fact("结果 A")],
        [edge(1, n) for n in (1, 2, 3, 4, 5, 6)],
        dict(scene_name="项目验收", message_ids=[2],
             memories=[fact("整体 B", 2), fact("部分 B", 2)],
             relations=[edge(2, 1, "PART_OF"), edge(2, 5), edge(3, 1)]))
    monkeypatch.setattr("kylinmemory.llm.client.call_llm", lambda **_: batch)
    owner = provider(tmp_path)
    try:
        p = owner._pipeline
        assert len(p.ingest([message(1), message(2)], user_id="u")["written"]) == 4
        assert set(edges(p.atoms)) == {("原因 A", "结果 A", "CAUSES"), ("部分 B", "整体 B", "PART_OF")}
    finally:
        owner.shutdown()


@pytest.mark.parametrize("invalid", [
    [edge(0, 1), edge(1, -1), edge(1, True), edge(True, 2), edge(1.0, 2), edge(1, "2")],
    [edge(1, 1), edge(1, 2, ["CAUSES"]), edge(1, 2, "UNKNOWN"), {}, None, "bad"],
    {"from": 1, "to": 2, "type": "CAUSES"}, None,
])
def test_bad_edges_do_not_drop_memories_or_accept_legacy_refs(tmp_path, monkeypatch, invalid):
    batch = response([fact("第一条", ref=1, relations=[dict(target_ref=2, relation="CAUSES")]),
                      fact("第二条", ref=2)], invalid)
    monkeypatch.setattr("kylinmemory.llm.client.call_llm", lambda **_: batch)
    owner = provider(tmp_path)
    try:
        p = owner._pipeline
        assert len(p.ingest([message(1)], user_id="u")["written"]) == 2
        assert not edges(p.atoms)
    finally:
        owner.shutdown()


def test_zero_based_scene_loses_only_its_edges():
    from kylinmemory.atom.extraction import _parse_scene_extraction
    items = _parse_scene_extraction([
        dict(scene_name="A", memories=[fact("a"), fact("b"), fact("c")],
             relations=[edge(1, 0), edge(2, 1)]),
        dict(scene_name="B", memories=[fact("d"), fact("e")], relations=[edge(1, 2)]),
    ])
    assert len(items) == 5
    assert all(not item.batch_links and not item.batch_refs for item in items[:3])
    assert items[3].batch_links == ((items[4].batch_refs[0], "CAUSES"),)


@pytest.mark.parametrize('kind,detail,expected', [
    ("CAUSES", "这直接导致了服务中断。", True),
    ("CAUSES", "That forced the team to cancel the workshop.", True),
    ("PART_OF", "The workshop is part of the spring festival.", True),
    ("RELATES_TO", "This refers to the launch mentioned earlier.", True),
    ("CAUSES", "My friend also went there.", False),
    ("PART_OF", "We both live in London.", False),
    ("RELATES_TO", "上周我也去了杭州。", False),
])
def test_distinct_turns_need_direct_evidence_for_a_scene_edge(monkeypatch, kind, detail, expected):
    batch = response([fact("事实 A"), fact("事实 B", 2)], [edge(1, 2, kind)])
    monkeypatch.setattr("kylinmemory.llm.client.call_llm", lambda **_: batch)
    items = OpenAICompatibleAtomExtractor().extract([
        dict(id=1, role="user", content="The team met in London."),
        dict(id=2, role="user", content=detail),
    ]).memories
    assert len(items) == 2
    assert any(item.batch_links for item in items) is expected


def test_request_local_numbers_survive_checkpoint_replay(tmp_path, monkeypatch):
    replies = iter([
        response([fact("原因 A"), fact("结果 A")], [edge(1, 2)]),
        TimeoutError("interrupted"),
        response([fact("原因 B", 11), fact("结果 B", 11)], [edge(1, 2)]),
    ])
    def request(**kw):
        item = next(replies)
        if isinstance(item, Exception):
            raise item
        return item
    monkeypatch.setattr("kylinmemory.llm.client.call_llm", request)
    owner = provider(tmp_path)
    try:
        p = owner._pipeline
        messages = [message(i) for i in range(1, 12)]
        with pytest.raises(TimeoutError):
            p.ingest(messages, session_id="s", user_id="u")
        assert len(p.ingest(messages, session_id="s", user_id="u")["written"]) == 4
        assert edges(p.atoms) == [("原因 A", "结果 A", "CAUSES"), ("原因 B", "结果 B", "CAUSES")]
    finally:
        owner.shutdown()


def test_confirmed_endpoint_and_merge_keep_direction(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as p:
        old = p.atoms.upsert(Atom.from_mapping(fact("年糕误食巧克力")))
        again = replace(old, id="again", source_message_ids=[2])
        other = Atom.from_mapping(fact("医院急诊", 3))
        written = p._apply_decisions([(again, [old]), (other, [])], [
            dict(record_id=again.id, action="skip", target_ids=[old.id]),
            dict(record_id=other.id, action="store")],
            batch_links=[(again.id, other.id, "CAUSES")])
        assert len(written) == 1
        assert edges(p.atoms) == [(old.content, other.content, "CAUSES")]
        current = p.atoms.get(old.id)
        merged = p.atoms.upsert(replace(current, id="merged", content="年糕误食了黑巧克力"),
                                replace_ids=[old.id], expected=current, merge=True)
        assert set(edges(p.atoms)) == {(merged.content, other.content, "CAUSES"),
                                      (old.content, other.content, "CAUSES")}


@pytest.mark.parametrize("action,content", [
    ("merge", "Caroline lives in Seattle near the museum"),
    ("update", "Caroline now lives in Toronto"),
])
def test_reference_to_duplicate_follows_only_a_same_batch_merge(tmp_path, action, content):
    with closing(MemoryPipelineManager(tmp_path)) as p:
        old = p.atoms.upsert(replace(Atom.from_mapping(fact("Caroline lives in Seattle")), type="persona"))
        duplicate = replace(old, id="duplicate")
        change = replace(Atom.from_mapping(fact(content, 2)), type="persona")
        first = Atom.from_mapping(fact("Earlier context", 3))
        second = Atom.from_mapping(fact("Later context", 4))
        p._apply_decisions([(duplicate, [old]), (change, [old]), (first, []), (second, [])], [
            dict(record_id=duplicate.id, action="skip", target_ids=[]),
            dict(record_id=change.id, action=action, target_ids=[old.id], merged_content=content),
            dict(record_id=first.id, action="store"),
            dict(record_id=second.id, action="store"),
        ], batch_links=[(first.id, duplicate.id, "RELATES_TO"), (second.id, change.id, "PART_OF")])
        assert p.atoms.get(old.id).superseded_by == change.id
        expected = {(second.content, content, "PART_OF")}
        if action == "merge":
            expected.add((first.content, content, "RELATES_TO"))
        assert set(edges(p.atoms)) == expected


def test_write_guard_and_cache_invalidation(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as p:
        store = p.atoms
        a, b, private = store.upsert_many([Atom.from_mapping(fact(text, userId=uid))
                                           for text, uid in [("launch", "u"), ("delay", "u"), ("secret", "v")]])
        version = store.cache_version(("", "u", "", ""))
        store.link_batch([(a, b, "PART_OF"), (a, a, "CAUSES"), (a, private, "CAUSES"),
                          (a, b, "UNKNOWN"), (a, b, "PART_OF")])
        assert edges(store) == [("launch", "delay", "PART_OF")]
        assert store.cache_version(("", "u", "", "")) != version
        store.atomic_update(b.id, {"content": "new detail"})
        store.link_batch([(a, b, "CAUSES")])
        assert len(edges(store)) == 1
        store.expire(a.id)
        store.link_batch([(a, store.get(b.id), "CAUSES")])
        assert len(edges(store)) == 1
