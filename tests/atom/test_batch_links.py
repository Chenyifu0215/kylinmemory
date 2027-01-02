"""Temporary relation references must resolve to current, scoped L1 records."""
from contextlib import closing
from dataclasses import replace
import json

import pytest

from kylinmemory.atom.extraction import OpenAICompatibleAtomExtractor
from kylinmemory.atom.models import Atom
from kylinmemory.memory.layered import AtomMemoryProvider
from kylinmemory.pipeline.manager import MemoryPipelineManager


def message(mid):
    return dict(id=mid, role="user", content="年糕误食巧克力，兽医给年糕打了止吐针。")


def fact(text, mid=1, **kw):
    return dict(content=text, type="fact", priority=80, source_message_ids=[mid], **kw)


def response(memories):
    args = dict(scenes=[dict(scene_name="宠物就诊", message_ids=[1], memories=memories)])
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
    link = dict(target_ref=2, relation="CAUSES")
    calls = []
    def request(**kw):
        calls.append(kw)
        return response([fact("年糕误食巧克力", ref=1, relations=[link, link]),
                         fact("兽医给年糕打止吐针", ref=2),
                         fact("兽医给年糕打止吐针", 2, ref=3, relations=[dict(target_ref=2, relation="PART_OF")])])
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


def test_ambiguous_or_rejected_endpoints_cannot_retarget(tmp_path, monkeypatch):
    pairs = [dict(target_ref=ref, relation="PART_OF") for ref in [1, 2, 3, 4]]
    batch = response([fact("第一条", ref=1, relations=pairs),
                      fact("被过滤", 99, ref=2), fact("第三条", ref=3),
                      fact("重复编号", ref=3, relations=[dict(target_ref=True, relation="CAUSES")]),
                      fact("无效日期", ref=4, event_start="bad"),
                      fact("无效关系", relations=[{}, "bad", dict(target_ref=1, relation=["CAUSES"])])])
    monkeypatch.setattr("kylinmemory.llm.client.call_llm", lambda **_: batch)
    owner = provider(tmp_path)
    try:
        p = owner._pipeline
        assert len(p.ingest([message(1)], user_id="u")["written"]) == 4
        assert not edges(p.atoms)
    finally:
        owner.shutdown()


def test_request_local_numbers_survive_checkpoint_replay(tmp_path, monkeypatch):
    replies = iter([
        response([fact("原因 A", ref=1, relations=[dict(target_ref=2, relation="CAUSES")]), fact("结果 A", ref=2)]),
        TimeoutError("interrupted"),
        response([fact("原因 B", 11, ref=1, relations=[dict(target_ref=2, relation="CAUSES")]),
                  fact("结果 B", 11, ref=2)]),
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
        old = p.atoms.upsert(Atom.from_mapping(fact("Caroline lives in Seattle")))
        duplicate = replace(old, id="duplicate")
        change = Atom.from_mapping(fact(content, 2))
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
